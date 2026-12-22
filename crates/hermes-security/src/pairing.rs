//! Time-limited device/DM pairing codes for messaging platforms.
//!
//! [`PairingGate`] issues 8-character alphanumeric pairing codes derived from an
//! HMAC-SHA256 of a process secret under a per-issue nonce, so codes cannot be
//! predicted without the secret. Verification compares HMAC digests in constant
//! time, codes are single-use and expire after a configurable TTL, and repeated
//! failed attempts trigger a bounded per-sender exponential lockout (fail closed
//! for that sender without locking out other callers or blocking code issuance).
//! Successfully paired senders are remembered in per-platform allowlists.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::time::{Duration as StdDuration, Instant};

use hermes_core::HermesResult;
use hmac::{Hmac, Mac};
use sha2::Sha256;
use time::{Duration, OffsetDateTime};
use zeroize::Zeroizing;

use crate::SecurityViolation;
use crate::redact::Redactor;

/// HMAC-SHA256 keyed hasher type used for all pairing derivations.
type HmacSha256 = Hmac<Sha256>;

/// Default validity window of a pairing code, in seconds.
pub const DEFAULT_TTL_SECS: i64 = 300;

/// Default number of failed verification attempts before a sender is locked out.
pub const DEFAULT_MAX_ATTEMPTS: u32 = 5;

/// Default initial per-sender lockout duration in seconds after reaching `max_attempts`.
pub const DEFAULT_LOCKOUT_BASE_SECS: u64 = 60;

/// Default maximum per-sender lockout duration in seconds (one hour).
pub const DEFAULT_LOCKOUT_MAX_SECS: u64 = 3_600;

/// Maximum number of sender failure records retained simultaneously.
pub const MAX_TRACKED_SENDERS: usize = 4_096;

/// Upper bound on a pairing code's validity window, in seconds (one week).
const MAX_TTL_SECS: i64 = 604_800;

/// Upper bound on configurable per-sender lockout duration, in seconds (one week).
const MAX_LOCKOUT_SECS: u64 = 604_800;

/// Upper bound on concurrently valid (unexpired, unused) pairing codes.
const MAX_OUTSTANDING_CODES: usize = 16;

/// Length of a pairing code in characters.
const CODE_LENGTH: usize = 8;

/// Maximum number of HMAC blocks examined when deriving one code.
const MAX_CODE_DERIVATION_BLOCKS: u64 = 64;

/// Largest byte value that maps uniformly onto the 62-character alphabet.
///
/// `248 = 4 * 62`; bytes at or above it are discarded so every character has
/// exactly four preimages instead of the biased `byte % 62` mapping.
const UNBIASED_BYTE_LIMIT: u8 = 248;

/// Alphabet for pairing codes: digits followed by upper- and lower-case letters.
const ALPHANUMERIC: &[u8; 62] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

/// One issued-but-unconsumed pairing code, stored as its verification digest.
struct OutstandingCode {
    /// Hex HMAC-SHA256 digest of the code under the gate secret (never the code).
    digest: String,
    /// Monotonic instant after which the code no longer verifies.
    expires_at_instant: Instant,
    /// Wall-clock expiry retained for display only; never used for enforcement.
    expires_at: OffsetDateTime,
}

/// Monotonic per-sender lockout state (fails closed to [`Self::Indefinite`] if
/// adding the backoff duration overflows [`Instant`]).
#[derive(Debug, Clone, Copy)]
enum Lockout {
    None,
    Until(Instant),
    Indefinite,
}

impl Lockout {
    fn is_active(self, now: Instant) -> bool {
        match self {
            Self::None => false,
            Self::Until(until) => until > now,
            Self::Indefinite => true,
        }
    }

    fn remaining(self, now: Instant) -> Option<StdDuration> {
        match self {
            Self::None => None,
            Self::Until(until) => until
                .checked_duration_since(now)
                .filter(|remaining| !remaining.is_zero()),
            Self::Indefinite => Some(StdDuration::MAX),
        }
    }
}

/// Per-sender consecutive failure counter and monotonic lockout state.
#[derive(Debug, Clone, Copy)]
struct SenderFailureState {
    failed_attempts: u32,
    lockout: Lockout,
    last_attempt_at: Instant,
}

/// Time-limited, per-sender attempt-limited pairing gate for DM platforms.
pub struct PairingGate {
    secret: Zeroizing<Vec<u8>>,
    ttl_secs: i64,
    max_attempts: u32,
    lockout_base: StdDuration,
    lockout_max: StdDuration,
    failures: BTreeMap<(String, String), SenderFailureState>,
    outstanding: Vec<OutstandingCode>,
    counter: u64,
    allowlist: BTreeMap<String, BTreeSet<String>>,
}

impl PairingGate {
    /// Create a gate with the default 5-minute TTL, 5-attempt lockout threshold,
    /// and 60s..=3600s per-sender exponential backoff.
    ///
    /// Returns an error when `secret` is empty.
    pub fn new(secret: impl Into<Vec<u8>>) -> HermesResult<Self> {
        Self::with_policy(secret, DEFAULT_TTL_SECS, DEFAULT_MAX_ATTEMPTS)
    }

    /// Create a gate with an explicit code TTL and per-sender lockout threshold,
    /// using the default 60s..=3600s exponential lockout backoff.
    ///
    /// `ttl_secs` must be within `0..=604_800` (zero expires codes immediately) and
    /// `max_attempts` at least one; an empty `secret` is rejected.
    pub fn with_policy(
        secret: impl Into<Vec<u8>>,
        ttl_secs: i64,
        max_attempts: u32,
    ) -> HermesResult<Self> {
        Self::with_lockout_policy(
            secret,
            ttl_secs,
            max_attempts,
            StdDuration::from_secs(DEFAULT_LOCKOUT_BASE_SECS),
            StdDuration::from_secs(DEFAULT_LOCKOUT_MAX_SECS),
        )
    }

    /// Create a gate with explicit code TTL, per-sender lockout threshold, and
    /// exponential lockout bounds (`lockout_base` doubled per failure after
    /// `max_attempts`, capped at `lockout_max`).
    ///
    /// Returns an error when `secret` is empty, `ttl_secs` is outside `0..=604_800`,
    /// `max_attempts` is zero, `lockout_base` is zero, `lockout_max < lockout_base`,
    /// or `lockout_max` exceeds `604_800` seconds.
    pub fn with_lockout_policy(
        secret: impl Into<Vec<u8>>,
        ttl_secs: i64,
        max_attempts: u32,
        lockout_base: StdDuration,
        lockout_max: StdDuration,
    ) -> HermesResult<Self> {
        let secret = secret.into();
        if secret.is_empty() {
            return Err(SecurityViolation::Pairing(
                "pairing secret key must not be empty".to_owned(),
            )
            .into());
        }
        if !(0..=MAX_TTL_SECS).contains(&ttl_secs) {
            return Err(SecurityViolation::Pairing(format!(
                "pairing TTL must be within 0..={MAX_TTL_SECS} seconds"
            ))
            .into());
        }
        if max_attempts == 0 {
            return Err(SecurityViolation::Pairing(
                "pairing max attempts must be at least one".to_owned(),
            )
            .into());
        }
        if lockout_base.is_zero() {
            return Err(SecurityViolation::Pairing(
                "pairing lockout base duration must be greater than zero".to_owned(),
            )
            .into());
        }
        if lockout_max < lockout_base {
            return Err(SecurityViolation::Pairing(
                "pairing lockout max duration must be at least lockout base duration".to_owned(),
            )
            .into());
        }
        if lockout_max > StdDuration::from_secs(MAX_LOCKOUT_SECS) {
            return Err(SecurityViolation::Pairing(format!(
                "pairing lockout max duration must be at most {MAX_LOCKOUT_SECS} seconds"
            ))
            .into());
        }
        Ok(Self {
            secret: Zeroizing::new(secret),
            ttl_secs,
            max_attempts,
            lockout_base,
            lockout_max,
            failures: BTreeMap::new(),
            outstanding: Vec::new(),
            counter: 0,
            allowlist: BTreeMap::new(),
        })
    }

    /// Issue a fresh 8-character alphanumeric pairing code valid for the gate TTL.
    ///
    /// Codes are derived from counter blocks of
    /// `HMAC-SHA256(secret, "hermes-pairing-issue:<counter>:<now>:block:<index>")`,
    /// using rejection sampling for an unbiased character distribution, and only
    /// their verification digest is retained. Individual sender lockouts do not
    /// block code issuance; only exceeding `MAX_OUTSTANDING_CODES` fails closed.
    pub fn issue_code(&mut self) -> HermesResult<String> {
        self.issue_code_at(Instant::now())
    }

    /// Issue a fresh pairing code whose monotonic expiry is anchored at `now`.
    ///
    /// This is the injected-clock counterpart to [`PairingGate::issue_code`], for
    /// tests and callers that advance a simulated monotonic clock.
    pub fn issue_code_at(&mut self, now: Instant) -> HermesResult<String> {
        let wall_now = OffsetDateTime::now_utc();
        self.outstanding
            .retain(|code| code.expires_at_instant > now);
        if self.outstanding.len() >= MAX_OUTSTANDING_CODES {
            return Err(SecurityViolation::Pairing(format!(
                "too many outstanding pairing codes (max {MAX_OUTSTANDING_CODES})"
            ))
            .into());
        }
        let nonce = format!(
            "{}:{}",
            self.counter,
            wall_now.unix_timestamp_nanos().div_euclid(1_000)
        );
        self.counter = self.counter.wrapping_add(1);
        let context = format!("hermes-pairing-issue:{nonce}");
        let code = derive_code(|block_index| {
            hmac_digest(&self.secret, &format!("{context}:block:{block_index}"))
        })?;
        let digest = hex::encode(hmac_digest(
            &self.secret,
            &format!("hermes-pairing-verify:{code}"),
        )?);
        let ttl = StdDuration::from_secs(self.ttl_secs.unsigned_abs());
        let monotonic_expiry = now.checked_add(ttl).unwrap_or(now);
        let display_expiry = wall_now
            .checked_add(Duration::seconds(self.ttl_secs))
            .unwrap_or(wall_now);
        self.outstanding.push(OutstandingCode {
            digest,
            expires_at_instant: monotonic_expiry,
            expires_at: display_expiry,
        });
        Ok(code)
    }

    /// Verify `code` and, on success, add `sender_id` to `platform`'s allowlist.
    ///
    /// Verification compares the HMAC digest of the presented code against every
    /// outstanding digest in constant time. Codes are single-use; wrong or expired
    /// codes increment only `(platform, sender_id)`'s failure counter, locking out
    /// that sender with bounded exponential backoff once `max_attempts` failures
    /// accumulate without locking other senders or invalidating outstanding codes.
    pub fn pair(&mut self, platform: &str, sender_id: &str, code: &str) -> HermesResult<()> {
        self.pair_at(platform, sender_id, code, Instant::now())
    }

    /// Verify `code` using an explicit monotonic `now` for deterministic code
    /// expiration and lockout evaluation in tests and callers with an injected clock.
    pub fn pair_at(
        &mut self,
        platform: &str,
        sender_id: &str,
        code: &str,
        now: Instant,
    ) -> HermesResult<()> {
        validate_identity("platform", platform)?;
        validate_identity("sender id", sender_id)?;

        let key = (platform.to_owned(), sender_id.to_owned());
        if self
            .failures
            .get(&key)
            .is_some_and(|state| state.lockout.is_active(now))
        {
            tracing::warn!(platform, "pairing attempt from temporarily locked sender");
            return Err(SecurityViolation::Pairing(
                "sender is temporarily locked out after too many failed pairing attempts"
                    .to_owned(),
            )
            .into());
        }

        self.outstanding
            .retain(|issued| issued.expires_at_instant > now);
        let presented = hex::encode(hmac_digest(
            &self.secret,
            &format!("hermes-pairing-verify:{code}"),
        )?);

        let mut matched_index = None;
        for (index, issued) in self.outstanding.iter().enumerate() {
            if Redactor::constant_time_eq(issued.digest.as_bytes(), presented.as_bytes()) {
                matched_index = Some(index);
            }
        }

        let Some(index) = matched_index else {
            let Some(attempts) = self.record_failure(key, now) else {
                tracing::warn!(
                    platform,
                    "pairing failure table saturated; rejecting attempt"
                );
                return Err(SecurityViolation::Pairing(
                    "pairing attempt rate-limited: sender tracking is saturated by locked-out senders"
                        .to_owned(),
                )
                .into());
            };
            tracing::warn!(attempt = attempts, platform, "pairing code rejected");
            if attempts >= self.max_attempts {
                tracing::warn!(
                    attempt = attempts,
                    platform,
                    lockout_secs = self.lockout_duration(attempts).as_secs(),
                    "sender temporarily locked out after repeated pairing failures"
                );
            }
            return Err(
                SecurityViolation::Pairing("invalid or expired pairing code".to_owned()).into(),
            );
        };

        self.outstanding.remove(index);
        self.failures.remove(&key);
        self.allowlist.entry(key.0).or_default().insert(key.1);
        Ok(())
    }

    /// Whether `sender_id` has been paired on `platform`.
    #[must_use]
    pub fn is_authorized(&self, platform: &str, sender_id: &str) -> bool {
        self.allowlist
            .get(platform)
            .is_some_and(|senders| senders.contains(sender_id))
    }

    /// Revoke `sender_id`'s pairing on `platform`; returns whether a pairing existed.
    pub fn revoke(&mut self, platform: &str, sender_id: &str) -> bool {
        let Some(senders) = self.allowlist.get_mut(platform) else {
            return false;
        };
        let removed = senders.remove(sender_id);
        if senders.is_empty() {
            self.allowlist.remove(platform);
        }
        removed
    }

    /// Whether `(platform, sender_id)` is currently locked out from pairing.
    #[must_use]
    pub fn is_sender_locked(&self, platform: &str, sender_id: &str) -> bool {
        self.is_sender_locked_at(platform, sender_id, Instant::now())
    }

    /// Whether `(platform, sender_id)` is locked out at monotonic instant `now`.
    #[must_use]
    pub fn is_sender_locked_at(&self, platform: &str, sender_id: &str, now: Instant) -> bool {
        self.sender_lockout_remaining_at(platform, sender_id, now)
            .is_some()
    }

    /// Remaining lockout duration for `(platform, sender_id)`, if actively locked.
    #[must_use]
    pub fn sender_lockout_remaining(&self, platform: &str, sender_id: &str) -> Option<StdDuration> {
        self.sender_lockout_remaining_at(platform, sender_id, Instant::now())
    }

    /// Remaining lockout duration for `(platform, sender_id)` at instant `now`.
    #[must_use]
    pub fn sender_lockout_remaining_at(
        &self,
        platform: &str,
        sender_id: &str,
        now: Instant,
    ) -> Option<StdDuration> {
        if self.failures.is_empty() || platform.len() > 128 || sender_id.len() > 128 {
            return None;
        }
        let key = (platform.to_owned(), sender_id.to_owned());
        self.failures
            .get(&key)
            .and_then(|state| state.lockout.remaining(now))
    }

    /// Clear any failure count and lockout for `(platform, sender_id)`.
    ///
    /// Returns `true` when an entry was present and removed.
    pub fn unlock_sender(&mut self, platform: &str, sender_id: &str) -> bool {
        if self.failures.is_empty() || platform.len() > 128 || sender_id.len() > 128 {
            return false;
        }
        self.failures
            .remove(&(platform.to_owned(), sender_id.to_owned()))
            .is_some()
    }

    /// Clear failure counts and active lockouts for all tracked senders.
    pub fn reset_lockouts(&mut self) {
        self.failures.clear();
    }

    /// Number of sender failure entries currently retained (at most [`MAX_TRACKED_SENDERS`]).
    #[must_use]
    pub fn tracked_sender_count(&self) -> usize {
        self.failures.len()
    }

    /// Whether the gate has a global lockout.
    ///
    /// Lockouts are scoped per sender with bounded TTLs so one caller cannot lock
    /// out others or block code issuance; this always returns `false`. Use
    /// [`PairingGate::is_sender_locked`] to inspect a specific caller.
    #[must_use]
    pub fn is_locked(&self) -> bool {
        let _ = self;
        false
    }

    fn record_failure(&mut self, key: (String, String), now: Instant) -> Option<u32> {
        if !self.failures.contains_key(&key) && !self.prune_and_evict_if_full(now) {
            return None;
        }
        let next_attempts = self
            .failures
            .get(&key)
            .map_or(0, |state| state.failed_attempts)
            .saturating_add(1);
        let lockout = if next_attempts >= self.max_attempts {
            let delay = self.lockout_duration(next_attempts);
            match now.checked_add(delay) {
                Some(until) => Lockout::Until(until),
                None => Lockout::Indefinite,
            }
        } else {
            Lockout::None
        };
        self.failures.insert(
            key,
            SenderFailureState {
                failed_attempts: next_attempts,
                lockout,
                last_attempt_at: now,
            },
        );
        Some(next_attempts)
    }

    fn lockout_duration(&self, failed_attempts: u32) -> StdDuration {
        let exponent = failed_attempts.saturating_sub(self.max_attempts);
        let mut delay = self.lockout_base.min(self.lockout_max);
        for _ in 0..exponent.min(64) {
            delay = delay.saturating_mul(2).min(self.lockout_max);
            if delay >= self.lockout_max {
                break;
            }
        }
        delay
    }

    /// Evict one unlocked or expired failure record while the table is full.
    ///
    /// Returns `false` when every retained sender is actively locked, in which case
    /// capacity is unavailable and the caller must fail closed rather than discard a
    /// live lockout.
    fn prune_and_evict_if_full(&mut self, now: Instant) -> bool {
        while self.failures.len() >= MAX_TRACKED_SENDERS {
            let victim = self
                .failures
                .iter()
                .filter(|(_, state)| !state.lockout.is_active(now))
                .min_by_key(|(key, state)| {
                    (
                        state.last_attempt_at,
                        state.failed_attempts,
                        key.0.as_str(),
                        key.1.as_str(),
                    )
                })
                .map(|(key, _)| key.clone());
            let Some(key) = victim else {
                return false;
            };
            self.failures.remove(&key);
        }
        true
    }
}

impl fmt::Debug for PairingGate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let now = Instant::now();
        let active_lockouts = self
            .failures
            .values()
            .filter(|state| state.lockout.is_active(now))
            .count();
        let next_outstanding_display_expiry =
            self.outstanding.iter().map(|code| code.expires_at).min();
        f.debug_struct("PairingGate")
            .field("ttl_secs", &self.ttl_secs)
            .field("max_attempts", &self.max_attempts)
            .field("lockout_base", &self.lockout_base)
            .field("lockout_max", &self.lockout_max)
            .field("tracked_senders", &self.failures.len())
            .field("active_lockouts", &active_lockouts)
            .field("outstanding", &self.outstanding.len())
            .field(
                "next_outstanding_display_expiry",
                &next_outstanding_display_expiry,
            )
            .finish_non_exhaustive()
    }
}

/// Compute the HMAC-SHA256 of `context` keyed by `secret`.
fn hmac_digest(secret: &[u8], context: &str) -> HermesResult<Vec<u8>> {
    let mut mac = HmacSha256::new_from_slice(secret)
        .map_err(|err| SecurityViolation::Pairing(format!("HMAC secret was rejected: {err}")))?;
    mac.update(context.as_bytes());
    Ok(mac.finalize().into_bytes().to_vec())
}

/// Derive a pairing code from successive HMAC blocks using rejection sampling.
///
/// `next_block` receives a monotonically increasing block index. Bytes at or above
/// [`UNBIASED_BYTE_LIMIT`] are discarded, and additional blocks are requested until
/// [`CODE_LENGTH`] unbiased characters have been collected or the block budget is
/// exhausted.
fn derive_code(mut next_block: impl FnMut(u64) -> HermesResult<Vec<u8>>) -> HermesResult<String> {
    let mut code = String::with_capacity(CODE_LENGTH);
    for block_index in 0..MAX_CODE_DERIVATION_BLOCKS {
        let block = next_block(block_index)?;
        for byte in block {
            if byte >= UNBIASED_BYTE_LIMIT {
                continue;
            }
            let index = usize::from(byte) % ALPHANUMERIC.len();
            code.push(char::from(ALPHANUMERIC[index]));
            if code.len() == CODE_LENGTH {
                return Ok(code);
            }
        }
    }
    Err(SecurityViolation::Pairing(format!(
        "pairing code derivation produced fewer than {CODE_LENGTH} unbiased bytes"
    ))
    .into())
}

/// Reject empty, oversized, or control-character pairing identities.
fn validate_identity(kind: &str, value: &str) -> HermesResult<()> {
    if value.is_empty() || value.len() > 128 || value.chars().any(char::is_control) {
        return Err(SecurityViolation::Pairing(format!(
            "{kind} must be 1..=128 characters without control characters"
        ))
        .into());
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn lock_senders(gate: &mut PairingGate, prefix: &str, count: usize, now: Instant) {
        for index in 0..count {
            let sender = format!("{prefix}-{index:04}");
            assert!(
                gate.pair_at("telegram", &sender, "bad", now).is_err(),
                "{sender}"
            );
        }
    }

    #[test]
    fn outstanding_code_expiration_is_monotonic_independent_of_wall_clock() {
        let mut gate = PairingGate::with_policy(b"pairing-monotonic", 300, 2).unwrap();
        let code = gate.issue_code().unwrap();
        let now = Instant::now();
        if let Some(issued) = gate.outstanding.last_mut() {
            issued.expires_at = OffsetDateTime::now_utc() - Duration::days(1);
        }
        gate.pair_at("telegram", "monotonic-sender", &code, now)
            .unwrap();
        assert!(gate.is_authorized("telegram", "monotonic-sender"));

        let mut expired = PairingGate::with_policy(b"pairing-monotonic-expired", 0, 2).unwrap();
        let expired_code = expired.issue_code().unwrap();
        if let Some(issued) = expired.outstanding.last_mut() {
            issued.expires_at = OffsetDateTime::now_utc() + Duration::days(1);
        }
        let error = expired
            .pair_at("telegram", "expired-sender", &expired_code, Instant::now())
            .unwrap_err();
        assert!(error.to_string().contains("expired"), "{error}");
    }

    #[test]
    fn code_derivation_rejects_biased_bytes_and_advances_blocks() {
        assert_eq!(
            usize::from(UNBIASED_BYTE_LIMIT),
            (256 / ALPHANUMERIC.len()) * ALPHANUMERIC.len()
        );

        let mut requested = Vec::new();
        let code = derive_code(|block_index| {
            requested.push(block_index);
            if block_index == 0 {
                Ok(vec![0xFF; 32])
            } else {
                Ok(vec![0; 32])
            }
        })
        .unwrap();
        assert_eq!(requested, vec![0, 1]);
        assert_eq!(code, "00000000");

        let code = derive_code(|_| Ok(vec![247; 32])).unwrap();
        assert_eq!(code, "zzzzzzzz");

        assert!(derive_code(|_| Ok(vec![248; 32])).is_err());
    }

    #[test]
    fn issued_codes_are_fixed_length_alphanumeric() {
        let mut gate = PairingGate::with_policy(b"pairing-code-shape", 0, 3).unwrap();
        for _ in 0..256 {
            let code = gate.issue_code().unwrap();
            assert_eq!(code.len(), CODE_LENGTH);
            assert!(code.bytes().all(|byte| ALPHANUMERIC.contains(&byte)));
        }
        assert_eq!(gate.outstanding.len(), 1);
    }

    #[test]
    fn saturation_rejects_new_sender_without_evicting_active_lockouts() {
        let now = Instant::now();
        let mut gate = PairingGate::with_policy(b"pairing-saturation", 300, 1).unwrap();
        lock_senders(&mut gate, "locked", MAX_TRACKED_SENDERS, now);
        assert_eq!(gate.tracked_sender_count(), MAX_TRACKED_SENDERS);
        assert!(gate.is_sender_locked_at("telegram", "locked-0000", now));

        let error = gate
            .pair_at("telegram", "overflow", "bad", now)
            .unwrap_err();
        assert!(error.to_string().contains("rate-limited"), "{error}");
        assert_eq!(gate.tracked_sender_count(), MAX_TRACKED_SENDERS);
        assert!(gate.is_sender_locked_at("telegram", "locked-0000", now));
        assert!(!gate.is_sender_locked_at("telegram", "overflow", now));
    }

    #[test]
    fn saturation_evicts_expired_entries_but_preserves_active_lockouts() {
        let start = Instant::now();
        let mut gate = PairingGate::with_policy(b"pairing-saturation-expiry", 300, 1).unwrap();
        lock_senders(&mut gate, "expired", MAX_TRACKED_SENDERS - 1, start);

        let anchor_at = start + StdDuration::from_secs(60);
        assert!(
            gate.pair_at("telegram", "anchor", "bad", anchor_at)
                .is_err()
        );
        assert_eq!(gate.tracked_sender_count(), MAX_TRACKED_SENDERS);
        assert!(gate.is_sender_locked_at("telegram", "anchor", anchor_at));

        let after = anchor_at + StdDuration::from_secs(1);
        assert!(gate.pair_at("telegram", "fresh", "bad", after).is_err());
        assert_eq!(gate.tracked_sender_count(), MAX_TRACKED_SENDERS);
        assert!(gate.is_sender_locked_at("telegram", "anchor", after));
        assert!(gate.is_sender_locked_at("telegram", "fresh", after));
    }
}
