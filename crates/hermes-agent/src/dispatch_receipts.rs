//! Durable dispatch receipts and child-write fencing for delegated runs.
//!
//! A delegated run's reply can be lost after its children were admitted: a
//! crash or restart before the result persisted, or a caller retrying the same
//! call. Resending that call must not start a second run. The request identity
//! is the id the caller already has for the call; nothing is ever deduplicated
//! by goal, so a new call with an identical goal has a new id and runs.
//!
//! One durable record per request binds the id to its owner, a digest of the
//! spawn payload and, once admitted, the original receipt. Only digests of the
//! id and payload are stored. On a resend:
//!
//! * same owner and payload: the original receipt returns, marked replayed;
//! * another payload: refused, and the receipt is not shown;
//! * another owner: its own key space, so a fork or another conversation never
//!   replays this run;
//! * the original is still being admitted: refused, since this process cannot
//!   wait on a claim it already observed;
//! * the original's admission never settled: refused as unconfirmed, naming the
//!   delegation when it was known, because its children may be running.
//!
//! Before an automatic resume, [`prepare_auto_resume`] reconciles the saved
//! transcript against [`EffectFence`]: every mutating call with no result that
//! no readback proved absent is fenced, an identical repeat is refused with a
//! `blocked` receipt, and a policy that refuses uncertainty blocks the resume
//! instead of asking the child to continue.
//!
//! Records written by a release that predates the current key derivation are
//! still found: [`DispatchReceipts::claim`] and
//! [`DispatchReceipts::reclaim_stale_claim`] probe the HEAD-era
//! `<owner>\0<request>` key alongside the canonical one, hold both per-key locks
//! in lexical order, and adopt a readable HEAD-era settlement under the
//! canonical key before answering. Upgrading therefore never admits a second
//! child for a request the earlier release already ran.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
#[cfg(unix)]
use std::fs::TryLockError;
use std::io::{Read as _, Write as _};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hermes_core::{
    EffectFence, FenceStatus, FencedOperation, HermesError, HermesResult, MAX_EFFECT_FENCE_OPS,
    RecoveryMessage, SecretScope, fence_note,
};
use hermes_security::{Redactor, Sha256Writer};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Maximum serialized byte length of one spawn payload accepted for a digest.
pub const MAX_RECEIPT_PAYLOAD_BYTES: usize = 256 * 1024;

/// Maximum JSON nesting depth accepted for one spawn payload.
pub const MAX_RECEIPT_PAYLOAD_DEPTH: usize = 64;

/// Maximum number of receipt records retained in memory by one store.
pub const MAX_IN_MEMORY_RECEIPTS: usize = 1_024;

/// Maximum number of durable receipt files retained under one profile home.
pub const MAX_DURABLE_RECEIPTS: usize = 2_048;

/// Maximum number of durable receipt files inspected by one prune pass.
pub const MAX_DISPATCH_RECEIPT_FILES: usize = 2_048;

/// How long an admitted receipt stays readable before a prune may drop it.
pub const RECEIPT_RETENTION: Duration = Duration::from_hours(168);

/// Maximum number of characters of a child summary stored in a receipt.
pub const MAX_RECEIPT_SUMMARY_CHARS: usize = 4_000;

/// Maximum number of tool calls inspected while collecting held request ids.
pub const MAX_SCANNED_TOOL_CALLS: usize = 512;

const MAX_RECEIPT_FILE_BYTES: u64 = 1024 * 1024;
const MAX_REQUEST_ID_BYTES: usize = 1_024;
const MAX_DELEGATION_ID_BYTES: usize = 512;
const MAX_CHILD_SESSION_ID_BYTES: usize = 512;
const RECEIPT_KEY_BYTES: usize = 32;
const MAX_RESUME_NOTE_BYTES: usize = 4_096;
const MAX_FENCED_TOOL_BYTES: usize = 128;
const MAX_FENCED_OPERATION_BYTES: usize = 128;
const MAX_REFUSAL_TOOLS: usize = 8;
/// A claim from a process whose liveness cannot be established is reclaimed
/// only after this long without a settlement.
const CLAIM_STALE_AFTER: Duration = Duration::from_hours(24);
const MAX_LOCK_ACQUIRE_ATTEMPTS: usize = 32;
const OWNER_DIGEST_PREFIX: &str = "sha256:v1:";
/// Owner identity prefix the HEAD-era key derivation wrote literally.
const LEGACY_OWNER_LITERAL_PREFIX: &str = "owner:v1:";
/// Longest owner the HEAD-era derivation stored literally instead of hashing.
const LEGACY_MAX_LITERAL_OWNER_BYTES: usize = 512;
/// Placeholder the redactor leaves where a scoped secret was removed.
const REDACTION_MARKER: &str = "[REDACTED]";
/// Refusal for a claim this process still holds a live guard for.
const STILL_ACTIVE_REFUSAL: &str = "an earlier admission of this exact request is still active in this process; no new child was started.";
/// Refusal for an unreadable record too recent to prove abandoned.
const UNREADABLE_REFUSAL: &str = "an earlier admission record for this exact request is unreadable and too recent to prove abandoned; no new child was started.";

/// Monotonic counter that keeps staged receipt names unique within a process.
static TEMP_RECEIPT_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Claims held by every durable store in this process.
///
/// The per-store active set alone cannot answer whether a record written by a
/// different store in the same process still has a live guard. This registry
/// makes that answer process-wide; cross-process safety comes from the PID
/// liveness check and the stale-age fallback.
static ACTIVE_DURABLE_CLAIMS: OnceLock<Mutex<BTreeSet<String>>> = OnceLock::new();

/// Sentence a replayed receipt carries.
const REPLAY_NOTE: &str = "This exact request was already admitted; this is its original receipt and no new child was started. Results of a background run re-enter the conversation once, as their own message.";

/// Stable identity of the session family that owns a receipt.
///
/// A compressed session keeps the root of its lineage, so a resend after a
/// rotation still matches; a fork or another conversation is a distinct owner
/// with its own key space. The complete identifier is retained in memory, but
/// durable storage and key derivation only ever use its SHA-256 digest, so the
/// owner's plaintext never reaches disk. Two owners that share a prefix remain
/// distinct identities.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ReceiptOwner(String);

impl ReceiptOwner {
    /// Construct an owner from a root or session identifier.
    #[must_use]
    pub fn new(value: &str) -> Self {
        Self(value.trim().to_owned())
    }

    /// Prefer the lineage root; fall back to the session itself when no root is
    /// known, so an isolated session still has a stable identity.
    #[must_use]
    pub fn for_session(session_id: &str, lineage_root: Option<&str>) -> Self {
        match lineage_root.map(str::trim).filter(|root| !root.is_empty()) {
            Some(root) => Self::new(root),
            None => Self::new(session_id),
        }
    }

    /// Borrow the complete, untruncated owner identifier.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Whether the owner carries no identifier.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Durable storage identity: a SHA-256 digest of the complete owner.
    ///
    /// Distinct owners never share one, and no owner plaintext is stored.
    fn identity(&self) -> String {
        owner_identity(&self.0)
    }
}

/// The bounded receipt a completed dispatch stores and replays.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DispatchReceipt {
    /// Child session the dispatch created.
    pub child_session_id: String,
    /// Whether the child completed successfully.
    pub ok: bool,
    /// Bounded, already-redacted summary of the child's result.
    pub summary: String,
    /// Whether this value is a replay of an earlier admission.
    #[serde(default)]
    pub replayed: bool,
}

impl DispatchReceipt {
    /// Build a receipt, bounding every stored field.
    ///
    /// `summary` must already be redacted; use [`Self::redacted`] when it came
    /// from a child and may contain secrets.
    #[must_use]
    pub fn new(child_session_id: &str, ok: bool, summary: &str) -> Self {
        Self {
            child_session_id: safe_identifier(child_session_id, MAX_CHILD_SESSION_ID_BYTES, None),
            ok,
            summary: bounded_chars(summary, MAX_RECEIPT_SUMMARY_CHARS),
            replayed: false,
        }
    }

    /// Build a receipt after redacting the summary and child identifier with an
    /// explicit secret scope, so no scoped value can reach durable storage or a
    /// replay.
    #[must_use]
    pub fn redacted(
        child_session_id: &str,
        ok: bool,
        summary: &str,
        secrets: Option<&SecretScope>,
    ) -> Self {
        Self {
            child_session_id: safe_identifier(
                child_session_id,
                MAX_CHILD_SESSION_ID_BYTES,
                secrets,
            ),
            ok,
            summary: bounded_chars(
                &Redactor::redact_text(summary, secrets),
                MAX_RECEIPT_SUMMARY_CHARS,
            ),
            replayed: false,
        }
    }

    /// Mark this value as a replay of the original admission.
    #[must_use]
    pub fn into_replay(mut self) -> Self {
        self.replayed = true;
        self
    }

    /// Note explaining a replay, when this value is one.
    #[must_use]
    pub fn replay_note(&self) -> Option<&'static str> {
        self.replayed.then_some(REPLAY_NOTE)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ReceiptState {
    Admitting,
    Admitted,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct StoredRecord {
    owner: String,
    payload: String,
    state: ReceiptState,
    #[serde(default)]
    pid: u32,
    /// Random per-claim ownership token. A release or update may only touch the
    /// record carrying the token it created.
    #[serde(default)]
    claim_token: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    delegation_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    receipt: Option<DispatchReceipt>,
    #[serde(default)]
    at: u64,
}

impl StoredRecord {
    fn admitting(owner: &ReceiptOwner, payload: &str) -> Self {
        Self {
            owner: owner.identity(),
            payload: payload.to_owned(),
            state: ReceiptState::Admitting,
            pid: std::process::id(),
            claim_token: uuid::Uuid::new_v4().to_string(),
            delegation_id: None,
            receipt: None,
            at: epoch_secs_now(),
        }
    }
}

/// Result of claiming one request identity.
#[derive(Debug)]
pub enum ClaimOutcome<'a> {
    /// No request id was supplied: every call runs, as an internal caller did.
    Unclaimed,
    /// This caller holds the claim and must [`Admission::settle`] or release it.
    Held(Admission<'a>),
    /// The identical request was already admitted; this is its original receipt.
    Replayed(DispatchReceipt),
    /// The request is refused and nothing may start.
    Refused(String),
}

/// A held claim on one request identity.
///
/// Dropping it without settling leaves an unconfirmed admission in place, so a
/// resend is refused rather than starting a second run.
#[derive(Debug)]
pub struct Admission<'a> {
    store: &'a DispatchReceipts,
    key: String,
    record: StoredRecord,
    active: bool,
}

impl Admission<'_> {
    /// Remove this guard from the live set exactly once.
    fn deactivate(&mut self) {
        if self.active {
            self.active = false;
            self.store.deactivate(&self.key, &self.record.claim_token);
        }
    }

    /// Delegation recorded for this admission, when already known.
    #[must_use]
    pub fn delegation_id(&self) -> Option<&str> {
        self.record.delegation_id.as_deref()
    }

    /// Record the delegation id as soon as children may exist.
    ///
    /// # Errors
    ///
    /// Returns an error when the durable record cannot be rewritten.
    pub fn note_delegation(&mut self, delegation_id: &str) -> HermesResult<()> {
        self.note_delegation_redacted(delegation_id, None)
    }

    /// Record the delegation id, redacting every scoped secret before it is
    /// persisted.
    ///
    /// Settlement cannot recover a scope it never received, so a delegation id
    /// built from secret-bearing values has to be redacted here. Settling with a
    /// redacted [`DispatchReceipt`] afterwards also replaces the stored value
    /// when the receipt proves the same identifier carried a secret.
    ///
    /// # Errors
    ///
    /// Returns an error when the durable record cannot be rewritten.
    pub fn note_delegation_redacted(
        &mut self,
        delegation_id: &str,
        secrets: Option<&SecretScope>,
    ) -> HermesResult<()> {
        let delegation_id = safe_identifier(delegation_id.trim(), MAX_DELEGATION_ID_BYTES, secrets);
        if delegation_id.is_empty() {
            return Ok(());
        }
        let previous = self.record.delegation_id.clone();
        self.record.delegation_id = Some(delegation_id);
        let result = self.store.persist_delegation(&self.key, &self.record);
        if result.is_ok() {
            self.store.stash(&self.key, &self.record);
        } else {
            self.record.delegation_id = previous;
        }
        result
    }

    /// Bind the original receipt to this claim and admit it.
    ///
    /// # Errors
    ///
    /// Returns an error when the durable record cannot be rewritten.
    pub fn settle(mut self, receipt: DispatchReceipt) -> HermesResult<()> {
        // A delegation recorded before settlement may still carry a scoped
        // secret that only the receipt's redaction knows about. When the settled
        // child identifier was redacted, the stored delegation is the same
        // identifier in its pre-redaction form, so it is replaced wholesale: the
        // durable record then cannot retain a value the settlement just proved
        // secret-bearing.
        let delegation = align_delegation_with_receipt(self.record.delegation_id.take(), &receipt);
        self.record.delegation_id = delegation.or_else(|| {
            (!receipt.child_session_id.is_empty()).then_some(receipt.child_session_id.clone())
        });
        self.record.state = ReceiptState::Admitted;
        self.record.receipt = Some(receipt);
        self.record.at = epoch_secs_now();
        let result = self.store.persist(&self.key, &self.record);
        if result.is_ok() {
            self.store.stash(&self.key, &self.record);
        }
        self.deactivate();
        result
    }

    /// Release a claim whose admission demonstrably started nothing.
    ///
    /// # Errors
    ///
    /// Returns an error when the durable record cannot be removed.
    pub fn release(mut self) -> HermesResult<()> {
        let result = self.store.release_claim(&self.key, &self.record);
        if result.is_ok() {
            self.store.forget(&self.key);
        }
        self.deactivate();
        result
    }
}

impl Drop for Admission<'_> {
    fn drop(&mut self) {
        // A guard that is dropped without settling or releasing must still
        // stop counting as live, but its durable claim stays unconfirmed.
        self.deactivate();
    }
}

/// Store of dispatch receipts, optionally durable under one profile home.
///
/// Every method takes `&self`, so one store can be shared by concurrent
/// dispatches; the record map is internally synchronized and no lock is held
/// across a spawn.
#[derive(Debug, Default)]
pub struct DispatchReceipts {
    home: Option<PathBuf>,
    records: Mutex<BTreeMap<String, StoredRecord>>,
    active_admissions: Mutex<BTreeMap<String, String>>,
}

impl DispatchReceipts {
    /// Create an in-memory store with no durable records.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a store whose records persist under
    /// `<home>/delegation/dispatch_receipts/`.
    ///
    /// The home path is normalized once: lexical aliases of the same directory
    /// (`/h`, `/h/.`, or a symlink and its target) resolve to one form, so two
    /// stores share both the on-disk records and the process-wide active-claim
    /// registry key and neither can reclaim a claim the other still holds.
    #[must_use]
    pub fn with_home(home: impl Into<PathBuf>) -> Self {
        let home = home.into();
        Self {
            home: Some(normalize_home_path(&home)),
            ..Self::default()
        }
    }

    /// Borrow the normalized home this store persists beneath, when durable.
    #[must_use]
    pub fn home(&self) -> Option<&Path> {
        self.home.as_deref()
    }

    /// Claim one request identity before any child is built.
    ///
    /// # Errors
    ///
    /// Returns an error for an empty owner, an oversized identity or payload, or
    /// a durable record that cannot be read or written.
    pub fn claim(
        &self,
        owner: &ReceiptOwner,
        request_id: Option<&str>,
        payload: &Value,
    ) -> HermesResult<ClaimOutcome<'_>> {
        let Some(request_id) = request_id
            .map(str::trim)
            .filter(|request_id| !request_id.is_empty())
        else {
            return Ok(ClaimOutcome::Unclaimed);
        };
        if owner.is_empty() {
            return Err(HermesError::Validation(
                "dispatch receipt owner must not be empty".to_owned(),
            ));
        }
        if request_id.len() > MAX_REQUEST_ID_BYTES {
            return Err(HermesError::Validation(format!(
                "dispatch receipt request id exceeds the {MAX_REQUEST_ID_BYTES}-byte limit"
            )));
        }
        let key = receipt_key(owner, request_id);
        let legacy = legacy_receipt_key(owner, request_id);
        let payload = payload_digest(payload)?;
        let mut records = self.records_lock();
        if let Some(cached) = records.get(&key).cloned() {
            if let (ReceiptState::Admitting, Some(home)) = (cached.state, self.home.as_deref()) {
                // An unsettled record in this cache may have been settled or
                // released by another instance. Answer from durable storage
                // under both the canonical and the HEAD-era key, never from a
                // stale `Admitting` cache.
                if let Some(answer) =
                    self.claim_from_durable(home, &key, &legacy, owner, &payload, &mut records)?
                {
                    return Ok(answer);
                }
            } else {
                let active = self.admission_is_active_any(&key, &cached);
                return Ok(answer_existing(&cached, owner, &payload, active));
            }
        }
        if let Some(home) = self.home.as_deref()
            && let Some(answer) =
                self.claim_from_durable(home, &key, &legacy, owner, &payload, &mut records)?
        {
            return Ok(answer);
        }
        // Reserve a cache slot before creating the durable record: the oldest
        // settled receipt is evicted, while a store full of unsettled claims
        // refuses the new claim instead of growing without bound.
        if !make_room(&mut records, MAX_IN_MEMORY_RECEIPTS) {
            return Ok(ClaimOutcome::Refused(
                "the dispatch receipt store is full of unsettled claims; retry after one settles or is reclaimed.".to_owned(),
            ));
        }
        let record = StoredRecord::admitting(owner, &payload);
        if let Some(home) = self.home.as_deref()
            && !create_record(home, &key, &record)?
        {
            // Another process claimed the identity between the load and the
            // create. Answer from whatever it wrote; never start a second run.
            return Ok(match load_record(home, &key)? {
                LoadedRecord::Valid(existing) => {
                    let active = self.admission_is_active(home, &key, &existing);
                    let answer = answer_existing(&existing, owner, &payload, active);
                    let _ = insert_bounded(&mut records, key, existing, MAX_IN_MEMORY_RECEIPTS);
                    answer
                }
                LoadedRecord::Corrupt | LoadedRecord::Missing => ClaimOutcome::Refused(
                    "another admission of this request is being claimed; retry later.".to_owned(),
                ),
            });
        }
        records.insert(key.clone(), record.clone());
        self.activate(&key, &record.claim_token);
        drop(records);
        Ok(ClaimOutcome::Held(Admission {
            store: self,
            key,
            record,
            active: true,
        }))
    }

    /// Resolve one request identity against durable storage, honouring both the
    /// canonical key and the HEAD-era key it replaced.
    ///
    /// Both per-key locks are held while the records are read, judged, and
    /// migrated, and they are always taken in lexical key order, so two
    /// claimants of one request can never deadlock. Returns `None` when neither
    /// key holds a record and no live guard owns the identity, so the caller may
    /// create a new claim.
    fn claim_from_durable<'a>(
        &'a self,
        home: &Path,
        canonical: &str,
        legacy: &str,
        owner: &ReceiptOwner,
        payload: &str,
        records: &mut BTreeMap<String, StoredRecord>,
    ) -> HermesResult<Option<ClaimOutcome<'a>>> {
        let locks = acquire_receipt_locks(home, &[canonical, legacy])?;
        let found = lookup_durable_record(home, canonical, legacy)?;
        let found = match found {
            DurableRecord::Corrupt { key, from_legacy } => {
                match self.resolve_corrupt_record(home, &key, canonical)? {
                    CorruptHandling::Freed => {
                        drop(locks);
                        return Ok(None);
                    }
                    CorruptHandling::Refused(reason) => {
                        drop(locks);
                        return Ok(Some(ClaimOutcome::Refused(reason)));
                    }
                    CorruptHandling::Recovered(record) => DurableRecord::Valid {
                        key,
                        record,
                        from_legacy,
                    },
                }
            }
            other => other,
        };
        let answer = match found {
            DurableRecord::Missing => {
                if self.any_admission_is_active(home, canonical) {
                    drop(locks);
                    return Ok(Some(ClaimOutcome::Refused(STILL_ACTIVE_REFUSAL.to_owned())));
                }
                drop(locks);
                return Ok(None);
            }
            DurableRecord::Corrupt { .. } => {
                // `resolve_corrupt_record` above returns every corrupt record
                // either freed or recovered, so this arm is unreachable.
                drop(locks);
                return Ok(Some(ClaimOutcome::Refused(
                    "an earlier admission record for this exact request is unreadable; no new child was started.".to_owned(),
                )));
            }
            DurableRecord::Valid {
                key,
                record,
                from_legacy,
            } => {
                let active = self.admission_is_active(home, canonical, record.as_ref());
                let answer = answer_existing(record.as_ref(), owner, payload, active);
                let matches = record.owner == owner.identity() && record.payload == payload;
                if from_legacy && matches {
                    // Adopt the HEAD-era proof under the canonical key so later
                    // claims, settlements, and prunes all see one record. The
                    // legacy file is dropped only after the canonical record is
                    // durable, so an interrupted migration loses nothing.
                    if record.state == ReceiptState::Admitted
                        && migrate_legacy_record(home, &key, record.as_ref(), canonical).is_ok()
                    {
                        let _ = insert_bounded(
                            records,
                            canonical.to_owned(),
                            *record,
                            MAX_IN_MEMORY_RECEIPTS,
                        );
                    }
                } else if !from_legacy {
                    let _ = insert_bounded(
                        records,
                        canonical.to_owned(),
                        *record,
                        MAX_IN_MEMORY_RECEIPTS,
                    );
                }
                answer
            }
        };
        drop(locks);
        Ok(Some(answer))
    }

    /// Decide what to do with an unreadable durable record while both per-key
    /// locks are held.
    fn resolve_corrupt_record(
        &self,
        home: &Path,
        corrupt_key: &str,
        canonical: &str,
    ) -> HermesResult<CorruptHandling> {
        if self.any_admission_is_active(home, canonical) {
            return Ok(CorruptHandling::Refused(STILL_ACTIVE_REFUSAL.to_owned()));
        }
        if quarantine_corrupt_record_locked(home, corrupt_key)? {
            return Ok(CorruptHandling::Freed);
        }
        match load_record(home, corrupt_key)? {
            LoadedRecord::Missing => Ok(CorruptHandling::Freed),
            LoadedRecord::Valid(record) => Ok(CorruptHandling::Recovered(Box::new(record))),
            LoadedRecord::Corrupt => Ok(CorruptHandling::Refused(UNREADABLE_REFUSAL.to_owned())),
        }
    }

    /// Drop a stale claim that provably started nothing.
    ///
    /// A claim that recorded a delegation id may have children running and is
    /// never reclaimed. A claim whose [`Admission`] guard is still alive is
    /// never reclaimed either, and that liveness answer covers every durable
    /// store in this process. Another process's claim is reclaimed only when
    /// that process is verifiably dead, or when its PID cannot be checked and
    /// the record is older than the stale-age threshold. A peer that is still
    /// alive is never displaced merely because this process has no local guard.
    ///
    /// The final read-check-unlink holds the same per-key lock as settlement,
    /// delegation, and release, so those writes can never race the unlink. A
    /// caller must only ask once it knows the earlier attempt never dispatched
    /// anything.
    ///
    /// # Errors
    ///
    /// Returns an error when the durable record cannot be removed.
    pub fn reclaim_stale_claim(
        &self,
        owner: &ReceiptOwner,
        request_id: &str,
    ) -> HermesResult<bool> {
        let request_id = request_id.trim();
        if owner.is_empty() || request_id.is_empty() {
            return Ok(false);
        }
        let key = receipt_key(owner, request_id);
        let legacy = legacy_receipt_key(owner, request_id);
        let identity = owner.identity();
        let mut records = self.records_lock();
        if let Some(existing) = records.get(&key)
            && self.admission_is_active_any(&key, existing)
        {
            return Ok(false);
        }
        let now = epoch_secs_now();
        let Some(home) = self.home.as_deref() else {
            let Some(existing) = records.get(&key) else {
                return Ok(false);
            };
            let active = self.admission_is_active_any(&key, existing);
            if !is_reclaimable(existing, &identity, active, now) {
                return Ok(false);
            }
            let _ = records.remove(&key);
            return Ok(true);
        };
        // Always re-read under both per-key locks. A cached unsettled record may
        // have a stale timestamp or may since have been settled, and an
        // in-memory age decision must never unlink durable proof of a live peer.
        let locks = acquire_receipt_locks(home, &[key.as_str(), legacy.as_str()])?;
        let found = match lookup_durable_record(home, &key, &legacy)? {
            DurableRecord::Corrupt {
                key: corrupt_key,
                from_legacy,
            } => match self.resolve_corrupt_record(home, &corrupt_key, &key)? {
                CorruptHandling::Freed => {
                    drop(locks);
                    let _ = records.remove(&key);
                    return Ok(true);
                }
                CorruptHandling::Refused(_) => {
                    drop(locks);
                    return Ok(false);
                }
                CorruptHandling::Recovered(record) => DurableRecord::Valid {
                    key: corrupt_key,
                    record,
                    from_legacy,
                },
            },
            other => other,
        };
        let answer = match found {
            DurableRecord::Missing => {
                let _ = records.remove(&key);
                Ok(false)
            }
            DurableRecord::Corrupt { .. } => Ok(false),
            DurableRecord::Valid {
                key: found_key,
                record: durable,
                ..
            } => {
                let active = self.admission_is_active(home, &key, durable.as_ref());
                if !is_reclaimable(durable.as_ref(), &identity, active, now) {
                    if found_key == key {
                        let _ = insert_bounded(
                            &mut records,
                            key.clone(),
                            *durable,
                            MAX_IN_MEMORY_RECEIPTS,
                        );
                    }
                    drop(locks);
                    return Ok(false);
                }
                let _ = records.remove(&key);
                remove_record_locked(home, &found_key)?;
                Ok(true)
            }
        };
        drop(locks);
        answer
    }

    /// Request ids already holding a receipt for `owner`.
    ///
    /// Only calls whose function name equals `call_name` are considered. The
    /// returned ids extend the emission-time uniqueness window, so a fresh call
    /// is renamed away from a request whose original left the visible history.
    #[must_use]
    pub fn held_request_ids(
        &self,
        owner: &ReceiptOwner,
        tool_calls: &[Value],
        call_name: &str,
    ) -> BTreeSet<String> {
        let mut held = BTreeSet::new();
        if owner.is_empty() || call_name.is_empty() {
            return held;
        }
        let records = self.records_lock();
        let directory = self.home.as_deref().map(receipts_dir);
        for call in tool_calls.iter().take(MAX_SCANNED_TOOL_CALLS) {
            if tool_call_name(call) != Some(call_name) {
                continue;
            }
            let Some(request_id) = tool_call_id(call) else {
                continue;
            };
            if request_id.is_empty() || request_id.len() > MAX_REQUEST_ID_BYTES {
                continue;
            }
            let key = receipt_key(owner, request_id);
            let legacy = legacy_receipt_key(owner, request_id);
            let in_memory = records.contains_key(&key);
            let on_disk = directory.as_deref().is_some_and(|directory| {
                directory.join(format!("{key}.json")).is_file()
                    || directory.join(format!("{legacy}.json")).is_file()
            });
            if in_memory || on_disk {
                held.insert(request_id.to_owned());
            }
        }
        held
    }

    /// Number of receipt records currently cached in memory.
    #[must_use]
    pub fn len(&self) -> usize {
        self.records_lock().len()
    }

    /// Whether no receipt record is cached in memory.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Drop settled records older than [`RECEIPT_RETENTION`], returning how
    /// many were removed. Unsettled claims are never aged out, because their
    /// children may still exist. Pruning is bounded and best effort.
    pub fn prune(&self, now_epoch_secs: u64) -> usize {
        let cutoff = now_epoch_secs.saturating_sub(RECEIPT_RETENTION.as_secs());
        let mut removed = 0;
        {
            let mut records = self.records_lock();
            let before = records.len();
            // An unsettled claim may still have a running child: only a
            // settled receipt may age out of either retention window.
            records
                .retain(|_, record| record.state != ReceiptState::Admitted || record.at >= cutoff);
            removed += before.saturating_sub(records.len());
        }
        let Some(home) = self.home.as_deref() else {
            return removed;
        };
        let directory = receipts_dir(home);
        if !is_real_directory(&directory) {
            return removed;
        }
        // Lock files are advisory coordination artifacts, not receipts. Remove
        // every unlocked one before the bounded receipt scan so a leaked lock
        // can neither survive forever nor consume the scan budget.
        cleanup_stale_lock_files(&directory);
        let Ok(entries) = fs::read_dir(&directory) else {
            return removed;
        };
        for entry in entries
            .flatten()
            .filter(|entry| {
                entry
                    .path()
                    .extension()
                    .and_then(|extension| extension.to_str())
                    == Some("json")
            })
            .take(MAX_DISPATCH_RECEIPT_FILES)
        {
            let path = entry.path();
            let Some(record) = read_record_lenient(&path) else {
                continue;
            };
            if record.state == ReceiptState::Admitted
                && record.at < cutoff
                && fs::remove_file(&path).is_ok()
            {
                removed = removed.saturating_add(1);
            }
        }
        removed
    }

    fn records_lock(&self) -> MutexGuard<'_, BTreeMap<String, StoredRecord>> {
        self.records
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn active_admissions_lock(&self) -> MutexGuard<'_, BTreeMap<String, String>> {
        self.active_admissions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn activate(&self, key: &str, token: &str) {
        if token.is_empty() {
            return;
        }
        let _ = self
            .active_admissions_lock()
            .insert(key.to_owned(), token.to_owned());
        if let Some(home) = self.home.as_deref() {
            let _ = active_durable_claims_lock().insert(durable_claim_key(home, key, token));
        }
    }

    fn deactivate(&self, key: &str, token: &str) {
        if token.is_empty() {
            return;
        }
        {
            let mut active = self.active_admissions_lock();
            if active.get(key).is_some_and(|current| current == token) {
                let _ = active.remove(key);
            }
        }
        if let Some(home) = self.home.as_deref() {
            let _ = active_durable_claims_lock().remove(&durable_claim_key(home, key, token));
        }
    }

    fn admission_is_active(&self, home: &Path, key: &str, record: &StoredRecord) -> bool {
        if record.claim_token.is_empty() {
            return false;
        }
        self.active_admissions_lock()
            .get(key)
            .is_some_and(|token| token == &record.claim_token)
            || active_durable_claims_lock().contains(&durable_claim_key(
                home,
                key,
                &record.claim_token,
            ))
    }

    fn admission_is_active_any(&self, key: &str, record: &StoredRecord) -> bool {
        if record.claim_token.is_empty() {
            return false;
        }
        self.active_admissions_lock()
            .get(key)
            .is_some_and(|token| token == &record.claim_token)
            || self.home.as_deref().is_some_and(|home| {
                active_durable_claims_lock().contains(&durable_claim_key(
                    home,
                    key,
                    &record.claim_token,
                ))
            })
    }

    /// Whether any live guard in this process still owns `key`, even when the
    /// durable record is unreadable and its token cannot be compared.
    fn any_admission_is_active(&self, home: &Path, key: &str) -> bool {
        self.active_admissions_lock().contains_key(key) || durable_key_has_active_claim(home, key)
    }

    fn stash(&self, key: &str, record: &StoredRecord) {
        let mut records = self.records_lock();
        let _ = insert_bounded(
            &mut records,
            key.to_owned(),
            record.clone(),
            MAX_IN_MEMORY_RECEIPTS,
        );
    }

    fn forget(&self, key: &str) {
        let _ = self.records_lock().remove(key);
    }

    fn persist(&self, key: &str, record: &StoredRecord) -> HermesResult<()> {
        match self.home.as_deref() {
            Some(home) => write_record(home, key, record),
            None => Ok(()),
        }
    }

    fn persist_delegation(&self, key: &str, record: &StoredRecord) -> HermesResult<()> {
        match self.home.as_deref() {
            Some(home) => update_delegation_locked(home, key, record),
            None => Ok(()),
        }
    }

    fn release_claim(&self, key: &str, record: &StoredRecord) -> HermesResult<()> {
        let Some(home) = self.home.as_deref() else {
            return Ok(());
        };
        release_record(home, key, record)
    }
}

/// Policy applied when an automatic resume finds fenced writes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum AutoResumePolicy {
    /// Resume with the fence armed: identical repeats are refused, reads run.
    #[default]
    FenceAndContinue,
    /// Refuse the automatic resume until a readback or approval lifts the fence.
    RefuseWhenFenced,
}

/// One fenced operation, reduced to its redacted identity for a receipt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FencedSummary {
    /// Occurrence-scoped operation identity.
    pub operation: String,
    /// Underlying tool name.
    pub tool: String,
    /// Lifecycle status that keeps the fence armed.
    pub status: String,
}

/// Outcome of preparing an automatic resume.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AutoResumeVerdict {
    /// Whether the caller may resume automatically.
    pub resume: bool,
    /// Sentence to append to the resume message (empty when nothing is fenced).
    pub fence_note: String,
    /// Fenced operations in deterministic operation order.
    pub fenced: Vec<FencedSummary>,
    /// Why the resume was refused, when `resume` is false.
    pub refusal: Option<String>,
}

impl AutoResumeVerdict {
    /// Whether any uncertain write is fenced.
    #[must_use]
    pub fn is_fenced(&self) -> bool {
        !self.fenced.is_empty()
    }

    /// Deterministic, bounded receipt of this decision.
    #[must_use]
    pub fn receipt(&self) -> AutoResumeReceipt {
        AutoResumeReceipt {
            resume: self.resume,
            fenced: self.fenced.clone(),
            refusal: self.refusal.clone(),
        }
    }
}

/// Deterministic record of one automatic-resume decision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoResumeReceipt {
    /// Whether the resume was allowed.
    pub resume: bool,
    /// Fenced operations, sorted by identity.
    pub fenced: Vec<FencedSummary>,
    /// Refusal text, when the resume was blocked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refusal: Option<String>,
}

/// Reconcile a child's uncertain writes before an automatic resume.
///
/// Every mutating call with no result that the readback cannot prove absent is
/// fenced on `session_id`; an identical repeat then receives a `blocked`
/// receipt from [`EffectFence::refusal`]. The verdict is derived from the
/// post-merge durable fence record, so an operation another instance merged
/// during reconciliation also blocks the resume. `policy` decides whether the
/// resume continues with the fence armed or is refused outright.
///
/// # Errors
///
/// Returns an error when the fence record cannot be read or written, or when
/// the history exceeds its bounded window.
pub fn prepare_auto_resume<F>(
    fence: &mut EffectFence,
    policy: AutoResumePolicy,
    child_id: &str,
    owner: &str,
    session_id: &str,
    history: &[RecoveryMessage],
    readback: F,
) -> HermesResult<AutoResumeVerdict>
where
    F: FnMut(&str, &Map<String, Value>) -> FenceStatus,
{
    let fenced = fence.reconcile(child_id, owner, session_id, history, readback)?;
    let summary = summarize_fenced(&fenced);
    if summary.is_empty() {
        return Ok(AutoResumeVerdict {
            resume: true,
            fence_note: String::new(),
            fenced: Vec::new(),
            refusal: None,
        });
    }
    match policy {
        AutoResumePolicy::FenceAndContinue => Ok(AutoResumeVerdict {
            resume: true,
            fence_note: bounded_text(&fence_note(&fenced), MAX_RESUME_NOTE_BYTES),
            fenced: summary,
            refusal: None,
        }),
        AutoResumePolicy::RefuseWhenFenced => Ok(AutoResumeVerdict {
            resume: false,
            fence_note: String::new(),
            refusal: Some(refusal_reason(&summary)),
            fenced: summary,
        }),
    }
}

fn summarize_fenced(fenced: &[FencedOperation]) -> Vec<FencedSummary> {
    fenced
        .iter()
        .take(MAX_EFFECT_FENCE_OPS)
        .map(|operation| FencedSummary {
            operation: bounded_text(&operation.operation, MAX_FENCED_OPERATION_BYTES),
            tool: bounded_text(&operation.tool, MAX_FENCED_TOOL_BYTES),
            status: operation.status.as_str().to_owned(),
        })
        .collect()
}

fn refusal_reason(fenced: &[FencedSummary]) -> String {
    let names = fenced
        .iter()
        .take(MAX_REFUSAL_TOOLS)
        .map(|entry| entry.tool.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    let hidden = fenced
        .len()
        .saturating_sub(fenced.len().min(MAX_REFUSAL_TOOLS));
    let extra = if hidden == 0 {
        String::new()
    } else {
        format!(", and {hidden} more")
    };
    bounded_text(
        &format!(
            "automatic resume refused: {} uncertain write(s) may already have taken effect and no readback proved them absent ({names}{extra}). Verify each effect with a read or approve it before resuming.",
            fenced.len()
        ),
        MAX_RESUME_NOTE_BYTES,
    )
}

/// Replace a pre-redaction delegation identifier with the redacted child id a
/// settlement carries.
///
/// The delegation is rewritten only when the settled child identifier was
/// redacted and the stored delegation was not. In that case the receipt proves
/// the same identifier carried a scoped secret, and keeping the raw form would
/// persist a value the settlement already scrubbed.
fn align_delegation_with_receipt(
    delegation: Option<String>,
    receipt: &DispatchReceipt,
) -> Option<String> {
    let delegation = delegation?;
    let child = &receipt.child_session_id;
    if child.contains(REDACTION_MARKER) && !delegation.contains(REDACTION_MARKER) {
        return Some(child.clone());
    }
    Some(delegation)
}

fn answer_existing<'a>(
    record: &StoredRecord,
    owner: &ReceiptOwner,
    payload: &str,
    active: bool,
) -> ClaimOutcome<'a> {
    let identity = owner.identity();
    if record.owner != identity {
        return ClaimOutcome::Refused(
            "this request id belongs to another conversation.".to_owned(),
        );
    }
    if record.payload != payload {
        return ClaimOutcome::Refused(
            "this request id was already used with different arguments.".to_owned(),
        );
    }
    match record.state {
        ReceiptState::Admitted => match record.receipt.clone() {
            Some(receipt) => ClaimOutcome::Replayed(receipt.into_replay()),
            None => ClaimOutcome::Refused(
                "this request id was admitted without a readable receipt.".to_owned(),
            ),
        },
        ReceiptState::Admitting => {
            if active {
                return ClaimOutcome::Refused(
                    "an earlier admission of this exact request has not settled in this process; no new child was started. Check the running children before dispatching again with a new call.".to_owned(),
                );
            }
            let reason = match record.delegation_id.as_deref() {
                Some(delegation) => format!(
                    "an earlier admission of this exact request did not confirm (delegation {delegation}; its children may be running) and has not settled. Check the running children before dispatching again with a new call."
                ),
                None => "an earlier admission of this exact request did not confirm and has not settled. Check the running children before dispatching again with a new call.".to_owned(),
            };
            ClaimOutcome::Refused(reason)
        }
    }
}

/// Stable identity of one spawn's arguments (canonical JSON; never stored raw).
///
/// The payload is streamed into a bounded SHA-256 writer, and its nesting depth
/// is checked iteratively before serialization, so an oversized or deeply
/// nested value is refused without ever building a full string copy.
///
/// # Errors
///
/// Returns an error when the payload nests deeper than
/// [`MAX_RECEIPT_PAYLOAD_DEPTH`], cannot be serialized, or exceeds
/// [`MAX_RECEIPT_PAYLOAD_BYTES`].
pub fn payload_digest(payload: &Value) -> HermesResult<String> {
    if !json_depth_within(payload, MAX_RECEIPT_PAYLOAD_DEPTH) {
        return Err(HermesError::Validation(format!(
            "dispatch receipt payload nests deeper than the {MAX_RECEIPT_PAYLOAD_DEPTH}-level limit"
        )));
    }
    let mut writer = Sha256Writer::new(MAX_RECEIPT_PAYLOAD_BYTES);
    if let Err(error) = serde_json::to_writer(&mut writer, payload) {
        if writer.exceeded() {
            return Err(HermesError::Validation(format!(
                "dispatch receipt payload exceeds the {MAX_RECEIPT_PAYLOAD_BYTES}-byte limit"
            )));
        }
        return Err(error.into());
    }
    Ok(writer.finish())
}

fn json_depth_within(value: &Value, max_depth: usize) -> bool {
    let mut pending = vec![(value, 1_usize)];
    while let Some((node, depth)) = pending.pop() {
        if depth > max_depth {
            return false;
        }
        let next_depth = depth.saturating_add(1);
        match node {
            Value::Array(items) => {
                pending.extend(items.iter().map(|item| (item, next_depth)));
            }
            Value::Object(map) => {
                pending.extend(map.values().map(|item| (item, next_depth)));
            }
            Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {}
        }
    }
    true
}

fn receipt_key(owner: &ReceiptOwner, request_id: &str) -> String {
    let identity = owner.identity();
    let mut canonical = Vec::with_capacity(identity.len() + request_id.len() + 24);
    append_length_prefixed(&mut canonical, identity.as_bytes());
    append_length_prefixed(&mut canonical, request_id.as_bytes());
    Redactor::sha256_hex(&canonical)
        .chars()
        .take(RECEIPT_KEY_BYTES)
        .collect()
}

/// Owner identity exactly as the HEAD-era key derivation wrote it.
///
/// HEAD stored a short owner literally behind `owner:v1:` and hashed only long
/// ones. The digest form is produced by the same function as today's identity,
/// so a long legacy owner still maps onto its current digest.
fn legacy_owner_identity(value: &str) -> String {
    if value.len() <= LEGACY_MAX_LITERAL_OWNER_BYTES {
        format!("{LEGACY_OWNER_LITERAL_PREFIX}{value}")
    } else {
        owner_identity(value)
    }
}

/// Durable key HEAD wrote for one request: `<owner>\0<request_id>` hashed.
///
/// This derivation is kept verbatim, quirks included, so a receipt written by a
/// previous release is still found after an upgrade. It is only ever read and
/// migrated onto [`receipt_key`]; nothing new is written under it.
fn legacy_receipt_key(owner: &ReceiptOwner, request_id: &str) -> String {
    let identity = legacy_owner_identity(owner.as_str());
    let mut canonical = String::with_capacity(identity.len() + request_id.len() + 1);
    canonical.push_str(&identity);
    canonical.push('\u{0}');
    canonical.push_str(request_id);
    Redactor::sha256_hex(canonical.as_bytes())
        .chars()
        .take(RECEIPT_KEY_BYTES)
        .collect()
}

fn append_length_prefixed(buffer: &mut Vec<u8>, component: &[u8]) {
    buffer.extend_from_slice(component.len().to_string().as_bytes());
    buffer.push(b':');
    buffer.extend_from_slice(component);
}

fn receipts_dir(home: &Path) -> PathBuf {
    home.join("delegation").join("dispatch_receipts")
}

/// Normalize a profile home before it becomes the process-wide claim key.
///
/// Two stores built from lexical aliases of one directory (`/h`, `/h/.`,
/// `/h/sub/..`, or a symlink and its target) must produce the same registry key,
/// so an admission held by one is never reclaimed by the other. The path is
/// canonicalized when it already exists and normalized component-wise otherwise;
/// the result is used for I/O as well, so both stores also share one record set.
fn normalize_home_path(home: &Path) -> PathBuf {
    if let Ok(canonical) = fs::canonicalize(home) {
        return canonical;
    }
    lexical_normalize_path(home)
}

/// Remove `.`, collapsible `..`, and trailing separators without touching the
/// filesystem.
fn lexical_normalize_path(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                // `file_name` is `Some` only for a trailing normal component,
                // so a root, prefix, or `..` is never popped.
                if normalized.file_name().is_some() {
                    let _ = normalized.pop();
                } else if !normalized.has_root() {
                    normalized.push(component.as_os_str());
                }
            }
            Component::Prefix(_) | Component::RootDir | Component::Normal(_) => {
                normalized.push(component.as_os_str());
            }
        }
    }
    if normalized.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        normalized
    }
}

fn record_path(home: &Path, key: &str) -> PathBuf {
    receipts_dir(home).join(format!("{key}.json"))
}

/// Result of reading one durable record.
///
/// A missing file and an unreadable one are deliberately distinct: a truncated
/// or malformed write can be quarantined, while a missing file is simply free
/// for a new claim.
#[derive(Debug)]
enum LoadedRecord {
    Missing,
    Corrupt,
    Valid(StoredRecord),
}

/// The durable record that answers one request identity.
///
/// `key` is the path the record was actually found at: the canonical key, or
/// the HEAD-era key when only a pre-upgrade record exists. The record is boxed so
/// this transient answer stays small next to its empty variant.
#[derive(Debug)]
enum DurableRecord {
    /// No record under either key.
    Missing,
    /// A readable record, already normalized for identification.
    Valid {
        key: String,
        record: Box<StoredRecord>,
        from_legacy: bool,
    },
    /// An unreadable record. It cannot name its owner, PID, token, or state.
    Corrupt { key: String, from_legacy: bool },
}

/// Outcome of judging an unreadable durable record under its lock.
#[derive(Debug)]
enum CorruptHandling {
    /// The unreadable record was moved aside; the identity is free.
    Freed,
    /// The record may still belong to a live writer, so nothing may start.
    Refused(String),
    /// The record became readable while the lock was held; answer from it.
    Recovered(Box<StoredRecord>),
}

/// Read the record for one request under both of its keys.
///
/// The canonical key always wins: a record migrated there is authoritative, and
/// a legacy file left behind by an interrupted migration can never shadow it.
/// The caller must hold both per-key locks so the answer cannot change under it.
fn lookup_durable_record(
    home: &Path,
    canonical: &str,
    legacy: &str,
) -> HermesResult<DurableRecord> {
    match load_record(home, canonical)? {
        LoadedRecord::Valid(record) => Ok(DurableRecord::Valid {
            key: canonical.to_owned(),
            record: Box::new(record),
            from_legacy: false,
        }),
        LoadedRecord::Corrupt => Ok(DurableRecord::Corrupt {
            key: canonical.to_owned(),
            from_legacy: false,
        }),
        LoadedRecord::Missing => match load_record(home, legacy)? {
            LoadedRecord::Valid(record) => Ok(DurableRecord::Valid {
                key: legacy.to_owned(),
                record: Box::new(record),
                from_legacy: true,
            }),
            LoadedRecord::Corrupt => Ok(DurableRecord::Corrupt {
                key: legacy.to_owned(),
                from_legacy: true,
            }),
            LoadedRecord::Missing => Ok(DurableRecord::Missing),
        },
    }
}

/// Whether an unreadable durable record is old enough to prove that no live
/// writer owns it.
///
/// An unreadable record cannot expose its PID or claim token, so freshness is
/// the only available evidence. Every failure fails closed: a record whose
/// metadata, modification time, or age cannot be read is never displaced,
/// because a peer may be writing it right now.
fn corrupt_record_is_stale(path: &Path, now: SystemTime) -> bool {
    let Ok(metadata) = fs::symlink_metadata(path) else {
        return false;
    };
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return false;
    }
    let Ok(modified) = metadata.modified() else {
        return false;
    };
    now.duration_since(modified)
        .is_ok_and(|age| age > CLAIM_STALE_AFTER)
}

fn load_record(home: &Path, key: &str) -> HermesResult<LoadedRecord> {
    let path = record_path(home, key);
    let Some((file, metadata)) =
        hermes_core::open_regular_nofollow(&path, "dispatch receipt", false)?
    else {
        return Ok(LoadedRecord::Missing);
    };
    if metadata.len() > MAX_RECEIPT_FILE_BYTES {
        return Ok(LoadedRecord::Corrupt);
    }
    let Some(bytes) = read_bounded_bytes(file)? else {
        return Ok(LoadedRecord::Corrupt);
    };
    if bytes.is_empty() {
        return Ok(LoadedRecord::Corrupt);
    }
    match serde_json::from_slice::<StoredRecord>(&bytes) {
        Ok(record) => Ok(LoadedRecord::Valid(normalize_record(record))),
        Err(_) => Ok(LoadedRecord::Corrupt),
    }
}

/// Normalize identifiers from older records before they can be echoed or
/// rewritten.
///
/// A legacy literal owner is replaced by its digest, and child/delegation
/// identifiers pass through the same redaction and validation as new writes.
fn normalize_record(mut record: StoredRecord) -> StoredRecord {
    let legacy_owner = record
        .owner
        .strip_prefix(LEGACY_OWNER_LITERAL_PREFIX)
        .map(str::to_owned);
    if let Some(raw_owner) = legacy_owner {
        record.owner = owner_identity(&raw_owner);
    }
    let delegation = record
        .delegation_id
        .as_deref()
        .map(|value| safe_identifier(value, MAX_DELEGATION_ID_BYTES, None));
    record.delegation_id = delegation;
    if let Some(receipt) = &mut record.receipt {
        let child_session_id =
            safe_identifier(&receipt.child_session_id, MAX_CHILD_SESSION_ID_BYTES, None);
        receipt.child_session_id = child_session_id;
    }
    record
}

fn serialize_record(record: &StoredRecord) -> HermesResult<Vec<u8>> {
    let bytes = serde_json::to_vec(record)?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_RECEIPT_FILE_BYTES {
        return Err(HermesError::Validation(format!(
            "dispatch receipt exceeds the {MAX_RECEIPT_FILE_BYTES}-byte limit"
        )));
    }
    Ok(bytes)
}

/// Create a durable record atomically under the per-record lock.
///
/// The JSON is staged in the same directory, fsynced, and renamed into place,
/// so a crash can never leave a half-written record at the final path. An
/// existing valid record is never overwritten; a corrupt one is quarantined
/// first when it is provably stale, and otherwise left in place so a live peer's
/// damaged record is never displaced into a duplicate run.
fn create_record(home: &Path, key: &str, record: &StoredRecord) -> HermesResult<bool> {
    let directory = receipts_dir(home);
    hermes_core::ensure_private_dir(&directory)?;
    ensure_real_directory(&directory)?;
    enforce_durable_capacity(&directory, MAX_DURABLE_RECEIPTS)?;
    let bytes = serialize_record(record)?;
    let _lock = acquire_receipt_lock(home, key)?;
    if durable_key_has_active_claim(home, key) {
        return Ok(false);
    }
    match load_record(home, key)? {
        LoadedRecord::Missing => {}
        LoadedRecord::Corrupt => {
            let _ = quarantine_corrupt_record_locked(home, key)?;
        }
        LoadedRecord::Valid(_) => return Ok(false),
    }
    write_staged_record(&directory, key, &bytes, true)
}

fn write_record(home: &Path, key: &str, record: &StoredRecord) -> HermesResult<()> {
    let directory = receipts_dir(home);
    hermes_core::ensure_private_dir(&directory)?;
    ensure_real_directory(&directory)?;
    let lock = acquire_receipt_lock(home, key)?;
    write_record_unlocked(home, key, record, &lock)
}

/// Write one record while the caller already holds the per-record lock.
///
/// The on-disk record is re-read and must still carry the caller's owner
/// digest, PID, and random claim token. A late settlement or delegation note
/// therefore cannot overwrite a claim that was reclaimed and recreated.
fn write_record_unlocked(
    home: &Path,
    key: &str,
    record: &StoredRecord,
    _lock: &fs::File,
) -> HermesResult<()> {
    let directory = receipts_dir(home);
    ensure_real_directory(&directory)?;
    let bytes = serialize_record(record)?;
    match load_record(home, key)? {
        LoadedRecord::Missing => Err(HermesError::Conflict(
            "dispatch claim disappeared before it could be written".to_owned(),
        )),
        LoadedRecord::Corrupt => Err(HermesError::Conflict(
            "dispatch claim record became unreadable; refusing to overwrite it".to_owned(),
        )),
        LoadedRecord::Valid(existing) if record_matches_claim(&existing, record) => {
            write_staged_record(&directory, key, &bytes, false).map(|_| ())
        }
        LoadedRecord::Valid(_) => Err(HermesError::Conflict(
            "dispatch claim changed before it could be written".to_owned(),
        )),
    }
}

/// Attach a delegation id only to the still-unsettled durable claim it belongs
/// to.
///
/// The re-read under the per-key lock prevents a reclaim or settlement that won
/// the race from being overwritten by a late delegation write, so a child only
/// starts after its claim is durably marked.
fn update_delegation_locked(home: &Path, key: &str, record: &StoredRecord) -> HermesResult<()> {
    let directory = receipts_dir(home);
    hermes_core::ensure_private_dir(&directory)?;
    ensure_real_directory(&directory)?;
    let lock = acquire_receipt_lock(home, key)?;
    let mut existing = match load_record(home, key)? {
        LoadedRecord::Missing => {
            return Err(HermesError::Conflict(
                "dispatch claim disappeared before its delegation was recorded".to_owned(),
            ));
        }
        LoadedRecord::Corrupt => {
            return Err(HermesError::Conflict(
                "dispatch claim became unreadable before its delegation was recorded".to_owned(),
            ));
        }
        LoadedRecord::Valid(existing) => existing,
    };
    if !record_matches_claim(&existing, record) {
        return Err(HermesError::Conflict(
            "dispatch claim changed before its delegation was recorded".to_owned(),
        ));
    }
    if existing.delegation_id == record.delegation_id {
        return Ok(());
    }
    if existing.delegation_id.is_some() {
        return Err(HermesError::Conflict(
            "dispatch claim already recorded a different delegation".to_owned(),
        ));
    }
    existing.delegation_id.clone_from(&record.delegation_id);
    write_record_unlocked(home, key, &existing, &lock)
}

/// Remove a durable claim only when the on-disk record still belongs to it.
///
/// The caller must hold the per-key lock for `key`, so the record cannot be
/// settled, reclaimed, or recreated between the caller's check and this unlink.
fn release_record(home: &Path, key: &str, record: &StoredRecord) -> HermesResult<()> {
    let directory = receipts_dir(home);
    hermes_core::ensure_private_dir(&directory)?;
    ensure_real_directory(&directory)?;
    let _lock = acquire_receipt_lock(home, key)?;
    match load_record(home, key)? {
        LoadedRecord::Missing => Ok(()),
        LoadedRecord::Corrupt => Err(HermesError::Conflict(
            "dispatch claim became unreadable before it could be released".to_owned(),
        )),
        LoadedRecord::Valid(existing) if record_matches_claim(&existing, record) => {
            remove_record_locked(home, key)
        }
        LoadedRecord::Valid(_) => Err(HermesError::Conflict(
            "dispatch claim changed before it could be released".to_owned(),
        )),
    }
}

/// Whether `existing` is still the exact unsettled claim described by
/// `expected`.
fn record_matches_claim(existing: &StoredRecord, expected: &StoredRecord) -> bool {
    !expected.claim_token.is_empty()
        && existing.state == ReceiptState::Admitting
        && existing.owner == expected.owner
        && existing.payload == expected.payload
        && existing.pid == expected.pid
        && existing.claim_token == expected.claim_token
}

/// Stage a complete record in the receipt directory and publish it atomically.
///
/// With `create_only` the rename refuses to replace a record that appeared
/// after the caller's check, preserving first-writer-wins admission.
fn write_staged_record(
    directory: &Path,
    key: &str,
    bytes: &[u8],
    create_only: bool,
) -> HermesResult<bool> {
    let target = directory.join(format!("{key}.json"));
    let temporary = unique_temporary_path(directory, key);
    let mut staged = TemporaryRecord::new(temporary.clone());
    let mut file = open_new_private_file(&temporary)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    ensure_real_directory(directory)?;
    ensure_staged_path(&file, &temporary)?;
    match fs::symlink_metadata(&target) {
        Ok(_) if create_only => return Ok(false),
        Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_file() => {
            return Err(HermesError::Security(format!(
                "refusing unsafe dispatch receipt target: {}",
                target.display()
            )));
        }
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound && create_only => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(HermesError::Conflict(
                "dispatch claim disappeared before it could be written".to_owned(),
            ));
        }
        Err(error) => return Err(error.into()),
    }
    fs::rename(&temporary, target)?;
    staged.disarm();
    sync_receipt_directory(directory)?;
    Ok(true)
}

/// Move an unreadable record aside without destroying its bytes.
///
/// The caller must hold the per-key lock for `key`. Returns whether a corrupt
/// record was actually quarantined: a record that became valid, disappeared, or
/// is still young enough to belong to a live writer is left untouched.
fn quarantine_corrupt_record_locked(home: &Path, key: &str) -> HermesResult<bool> {
    let directory = receipts_dir(home);
    ensure_real_directory(&directory)?;
    match load_record(home, key)? {
        LoadedRecord::Missing | LoadedRecord::Valid(_) => return Ok(false),
        LoadedRecord::Corrupt => {}
    }
    let path = directory.join(format!("{key}.json"));
    match fs::symlink_metadata(&path) {
        Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_file() => {
            return Err(HermesError::Security(format!(
                "refusing to quarantine unsafe dispatch receipt: {}",
                path.display()
            )));
        }
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error.into()),
    }
    // A corrupt record cannot name its PID or token, so a record written moments
    // ago may still belong to a live peer that is mid-write. Only a record older
    // than the stale window proves that no writer can still own it; anything
    // fresher, or whose age cannot be read, is left exactly where it is.
    if !corrupt_record_is_stale(&path, SystemTime::now()) {
        return Ok(false);
    }
    let quarantine = unique_quarantine_path(&directory, key);
    match fs::rename(&path, &quarantine) {
        Ok(()) => {
            sync_receipt_directory(&directory)?;
            Ok(true)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

/// Move a readable HEAD-era record onto the canonical key path.
///
/// The canonical record is published first and the legacy file is unlinked only
/// afterwards, so an interruption can never lose the admission proof. Returns
/// whether the canonical record exists; a failure leaves the legacy record
/// readable in place, which keeps [`lookup_durable_record`] answering from it.
fn migrate_legacy_record(
    home: &Path,
    legacy_key: &str,
    record: &StoredRecord,
    canonical_key: &str,
) -> HermesResult<bool> {
    let directory = receipts_dir(home);
    ensure_real_directory(&directory)?;
    let bytes = serialize_record(record)?;
    if !write_staged_record(&directory, canonical_key, &bytes, true)? {
        return Ok(false);
    }
    let legacy_path = directory.join(format!("{legacy_key}.json"));
    match fs::remove_file(&legacy_path) {
        Ok(()) => {
            sync_receipt_directory(&directory)?;
            Ok(true)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(true),
        Err(error) => Err(error.into()),
    }
}

/// Unlink one record. The caller must hold the per-key lock for `key`.
fn remove_record_locked(home: &Path, key: &str) -> HermesResult<()> {
    let directory = receipts_dir(home);
    ensure_real_directory(&directory)?;
    match fs::remove_file(directory.join(format!("{key}.json"))) {
        Ok(()) => {
            sync_receipt_directory(&directory)?;
            Ok(())
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

/// Fsync the receipt directory after a publish or unlink.
fn sync_receipt_directory(directory: &Path) -> HermesResult<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;

        let mut options = fs::OpenOptions::new();
        options
            .read(true)
            .custom_flags(crate::checkpoints::unix_o_nofollow());
        let file = options.open(directory)?;
        if let Err(error) = file.sync_all() {
            let benign = matches!(
                error.kind(),
                std::io::ErrorKind::InvalidInput | std::io::ErrorKind::Unsupported
            ) || error.raw_os_error() == Some(9);
            if !benign {
                return Err(error.into());
            }
        }
    }
    #[cfg(not(unix))]
    let _ = directory;
    Ok(())
}

fn unique_quarantine_path(directory: &Path, key: &str) -> PathBuf {
    let sequence = TEMP_RECEIPT_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.subsec_nanos());
    directory.join(format!(
        ".{key}.corrupt.{}.{nanos}.{sequence}.quarantine",
        std::process::id()
    ))
}

/// A staged receipt file removed on drop unless the rename succeeded.
#[derive(Debug)]
struct TemporaryRecord {
    path: PathBuf,
    armed: bool,
}

impl TemporaryRecord {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TemporaryRecord {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Stage path carrying a monotonic counter, the process id, and the current
/// sub-second clock, so no other writer can predict or reuse it.
fn unique_temporary_path(directory: &Path, key: &str) -> PathBuf {
    let sequence = TEMP_RECEIPT_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.subsec_nanos());
    directory.join(format!(
        ".{key}.{}.{nanos}.{sequence}.tmp",
        std::process::id()
    ))
}

/// Open a new owner-only file without following a symlink planted at `path`.
fn open_new_private_file(path: &Path) -> std::io::Result<fs::File> {
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options
            .mode(0o600)
            .custom_flags(crate::checkpoints::unix_o_nofollow());
    }
    options.open(path)
}

/// Whether `path` itself is a real directory, never a symlink to one.
fn is_real_directory(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .is_ok_and(|metadata| metadata.is_dir() && !metadata.file_type().is_symlink())
}

fn ensure_real_directory(path: &Path) -> HermesResult<()> {
    let metadata = fs::symlink_metadata(path)?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(HermesError::Security(format!(
            "refusing unsafe dispatch receipt directory: {}",
            path.display()
        )));
    }
    Ok(())
}

/// Verify the stage path still names the open regular file written to it.
fn ensure_staged_path(file: &fs::File, path: &Path) -> HermesResult<()> {
    let staged = fs::symlink_metadata(path)?;
    let opened = file.metadata()?;
    if staged.file_type().is_symlink() || !staged.is_file() || !opened.is_file() {
        return Err(HermesError::Security(format!(
            "refusing unsafe staged dispatch receipt: {}",
            path.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;

        if (staged.dev(), staged.ino()) != (opened.dev(), opened.ino()) {
            return Err(HermesError::Security(format!(
                "staged dispatch receipt changed while writing: {}",
                path.display()
            )));
        }
    }
    Ok(())
}

/// Read at most [`MAX_RECEIPT_FILE_BYTES`] from an already verified descriptor.
fn read_bounded_bytes(file: fs::File) -> HermesResult<Option<Vec<u8>>> {
    let mut bytes = Vec::new();
    file.take(MAX_RECEIPT_FILE_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_RECEIPT_FILE_BYTES {
        return Ok(None);
    }
    Ok(Some(bytes))
}

/// Best-effort bounded read used by prune and capacity eviction; a planted
/// symlink or non-regular entry is skipped rather than followed.
fn read_record_lenient(path: &Path) -> Option<StoredRecord> {
    let (file, metadata) =
        hermes_core::open_regular_nofollow(path, "dispatch receipt", false).ok()??;
    if metadata.len() > MAX_RECEIPT_FILE_BYTES {
        return None;
    }
    let bytes = read_bounded_bytes(file).ok()??;
    serde_json::from_slice(&bytes).ok().map(normalize_record)
}

/// Keep the durable receipt directory within `limit` files.
///
/// Only settled records are evicted, oldest first. When every file is still an
/// unsettled claim the store refuses the new claim instead of discarding proof
/// that a child may exist.
fn enforce_durable_capacity(directory: &Path, limit: usize) -> HermesResult<()> {
    let Ok(entries) = fs::read_dir(directory) else {
        return Ok(());
    };
    let mut paths = Vec::new();
    let mut scan_truncated = false;
    for entry in entries.flatten() {
        let path = entry.path();
        // Filter first: lock, staging, and quarantine files are coordination
        // artifacts and must never consume the bounded receipt scan.
        if path.extension().and_then(|extension| extension.to_str()) != Some("json") {
            continue;
        }
        if paths.len() >= MAX_DISPATCH_RECEIPT_FILES {
            scan_truncated = true;
            break;
        }
        paths.push(path);
    }
    if paths.len() < limit && !scan_truncated {
        return Ok(());
    }
    let mut evictable = Vec::new();
    for path in &paths {
        if let Some(record) = read_record_lenient(path)
            && record.state == ReceiptState::Admitted
        {
            evictable.push((record.at, path.clone()));
        }
    }
    evictable.sort_by(|left, right| left.0.cmp(&right.0).then_with(|| left.1.cmp(&right.1)));
    let mut remaining = paths.len();
    for (_, path) in evictable {
        if remaining < limit {
            break;
        }
        if fs::remove_file(&path).is_ok() {
            remaining = remaining.saturating_sub(1);
        }
    }
    if remaining >= limit || scan_truncated {
        return Err(HermesError::Validation(format!(
            "durable dispatch receipt store is at its {limit}-record bound; retry after pruning"
        )));
    }
    Ok(())
}

/// Free exactly one slot by evicting the oldest settled record, if any.
fn make_room(records: &mut BTreeMap<String, StoredRecord>, limit: usize) -> bool {
    if records.len() < limit {
        return true;
    }
    let oldest = records
        .iter()
        .filter(|(_, record)| record.state == ReceiptState::Admitted)
        .min_by_key(|(_, record)| record.at)
        .map(|(key, _)| key.clone());
    match oldest {
        Some(key) => {
            let _ = records.remove(&key);
            true
        }
        None => false,
    }
}

fn insert_bounded(
    records: &mut BTreeMap<String, StoredRecord>,
    key: String,
    record: StoredRecord,
    limit: usize,
) -> bool {
    if !records.contains_key(&key) && !make_room(records, limit) {
        return false;
    }
    let _ = records.insert(key, record);
    true
}

fn owner_identity(value: &str) -> String {
    // Always hash: a short owner is just as secret-bearing as a long one, and no
    // plaintext owner may ever reach a durable record.
    format!(
        "{OWNER_DIGEST_PREFIX}{}",
        Redactor::sha256_hex(value.as_bytes())
    )
}

/// Whether a record still names an abandoned claim that provably started
/// nothing.
///
/// `active` covers every durable store in this process. A same-process claim
/// with no live guard is reclaimable; a peer process is reclaimed only when its
/// PID is verifiably dead, or when liveness cannot be checked and the record is
/// older than [`CLAIM_STALE_AFTER`]. A live peer is never displaced.
fn is_reclaimable(record: &StoredRecord, identity: &str, active: bool, now: u64) -> bool {
    record.owner == identity
        && record.state == ReceiptState::Admitting
        && record.delegation_id.is_none()
        && !active
        && claim_has_fallen_stale(record, now)
}

fn claim_has_fallen_stale(record: &StoredRecord, now: u64) -> bool {
    if record.pid == std::process::id() {
        // `active` was checked against the process-wide claim registry, so no
        // other store in this process still holds a guard.
        return true;
    }
    match process_is_alive(record.pid) {
        Some(true) => false,
        Some(false) => true,
        None => record.at.saturating_add(CLAIM_STALE_AFTER.as_secs()) <= now,
    }
}

/// Whether `pid` names a live process.
///
/// `None` means liveness cannot be established on this platform, in which case
/// callers fall back to the stale-age threshold.
#[cfg(target_os = "linux")]
fn process_is_alive(pid: u32) -> Option<bool> {
    if pid == 0 {
        return None;
    }
    if pid == std::process::id() {
        return Some(true);
    }
    match fs::metadata(format!("/proc/{pid}")) {
        Ok(metadata) if metadata.is_dir() => Some(true),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Some(false),
        Err(error) if error.kind() == std::io::ErrorKind::PermissionDenied => Some(true),
        Ok(_) | Err(_) => None,
    }
}

#[cfg(windows)]
fn process_is_alive(pid: u32) -> Option<bool> {
    if pid == 0 {
        return None;
    }
    Some(hermes_core::process_liveness::process_is_running(pid))
}

#[cfg(not(any(target_os = "linux", windows)))]
fn process_is_alive(pid: u32) -> Option<bool> {
    let _ = pid;
    None
}

fn active_durable_claims_lock() -> MutexGuard<'static, BTreeSet<String>> {
    ACTIVE_DURABLE_CLAIMS
        .get_or_init(|| Mutex::new(BTreeSet::new()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn durable_claim_key(home: &Path, key: &str, token: &str) -> String {
    format!("{}:{key}:{token}", home.display())
}

fn durable_key_has_active_claim(home: &Path, key: &str) -> bool {
    let prefix = format!("{}:{key}:", home.display());
    active_durable_claims_lock()
        .iter()
        .any(|claim| claim.starts_with(&prefix))
}

/// Acquire the per-key locks for one request identity.
///
/// Every caller that needs more than one lock acquires them sorted by key, so
/// the canonical key and the HEAD-era key it replaced can never deadlock against
/// each other. The returned files must stay alive for as long as the caller
/// depends on the locks; dropping them releases the advisory locks.
fn acquire_receipt_locks(home: &Path, keys: &[&str]) -> HermesResult<Vec<fs::File>> {
    let mut unique = keys.to_vec();
    unique.sort_unstable();
    unique.dedup();
    let mut locks = Vec::with_capacity(unique.len());
    for key in unique {
        locks.push(acquire_receipt_lock(home, key)?);
    }
    Ok(locks)
}

/// Acquire the exclusive per-key lock that serializes settlement writes with
/// stale-claim reclamation across processes.
///
/// The lock file is created `O_CREAT | O_EXCL | O_NOFOLLOW` with mode `0o600`
/// and re-opened without following a symlink. After the advisory lock is taken,
/// the path must still name the opened file; otherwise a concurrent stale-lock
/// cleanup won the race and the acquisition is retried on the fresh file. The
/// lock releases when the returned file is dropped.
fn acquire_receipt_lock(home: &Path, key: &str) -> HermesResult<fs::File> {
    let directory = receipts_dir(home);
    hermes_core::ensure_private_dir(&directory)?;
    ensure_real_directory(&directory)?;
    let lock_path = directory.join(format!(".{key}.reclaim.lock"));
    for _ in 0..MAX_LOCK_ACQUIRE_ATTEMPTS {
        let file = match open_new_private_file(&lock_path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                match open_existing_private_file(&lock_path) {
                    Ok(file) => file,
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                    Err(error) => return Err(error.into()),
                }
            }
            Err(error) => return Err(error.into()),
        };
        if !file.metadata()?.is_file() {
            return Err(HermesError::Security(
                "dispatch receipt lock path must be a regular file".to_owned(),
            ));
        }
        file.lock()?;
        if path_names_opened_file(&lock_path, &file)? {
            return Ok(file);
        }
    }
    Err(HermesError::Conflict(
        "dispatch receipt lock is contended; retry later".to_owned(),
    ))
}

fn open_existing_private_file(path: &Path) -> std::io::Result<fs::File> {
    let mut options = fs::OpenOptions::new();
    options.read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(crate::checkpoints::unix_o_nofollow());
    }
    options.open(path)
}

/// Sweep unlocked `.reclaim.lock` files left behind by a crashed writer.
///
/// On Unix the advisory lock is taken and the inode identity re-verified before
/// the unlink, so a live writer's lock is never removed. On every other platform
/// lock files are persistent and this pass leaves them in place, because an
/// unlink there cannot be proven safe against a waiter already blocked on the
/// removed object. Lock filenames are filtered out before any receipt budget is
/// consumed.
fn cleanup_stale_lock_files(directory: &Path) {
    let Ok(entries) = fs::read_dir(directory) else {
        return;
    };
    let mut inspected = 0_usize;
    for entry in entries.flatten() {
        if inspected >= MAX_DISPATCH_RECEIPT_FILES {
            break;
        }
        let path = entry.path();
        if !is_reclaim_lock_path(&path) {
            continue;
        }
        inspected = inspected.saturating_add(1);
        let _ = cleanup_lock_file(&path);
    }
}

fn is_reclaim_lock_path(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.starts_with('.') && name.ends_with(".reclaim.lock"))
}

/// Unlink one unlocked per-key lock file.
///
/// Only a target that verifies file identity can prove the path still names the
/// object it locked. Unlinking an empty advisory-lock file is a Unix-only
/// optimization; on other platforms lock files are persistent (see the
/// `cfg(not(unix))` variant below) and every waiter serializes on the same file.
#[cfg(unix)]
fn cleanup_lock_file(path: &Path) -> HermesResult<()> {
    let file = match open_existing_private_file(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    if !file.metadata()?.is_file() {
        return Ok(());
    }
    match file.try_lock() {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => return Ok(()),
        Err(TryLockError::Error(error)) => return Err(error.into()),
    }
    if !path_names_opened_file(path, &file)? {
        return Ok(());
    }
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

/// Lock files are never unlinked on platforms without file-identity checks.
///
/// `path_names_opened_file` cannot compare `(device, inode)` there, so unlinking
/// a released lock would let a waiter keep a lock on the removed object while a
/// new writer creates and locks a fresh file at the same path: two writers
/// inside one critical section. Keeping the file in place makes every waiter
/// serialize on the same stable object; the files are reused, so nothing
/// accumulates per claim and a crashed writer's lock is simply re-locked.
#[cfg(not(unix))]
fn cleanup_lock_file(path: &Path) -> HermesResult<()> {
    // Still refuse to treat a symlink or directory as a lock artifact, so a
    // planted entry is surfaced instead of being silently ignored.
    if let Ok(metadata) = fs::symlink_metadata(path)
        && (metadata.file_type().is_symlink() || !metadata.is_file())
    {
        return Err(HermesError::Security(format!(
            "refusing unsafe dispatch receipt lock: {}",
            path.display()
        )));
    }
    Ok(())
}

/// Whether `path` still names the exact regular file opened as `file`.
fn path_names_opened_file(path: &Path, file: &fs::File) -> HermesResult<bool> {
    let named = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error.into()),
    };
    let opened = file.metadata()?;
    if named.file_type().is_symlink() || !named.is_file() || !opened.is_file() {
        return Ok(false);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;

        if (named.dev(), named.ino()) != (opened.dev(), opened.ino()) {
            return Ok(false);
        }
    }
    #[cfg(not(unix))]
    let _ = &opened;
    Ok(true)
}

fn tool_call_name(call: &Value) -> Option<&str> {
    call.get("function")
        .and_then(|function| function.get("name"))
        .and_then(Value::as_str)
        .or_else(|| call.get("name").and_then(Value::as_str))
}

fn tool_call_id(call: &Value) -> Option<&str> {
    ["id", "call_id", "tool_call_id"]
        .iter()
        .find_map(|field| call.get(*field).and_then(Value::as_str))
}

fn epoch_secs_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

/// Redact, bound, and validate a persisted identifier such as a child session
/// or delegation id.
///
/// Generic credential shapes and configured secrets are removed before the
/// value is truncated, and control characters (including NUL and line breaks)
/// are replaced so a stored identifier can never forge a second record field.
fn safe_identifier(value: &str, max_bytes: usize, secrets: Option<&SecretScope>) -> String {
    let redacted = Redactor::redact_file_content(value, secrets);
    let bounded = bounded_text(&redacted, max_bytes);
    let mut sanitized = String::with_capacity(bounded.len());
    for character in bounded.chars() {
        if character.is_control() {
            sanitized.push('_');
        } else {
            sanitized.push(character);
        }
    }
    sanitized
}

fn bounded_text(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text.get(..end).unwrap_or_default().to_owned()
}

fn bounded_chars(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use hermes_core::RecoveryToolCall;
    use serde_json::json;
    use tempfile::tempdir;

    fn owner(value: &str) -> ReceiptOwner {
        ReceiptOwner::new(value)
    }

    fn payload(prompt: &str) -> Value {
        json!({"role": "review", "prompt": prompt, "max_iterations": 4})
    }

    fn receipt(id: &str, summary: &str) -> DispatchReceipt {
        DispatchReceipt::new(id, true, summary)
    }

    fn assistant_write(call_id: &str, path: &str) -> RecoveryMessage {
        RecoveryMessage {
            role: "assistant".to_owned(),
            tool_calls: vec![RecoveryToolCall {
                id: Some(call_id.to_owned()),
                name: Some("write_file".to_owned()),
                arguments: Some(json!({"path": path, "content": "replacement"})),
                ..RecoveryToolCall::default()
            }],
            ..RecoveryMessage::default()
        }
    }

    fn write_arguments(path: &str) -> Map<String, Value> {
        json!({"path": path, "content": "replacement"})
            .as_object()
            .unwrap()
            .clone()
    }

    fn json_record_count(directory: &Path) -> usize {
        let Ok(entries) = fs::read_dir(directory) else {
            return 0;
        };
        entries
            .flatten()
            .filter(|entry| {
                entry
                    .path()
                    .extension()
                    .and_then(|extension| extension.to_str())
                    == Some("json")
            })
            .count()
    }

    /// Backdate a file so the stale-age gates see it as abandoned.
    fn age_file(path: &Path, age: Duration) {
        let file = fs::OpenOptions::new().write(true).open(path).unwrap();
        let when = SystemTime::now().checked_sub(age).unwrap_or(UNIX_EPOCH);
        file.set_times(fs::FileTimes::new().set_modified(when))
            .unwrap();
    }

    fn quarantine_count(directory: &Path) -> usize {
        let Ok(entries) = fs::read_dir(directory) else {
            return 0;
        };
        entries
            .flatten()
            .filter(|entry| {
                entry
                    .path()
                    .extension()
                    .and_then(|extension| extension.to_str())
                    == Some("quarantine")
            })
            .count()
    }

    #[test]
    fn payload_digest_is_canonical_and_never_echoes_the_payload() {
        let first = payload_digest(&json!({"a": 1, "b": "super-secret-value"})).unwrap();
        let second = payload_digest(&json!({"b": "super-secret-value", "a": 1})).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.len(), 64);
        assert!(!first.contains("super-secret-value"));
    }

    #[test]
    fn an_oversized_payload_is_refused() {
        let payload = json!({"prompt": "x".repeat(MAX_RECEIPT_PAYLOAD_BYTES + 1)});
        assert!(payload_digest(&payload).is_err());
    }

    #[test]
    fn an_owner_prefers_its_lineage_root_and_a_replay_is_marked() {
        assert_eq!(
            ReceiptOwner::for_session("session-2", Some("root-1")).as_str(),
            "root-1"
        );
        assert_eq!(
            ReceiptOwner::for_session("session-2", Some("   ")).as_str(),
            "session-2"
        );
        assert_eq!(
            ReceiptOwner::for_session(" session-2 ", None).as_str(),
            "session-2"
        );
        assert!(owner("  ").is_empty());

        let original = receipt("child-1", "done");
        assert!(original.replay_note().is_none());
        let replay = original.into_replay();
        assert!(replay.replayed);
        assert!(replay.replay_note().unwrap().contains("already admitted"));
    }

    #[test]
    fn an_empty_owner_is_refused() {
        let store = DispatchReceipts::new();
        let error = store
            .claim(&owner("   "), Some("call-1"), &payload("goal"))
            .unwrap_err();
        assert!(error.to_string().contains("owner must not be empty"));
    }

    #[test]
    fn a_request_without_an_identity_is_always_unclaimed() {
        let store = DispatchReceipts::new();
        let candidates: [Option<&str>; 3] = [None, Some(""), Some("   ")];
        for absent in candidates {
            assert!(matches!(
                store
                    .claim(&owner("root"), absent, &payload("goal"))
                    .unwrap(),
                ClaimOutcome::Unclaimed
            ));
        }
        assert!(store.is_empty());
    }

    #[test]
    fn an_admitted_request_replays_its_original_receipt() {
        let store = DispatchReceipts::new();
        let owner = owner("root");
        let value = payload("goal");
        let admission = match store.claim(&owner, Some("call-1"), &value).unwrap() {
            ClaimOutcome::Held(admission) => admission,
            other => panic!("expected a held claim, got {other:?}"),
        };
        admission
            .settle(receipt("child-1", "finished the review"))
            .unwrap();

        match store.claim(&owner, Some("call-1"), &value).unwrap() {
            ClaimOutcome::Replayed(replayed) => {
                assert!(replayed.replayed);
                assert_eq!(replayed.child_session_id, "child-1");
                assert_eq!(replayed.summary, "finished the review");
                assert!(replayed.replay_note().unwrap().contains("already admitted"));
            }
            other => panic!("expected a replay, got {other:?}"),
        }
        assert_eq!(store.len(), 1);
    }

    #[test]
    fn another_payload_is_refused_without_disclosing_the_receipt() {
        let store = DispatchReceipts::new();
        let owner = owner("root");
        match store
            .claim(&owner, Some("call-1"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Held(admission) => {
                admission.settle(receipt("child-1", "done")).unwrap();
            }
            other => panic!("expected a held claim, got {other:?}"),
        }

        match store
            .claim(&owner, Some("call-1"), &payload("other goal"))
            .unwrap()
        {
            ClaimOutcome::Refused(reason) => {
                assert!(reason.contains("different arguments"));
                assert!(!reason.contains("child-1"));
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn another_owner_has_its_own_key_space() {
        let store = DispatchReceipts::new();
        let first_owner = owner("root");
        match store
            .claim(&first_owner, Some("call-1"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Held(admission) => {
                admission.settle(receipt("child-1", "done")).unwrap();
            }
            other => panic!("expected a held claim, got {other:?}"),
        }

        // A fork or another conversation is a distinct owner: its identical
        // request id names its own claim rather than replaying another run.
        let second_owner = owner("another");
        match store
            .claim(&second_owner, Some("call-1"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Held(admission) => {
                admission.settle(receipt("child-2", "done too")).unwrap();
            }
            other => panic!("expected an owner-scoped claim, got {other:?}"),
        }
        match store
            .claim(&second_owner, Some("call-1"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Replayed(replayed) => {
                assert_eq!(replayed.child_session_id, "child-2");
                assert!(!replayed.summary.contains("child-1"));
            }
            other => panic!("expected its own replay, got {other:?}"),
        }
        match store
            .claim(&first_owner, Some("call-1"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Replayed(replayed) => {
                assert_eq!(replayed.child_session_id, "child-1");
            }
            other => panic!("expected the first owner's replay, got {other:?}"),
        }
    }

    #[test]
    fn a_second_admission_in_this_process_is_refused_as_in_flight() {
        let store = DispatchReceipts::new();
        let owner = owner("root");
        let value = payload("goal");
        let first = match store.claim(&owner, Some("call-1"), &value).unwrap() {
            ClaimOutcome::Held(admission) => admission,
            other => panic!("expected a held claim, got {other:?}"),
        };
        assert!(first.delegation_id().is_none());
        match store.claim(&owner, Some("call-1"), &value).unwrap() {
            ClaimOutcome::Refused(reason) => assert!(reason.contains("has not settled")),
            other => panic!("expected a refusal, got {other:?}"),
        }
        first.release().unwrap();
        assert!(matches!(
            store.claim(&owner, Some("call-1"), &value).unwrap(),
            ClaimOutcome::Held(_)
        ));
    }

    #[test]
    fn a_stale_claim_that_started_nothing_is_reclaimed() {
        let store = DispatchReceipts::new();
        let owner = owner("root");
        let value = payload("goal");
        let held = match store.claim(&owner, Some("call-1"), &value).unwrap() {
            ClaimOutcome::Held(admission) => admission,
            other => panic!("expected a held claim, got {other:?}"),
        };
        // A live guard is authoritative: its claim cannot be reclaimed even
        // though the durable record is still unsettled.
        assert!(!store.reclaim_stale_claim(&owner, "call-1").unwrap());
        drop(held);
        assert!(store.reclaim_stale_claim(&owner, "call-1").unwrap());
        assert!(!store.reclaim_stale_claim(&owner, "call-1").unwrap());

        let held = match store.claim(&owner, Some("call-1"), &value).unwrap() {
            ClaimOutcome::Held(admission) => admission,
            other => panic!("expected a reclaimed claim, got {other:?}"),
        };
        held.settle(receipt("child-1", "done")).unwrap();
        assert!(!store.reclaim_stale_claim(&owner, "call-1").unwrap());
        assert!(
            !store
                .reclaim_stale_claim(&self::owner("another"), "call-1")
                .unwrap()
        );
    }

    #[test]
    fn an_active_admission_cannot_be_reclaimed_while_its_guard_lives() {
        let home = tempdir().unwrap();
        let store = DispatchReceipts::with_home(home.path());
        let owner = owner("root");
        let held = match store
            .claim(&owner, Some("call-live"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Held(admission) => admission,
            other => panic!("expected a held claim, got {other:?}"),
        };
        assert!(!store.reclaim_stale_claim(&owner, "call-live").unwrap());
        assert!(record_path(home.path(), &receipt_key(&owner, "call-live")).exists());
        drop(held);
        assert!(store.reclaim_stale_claim(&owner, "call-live").unwrap());
        assert!(!record_path(home.path(), &receipt_key(&owner, "call-live")).exists());
    }

    #[test]
    fn an_expired_admitting_claim_survives_memory_and_disk_pruning() {
        let home = tempdir().unwrap();
        let store = DispatchReceipts::with_home(home.path());
        let owner = owner("root");
        let held = match store
            .claim(&owner, Some("call-pending"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Held(admission) => admission,
            other => panic!("expected a held claim, got {other:?}"),
        };
        let path = record_path(home.path(), &receipt_key(&owner, "call-pending"));
        assert!(path.exists());
        assert_eq!(store.len(), 1);

        // `u64::MAX` puts every current timestamp before the retention cutoff.
        assert_eq!(store.prune(u64::MAX), 0);
        assert_eq!(store.len(), 1);
        assert!(path.exists());

        // The unconfirmed claim still refuses a resend instead of starting a
        // second child, and dropping its guard never makes it pruneable.
        match store
            .claim(&owner, Some("call-pending"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Refused(reason) => assert!(reason.contains("has not settled")),
            other => panic!("expected an in-flight refusal, got {other:?}"),
        }
        drop(held);
        assert_eq!(store.prune(u64::MAX), 0);
        assert_eq!(store.len(), 1);
        let decoded: StoredRecord =
            serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(decoded.state, ReceiptState::Admitting);
    }

    #[test]
    fn a_cached_admitting_record_refreshes_from_durable_storage() {
        let home = tempdir().unwrap();
        let first = DispatchReceipts::with_home(home.path());
        let second = DispatchReceipts::with_home(home.path());
        let owner = owner("root");
        let value = payload("goal");
        let admission = match first.claim(&owner, Some("call-shared"), &value).unwrap() {
            ClaimOutcome::Held(admission) => admission,
            other => panic!("expected a held claim, got {other:?}"),
        };
        match second.claim(&owner, Some("call-shared"), &value).unwrap() {
            ClaimOutcome::Refused(reason) => assert!(reason.contains("has not settled")),
            other => panic!("expected an in-flight refusal, got {other:?}"),
        }

        admission
            .settle(receipt("child-shared", "settled by its owner"))
            .unwrap();

        // The second store cached the unsettled record. It must re-read the
        // durable record before answering and now replay the settled receipt.
        match second.claim(&owner, Some("call-shared"), &value).unwrap() {
            ClaimOutcome::Replayed(replayed) => {
                assert!(replayed.replayed);
                assert_eq!(replayed.child_session_id, "child-shared");
                assert_eq!(replayed.summary, "settled by its owner");
            }
            other => panic!("expected a durable replay, got {other:?}"),
        }
    }

    #[test]
    fn a_stale_cache_cannot_unlink_a_record_settled_by_another_instance() {
        let home = tempdir().unwrap();
        let first = DispatchReceipts::with_home(home.path());
        let second = DispatchReceipts::with_home(home.path());
        let owner = owner("root");
        let value = payload("goal");
        let admission = match first.claim(&owner, Some("call-race"), &value).unwrap() {
            ClaimOutcome::Held(admission) => admission,
            other => panic!("expected a held claim, got {other:?}"),
        };
        // The second instance caches the durable unsettled record.
        match second.claim(&owner, Some("call-race"), &value).unwrap() {
            ClaimOutcome::Refused(reason) => assert!(reason.contains("has not settled")),
            other => panic!("expected an in-flight refusal, got {other:?}"),
        }

        // An empty child id keeps `delegation_id` unset, so the stale cached
        // view still looks reclaimable; only the re-read under the per-key lock
        // can see that the record settled.
        admission.settle(receipt("", "done")).unwrap();
        assert!(!second.reclaim_stale_claim(&owner, "call-race").unwrap());
        let path = record_path(home.path(), &receipt_key(&owner, "call-race"));
        let decoded: StoredRecord =
            serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(decoded.state, ReceiptState::Admitted);
    }

    #[test]
    fn a_late_delegation_note_never_resurrects_a_reclaimed_claim() {
        let home = tempdir().unwrap();
        let first = DispatchReceipts::with_home(home.path());
        let second = DispatchReceipts::with_home(home.path());
        let owner = owner("root");
        let mut held = match first
            .claim(&owner, Some("call-late"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Held(admission) => admission,
            other => panic!("expected a held claim, got {other:?}"),
        };
        // The live guard is visible to every store in this process, so a second
        // instance must not reclaim the record out from under it.
        assert!(!second.reclaim_stale_claim(&owner, "call-late").unwrap());

        // Even if the durable record disappears through an unrelated failure, a
        // late delegation note cannot recreate it.
        let path = record_path(home.path(), &receipt_key(&owner, "call-late"));
        fs::remove_file(&path).unwrap();
        let error = held.note_delegation("delegation-late").unwrap_err();
        assert!(error.to_string().contains("disappeared"), "{error}");
        assert!(!path.exists());

        // Once the guard is gone, a fresh claim can proceed because the durable
        // record is authoritatively absent.
        drop(held);
        assert!(!second.reclaim_stale_claim(&owner, "call-late").unwrap());
        match first
            .claim(&owner, Some("call-late"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Held(_) => {}
            other => panic!("expected a fresh claim, got {other:?}"),
        }
    }

    #[test]
    fn a_claim_that_recorded_a_delegation_is_never_reclaimed() {
        let store = DispatchReceipts::new();
        let owner = owner("root");
        let mut held = match store
            .claim(&owner, Some("call-1"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Held(admission) => admission,
            other => panic!("expected a held claim, got {other:?}"),
        };
        held.note_delegation("delegation-1").unwrap();
        assert_eq!(held.delegation_id(), Some("delegation-1"));
        assert!(!store.reclaim_stale_claim(&owner, "call-1").unwrap());
    }

    #[test]
    fn durable_records_store_digests_only_and_replay_across_instances() {
        let home = tempdir().unwrap();
        let store = DispatchReceipts::with_home(home.path());
        let owner = owner("root");
        let value = json!({"prompt": "super-secret-value", "role": "review"});
        let summary = "s".repeat(MAX_RECEIPT_SUMMARY_CHARS * 2);
        match store.claim(&owner, Some("call-1"), &value).unwrap() {
            ClaimOutcome::Held(admission) => {
                admission.settle(receipt("child-1", &summary)).unwrap();
            }
            other => panic!("expected a held claim, got {other:?}"),
        }

        let key = receipt_key(&owner, "call-1");
        let path = record_path(home.path(), &key);
        let stored = fs::read_to_string(&path).unwrap();
        assert!(!stored.contains("super-secret-value"));
        assert!(stored.contains("admitted"));
        assert!(stored.contains("child-1"));
        assert!(u64::try_from(stored.len()).unwrap() <= MAX_RECEIPT_FILE_BYTES);
        let decoded: StoredRecord = serde_json::from_str(&stored).unwrap();
        assert_eq!(
            decoded.receipt.unwrap().summary.chars().count(),
            MAX_RECEIPT_SUMMARY_CHARS
        );

        drop(store);
        let reopened = DispatchReceipts::with_home(home.path());
        match reopened.claim(&owner, Some("call-1"), &value).unwrap() {
            ClaimOutcome::Replayed(replayed) => {
                assert!(replayed.replayed);
                assert_eq!(replayed.child_session_id, "child-1");
            }
            other => panic!("expected a replay after restart, got {other:?}"),
        }
    }

    #[test]
    fn prune_drops_durable_records_past_retention() {
        let home = tempdir().unwrap();
        let store = DispatchReceipts::with_home(home.path());
        let owner = owner("root");
        match store
            .claim(&owner, Some("call-1"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Held(admission) => {
                admission.settle(receipt("child-1", "done")).unwrap();
            }
            other => panic!("expected a held claim, got {other:?}"),
        }
        assert_eq!(store.len(), 1);
        assert!(store.prune(u64::MAX) >= 1);
        assert!(store.is_empty());
        assert!(!record_path(home.path(), &receipt_key(&owner, "call-1")).exists());
        assert_eq!(store.prune(u64::MAX), 0);
    }

    #[test]
    fn held_request_ids_include_only_recorded_calls_of_the_named_function() {
        let home = tempdir().unwrap();
        let store = DispatchReceipts::with_home(home.path());
        let owner = owner("root");
        match store
            .claim(&owner, Some("call-1"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Held(admission) => {
                admission.settle(receipt("child-1", "done")).unwrap();
            }
            other => panic!("expected a held claim, got {other:?}"),
        }
        drop(store);

        let reopened = DispatchReceipts::with_home(home.path());
        let calls = vec![
            json!({"id": "call-1", "function": {"name": "dispatch_child"}}),
            json!({"id": "call-2", "function": {"name": "read_file"}}),
            json!({"id": "call-3", "function": {"name": "dispatch_child"}}),
            json!({"call_id": "call-1", "name": "dispatch_child"}),
        ];
        let held = reopened.held_request_ids(&owner, &calls, "dispatch_child");
        let expected: BTreeSet<String> = ["call-1".to_owned()].into_iter().collect();
        assert_eq!(held, expected);
        assert_eq!(
            reopened
                .held_request_ids(&self::owner("another"), &calls, "dispatch_child")
                .len(),
            0
        );
        assert_eq!(
            reopened.held_request_ids(&owner, &calls, "read_file").len(),
            0
        );
    }

    #[test]
    fn uncertainty_is_fenced_and_an_identical_repeat_is_blocked() {
        let mut fence = EffectFence::new();
        let history = [assistant_write("call-1", "notes.txt")];
        let verdict = prepare_auto_resume(
            &mut fence,
            AutoResumePolicy::FenceAndContinue,
            "child-1",
            "parent-1",
            "session-1",
            &history,
            |_tool, _arguments| FenceStatus::Unresolved,
        )
        .unwrap();

        assert!(verdict.resume);
        assert!(verdict.is_fenced());
        assert_eq!(verdict.fenced.len(), 1);
        assert_eq!(verdict.fenced[0].tool, "write_file");
        assert_eq!(verdict.fenced[0].status, "unresolved");
        assert!(verdict.fence_note.contains("write_file"));
        assert!(verdict.refusal.is_none());

        let receipt = fence
            .refusal(
                Some("session-1"),
                "write_file",
                &write_arguments("notes.txt"),
            )
            .unwrap()
            .expect("an identical repeat must be blocked");
        assert!(receipt.contains("blocked"));
        assert!(receipt.contains("write_file"));
        assert!(
            fence
                .refusal(
                    Some("session-1"),
                    "write_file",
                    &write_arguments("other.txt"),
                )
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn refusing_policy_blocks_the_automatic_resume() {
        let mut fence = EffectFence::new();
        let verdict = prepare_auto_resume(
            &mut fence,
            AutoResumePolicy::RefuseWhenFenced,
            "child-1",
            "parent-1",
            "session-1",
            &[assistant_write("call-1", "notes.txt")],
            |_tool, _arguments| FenceStatus::Unresolved,
        )
        .unwrap();

        assert!(!verdict.resume);
        assert!(verdict.is_fenced());
        assert_eq!(verdict.fence_note, "");
        let refusal = verdict.refusal.unwrap();
        assert!(refusal.contains("automatic resume refused"));
        assert!(refusal.len() <= MAX_RESUME_NOTE_BYTES);
    }

    #[test]
    fn an_absent_readback_allows_the_resume() {
        let mut fence = EffectFence::new();
        let verdict = prepare_auto_resume(
            &mut fence,
            AutoResumePolicy::RefuseWhenFenced,
            "child-1",
            "parent-1",
            "session-1",
            &[assistant_write("call-1", "notes.txt")],
            |_tool, _arguments| FenceStatus::Absent,
        )
        .unwrap();

        assert!(verdict.resume);
        assert!(!verdict.is_fenced());
        assert_eq!(verdict.fence_note, "");
        assert!(verdict.refusal.is_none());
        assert!(
            fence
                .refusal(
                    Some("session-1"),
                    "write_file",
                    &write_arguments("notes.txt"),
                )
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn an_owner_approval_lifts_the_fence_on_the_next_resume() {
        let mut fence = EffectFence::new();
        let history = [assistant_write("call-1", "notes.txt")];
        let first = prepare_auto_resume(
            &mut fence,
            AutoResumePolicy::FenceAndContinue,
            "child-1",
            "parent-1",
            "session-1",
            &history,
            |_tool, _arguments| FenceStatus::Unresolved,
        )
        .unwrap();
        let operation = first.fenced[0].operation.clone();
        assert!(fence.approve("child-1", "parent-1", &operation).unwrap());

        let second = prepare_auto_resume(
            &mut fence,
            AutoResumePolicy::RefuseWhenFenced,
            "child-1",
            "parent-1",
            "session-1",
            &history,
            |_tool, _arguments| FenceStatus::Unresolved,
        )
        .unwrap();
        assert!(second.resume);
        assert!(!second.is_fenced());
    }

    #[test]
    fn a_fence_survives_a_second_resume_instance() {
        let home = tempdir().unwrap();
        let history = [assistant_write("call-1", "notes.txt")];
        {
            let mut fence = EffectFence::with_home(home.path());
            let verdict = prepare_auto_resume(
                &mut fence,
                AutoResumePolicy::FenceAndContinue,
                "child-1",
                "parent-1",
                "session-1",
                &history,
                |_tool, _arguments| FenceStatus::Unresolved,
            )
            .unwrap();
            assert!(verdict.is_fenced());
        }

        // A fresh fence reads the durable record, so a second resume still
        // refuses the operation instead of trusting a clean in-memory state.
        let mut reopened = EffectFence::with_home(home.path());
        let verdict = prepare_auto_resume(
            &mut reopened,
            AutoResumePolicy::RefuseWhenFenced,
            "child-1",
            "parent-1",
            "session-1",
            &history,
            |_tool, _arguments| FenceStatus::Present,
        )
        .unwrap();
        assert!(!verdict.resume);
        assert!(verdict.is_fenced());
        assert!(
            reopened
                .refusal(
                    Some("session-1"),
                    "write_file",
                    &write_arguments("notes.txt"),
                )
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn a_sibling_unresolved_operation_merged_during_reconcile_refuses_resume() {
        let home = tempdir().unwrap();
        let history = [assistant_write("call-1", "notes.txt")];
        let sibling_history = [assistant_write("call-2", "other.txt")];
        let mut first = EffectFence::with_home(home.path());
        let initial = prepare_auto_resume(
            &mut first,
            AutoResumePolicy::FenceAndContinue,
            "child-1",
            "parent-1",
            "session-1",
            &history,
            |_tool, _arguments| FenceStatus::Absent,
        )
        .unwrap();
        assert!(initial.resume);
        assert!(!initial.is_fenced());

        // A second instance adds an unresolved operation to the same record
        // after the first one cached its own settled view.
        let mut sibling = EffectFence::with_home(home.path());
        let sibling_verdict = prepare_auto_resume(
            &mut sibling,
            AutoResumePolicy::FenceAndContinue,
            "child-1",
            "parent-1",
            "session-1",
            &sibling_history,
            |_tool, _arguments| FenceStatus::Unresolved,
        )
        .unwrap();
        assert!(sibling_verdict.is_fenced());

        // Reconcile merges the durable operation during its write. The refusal
        // policy must see that post-merge operation, not only the local one.
        let verdict = prepare_auto_resume(
            &mut first,
            AutoResumePolicy::RefuseWhenFenced,
            "child-1",
            "parent-1",
            "session-1",
            &history,
            |_tool, _arguments| FenceStatus::Absent,
        )
        .unwrap();
        assert!(!verdict.resume);
        assert!(verdict.is_fenced());
        assert!(
            verdict
                .fenced
                .iter()
                .any(|operation| operation.tool == "write_file" && operation.status == "unresolved"),
            "{:?}",
            verdict.fenced
        );
        assert!(verdict.refusal.is_some());
    }

    #[test]
    fn the_resume_receipt_is_deterministic_and_bounded() {
        let mut fence = EffectFence::new();
        let verdict = prepare_auto_resume(
            &mut fence,
            AutoResumePolicy::FenceAndContinue,
            "child-1",
            "parent-1",
            "session-1",
            &[assistant_write("call-1", "notes.txt")],
            |_tool, _arguments| FenceStatus::Unresolved,
        )
        .unwrap();

        let receipt = verdict.receipt();
        let first = serde_json::to_string(&receipt).unwrap();
        let second = serde_json::to_string(&receipt).unwrap();
        assert_eq!(first, second);
        assert!(first.contains("\"resume\":true"));
        assert!(first.contains("write_file"));
        assert!(first.len() <= MAX_RESUME_NOTE_BYTES * 4);

        let decoded: AutoResumeReceipt = serde_json::from_str(&first).unwrap();
        assert_eq!(decoded, receipt);
        assert!(decoded.refusal.is_none());
    }

    #[test]
    fn an_empty_history_resumes_without_a_fence() {
        let mut fence = EffectFence::new();
        let verdict = prepare_auto_resume(
            &mut fence,
            AutoResumePolicy::RefuseWhenFenced,
            "child-1",
            "parent-1",
            "session-1",
            &[],
            |_tool, _arguments| FenceStatus::Unresolved,
        )
        .unwrap();
        assert!(verdict.resume);
        assert_eq!(verdict.fence_note, fence_note(&[]));
        assert_eq!(verdict.fence_note, "");
    }

    #[test]
    fn long_owners_sharing_a_prefix_keep_separate_receipts() {
        const LONG_OWNER_BYTES: usize = 512;
        let home = tempdir().unwrap();
        let store = DispatchReceipts::with_home(home.path());
        let prefix = "p".repeat(LONG_OWNER_BYTES);
        let first = owner(&format!("{prefix}-first"));
        let second = owner(&format!("{prefix}-second"));
        assert_eq!(first.as_str().len(), LONG_OWNER_BYTES + 6);
        assert_ne!(first.as_str(), second.as_str());
        assert_ne!(
            receipt_key(&first, "call-1"),
            receipt_key(&second, "call-1")
        );

        for (current, child) in [(&first, "child-first"), (&second, "child-second")] {
            match store
                .claim(current, Some("call-1"), &payload("goal"))
                .unwrap()
            {
                ClaimOutcome::Held(admission) => {
                    admission.settle(receipt(child, "done")).unwrap();
                }
                other => panic!("expected a held claim, got {other:?}"),
            }
        }
        for (current, child) in [(&first, "child-first"), (&second, "child-second")] {
            match store
                .claim(current, Some("call-1"), &payload("goal"))
                .unwrap()
            {
                ClaimOutcome::Replayed(replayed) => {
                    assert_eq!(replayed.child_session_id, child);
                }
                other => panic!("expected its own replay, got {other:?}"),
            }
        }
        assert_eq!(json_record_count(&receipts_dir(home.path())), 2);

        drop(store);
        let reopened = DispatchReceipts::with_home(home.path());
        for (current, child) in [(&first, "child-first"), (&second, "child-second")] {
            match reopened
                .claim(current, Some("call-1"), &payload("goal"))
                .unwrap()
            {
                ClaimOutcome::Replayed(replayed) => {
                    assert_eq!(replayed.child_session_id, child);
                }
                other => panic!("expected a durable replay, got {other:?}"),
            }
        }
    }

    #[test]
    fn receipt_memory_is_bounded_and_refuses_when_every_claim_is_unsettled() {
        let store = DispatchReceipts::new();
        let root = owner("root");
        let mut held = Vec::new();
        for index in 0..MAX_IN_MEMORY_RECEIPTS {
            let request_id = format!("call-{index}");
            match store
                .claim(&root, Some(&request_id), &payload("goal"))
                .unwrap()
            {
                ClaimOutcome::Held(admission) => held.push(admission),
                other => panic!("expected a held claim, got {other:?}"),
            }
        }
        assert_eq!(store.len(), MAX_IN_MEMORY_RECEIPTS);

        match store
            .claim(&root, Some("call-overflow"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Refused(reason) => assert!(reason.contains("full")),
            other => panic!("expected a capacity refusal, got {other:?}"),
        }

        let released = held.pop().unwrap();
        released.release().unwrap();
        assert_eq!(store.len(), MAX_IN_MEMORY_RECEIPTS - 1);
        assert!(matches!(
            store
                .claim(&root, Some("call-overflow"), &payload("goal"))
                .unwrap(),
            ClaimOutcome::Held(_)
        ));
    }

    #[test]
    fn durable_receipt_capacity_evicts_only_settled_records() {
        let home = tempdir().unwrap();
        let directory = receipts_dir(home.path());
        hermes_core::ensure_private_dir(&directory).unwrap();
        for index in 0..3_u64 {
            let mut record = StoredRecord::admitting(&owner("root"), "digest");
            record.state = ReceiptState::Admitted;
            record.at = index;
            record.receipt = Some(receipt(&format!("child-{index}"), "done"));
            assert!(
                create_record(home.path(), &format!("settled{index}"), &record).unwrap(),
                "each settled record is created"
            );
        }
        assert_eq!(json_record_count(&directory), 3);

        enforce_durable_capacity(&directory, 2).unwrap();
        assert_eq!(json_record_count(&directory), 1);
        assert!(!record_path(home.path(), "settled0").exists());
        assert!(!record_path(home.path(), "settled1").exists());
        assert!(record_path(home.path(), "settled2").exists());

        let pending_home = tempdir().unwrap();
        let pending_directory = receipts_dir(pending_home.path());
        hermes_core::ensure_private_dir(&pending_directory).unwrap();
        for index in 0..2_u64 {
            let mut record = StoredRecord::admitting(&owner("root"), "digest");
            record.at = index;
            assert!(
                create_record(pending_home.path(), &format!("pending{index}"), &record).unwrap()
            );
        }
        assert!(enforce_durable_capacity(&pending_directory, 2).is_err());
        assert_eq!(json_record_count(&pending_directory), 2);
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_at_a_receipt_path_is_refused_without_reading_its_target() {
        use std::os::unix::fs::symlink;

        let home = tempdir().unwrap();
        let directory = receipts_dir(home.path());
        hermes_core::ensure_private_dir(&directory).unwrap();
        let victim = home.path().join("victim.txt");
        fs::write(&victim, b"original contents").unwrap();

        let root = owner("root");
        let key = receipt_key(&root, "call-1");
        symlink(&victim, record_path(home.path(), &key)).unwrap();

        let store = DispatchReceipts::with_home(home.path());
        assert!(
            store
                .claim(&root, Some("call-1"), &payload("goal"))
                .is_err()
        );
        assert_eq!(fs::read(&victim).unwrap(), b"original contents");

        let record = StoredRecord::admitting(&root, "digest");
        assert!(!create_record(home.path(), &key, &record).unwrap_or(false));
        assert_eq!(fs::read(&victim).unwrap(), b"original contents");
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_at_a_staged_receipt_path_is_refused_without_clobbering_it() {
        use std::os::unix::fs::symlink;

        let home = tempdir().unwrap();
        let directory = receipts_dir(home.path());
        hermes_core::ensure_private_dir(&directory).unwrap();
        let victim = home.path().join("staged-victim.txt");
        fs::write(&victim, b"original contents").unwrap();

        let staged = unique_temporary_path(&directory, "key");
        symlink(&victim, &staged).unwrap();
        assert!(open_new_private_file(&staged).is_err());
        assert_eq!(fs::read(&victim).unwrap(), b"original contents");
    }

    #[test]
    fn a_deeply_nested_payload_is_refused_before_serialization() {
        let mut nested = json!(null);
        for _ in 0..(MAX_RECEIPT_PAYLOAD_DEPTH - 1) {
            nested = json!([nested]);
        }
        assert!(payload_digest(&nested).is_ok());

        let too_deep = json!([nested]);
        let message = payload_digest(&too_deep).unwrap_err().to_string();
        assert!(message.contains("nests deeper"), "{message}");
    }

    #[test]
    fn a_receipt_redacts_a_scoped_secret_before_storage() {
        let mut scope = SecretScope::in_memory();
        let secret = "dispatch-receipt-scoped-secret-13579";
        scope.set("RECEIPT_SECRET", secret).unwrap();

        let value = DispatchReceipt::redacted(
            "child-1",
            true,
            &format!("the child reported token={secret}"),
            Some(&scope),
        );
        assert!(!value.summary.contains(secret), "{}", value.summary);
        assert!(value.summary.contains("[REDACTED]"), "{}", value.summary);
    }

    #[test]
    fn receipt_keys_length_prefix_distinct_tuple_components() {
        let mut left = Vec::new();
        append_length_prefixed(&mut left, b"A\0B");
        append_length_prefixed(&mut left, b"C");
        let mut right = Vec::new();
        append_length_prefixed(&mut right, b"A");
        append_length_prefixed(&mut right, b"B\0C");
        assert_ne!(left, right);
        assert_ne!(
            receipt_key(&owner("A\0B"), "C"),
            receipt_key(&owner("A"), "B\0C")
        );
    }

    #[test]
    fn owner_identity_is_a_sha256_digest_for_every_owner_length() {
        let long = "p".repeat(1_024);
        for value in ["root".to_owned(), "secret-owner".to_owned(), long] {
            let identity = owner_identity(&value);
            assert_eq!(
                identity,
                format!(
                    "{OWNER_DIGEST_PREFIX}{}",
                    Redactor::sha256_hex(value.as_bytes())
                )
            );
            assert_eq!(identity.len(), OWNER_DIGEST_PREFIX.len() + 64);
            assert!(!identity.contains(value.as_str()));
        }
    }

    #[test]
    fn corrupt_record_is_quarantined_and_the_key_becomes_claimable() {
        let home = tempdir().unwrap();
        let store = DispatchReceipts::with_home(home.path());
        let owner = owner("root");
        let value = payload("goal");
        match store.claim(&owner, Some("call-corrupt"), &value).unwrap() {
            ClaimOutcome::Held(admission) => {
                admission.settle(receipt("child-old", "done")).unwrap();
            }
            other => panic!("expected a held claim, got {other:?}"),
        }
        let path = record_path(home.path(), &receipt_key(&owner, "call-corrupt"));
        fs::write(&path, b"{truncated").unwrap();
        age_file(&path, CLAIM_STALE_AFTER + Duration::from_secs(60));

        let reopened = DispatchReceipts::with_home(home.path());
        let admission = match reopened
            .claim(&owner, Some("call-corrupt"), &value)
            .unwrap()
        {
            ClaimOutcome::Held(admission) => admission,
            other => panic!("expected a reclaimed key, got {other:?}"),
        };
        let directory = receipts_dir(home.path());
        assert_eq!(json_record_count(&directory), 1);
        assert_eq!(quarantine_count(&directory), 1);
        admission.release().unwrap();
        assert!(!record_path(home.path(), &receipt_key(&owner, "call-corrupt")).exists());
    }

    #[test]
    fn a_live_guard_blocks_corrupt_record_quarantine() {
        let home = tempdir().unwrap();
        let first = DispatchReceipts::with_home(home.path());
        let second = DispatchReceipts::with_home(home.path());
        let owner = owner("root");
        let value = payload("goal");
        let held = match first
            .claim(&owner, Some("call-corrupt-live"), &value)
            .unwrap()
        {
            ClaimOutcome::Held(admission) => admission,
            other => panic!("expected a held claim, got {other:?}"),
        };
        let path = record_path(home.path(), &receipt_key(&owner, "call-corrupt-live"));
        fs::write(&path, b"{truncated").unwrap();

        match second
            .claim(&owner, Some("call-corrupt-live"), &value)
            .unwrap()
        {
            ClaimOutcome::Refused(reason) => assert!(reason.contains("still active"), "{reason}"),
            other => panic!("expected an active refusal, got {other:?}"),
        }
        assert!(path.exists(), "a live guard's corrupt record must stay put");
        assert!(
            !second
                .reclaim_stale_claim(&owner, "call-corrupt-live")
                .unwrap()
        );
        assert!(path.exists());

        drop(held);
        // Reclaiming a corrupt record means quarantining it, which requires both
        // that no guard is live and that the file is older than the stale window.
        assert!(
            !second
                .reclaim_stale_claim(&owner, "call-corrupt-live")
                .unwrap()
        );
        assert!(path.exists(), "a fresh corrupt record must stay put");
        age_file(&path, CLAIM_STALE_AFTER + Duration::from_secs(60));
        assert!(
            second
                .reclaim_stale_claim(&owner, "call-corrupt-live")
                .unwrap()
        );
        assert!(!path.exists());
        assert_eq!(quarantine_count(&receipts_dir(home.path())), 1);
    }

    #[test]
    fn a_missing_record_cannot_bypass_a_live_guard() {
        let home = tempdir().unwrap();
        let first = DispatchReceipts::with_home(home.path());
        let second = DispatchReceipts::with_home(home.path());
        let owner = owner("root");
        let value = payload("goal");
        let held = match first
            .claim(&owner, Some("call-missing-live"), &value)
            .unwrap()
        {
            ClaimOutcome::Held(admission) => admission,
            other => panic!("expected a held claim, got {other:?}"),
        };
        let path = record_path(home.path(), &receipt_key(&owner, "call-missing-live"));
        fs::remove_file(&path).unwrap();

        match second
            .claim(&owner, Some("call-missing-live"), &value)
            .unwrap()
        {
            ClaimOutcome::Refused(reason) => assert!(reason.contains("still active"), "{reason}"),
            other => panic!("expected an active refusal, got {other:?}"),
        }
        assert!(!path.exists());

        drop(held);
        match second
            .claim(&owner, Some("call-missing-live"), &value)
            .unwrap()
        {
            ClaimOutcome::Held(admission) => admission.release().unwrap(),
            other => panic!("expected a fresh claim once the guard is gone, got {other:?}"),
        }
    }

    #[test]
    fn prune_cleans_lock_files_without_starving_the_receipt_scan() {
        let home = tempdir().unwrap();
        let directory = receipts_dir(home.path());
        hermes_core::ensure_private_dir(&directory).unwrap();
        let mut record = StoredRecord::admitting(&owner("root"), "digest");
        record.state = ReceiptState::Admitted;
        record.at = 0;
        record.receipt = Some(receipt("child-old", "done"));
        assert!(create_record(home.path(), "settled", &record).unwrap());

        // More leaked lock files than one bounded receipt scan may inspect.
        for index in 0..=MAX_DISPATCH_RECEIPT_FILES {
            fs::write(directory.join(format!(".lock-{index}.reclaim.lock")), b"").unwrap();
        }
        let held_lock_path = directory.join(".held.reclaim.lock");
        let held_lock = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&held_lock_path)
            .unwrap();
        held_lock.lock().unwrap();

        // Only the one `.json` entry is a receipt; lock files never consume the
        // receipt budget.
        assert!(enforce_durable_capacity(&directory, 2).is_ok());
        let store = DispatchReceipts::with_home(home.path());
        assert!(store.prune(u64::MAX) >= 1);
        assert!(!record_path(home.path(), "settled").exists());
        assert!(
            held_lock_path.exists(),
            "prune must not remove a lock another writer still holds"
        );
        held_lock.unlock().unwrap();
    }

    #[test]
    fn reclaim_requires_a_dead_pid_or_a_stale_unknown_pid() {
        let now = epoch_secs_now();
        let identity = owner_identity("root");
        let mut record = StoredRecord::admitting(&owner("root"), "digest");
        assert!(is_reclaimable(&record, &identity, false, now));
        assert!(!is_reclaimable(&record, &identity, true, now));

        record.pid = 0;
        record.at = now;
        assert!(!is_reclaimable(&record, &identity, false, now));
        record.at = now.saturating_sub(CLAIM_STALE_AFTER.as_secs().saturating_add(1));
        assert!(is_reclaimable(&record, &identity, false, now));
        record.at = 0;
        assert!(!is_reclaimable(&record, &identity, true, now));

        #[cfg(target_os = "linux")]
        {
            if std::process::id() != 1 && std::path::Path::new("/proc/1").exists() {
                let mut live = StoredRecord::admitting(&owner("root"), "digest");
                live.pid = 1;
                live.at = 0;
                assert!(!is_reclaimable(&live, &identity, false, now));
            }
            let mut dead = StoredRecord::admitting(&owner("root"), "digest");
            dead.pid = u32::MAX;
            dead.at = now;
            assert!(is_reclaimable(&dead, &identity, false, now));
        }
    }

    #[test]
    fn settlement_refuses_to_overwrite_a_foreign_claim_token() {
        let home = tempdir().unwrap();
        let store = DispatchReceipts::with_home(home.path());
        let owner = owner("root");
        let held = match store
            .claim(&owner, Some("call-settle"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Held(admission) => admission,
            other => panic!("expected a held claim, got {other:?}"),
        };
        let path = record_path(home.path(), &receipt_key(&owner, "call-settle"));
        let mut record: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        record["claim_token"] = Value::String("foreign-token".to_owned());
        fs::write(&path, serde_json::to_vec(&record).unwrap()).unwrap();

        let error = held.settle(receipt("child-1", "done")).unwrap_err();
        assert!(error.to_string().contains("changed"), "{error}");
        let stored = fs::read_to_string(&path).unwrap();
        assert!(stored.contains("foreign-token"));
        assert!(stored.contains("admitting"));
    }

    #[test]
    fn release_refuses_to_remove_a_foreign_claim_token() {
        let home = tempdir().unwrap();
        let store = DispatchReceipts::with_home(home.path());
        let owner = owner("root");
        let held = match store
            .claim(&owner, Some("call-release"), &payload("goal"))
            .unwrap()
        {
            ClaimOutcome::Held(admission) => admission,
            other => panic!("expected a held claim, got {other:?}"),
        };
        let path = record_path(home.path(), &receipt_key(&owner, "call-release"));
        let mut record: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        record["claim_token"] = Value::String("foreign-token".to_owned());
        fs::write(&path, serde_json::to_vec(&record).unwrap()).unwrap();

        let error = held.release().unwrap_err();
        assert!(error.to_string().contains("changed"), "{error}");
        assert!(path.exists());
    }

    #[test]
    fn legacy_receipt_key_matches_the_head_derivation() {
        let root_owner = owner("root");
        let mut canonical = String::from("owner:v1:root");
        canonical.push('\u{0}');
        canonical.push_str("call-legacy");
        let expected: String = Redactor::sha256_hex(canonical.as_bytes())
            .chars()
            .take(RECEIPT_KEY_BYTES)
            .collect();
        assert_eq!(legacy_receipt_key(&root_owner, "call-legacy"), expected);
        assert_ne!(
            legacy_receipt_key(&root_owner, "call-legacy"),
            receipt_key(&root_owner, "call-legacy")
        );

        // A long owner was hashed even by the HEAD-era derivation.
        let long = "p".repeat(LEGACY_MAX_LITERAL_OWNER_BYTES + 1);
        let mut canonical = owner_identity(&long);
        canonical.push('\u{0}');
        canonical.push_str("call-long");
        let expected: String = Redactor::sha256_hex(canonical.as_bytes())
            .chars()
            .take(RECEIPT_KEY_BYTES)
            .collect();
        assert_eq!(
            legacy_receipt_key(&owner(&long), "call-long"),
            expected,
            "a long HEAD-era owner must hash exactly like it used to"
        );
    }

    #[test]
    fn lexical_home_normalization_strips_dot_and_parent_components() {
        let home = Path::new("/profiles/agent/.local");
        assert_eq!(
            lexical_normalize_path(&home.join(".")),
            lexical_normalize_path(home)
        );
        assert_eq!(
            lexical_normalize_path(&home.join("delegation").join("..")),
            lexical_normalize_path(home)
        );
        assert_eq!(lexical_normalize_path(Path::new("/")), PathBuf::from("/"));
        assert_eq!(
            lexical_normalize_path(Path::new("relative/./nested/")),
            PathBuf::from("relative/nested")
        );
    }

    #[test]
    fn two_stores_built_from_aliases_share_one_normalized_home() {
        let home = tempdir().unwrap();
        let first = DispatchReceipts::with_home(home.path());
        let second = DispatchReceipts::with_home(home.path().join("."));
        assert_eq!(first.home(), second.home());
    }
}
