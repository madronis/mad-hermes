//! OAuth provider authentication health for watched provider grants.
//!
//! The module mirrors the upstream health contract for OpenAI Codex,
//! Anthropic, and Nous Portal: normalized wire snapshots, a pure state-machine
//! evaluator built on injected inspection/refresh/probe operations, and a
//! revision-guarded store that serializes manual refreshes per
//! `(home, provider)` slot. No network I/O is performed here; callers provide
//! an [`OAuthHealthBackend`] and deterministic timestamps.
#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

use hermes_security::Redactor;
use serde::{Deserialize, Serialize};
use zeroize::Zeroizing;

/// Providers whose OAuth grant health is tracked by the status surface.
pub const WATCHED_OAUTH_PROVIDERS: &[&str] = &["openai-codex", "anthropic", "nous"];

/// Maximum number of Unicode scalar values retained in a health detail.
pub const MAX_DETAIL_CHARS: usize = 240;

/// Maximum number of `(home, provider)` slots retained by a store.
///
/// The cap keeps arbitrary caller-supplied home keys from growing the cache
/// without bound. When the cap is reached, the oldest idle slot is evicted;
/// if every slot is currently locked by an in-flight refresh the insert fails
/// closed instead of dropping a slot in use.
pub const MAX_HEALTH_SLOTS: usize = 256;

/// Coarse health of one watched OAuth provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthHealthStatus {
    /// The local grant is usable and no rejection is active.
    Healthy,
    /// The local grant is expired, rejected, or could not be verified.
    Stale,
    /// No local sign-in is configured for the provider.
    Absent,
}

/// Why a provider's OAuth grant is stale.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StaleReason {
    /// A refresh attempt was terminally rejected by the provider.
    RefreshRejected,
    /// The grant expired and no refresh produced a usable token.
    ExpiredNoRefresh,
    /// The provider actively rejected the token with an authentication error.
    #[serde(rename = "api_rejected_401")]
    ApiRejected401,
    /// A forced refresh completed without returning a usable token.
    MissingTokens,
    /// Verification could not reach the provider, so the grant is inconclusive.
    ProbeUnreachable,
}

impl StaleReason {
    /// Return the stable snake-case wire value for this reason.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RefreshRejected => "refresh_rejected",
            Self::ExpiredNoRefresh => "expired_no_refresh",
            Self::ApiRejected401 => "api_rejected_401", // gitleaks:allow
            Self::MissingTokens => "missing_tokens",
            Self::ProbeUnreachable => "probe_unreachable",
        }
    }
}

/// Outcome of an active token probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProbeOutcome {
    /// The provider accepted the token.
    Accepted,
    /// The provider rejected the token and supplied a sanitized explanation.
    Rejected(String),
    /// The probe was inconclusive and supplied a sanitized explanation.
    Unknown(String),
}

/// Local grant state observed before a health transition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LocalGrantState {
    /// No local grant exists.
    Absent,
    /// A usable local token exists without refreshing.
    Healthy,
    /// A local token exists but needs a refresh before use.
    NeedsRefresh,
    /// The local grant requires a new sign-in and cannot be refreshed.
    Terminal(String),
}

/// Error returned by backend inspection or refresh operations.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AuthEvalError {
    /// The failure is terminal for the local grant and needs a new sign-in.
    #[error("{0}")]
    Terminal(String),
    /// The failure is transient and may clear on a later attempt.
    #[error("{0}")]
    Transient(String),
}

impl AuthEvalError {
    /// Return whether this failure requires a new sign-in.
    #[must_use]
    pub const fn is_terminal(&self) -> bool {
        matches!(self, Self::Terminal(_))
    }

    /// Return whether this failure may clear on a later attempt.
    #[must_use]
    pub const fn is_transient(&self) -> bool {
        matches!(self, Self::Transient(_))
    }

    /// Return the sanitized failure message.
    #[must_use]
    pub fn message(&self) -> &str {
        match self {
            Self::Terminal(message) | Self::Transient(message) => message,
        }
    }
}

/// A usable credential returned by a successful refresh.
#[derive(Clone, PartialEq, Eq)]
pub struct RefreshedCredential {
    /// Bearer access token; zeroized on drop and never included in debug output.
    access_token: Zeroizing<String>,
    /// Optional provider base URL associated with the token.
    pub base_url: Option<String>,
}

impl RefreshedCredential {
    /// Create a credential with no base URL.
    #[must_use]
    pub fn new(access_token: impl Into<String>) -> Self {
        Self {
            access_token: Zeroizing::new(access_token.into()),
            base_url: None,
        }
    }

    /// Create a credential from a token and optional base URL.
    #[must_use]
    pub fn from_parts(access_token: impl Into<String>, base_url: Option<String>) -> Self {
        let base_url = base_url
            .map(|url| url.trim().to_owned())
            .filter(|url| !url.is_empty());
        Self {
            access_token: Zeroizing::new(access_token.into()),
            base_url,
        }
    }

    /// Attach a provider base URL, dropping an empty value.
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        let base_url = base_url.into();
        let trimmed = base_url.trim();
        self.base_url = (!trimmed.is_empty()).then(|| trimmed.to_owned());
        self
    }

    /// Return the bearer access token.
    #[must_use]
    pub fn access_token(&self) -> &str {
        self.access_token.as_str()
    }

    /// Return the bearer access token.
    #[must_use]
    pub fn token(&self) -> &str {
        self.access_token.as_str()
    }

    /// Return the optional provider base URL.
    #[must_use]
    pub fn base_url(&self) -> Option<&str> {
        self.base_url.as_deref()
    }

    /// Trim the token and base URL, returning `None` when the token is empty.
    fn into_usable(self) -> Option<Self> {
        let Self {
            access_token,
            base_url,
        } = self;
        let access_token = access_token.trim();
        if access_token.is_empty() {
            return None;
        }
        let base_url = base_url
            .map(|url| url.trim().to_owned())
            .filter(|url| !url.is_empty());
        Some(Self {
            access_token: Zeroizing::new(access_token.to_owned()),
            base_url,
        })
    }
}

impl fmt::Debug for RefreshedCredential {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let token = self.access_token.trim();
        let base_url = self.base_url.as_deref().map(|url| {
            let without_token = if token.is_empty() {
                url.to_owned()
            } else {
                url.replace(token, "[REDACTED]")
            };
            Redactor::redact_text(&without_token, None)
        });
        formatter
            .debug_struct("RefreshedCredential")
            .field("access_token", &"[REDACTED]")
            .field("base_url", &base_url)
            .finish()
    }
}

/// Wire-compatible snapshot of one watched provider's OAuth health.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProviderAuthHealth {
    /// Normalized provider slug.
    pub provider: String,
    /// Human-friendly provider label.
    pub provider_label: String,
    /// Coarse health status.
    pub status: AuthHealthStatus,
    /// Exact CLI command that re-authenticates this provider.
    pub cli_command: String,
    /// Unix timestamp in seconds when the snapshot was evaluated.
    pub checked_at: f64,
    /// Reason attached to a stale snapshot.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<StaleReason>,
    /// Sanitized, whitespace-collapsed explanation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// Named profile, with the default profile represented as `None`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
}

impl ProviderAuthHealth {
    /// Build a normalized health snapshot.
    ///
    /// The provider slug is trimmed and ASCII-lowercased. Detail text is
    /// whitespace-collapsed, secret-redacted, omitted when empty, and truncated
    /// to [`MAX_DETAIL_CHARS`] Unicode scalar values with a trailing ellipsis.
    /// The `default` profile is normalized to `None`.
    #[must_use]
    pub fn new(
        provider: impl AsRef<str>,
        status: AuthHealthStatus,
        reason: Option<StaleReason>,
        detail: impl AsRef<str>,
        profile: Option<&str>,
        checked_at: f64,
    ) -> Self {
        let provider = normalize_provider(provider.as_ref());
        let provider_label = provider_label_for(&provider);
        let cli_command = if is_safe_provider_slug(&provider) {
            format!("hermes login --provider {provider}")
        } else {
            "hermes login".to_owned()
        };
        let detail = normalize_detail(detail.as_ref());
        let profile = normalize_profile(profile);
        Self {
            provider,
            provider_label,
            status,
            cli_command,
            checked_at,
            reason,
            detail,
            profile,
        }
    }
}

/// Result of one revision-guarded store commit.
#[derive(Debug, Clone, PartialEq)]
pub struct AuthHealthCommit {
    /// Effective health after the attempt.
    ///
    /// When a commit is rejected or deduplicated, this is the health already
    /// committed to the slot (or the proposed health when the slot was empty).
    pub health: ProviderAuthHealth,
    /// Newly committed health only when status, reason, or detail changed.
    pub transition: Option<ProviderAuthHealth>,
    /// Whether the proposed health was written to the slot.
    pub committed: bool,
}

impl AuthHealthCommit {
    fn rejected(committed: Option<ProviderAuthHealth>, proposed: ProviderAuthHealth) -> Self {
        Self {
            health: committed.unwrap_or(proposed),
            transition: None,
            committed: false,
        }
    }

    /// Return the effective committed health.
    #[must_use]
    pub fn health(&self) -> &ProviderAuthHealth {
        &self.health
    }

    /// Return the transition delta, when one was emitted.
    #[must_use]
    pub fn transition(&self) -> Option<&ProviderAuthHealth> {
        self.transition.as_ref()
    }
}

/// Injected local-grant operations used by the health evaluator.
///
/// Implementations may perform I/O, but unit tests should provide deterministic
/// fakes so no network or filesystem access is required.
pub trait OAuthHealthBackend {
    /// Inspect the local grant without refreshing it.
    fn inspect(&self, provider: &str) -> Result<LocalGrantState, AuthEvalError>;

    /// Refresh the local grant, optionally forcing a refresh even when the
    /// cached token still appears valid.
    fn refresh(
        &self,
        provider: &str,
        force: bool,
    ) -> Result<Option<RefreshedCredential>, AuthEvalError>;

    /// Actively verify a refreshed credential with the provider.
    ///
    /// Backends without an active probe return [`ProbeOutcome::Unknown`].
    fn probe(&self, _provider: &str, _credential: &RefreshedCredential) -> ProbeOutcome {
        ProbeOutcome::Unknown("active credential probe is not implemented".to_owned())
    }
}

/// Evaluate background health with optional refresh.
///
/// Transient inspection failures are suppressed as healthy unless
/// `raise_on_transient` is set. Transient refresh failures are likewise raised
/// only when requested.
pub fn evaluate_provider_auth_health<B: OAuthHealthBackend + ?Sized>(
    backend: &B,
    provider: &str,
    attempt_refresh: bool,
    profile: Option<&str>,
    raise_on_transient: bool,
    now_secs: f64,
) -> Result<ProviderAuthHealth, AuthEvalError> {
    let provider = normalize_provider(provider);
    let make = |status: AuthHealthStatus,
                reason: Option<StaleReason>,
                detail: &str|
     -> ProviderAuthHealth {
        ProviderAuthHealth::new(provider.as_str(), status, reason, detail, profile, now_secs)
    };

    if !is_watched_provider(&provider) {
        return Ok(make(AuthHealthStatus::Absent, None, ""));
    }

    let grant = match backend.inspect(&provider) {
        Ok(grant) => grant,
        Err(AuthEvalError::Terminal(message)) => LocalGrantState::Terminal(message),
        Err(AuthEvalError::Transient(message)) => {
            return if raise_on_transient {
                Err(AuthEvalError::Transient(message))
            } else {
                Ok(make(AuthHealthStatus::Healthy, None, ""))
            };
        }
    };

    match grant {
        LocalGrantState::Absent => Ok(make(AuthHealthStatus::Absent, None, "")),
        LocalGrantState::Terminal(detail) => Ok(make(
            AuthHealthStatus::Stale,
            Some(StaleReason::RefreshRejected),
            &detail,
        )),
        LocalGrantState::Healthy => Ok(make(AuthHealthStatus::Healthy, None, "")),
        LocalGrantState::NeedsRefresh if !attempt_refresh => {
            Ok(make(AuthHealthStatus::Healthy, None, ""))
        }
        LocalGrantState::NeedsRefresh => match backend.refresh(&provider, false) {
            Ok(Some(credential)) if !credential.access_token().trim().is_empty() => {
                Ok(make(AuthHealthStatus::Healthy, None, ""))
            }
            Ok(None | Some(_)) => {
                let label = provider_label_for(&provider);
                Ok(make(
                    AuthHealthStatus::Stale,
                    Some(StaleReason::ExpiredNoRefresh),
                    &format!("{label} OAuth token could not be refreshed."),
                ))
            }
            Err(AuthEvalError::Terminal(message)) => Ok(make(
                AuthHealthStatus::Stale,
                Some(StaleReason::RefreshRejected),
                &message,
            )),
            Err(AuthEvalError::Transient(message)) => {
                if raise_on_transient {
                    Err(AuthEvalError::Transient(message))
                } else {
                    Ok(make(AuthHealthStatus::Healthy, None, ""))
                }
            }
        },
    }
}

/// Force a refresh, verify the refreshed token when supported, and return the
/// resulting health snapshot.
///
/// This path never raises transient failures; they become
/// [`StaleReason::ProbeUnreachable`] snapshots so the caller can retry.
pub fn verify_and_restore_provider_auth<B: OAuthHealthBackend + ?Sized>(
    backend: &B,
    provider: &str,
    profile: Option<&str>,
    now_secs: f64,
) -> ProviderAuthHealth {
    let provider = normalize_provider(provider);
    let make = |status: AuthHealthStatus,
                reason: Option<StaleReason>,
                detail: &str|
     -> ProviderAuthHealth {
        ProviderAuthHealth::new(provider.as_str(), status, reason, detail, profile, now_secs)
    };

    if !is_watched_provider(&provider) {
        return make(AuthHealthStatus::Absent, None, "");
    }

    match backend.inspect(&provider) {
        Ok(LocalGrantState::Absent) => return make(AuthHealthStatus::Absent, None, ""),
        Err(AuthEvalError::Transient(message)) => {
            return make(
                AuthHealthStatus::Stale,
                Some(StaleReason::ProbeUnreachable),
                &message,
            );
        }
        Ok(_) | Err(AuthEvalError::Terminal(_)) => {}
    }

    match backend.refresh(&provider, true) {
        Err(AuthEvalError::Terminal(message)) => make(
            AuthHealthStatus::Stale,
            Some(StaleReason::RefreshRejected),
            &message,
        ),
        Err(AuthEvalError::Transient(message)) => make(
            AuthHealthStatus::Stale,
            Some(StaleReason::ProbeUnreachable),
            &message,
        ),
        Ok(None) => make(
            AuthHealthStatus::Stale,
            Some(StaleReason::MissingTokens),
            &missing_tokens_detail(&provider),
        ),
        Ok(Some(credential)) => match credential.into_usable() {
            None => make(
                AuthHealthStatus::Stale,
                Some(StaleReason::MissingTokens),
                &missing_tokens_detail(&provider),
            ),
            Some(credential) => {
                if !supports_active_probe(&provider) {
                    return make(AuthHealthStatus::Healthy, None, "");
                }
                match backend.probe(&provider, &credential) {
                    ProbeOutcome::Accepted => make(AuthHealthStatus::Healthy, None, ""),
                    ProbeOutcome::Rejected(message) => make(
                        AuthHealthStatus::Stale,
                        Some(StaleReason::ApiRejected401),
                        &message,
                    ),
                    ProbeOutcome::Unknown(message) => make(
                        AuthHealthStatus::Stale,
                        Some(StaleReason::ProbeUnreachable),
                        &message,
                    ),
                }
            }
        },
    }
}

#[derive(Debug, Default)]
struct StoreInner {
    slots: HashMap<(String, String), HealthSlot>,
    tick: u64,
}

impl StoreInner {
    /// Ensure a slot exists for `key`, evicting the oldest idle slot when the
    /// cache is at capacity. Returns `false` when the cap is reached and every
    /// slot is currently locked, so the caller fails closed without inserting.
    fn ensure_slot(&mut self, key: &(String, String)) -> bool {
        self.tick = self.tick.saturating_add(1);
        let tick = self.tick;
        if let Some(slot) = self.slots.get_mut(key) {
            slot.last_used = tick;
            return true;
        }
        if self.slots.len() >= MAX_HEALTH_SLOTS {
            let evicted = self
                .slots
                .iter()
                .filter(|(_, slot)| {
                    Arc::strong_count(&slot.verify_lock) == 1 && slot.verify_lock.try_lock().is_ok()
                })
                .min_by_key(|(_, slot)| slot.last_used)
                .map(|(key, _)| key.clone());
            match evicted {
                Some(evicted) => {
                    self.slots.remove(&evicted);
                }
                None => return false,
            }
        }
        self.slots.insert(
            key.clone(),
            HealthSlot {
                last_used: tick,
                ..HealthSlot::default()
            },
        );
        true
    }
}

#[derive(Debug, Default)]
struct HealthSlot {
    health: Option<ProviderAuthHealth>,
    revision: u64,
    verified_revision: u64,
    active_rejection: bool,
    last_used: u64,
    verify_lock: Arc<Mutex<()>>,
}

/// Thread-safe health cache with per-`(home, provider)` refresh serialization.
///
/// Each slot tracks a monotonic revision and the revision that last completed a
/// verified manual refresh. A refresh captures the slot revision before probing
/// and commits only when that revision is still current, so a late probe result
/// cannot overwrite a newer live rejection or a newer successful sign-in.
#[derive(Debug, Default)]
pub struct ProviderAuthHealthStore {
    inner: Mutex<StoreInner>,
}

impl ProviderAuthHealthStore {
    /// Create an empty store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Return cached health for every watched provider, evaluating and caching
    /// providers that have no slot yet. Absent providers are omitted.
    #[must_use]
    pub fn snapshot_all<B: OAuthHealthBackend + ?Sized>(
        &self,
        backend: &B,
        home_key: &str,
        profile: Option<&str>,
        now_secs: f64,
    ) -> Vec<ProviderAuthHealth> {
        let mut snapshot = Vec::with_capacity(WATCHED_OAUTH_PROVIDERS.len());
        for provider in WATCHED_OAUTH_PROVIDERS {
            let key = (home_key.to_owned(), provider.to_string());
            let cached = {
                let state = lock_or_recover(&self.inner);
                state.slots.get(&key).and_then(|slot| slot.health.clone())
            };
            let health = if let Some(cached) = cached {
                cached
            } else {
                let Ok(evaluated) = evaluate_provider_auth_health(
                    backend, provider, false, profile, false, now_secs,
                ) else {
                    continue;
                };
                let stored = {
                    let mut state = lock_or_recover(&self.inner);
                    if state.ensure_slot(&key) {
                        state.slots.get_mut(&key).and_then(|slot| {
                            if slot.health.is_none() {
                                slot.health = Some(evaluated);
                            }
                            slot.health.clone()
                        })
                    } else {
                        None
                    }
                };
                let Some(stored) = stored else {
                    continue;
                };
                stored
            };
            if health.status != AuthHealthStatus::Absent {
                snapshot.push(health);
            }
        }
        snapshot
    }

    /// Record a causal live authentication rejection for one provider.
    ///
    /// Duplicate identical rejections advance the slot revision without
    /// emitting a transition, so an in-flight refresh with the old revision is
    /// still rejected.
    pub fn record_causal_failure(
        &self,
        home_key: &str,
        provider: &str,
        detail: &str,
        profile: Option<&str>,
        now_secs: f64,
    ) -> Option<ProviderAuthHealth> {
        let provider = normalize_provider(provider);
        let health = ProviderAuthHealth::new(
            provider.clone(),
            AuthHealthStatus::Stale,
            Some(StaleReason::ApiRejected401),
            detail,
            profile,
            now_secs,
        );
        self.commit_inner(home_key, &provider, None, health, false, false)
            .transition
    }

    /// Commit a background observation without claiming a verified refresh.
    ///
    /// An active live rejection is preserved against healthy or absent
    /// observations, matching the monitor's timer behavior.
    pub fn commit_observation(
        &self,
        home_key: &str,
        provider: &str,
        health: ProviderAuthHealth,
    ) -> AuthHealthCommit {
        self.commit_inner(home_key, provider, None, health, false, true)
    }

    /// Commit a manual refresh result only when `expected_revision` is current.
    ///
    /// A stale or out-of-order commit is rejected and the already committed
    /// health is returned instead of being overwritten.
    pub fn commit_if_current_revision(
        &self,
        home_key: &str,
        provider: &str,
        expected_revision: u64,
        health: ProviderAuthHealth,
    ) -> AuthHealthCommit {
        let force = health.status == AuthHealthStatus::Healthy;
        self.commit_inner(
            home_key,
            provider,
            Some(expected_revision),
            health,
            force,
            false,
        )
    }

    /// Serialize a manual refresh for `(home_key, provider)`, then commit the
    /// result against the revision captured before the probe.
    pub fn refresh_and_restore<B: OAuthHealthBackend + ?Sized>(
        &self,
        backend: &B,
        home_key: &str,
        provider: &str,
        profile: Option<&str>,
        now_secs: f64,
    ) -> AuthHealthCommit {
        let provider = normalize_provider(provider);
        if !is_watched_provider(&provider) {
            let health = ProviderAuthHealth::new(
                provider.as_str(),
                AuthHealthStatus::Absent,
                None,
                "",
                profile,
                now_secs,
            );
            return AuthHealthCommit::rejected(None, health);
        }
        let key = (home_key.to_owned(), provider.clone());
        let verify_lock = {
            let mut state = lock_or_recover(&self.inner);
            if !state.ensure_slot(&key) {
                return AuthHealthCommit::rejected(
                    None,
                    capacity_unavailable_health(&provider, now_secs),
                );
            }
            state
                .slots
                .get(&key)
                .map(|slot| Arc::clone(&slot.verify_lock))
        };
        let Some(verify_lock) = verify_lock else {
            return AuthHealthCommit::rejected(
                None,
                capacity_unavailable_health(&provider, now_secs),
            );
        };
        let _guard = lock_or_recover(&verify_lock);
        let expected_revision = self.revision(home_key, &provider);
        let health = verify_and_restore_provider_auth(backend, &provider, profile, now_secs);
        self.commit_if_current_revision(home_key, &provider, expected_revision, health)
    }

    /// Verify and restore a provider's grant, returning the effective committed
    /// health snapshot.
    pub fn report_provider_auth_restored<B: OAuthHealthBackend + ?Sized>(
        &self,
        backend: &B,
        home_key: &str,
        provider: &str,
        profile: Option<&str>,
        now_secs: f64,
    ) -> ProviderAuthHealth {
        self.refresh_and_restore(backend, home_key, provider, profile, now_secs)
            .health
    }

    /// Return the current committed health for one `(home, provider)` slot.
    #[must_use]
    pub fn current_health(&self, home_key: &str, provider: &str) -> Option<ProviderAuthHealth> {
        let key = (home_key.to_owned(), normalize_provider(provider));
        let state = lock_or_recover(&self.inner);
        state.slots.get(&key).and_then(|slot| slot.health.clone())
    }

    /// Return the monotonic revision for one `(home, provider)` slot.
    #[must_use]
    pub fn revision(&self, home_key: &str, provider: &str) -> u64 {
        let key = (home_key.to_owned(), normalize_provider(provider));
        let state = lock_or_recover(&self.inner);
        state.slots.get(&key).map_or(0, |slot| slot.revision)
    }

    /// Return the last verified manual-refresh revision for one slot.
    #[must_use]
    pub fn verified_revision(&self, home_key: &str, provider: &str) -> u64 {
        let key = (home_key.to_owned(), normalize_provider(provider));
        let state = lock_or_recover(&self.inner);
        state
            .slots
            .get(&key)
            .map_or(0, |slot| slot.verified_revision)
    }

    fn commit_inner(
        &self,
        home_key: &str,
        provider: &str,
        expected_revision: Option<u64>,
        health: ProviderAuthHealth,
        force: bool,
        preserve_active_rejection: bool,
    ) -> AuthHealthCommit {
        let provider = normalize_provider(provider);
        if !is_watched_provider(&provider) {
            return AuthHealthCommit::rejected(None, health);
        }
        let key = (home_key.to_owned(), provider);
        let new_is_rejection = is_live_401(&health);
        let mut state = lock_or_recover(&self.inner);
        if !state.ensure_slot(&key) {
            return AuthHealthCommit::rejected(None, health);
        }
        let Some(slot) = state.slots.get_mut(&key) else {
            return AuthHealthCommit::rejected(None, health);
        };
        let previous = slot.health.clone();
        let active_rejection = slot.active_rejection;

        if let Some(expected) = expected_revision
            && expected != slot.revision
        {
            return AuthHealthCommit::rejected(previous, health);
        }

        if preserve_active_rejection
            && has_active_rejection(active_rejection, previous.as_ref())
            && matches!(
                health.status,
                AuthHealthStatus::Healthy | AuthHealthStatus::Absent
            )
        {
            return AuthHealthCommit::rejected(previous, health);
        }

        let same = previous
            .as_ref()
            .is_some_and(|current| same_transition(current, &health));

        if new_is_rejection {
            slot.revision = slot.revision.saturating_add(1);
            slot.active_rejection = true;
        }
        if same && !force {
            let effective = previous.unwrap_or(health);
            return AuthHealthCommit {
                health: effective,
                transition: None,
                committed: false,
            };
        }

        slot.health = Some(health.clone());
        if health.status == AuthHealthStatus::Healthy {
            slot.active_rejection = false;
        }
        if !new_is_rejection {
            slot.revision = slot.revision.saturating_add(1);
            if force && health.status == AuthHealthStatus::Healthy {
                slot.verified_revision = slot.revision;
            }
        }
        AuthHealthCommit {
            committed: true,
            health: health.clone(),
            transition: (!same).then_some(health),
        }
    }
}

fn normalize_provider(provider: &str) -> String {
    provider.trim().to_ascii_lowercase()
}

fn is_safe_provider_slug(provider: &str) -> bool {
    let mut bytes = provider.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    first.is_ascii_alphanumeric()
        && bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
}

fn capacity_unavailable_health(provider: &str, now_secs: f64) -> ProviderAuthHealth {
    ProviderAuthHealth::new(
        provider,
        AuthHealthStatus::Stale,
        Some(StaleReason::ProbeUnreachable),
        "auth health store at capacity",
        None,
        now_secs,
    )
}

fn provider_label_for(provider: &str) -> String {
    match provider {
        "openai-codex" => "Codex".to_owned(),
        "anthropic" => "Anthropic".to_owned(),
        "nous" => "Nous Portal".to_owned(),
        _ => provider.to_owned(),
    }
}

fn missing_tokens_detail(provider: &str) -> String {
    let label = provider_label_for(provider);
    format!("No usable {label} OAuth token found. Sign in again.")
}

fn is_watched_provider(provider: &str) -> bool {
    WATCHED_OAUTH_PROVIDERS.contains(&provider)
}

fn supports_active_probe(provider: &str) -> bool {
    matches!(provider, "openai-codex" | "anthropic")
}

fn normalize_profile(profile: Option<&str>) -> Option<String> {
    let profile = profile.unwrap_or_default().trim();
    (!profile.is_empty() && profile != "default").then(|| profile.to_owned())
}

fn normalize_detail(detail: &str) -> Option<String> {
    let collapsed = collapse_whitespace(detail);
    if collapsed.is_empty() {
        return None;
    }
    let redacted = Redactor::redact_text(&collapsed, None);
    let redacted = collapse_whitespace(&redacted);
    if redacted.is_empty() {
        None
    } else {
        Some(truncate_chars(&redacted, MAX_DETAIL_CHARS))
    }
}

fn collapse_whitespace(text: &str) -> String {
    let mut collapsed = String::new();
    for word in text.split_whitespace() {
        if !collapsed.is_empty() {
            collapsed.push(' ');
        }
        collapsed.push_str(word);
    }
    collapsed
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    if max_chars == 0 {
        return String::new();
    }
    let mut truncated: String = text.chars().take(max_chars - 1).collect();
    truncated.push('…');
    truncated
}

fn is_live_401(health: &ProviderAuthHealth) -> bool {
    health.status == AuthHealthStatus::Stale && health.reason == Some(StaleReason::ApiRejected401)
}

fn has_active_rejection(active_rejection: bool, health: Option<&ProviderAuthHealth>) -> bool {
    health.is_some_and(is_live_401)
        || (active_rejection
            && health.is_some_and(|health| {
                health.status == AuthHealthStatus::Stale
                    && health.reason == Some(StaleReason::ProbeUnreachable)
            }))
}

fn same_transition(left: &ProviderAuthHealth, right: &ProviderAuthHealth) -> bool {
    left.status == right.status && left.reason == right.reason && left.detail == right.detail
}

fn lock_or_recover<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::items_after_statements,
    clippy::type_complexity,
    clippy::redundant_clone,
    clippy::significant_drop_tightening,
    clippy::similar_names
)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::{Arc, Barrier, Condvar, Mutex};
    use std::thread;
    use std::time::Duration;

    use serde_json::json;

    use super::*;

    #[derive(Default)]
    struct FakeBackend {
        inspect_results: Mutex<VecDeque<Result<LocalGrantState, AuthEvalError>>>,
        refresh_results: Mutex<VecDeque<Result<Option<RefreshedCredential>, AuthEvalError>>>,
        probe_results: Mutex<VecDeque<ProbeOutcome>>,
        inspect_calls: Mutex<Vec<String>>,
        refresh_calls: Mutex<Vec<(String, bool)>>,
        probe_calls: Mutex<Vec<(String, String)>>,
    }

    impl FakeBackend {
        fn with_inspect(self, result: Result<LocalGrantState, AuthEvalError>) -> Self {
            self.inspect_results
                .lock()
                .expect("inspect queue")
                .push_back(result);
            self
        }

        fn with_refresh(self, result: Result<Option<RefreshedCredential>, AuthEvalError>) -> Self {
            self.refresh_results
                .lock()
                .expect("refresh queue")
                .push_back(result);
            self
        }

        fn with_probe(self, result: ProbeOutcome) -> Self {
            self.probe_results
                .lock()
                .expect("probe queue")
                .push_back(result);
            self
        }

        fn inspect_calls(&self) -> Vec<String> {
            self.inspect_calls.lock().expect("inspect calls").clone()
        }

        fn refresh_calls(&self) -> Vec<(String, bool)> {
            self.refresh_calls.lock().expect("refresh calls").clone()
        }

        fn probe_calls(&self) -> Vec<(String, String)> {
            self.probe_calls.lock().expect("probe calls").clone()
        }
    }

    impl OAuthHealthBackend for FakeBackend {
        fn inspect(&self, provider: &str) -> Result<LocalGrantState, AuthEvalError> {
            self.inspect_calls
                .lock()
                .expect("inspect calls")
                .push(provider.to_owned());
            self.inspect_results
                .lock()
                .expect("inspect queue")
                .pop_front()
                .unwrap_or(Ok(LocalGrantState::Healthy))
        }

        fn refresh(
            &self,
            provider: &str,
            force: bool,
        ) -> Result<Option<RefreshedCredential>, AuthEvalError> {
            self.refresh_calls
                .lock()
                .expect("refresh calls")
                .push((provider.to_owned(), force));
            self.refresh_results
                .lock()
                .expect("refresh queue")
                .pop_front()
                .unwrap_or(Ok(None))
        }

        fn probe(&self, provider: &str, credential: &RefreshedCredential) -> ProbeOutcome {
            self.probe_calls
                .lock()
                .expect("probe calls")
                .push((provider.to_owned(), credential.access_token().to_owned()));
            self.probe_results
                .lock()
                .expect("probe queue")
                .pop_front()
                .unwrap_or_else(|| ProbeOutcome::Unknown("no probe scripted".to_owned()))
        }
    }

    fn evaluate(
        backend: &FakeBackend,
        provider: &str,
        attempt_refresh: bool,
        raise_on_transient: bool,
    ) -> Result<ProviderAuthHealth, AuthEvalError> {
        evaluate_provider_auth_health(
            backend,
            provider,
            attempt_refresh,
            None,
            raise_on_transient,
            100.0,
        )
    }

    fn verify(backend: &FakeBackend, provider: &str) -> ProviderAuthHealth {
        verify_and_restore_provider_auth(backend, provider, None, 200.0)
    }

    fn healthy(provider: &str, checked_at: f64) -> ProviderAuthHealth {
        ProviderAuthHealth::new(
            provider,
            AuthHealthStatus::Healthy,
            None,
            "",
            None,
            checked_at,
        )
    }

    #[test]
    fn wire_payload_matches_provider_auth_changed_contract() {
        let health = ProviderAuthHealth::new(
            " OpenAI-Codex ",
            AuthHealthStatus::Stale,
            Some(StaleReason::ApiRejected401),
            "  Codex\n rejected\tBearer abcdefghijklmnop and sk-proj-1234567890abcdef1234  ",
            Some("default"),
            1_735_000_000.25,
        );
        assert_eq!(health.provider, "openai-codex");
        assert_eq!(health.provider_label, "Codex");
        assert_eq!(health.cli_command, "hermes login --provider openai-codex");
        assert_eq!(health.profile, None);
        assert_eq!(
            health.detail.as_deref(),
            Some("Codex rejected Bearer [REDACTED] and [REDACTED]")
        );

        let value = serde_json::to_value(&health).unwrap();
        assert_eq!(
            value,
            json!({
                "provider": "openai-codex",
                "provider_label": "Codex",
                "status": "stale",
                "cli_command": "hermes login --provider openai-codex",
                "checked_at": 1_735_000_000.25,
                "reason": "api_rejected_401",
                "detail": "Codex rejected Bearer [REDACTED] and [REDACTED]"
            })
        );

        let decoded: ProviderAuthHealth = serde_json::from_value(value).unwrap();
        assert_eq!(decoded, health);

        let healthy = ProviderAuthHealth::new(
            "anthropic",
            AuthHealthStatus::Healthy,
            None,
            "   ",
            Some(" work "),
            42.0,
        );
        let value = serde_json::to_value(&healthy).unwrap();
        assert_eq!(
            value,
            json!({
                "provider": "anthropic",
                "provider_label": "Anthropic",
                "status": "healthy",
                "cli_command": "hermes login --provider anthropic",
                "checked_at": 42.0,
                "profile": "work"
            })
        );
        assert!(value.get("reason").is_none());
        assert!(value.get("detail").is_none());

        let fallback =
            ProviderAuthHealth::new("openrouter", AuthHealthStatus::Absent, None, "", None, 0.0);
        assert_eq!(fallback.provider_label, "openrouter");
        assert_eq!(fallback.cli_command, "hermes login --provider openrouter");
        assert_eq!(
            serde_json::to_value(&fallback).unwrap()["status"],
            json!("absent")
        );

        let nous =
            ProviderAuthHealth::new("nous", AuthHealthStatus::Healthy, None, "", Some("  "), 1.0);
        assert_eq!(nous.provider_label, "Nous Portal");
        assert_eq!(nous.cli_command, "hermes login --provider nous");
        assert_eq!(nous.profile, None);
    }

    #[test]
    fn stale_reason_wire_strings_are_exact() {
        for (reason, wire) in [
            (StaleReason::RefreshRejected, "refresh_rejected"),
            (StaleReason::ExpiredNoRefresh, "expired_no_refresh"),
            (StaleReason::ApiRejected401, "api_rejected_401"), // gitleaks:allow
            (StaleReason::MissingTokens, "missing_tokens"),
            (StaleReason::ProbeUnreachable, "probe_unreachable"),
        ] {
            assert_eq!(reason.as_str(), wire);
            assert_eq!(serde_json::to_value(reason).unwrap(), json!(wire));
            assert_eq!(
                serde_json::from_value::<StaleReason>(json!(wire)).unwrap(),
                reason
            );
        }
    }

    #[test]
    fn detail_is_collapsed_redacted_and_utf8_safely_truncated() {
        let collapsed = ProviderAuthHealth::new(
            "nous",
            AuthHealthStatus::Stale,
            Some(StaleReason::ProbeUnreachable),
            "  alpha\n\tbeta   gamma  ",
            None,
            1.0,
        );
        assert_eq!(collapsed.detail.as_deref(), Some("alpha beta gamma"));

        let empty = ProviderAuthHealth::new(
            "nous",
            AuthHealthStatus::Stale,
            Some(StaleReason::MissingTokens),
            " \n\t ",
            None,
            1.0,
        );
        assert_eq!(empty.detail, None);

        let long = "é".repeat(300);
        let truncated = ProviderAuthHealth::new(
            "nous",
            AuthHealthStatus::Stale,
            Some(StaleReason::RefreshRejected),
            long,
            None,
            1.0,
        );
        let detail = truncated.detail.expect("truncated detail");
        assert_eq!(detail.chars().count(), MAX_DETAIL_CHARS);
        assert_eq!(detail.chars().last(), Some('…'));
        assert!(detail.chars().take(MAX_DETAIL_CHARS - 1).all(|c| c == 'é'));

        let exact = ProviderAuthHealth::new(
            "nous",
            AuthHealthStatus::Stale,
            Some(StaleReason::RefreshRejected),
            "x".repeat(MAX_DETAIL_CHARS),
            None,
            1.0,
        );
        let detail = exact.detail.expect("exact detail");
        assert_eq!(detail.chars().count(), MAX_DETAIL_CHARS);
        assert!(!detail.ends_with('…'));

        let fake_key = ["sk", "-proj-", "1234567890abcdef1234"].concat();
        let secret = "bearer-placeholder-val";
        let redacted = ProviderAuthHealth::new(
            "openai-codex",
            AuthHealthStatus::Stale,
            Some(StaleReason::ApiRejected401),
            format!("rejected {fake_key} and Bearer {secret}"),
            None,
            1.0,
        );
        let detail = redacted.detail.expect("redacted detail");
        assert!(!detail.contains(&fake_key), "{detail}");
        assert!(!detail.contains(secret), "{detail}");
        assert!(detail.contains("[REDACTED]"), "{detail}");
    }

    #[test]
    fn refreshed_credential_debug_redacts_token_from_base_url() {
        let secret_val = ["sample", "-val-", "1234567890"].concat();
        let credential = RefreshedCredential::new(format!("  {secret_val}  ")).with_base_url(
            format!("https://user:{secret_val}@example.invalid/path?token={secret_val}"),
        );
        let debug = format!("{credential:?}");
        assert!(!debug.contains(&secret_val), "{debug}");
        assert!(debug.contains("[REDACTED]"), "{debug}");
    }

    #[test]
    fn evaluate_covers_unwatched_inspection_and_attempt_refresh_states() {
        let unwatched = FakeBackend::default();
        let health = evaluate(&unwatched, " OpenRouter ", true, false).unwrap();
        assert_eq!(health.status, AuthHealthStatus::Absent);
        assert_eq!(unwatched.inspect_calls().len(), 0);

        let absent = FakeBackend::default().with_inspect(Ok(LocalGrantState::Absent));
        assert_eq!(
            evaluate(&absent, "nous", true, false).unwrap().status,
            AuthHealthStatus::Absent
        );

        let terminal = FakeBackend::default()
            .with_inspect(Ok(LocalGrantState::Terminal("grant expired".to_owned())));
        let health = evaluate(&terminal, "anthropic", true, false).unwrap();
        assert_eq!(health.status, AuthHealthStatus::Stale);
        assert_eq!(health.reason, Some(StaleReason::RefreshRejected));
        assert_eq!(health.detail.as_deref(), Some("grant expired"));
        assert_eq!(terminal.refresh_calls().len(), 0);

        let healthy = FakeBackend::default().with_inspect(Ok(LocalGrantState::Healthy));
        assert_eq!(
            evaluate(&healthy, "openai-codex", true, false)
                .unwrap()
                .status,
            AuthHealthStatus::Healthy
        );

        let no_refresh = FakeBackend::default().with_inspect(Ok(LocalGrantState::NeedsRefresh));
        assert_eq!(
            evaluate(&no_refresh, "openai-codex", false, false)
                .unwrap()
                .status,
            AuthHealthStatus::Healthy
        );
        assert_eq!(no_refresh.refresh_calls().len(), 0);

        let transient = FakeBackend::default()
            .with_inspect(Err(AuthEvalError::Transient("offline".to_owned())));
        assert_eq!(
            evaluate(&transient, "nous", true, false).unwrap().status,
            AuthHealthStatus::Healthy
        );

        let raised = FakeBackend::default()
            .with_inspect(Err(AuthEvalError::Transient("offline".to_owned())));
        assert_eq!(
            evaluate(&raised, "nous", true, true),
            Err(AuthEvalError::Transient("offline".to_owned()))
        );

        let terminal_error =
            FakeBackend::default().with_inspect(Err(AuthEvalError::Terminal("revoked".to_owned())));
        let health = evaluate(&terminal_error, "nous", true, false).unwrap();
        assert_eq!(health.reason, Some(StaleReason::RefreshRejected));
        assert_eq!(health.detail.as_deref(), Some("revoked"));
    }

    #[test]
    fn evaluate_covers_refresh_success_empty_terminal_and_transient() {
        let success = FakeBackend::default()
            .with_inspect(Ok(LocalGrantState::NeedsRefresh))
            .with_refresh(Ok(Some(RefreshedCredential::new("token"))));
        let health = evaluate(&success, "anthropic", true, false).unwrap();
        assert_eq!(health.status, AuthHealthStatus::Healthy);
        assert_eq!(
            success.refresh_calls(),
            vec![("anthropic".to_owned(), false)]
        );

        let empty = FakeBackend::default()
            .with_inspect(Ok(LocalGrantState::NeedsRefresh))
            .with_refresh(Ok(None));
        let health = evaluate(&empty, "anthropic", true, false).unwrap();
        assert_eq!(health.status, AuthHealthStatus::Stale);
        assert_eq!(health.reason, Some(StaleReason::ExpiredNoRefresh));
        assert_eq!(
            health.detail.as_deref(),
            Some("Anthropic OAuth token could not be refreshed.")
        );

        let blank = FakeBackend::default()
            .with_inspect(Ok(LocalGrantState::NeedsRefresh))
            .with_refresh(Ok(Some(RefreshedCredential::new(" \t\n "))));
        let health = evaluate(&blank, "anthropic", true, false).unwrap();
        assert_eq!(health.status, AuthHealthStatus::Stale);
        assert_eq!(health.reason, Some(StaleReason::ExpiredNoRefresh));
        assert_eq!(
            health.detail.as_deref(),
            Some("Anthropic OAuth token could not be refreshed.")
        );

        let terminal = FakeBackend::default()
            .with_inspect(Ok(LocalGrantState::NeedsRefresh))
            .with_refresh(Err(AuthEvalError::Terminal("revoked".to_owned())));
        let health = evaluate(&terminal, "openai-codex", true, false).unwrap();
        assert_eq!(health.status, AuthHealthStatus::Stale);
        assert_eq!(health.reason, Some(StaleReason::RefreshRejected));
        assert_eq!(health.detail.as_deref(), Some("revoked"));

        let transient = FakeBackend::default()
            .with_inspect(Ok(LocalGrantState::NeedsRefresh))
            .with_refresh(Err(AuthEvalError::Transient("timed out".to_owned())));
        assert_eq!(
            evaluate(&transient, "nous", true, false).unwrap().status,
            AuthHealthStatus::Healthy
        );

        let raised = FakeBackend::default()
            .with_inspect(Ok(LocalGrantState::NeedsRefresh))
            .with_refresh(Err(AuthEvalError::Transient("timed out".to_owned())));
        assert_eq!(
            evaluate(&raised, "nous", true, true),
            Err(AuthEvalError::Transient("timed out".to_owned()))
        );
    }

    #[test]
    fn verify_covers_unwatched_absent_and_inspection_transient() {
        let unwatched = FakeBackend::default();
        assert_eq!(
            verify(&unwatched, "openrouter").status,
            AuthHealthStatus::Absent
        );
        assert_eq!(unwatched.refresh_calls().len(), 0);

        let absent = FakeBackend::default().with_inspect(Ok(LocalGrantState::Absent));
        assert_eq!(verify(&absent, "nous").status, AuthHealthStatus::Absent);
        assert_eq!(absent.refresh_calls().len(), 0);

        let transient = FakeBackend::default()
            .with_inspect(Err(AuthEvalError::Transient("offline".to_owned())));
        let health = verify(&transient, "anthropic");
        assert_eq!(health.status, AuthHealthStatus::Stale);
        assert_eq!(health.reason, Some(StaleReason::ProbeUnreachable));
        assert_eq!(health.detail.as_deref(), Some("offline"));
        assert_eq!(transient.refresh_calls().len(), 0);

        let terminal_state = FakeBackend::default()
            .with_inspect(Ok(LocalGrantState::Terminal("expired".to_owned())))
            .with_refresh(Ok(Some(RefreshedCredential::new("restored"))));
        assert_eq!(
            verify(&terminal_state, "nous").status,
            AuthHealthStatus::Healthy
        );
        assert_eq!(
            terminal_state.refresh_calls(),
            vec![("nous".to_owned(), true)]
        );
    }

    #[test]
    fn verify_covers_refresh_errors_and_missing_tokens() {
        let terminal = FakeBackend::default()
            .with_inspect(Ok(LocalGrantState::NeedsRefresh))
            .with_refresh(Err(AuthEvalError::Terminal("revoked".to_owned())));
        let health = verify(&terminal, "openai-codex");
        assert_eq!(health.status, AuthHealthStatus::Stale);
        assert_eq!(health.reason, Some(StaleReason::RefreshRejected));
        assert_eq!(health.detail.as_deref(), Some("revoked"));

        let transient = FakeBackend::default()
            .with_inspect(Ok(LocalGrantState::NeedsRefresh))
            .with_refresh(Err(AuthEvalError::Transient("timed out".to_owned())));
        let health = verify(&transient, "anthropic");
        assert_eq!(health.status, AuthHealthStatus::Stale);
        assert_eq!(health.reason, Some(StaleReason::ProbeUnreachable));
        assert_eq!(health.detail.as_deref(), Some("timed out"));

        let empty = FakeBackend::default()
            .with_inspect(Ok(LocalGrantState::NeedsRefresh))
            .with_refresh(Ok(None));
        let health = verify(&empty, "anthropic");
        assert_eq!(health.status, AuthHealthStatus::Stale);
        assert_eq!(health.reason, Some(StaleReason::MissingTokens));
        assert_eq!(
            health.detail.as_deref(),
            Some("No usable Anthropic OAuth token found. Sign in again.")
        );

        let blank = FakeBackend::default()
            .with_inspect(Ok(LocalGrantState::NeedsRefresh))
            .with_refresh(Ok(Some(RefreshedCredential::new(" \t\n "))));
        let health = verify(&blank, "anthropic");
        assert_eq!(health.status, AuthHealthStatus::Stale);
        assert_eq!(health.reason, Some(StaleReason::MissingTokens));
        assert_eq!(
            health.detail.as_deref(),
            Some("No usable Anthropic OAuth token found. Sign in again.")
        );
        assert_eq!(blank.probe_calls().len(), 0);
    }

    #[test]
    fn verify_probes_supported_providers_and_skips_nous() {
        let accepted = FakeBackend::default()
            .with_inspect(Ok(LocalGrantState::NeedsRefresh))
            .with_refresh(Ok(Some(
                RefreshedCredential::new("codex-token").with_base_url("https://codex.test"),
            )))
            .with_probe(ProbeOutcome::Accepted);
        assert_eq!(
            verify(&accepted, "openai-codex").status,
            AuthHealthStatus::Healthy
        );
        assert_eq!(
            accepted.probe_calls(),
            vec![("openai-codex".to_owned(), "codex-token".to_owned())]
        );

        let padded = FakeBackend::default()
            .with_inspect(Ok(LocalGrantState::NeedsRefresh))
            .with_refresh(Ok(Some(RefreshedCredential::new("  padded-token \n"))))
            .with_probe(ProbeOutcome::Accepted);
        assert_eq!(
            verify(&padded, "openai-codex").status,
            AuthHealthStatus::Healthy
        );
        assert_eq!(
            padded.probe_calls(),
            vec![("openai-codex".to_owned(), "padded-token".to_owned())]
        );

        let rejected = FakeBackend::default()
            .with_inspect(Ok(LocalGrantState::NeedsRefresh))
            .with_refresh(Ok(Some(RefreshedCredential::new("codex-token"))))
            .with_probe(ProbeOutcome::Rejected("HTTP 401".to_owned()));
        let health = verify(&rejected, "openai-codex");
        assert_eq!(health.status, AuthHealthStatus::Stale);
        assert_eq!(health.reason, Some(StaleReason::ApiRejected401));
        assert_eq!(health.detail.as_deref(), Some("HTTP 401"));

        let unknown = FakeBackend::default()
            .with_inspect(Ok(LocalGrantState::NeedsRefresh))
            .with_refresh(Ok(Some(RefreshedCredential::new("anthropic-token"))))
            .with_probe(ProbeOutcome::Unknown("HTTP 503".to_owned()));
        let health = verify(&unknown, "anthropic");
        assert_eq!(health.status, AuthHealthStatus::Stale);
        assert_eq!(health.reason, Some(StaleReason::ProbeUnreachable));
        assert_eq!(health.detail.as_deref(), Some("HTTP 503"));

        let nous = FakeBackend::default()
            .with_inspect(Ok(LocalGrantState::NeedsRefresh))
            .with_refresh(Ok(Some(RefreshedCredential::new("nous-token"))));
        assert_eq!(verify(&nous, "nous").status, AuthHealthStatus::Healthy);
        assert_eq!(nous.probe_calls().len(), 0);
    }

    #[test]
    fn store_snapshot_caches_evaluations_and_omits_absent_providers() {
        let store = ProviderAuthHealthStore::new();
        let backend = FakeBackend::default()
            .with_inspect(Ok(LocalGrantState::Absent))
            .with_inspect(Ok(LocalGrantState::Healthy))
            .with_inspect(Ok(LocalGrantState::Healthy));

        let first = store.snapshot_all(&backend, "home-a", None, 10.0);
        assert_eq!(first.len(), 2);
        assert_eq!(first[0].provider, "anthropic");
        assert_eq!(first[1].provider, "nous");
        assert_eq!(backend.inspect_calls().len(), 3);

        let second = store.snapshot_all(&backend, "home-a", None, 11.0);
        assert_eq!(second, first);
        assert_eq!(backend.inspect_calls().len(), 3);
    }

    #[test]
    fn store_revision_guard_returns_newer_committed_health() {
        let store = ProviderAuthHealthStore::new();
        assert_eq!(store.revision("home", "openai-codex"), 0);

        let transition = store.record_causal_failure(
            "home",
            "openai-codex",
            "HTTP 401 from provider",
            None,
            10.0,
        );
        assert!(transition.is_some());
        assert_eq!(store.revision("home", "openai-codex"), 1);

        let late = store.commit_if_current_revision(
            "home",
            "openai-codex",
            0,
            healthy("openai-codex", 20.0),
        );
        assert!(!late.committed);
        assert!(late.transition.is_none());
        assert_eq!(late.health.status, AuthHealthStatus::Stale);
        assert_eq!(late.health.reason, Some(StaleReason::ApiRejected401));
        assert_eq!(
            store
                .current_health("home", "openai-codex")
                .expect("committed rejection"),
            late.health
        );

        let current_revision = store.revision("home", "openai-codex");
        let restored = store.commit_if_current_revision(
            "home",
            "openai-codex",
            current_revision,
            healthy("openai-codex", 30.0),
        );
        assert!(restored.committed);
        assert!(restored.transition.is_some());
        assert_eq!(restored.health.status, AuthHealthStatus::Healthy);
        assert_eq!(store.verified_revision("home", "openai-codex"), 2);

        let stale_refresh = store.commit_if_current_revision(
            "home",
            "openai-codex",
            current_revision,
            ProviderAuthHealth::new(
                "openai-codex",
                AuthHealthStatus::Stale,
                Some(StaleReason::ProbeUnreachable),
                "late probe",
                None,
                40.0,
            ),
        );
        assert!(!stale_refresh.committed);
        assert_eq!(stale_refresh.health.status, AuthHealthStatus::Healthy);
        assert_eq!(
            store
                .current_health("home", "openai-codex")
                .expect("healthy slot"),
            restored.health
        );
    }

    #[test]
    fn store_accepts_current_401_after_verified_healthy() {
        let store = ProviderAuthHealthStore::new();
        let first = store.commit_if_current_revision(
            "home",
            "openai-codex",
            0,
            healthy("openai-codex", 1.0),
        );
        assert!(first.committed);
        assert_eq!(store.revision("home", "openai-codex"), 1);
        assert_eq!(store.verified_revision("home", "openai-codex"), 1);

        let rejection = store.commit_if_current_revision(
            "home",
            "openai-codex",
            store.revision("home", "openai-codex"),
            ProviderAuthHealth::new(
                "openai-codex",
                AuthHealthStatus::Stale,
                Some(StaleReason::ApiRejected401),
                "HTTP 401 after verified refresh",
                None,
                2.0,
            ),
        );
        assert!(rejection.committed);
        assert!(rejection.transition.is_some());
        assert_eq!(rejection.health.reason, Some(StaleReason::ApiRejected401));
        assert_eq!(store.revision("home", "openai-codex"), 2);
        assert_eq!(
            store
                .current_health("home", "openai-codex")
                .expect("live rejection"),
            rejection.health
        );
    }

    #[test]
    fn store_dedups_transitions_but_duplicate_401_advances_revision() {
        let store = ProviderAuthHealthStore::new();

        let first =
            store.commit_if_current_revision("home", "anthropic", 0, healthy("anthropic", 1.0));
        assert!(first.committed);
        assert!(first.transition.is_some());
        assert_eq!(store.revision("home", "anthropic"), 1);
        assert_eq!(store.verified_revision("home", "anthropic"), 1);

        let same =
            store.commit_if_current_revision("home", "anthropic", 1, healthy("anthropic", 2.0));
        assert!(same.committed);
        assert!(same.transition.is_none());
        assert_eq!(store.revision("home", "anthropic"), 2);
        assert_eq!(store.verified_revision("home", "anthropic"), 2);
        assert_eq!(same.health.checked_at, 2.0);

        let rejection = store.record_causal_failure("home", "anthropic", "HTTP 401", None, 3.0);
        assert!(rejection.is_some());
        assert_eq!(store.revision("home", "anthropic"), 3);

        let duplicate = store.record_causal_failure("home", "anthropic", "HTTP 401", None, 4.0);
        assert!(duplicate.is_none());
        assert_eq!(store.revision("home", "anthropic"), 4);
        assert_eq!(
            store
                .current_health("home", "anthropic")
                .expect("rejection")
                .checked_at,
            3.0
        );

        let changed =
            store.record_causal_failure("home", "anthropic", "HTTP 401 (rotated)", None, 5.0);
        assert!(changed.is_some());
        assert_eq!(store.revision("home", "anthropic"), 5);
        assert_eq!(
            changed.expect("changed rejection").detail.as_deref(),
            Some("HTTP 401 (rotated)")
        );

        let preserved = store.commit_observation("home", "anthropic", healthy("anthropic", 6.0));
        assert!(!preserved.committed);
        assert!(preserved.transition.is_none());
        assert_eq!(preserved.health.reason, Some(StaleReason::ApiRejected401));

        let current_revision = store.revision("home", "anthropic");
        let inconclusive = store.commit_if_current_revision(
            "home",
            "anthropic",
            current_revision,
            ProviderAuthHealth::new(
                "anthropic",
                AuthHealthStatus::Stale,
                Some(StaleReason::ProbeUnreachable),
                "refresh unavailable",
                None,
                7.0,
            ),
        );
        assert!(inconclusive.committed);
        assert_eq!(
            inconclusive.health.reason,
            Some(StaleReason::ProbeUnreachable)
        );

        let still_preserved =
            store.commit_observation("home", "anthropic", healthy("anthropic", 8.0));
        assert!(!still_preserved.committed);
        assert_eq!(
            still_preserved.health.reason,
            Some(StaleReason::ProbeUnreachable)
        );

        let recovered = store.commit_if_current_revision(
            "home",
            "anthropic",
            store.revision("home", "anthropic"),
            healthy("anthropic", 9.0),
        );
        assert!(recovered.committed);
        assert_eq!(recovered.health.status, AuthHealthStatus::Healthy);
        assert_eq!(recovered.health.reason, None);
    }

    #[derive(Default)]
    struct SerialState {
        calls: usize,
        active: usize,
        max_active: usize,
        first_entered: bool,
        released: bool,
    }

    #[derive(Default)]
    struct SerialRefreshBackend {
        state: Mutex<SerialState>,
        entered: Condvar,
        release: Condvar,
    }

    impl SerialRefreshBackend {
        fn wait_until_entered(&self) {
            let mut state = self.state.lock().expect("serial state");
            while !state.first_entered {
                state = self.entered.wait(state).expect("entered wait");
            }
        }

        fn release(&self) {
            let mut state = self.state.lock().expect("serial state");
            state.released = true;
            self.release.notify_all();
        }

        fn max_active(&self) -> usize {
            self.state.lock().expect("serial state").max_active
        }

        fn calls(&self) -> usize {
            self.state.lock().expect("serial state").calls
        }
    }

    impl OAuthHealthBackend for SerialRefreshBackend {
        fn inspect(&self, _provider: &str) -> Result<LocalGrantState, AuthEvalError> {
            Ok(LocalGrantState::NeedsRefresh)
        }

        fn refresh(
            &self,
            _provider: &str,
            _force: bool,
        ) -> Result<Option<RefreshedCredential>, AuthEvalError> {
            let mut state = self.state.lock().expect("serial state");
            state.calls = state.calls.saturating_add(1);
            let call = state.calls;
            state.active = state.active.saturating_add(1);
            state.max_active = state.max_active.max(state.active);
            if call == 1 {
                state.first_entered = true;
                self.entered.notify_all();
                while !state.released {
                    state = self.release.wait(state).expect("release wait");
                }
            }
            state.active = state.active.saturating_sub(1);
            Ok(Some(RefreshedCredential::new(format!("token-{call}"))))
        }

        fn probe(&self, _provider: &str, _credential: &RefreshedCredential) -> ProbeOutcome {
            ProbeOutcome::Accepted
        }
    }

    #[test]
    fn store_serializes_concurrent_refreshes_per_home_provider() {
        let store = Arc::new(ProviderAuthHealthStore::new());
        let backend = Arc::new(SerialRefreshBackend::default());
        let start = Arc::new(Barrier::new(3));
        let mut handles = Vec::new();

        for index in 0_u32..2 {
            let store = Arc::clone(&store);
            let backend = Arc::clone(&backend);
            let start = Arc::clone(&start);
            handles.push(thread::spawn(move || {
                start.wait();
                store.report_provider_auth_restored(
                    backend.as_ref(),
                    "home",
                    "nous",
                    None,
                    10.0 + f64::from(index),
                )
            }));
        }

        start.wait();
        backend.wait_until_entered();
        thread::sleep(Duration::from_millis(100));
        assert_eq!(backend.max_active(), 1);
        backend.release();

        for handle in handles {
            let health = handle.join().expect("refresh thread");
            assert_eq!(health.status, AuthHealthStatus::Healthy);
        }
        assert_eq!(backend.calls(), 2);
        assert_eq!(backend.max_active(), 1);
        assert_eq!(store.revision("home", "nous"), 2);
    }

    fn slots_len(store: &ProviderAuthHealthStore) -> usize {
        store.inner.lock().expect("store inner").slots.len()
    }

    #[test]
    fn store_rejects_unwatched_providers_without_allocating_slots() {
        let store = ProviderAuthHealthStore::new();
        let backend = FakeBackend::default();

        assert!(
            store
                .record_causal_failure("home", "openrouter", "HTTP 401", None, 1.0)
                .is_none()
        );

        let observed = store.commit_observation("home", "openrouter", healthy("openrouter", 2.0));
        assert!(!observed.committed);
        assert!(observed.transition.is_none());

        let manual =
            store.commit_if_current_revision("home", "openrouter", 0, healthy("openrouter", 3.0));
        assert!(!manual.committed);
        assert!(manual.transition.is_none());

        let refreshed = store.refresh_and_restore(&backend, "home", "openrouter", None, 4.0);
        assert!(!refreshed.committed);
        assert!(refreshed.transition.is_none());
        assert_eq!(refreshed.health.status, AuthHealthStatus::Absent);

        assert_eq!(slots_len(&store), 0);
        assert_eq!(backend.inspect_calls().len(), 0);
        assert_eq!(backend.refresh_calls().len(), 0);
    }

    #[test]
    fn store_bounds_slots_for_many_distinct_home_keys() {
        let store = ProviderAuthHealthStore::new();
        let total = MAX_HEALTH_SLOTS + 32;
        for index in 0..total {
            let home = format!("home-{index}");
            let commit = store.commit_if_current_revision(&home, "nous", 0, healthy("nous", 1.0));
            assert!(commit.committed);
            assert!(slots_len(&store) <= MAX_HEALTH_SLOTS);
        }
        assert_eq!(slots_len(&store), MAX_HEALTH_SLOTS);
    }

    #[test]
    fn stale_revision_cannot_overwrite_newer_refresh_rejected() {
        let store = ProviderAuthHealthStore::new();
        let rejected = store.commit_if_current_revision(
            "home",
            "openai-codex",
            0,
            ProviderAuthHealth::new(
                "openai-codex",
                AuthHealthStatus::Stale,
                Some(StaleReason::RefreshRejected),
                "refresh rejected",
                None,
                1.0,
            ),
        );
        assert!(rejected.committed);
        let revision = store.revision("home", "openai-codex");
        assert_eq!(revision, 1);

        let overwrite = store.commit_if_current_revision(
            "home",
            "openai-codex",
            revision - 1,
            ProviderAuthHealth::new(
                "openai-codex",
                AuthHealthStatus::Stale,
                Some(StaleReason::ProbeUnreachable),
                "late probe",
                None,
                2.0,
            ),
        );
        assert!(!overwrite.committed);
        assert!(overwrite.transition.is_none());
        assert_eq!(overwrite.health.reason, Some(StaleReason::RefreshRejected));
        assert_eq!(
            store
                .current_health("home", "openai-codex")
                .expect("committed rejection")
                .reason,
            Some(StaleReason::RefreshRejected)
        );
    }

    #[test]
    fn cli_command_falls_back_for_unsafe_provider_slugs() {
        for provider in ["foo; evil", "openai-codex --flag", "codex\n--x", " ", ""] {
            let health =
                ProviderAuthHealth::new(provider, AuthHealthStatus::Absent, None, "", None, 0.0);
            assert_eq!(health.cli_command, "hermes login", "{provider:?}");
        }

        let safe = ProviderAuthHealth::new(
            "openai_codex-2",
            AuthHealthStatus::Absent,
            None,
            "",
            None,
            0.0,
        );
        assert_eq!(safe.cli_command, "hermes login --provider openai_codex-2");
    }

    #[test]
    fn cli_command_rejects_leading_hyphens_and_underscores() {
        for provider in ["--help", "-v", "-codex", "_codex", "__proto"] {
            let health =
                ProviderAuthHealth::new(provider, AuthHealthStatus::Absent, None, "", None, 0.0);
            assert_eq!(health.cli_command, "hermes login", "{provider:?}");
        }
    }

    #[test]
    fn refresh_and_restore_fails_closed_at_capacity_without_backend_calls() {
        let store = ProviderAuthHealthStore::new();
        let backend = FakeBackend::default();
        let mut pinned = Vec::with_capacity(MAX_HEALTH_SLOTS);
        {
            let mut state = store.inner.lock().expect("store inner");
            for index in 0..MAX_HEALTH_SLOTS {
                let key = (format!("home-{index}"), "nous".to_owned());
                let slot = HealthSlot::default();
                pinned.push(Arc::clone(&slot.verify_lock));
                state.slots.insert(key, slot);
            }
            assert_eq!(state.slots.len(), MAX_HEALTH_SLOTS);
        }

        let commit = store.refresh_and_restore(&backend, "overflow", "nous", None, 42.0);
        assert!(!commit.committed);
        assert!(commit.transition.is_none());
        assert_eq!(commit.health.status, AuthHealthStatus::Stale);
        assert_eq!(commit.health.reason, Some(StaleReason::ProbeUnreachable));
        assert_eq!(
            commit.health.detail.as_deref(),
            Some("auth health store at capacity")
        );
        assert_eq!(commit.health.checked_at, 42.0);
        assert_eq!(backend.inspect_calls().len(), 0);
        assert_eq!(backend.refresh_calls().len(), 0);
        assert_eq!(backend.probe_calls().len(), 0);

        drop(pinned);
    }

    #[test]
    fn ensure_slot_does_not_evict_slot_with_cloned_verify_lock() {
        let store = ProviderAuthHealthStore::new();
        let pinned_key = ("home-pinned".to_owned(), "nous".to_owned());
        let pin;
        {
            let mut state = store.inner.lock().expect("store inner");
            for index in 0..MAX_HEALTH_SLOTS - 1 {
                let key = (format!("home-{index}"), "nous".to_owned());
                state.slots.insert(key, HealthSlot::default());
            }
            let slot = HealthSlot::default();
            pin = Arc::clone(&slot.verify_lock);
            state.slots.insert(pinned_key.clone(), slot);
            assert_eq!(state.slots.len(), MAX_HEALTH_SLOTS);

            assert!(state.ensure_slot(&("home-new".to_owned(), "nous".to_owned())));
            assert!(state.slots.contains_key(&pinned_key));
            assert_eq!(state.slots.len(), MAX_HEALTH_SLOTS);
        }
        drop(pin);
    }
}
