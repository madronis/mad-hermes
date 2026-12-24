//! OAuth provider authentication health for watched provider grants.
//!
//! The module mirrors the upstream health contract for OpenAI Codex,
//! Anthropic, and Nous Portal: normalized wire snapshots, a pure state-machine
//! evaluator built on injected inspection/refresh/probe operations, and a
//! revision-guarded store that serializes manual refreshes per
//! `(home, provider, profile)` slot. No network I/O is performed here; callers
//! provide an [`OAuthHealthBackend`] and deterministic timestamps.
#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

use hermes_core::{HermesError, HermesResult};
use hermes_security::{Redactor, SsrfPolicy};
use serde::{Deserialize, Serialize};
use url::{Host, Url};
use zeroize::Zeroizing;

/// Providers whose OAuth grant health is tracked by the status surface.
pub const WATCHED_OAUTH_PROVIDERS: &[&str] = &["openai-codex", "anthropic", "nous"];

/// Maximum number of Unicode scalar values retained in a health detail.
pub const MAX_DETAIL_CHARS: usize = 240;

/// Maximum number of raw bytes inspected before a detail is redacted.
///
/// Provider error bodies are attacker-influenced and can be arbitrarily large.
/// Capping the raw input on a UTF-8 boundary before whitespace collapsing and
/// redaction keeps multi-megabyte bodies from causing unbounded CPU/allocation
/// work.
pub const MAX_RAW_DETAIL_BYTES: usize = 8192;

/// Maximum number of bytes accepted verbatim for a home key or normalized
/// profile key.
///
/// Callers supply both values, so bounding them prevents an unbounded key from
/// growing the slot cache indefinitely. Longer values are replaced by a
/// collision-free SHA-256 digest instead of being truncated, so two distinct
/// identifiers that share a prefix can never share a slot.
pub const MAX_SLOT_KEY_BYTES: usize = 256;

/// Maximum number of `(home, provider, profile)` slots retained by a store.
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
    /// Whether a constructor rejected an unsafe non-empty base URL.
    base_url_rejected: bool,
}

impl RefreshedCredential {
    /// Create a credential with no base URL.
    #[must_use]
    pub fn new(access_token: impl Into<String>) -> Self {
        Self {
            access_token: Zeroizing::new(access_token.into()),
            base_url: None,
            base_url_rejected: false,
        }
    }

    /// Create a credential from a token and optional base URL.
    ///
    /// An empty base URL is dropped. A non-empty base URL that is not a valid
    /// `https://` endpoint without embedded credentials marks the credential as
    /// unusable so an attacker-controlled URL can never receive the token.
    #[must_use]
    pub fn from_parts(access_token: impl Into<String>, base_url: Option<String>) -> Self {
        let (base_url, base_url_rejected) = normalize_refreshed_base_url(base_url);
        Self {
            access_token: Zeroizing::new(access_token.into()),
            base_url,
            base_url_rejected,
        }
    }

    /// Attach a provider base URL, dropping an empty or unsafe value.
    ///
    /// Unsafe values mark the credential as unusable, matching
    /// [`RefreshedCredential::from_parts`].
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        let (base_url, base_url_rejected) = normalize_refreshed_base_url(Some(base_url.into()));
        self.base_url = base_url;
        self.base_url_rejected = base_url_rejected;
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

    /// Trim the token and base URL, returning `None` when the token is empty,
    /// contains a control character, or the credential carries an unsafe base
    /// URL.
    ///
    /// The base URL is revalidated here as well as in the constructors because
    /// its field is public and can be assigned directly. `verify_and_restore`
    /// only probes after this method succeeds, so a rejected URL can never
    /// receive the refreshed bearer token.
    fn into_usable(self) -> Option<Self> {
        let Self {
            access_token,
            base_url,
            base_url_rejected,
        } = self;
        let access_token = access_token.trim();
        if access_token.is_empty() || access_token.chars().any(char::is_control) {
            return None;
        }
        let (base_url, rejected_now) = normalize_refreshed_base_url(base_url);
        if base_url_rejected || rejected_now {
            return None;
        }
        Some(Self {
            access_token: Zeroizing::new(access_token.to_owned()),
            base_url,
            base_url_rejected: false,
        })
    }
}

/// Normalize and validate an optional refreshed-credential base URL.
///
/// Returns `(url, rejected)`. Empty values become `(None, false)`; unsafe
/// non-empty values become `(None, true)` so callers can treat the whole
/// credential as unusable.
fn normalize_refreshed_base_url(base_url: Option<String>) -> (Option<String>, bool) {
    let Some(raw) = base_url else {
        return (None, false);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return (None, false);
    }
    match validate_refreshed_base_url(trimmed) {
        Some(url) => (Some(url), false),
        None => (None, true),
    }
}

/// Validate a refreshed credential's base URL against the strict OAuth probe
/// contract.
///
/// Only hierarchical `https://` URLs without embedded userinfo, IP literals,
/// control characters, or non-standard ports are accepted. Plaintext HTTP
/// (including loopback) is refused because the refreshed bearer token must
/// never travel in clear text. The validated URL is returned in its canonical
/// serialized form, so callers receive exactly the scheme, host, and
/// percent-encoding that was validated rather than the raw input string.
fn validate_refreshed_base_url(raw: &str) -> Option<String> {
    validate_oauth_probe_url(raw)
        .ok()
        .map(|url| url.as_str().to_owned())
}

/// Validate a URL that will receive an OAuth bearer token during an active
/// provider probe.
///
/// This is the strict, statically checkable half of the probe SSRF contract (see
/// [`OAuthHealthBackend::probe`]): the URL must be `https://`, must be accepted
/// by [`SsrfPolicy::validate_url`], must use a DNS hostname rather than an IP
/// literal, must not embed userinfo, must not contain control characters, and
/// must not target a non-standard port. DNS resolution and address pinning are
/// deliberately left to the caller, which must use
/// [`SsrfPolicy::resolve_and_validate_url`] immediately before connecting.
pub fn validate_oauth_probe_url(raw: &str) -> HermesResult<Url> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "OAuth probe URL must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "OAuth probe URL must not contain control characters".to_owned(),
        ));
    }

    let url = SsrfPolicy::validate_url(trimmed, false)?;

    if url.scheme() != "https" {
        return Err(HermesError::Validation(
            "OAuth probe URL must use https://".to_owned(),
        ));
    }
    if url.host_str().is_none_or(str::is_empty) {
        return Err(HermesError::Validation(
            "OAuth probe URL must include a host".to_owned(),
        ));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(HermesError::Validation(
            "OAuth probe URL must not embed username or password credentials".to_owned(),
        ));
    }
    if matches!(url.host(), Some(Host::Ipv4(_) | Host::Ipv6(_))) {
        return Err(HermesError::Validation(
            "OAuth probe URL must use a DNS hostname, not an IP literal".to_owned(),
        ));
    }
    if url.port().is_some_and(|port| port != 443) {
        return Err(HermesError::Validation(
            "OAuth probe URL must not use a non-standard port".to_owned(),
        ));
    }

    Ok(url)
}

impl fmt::Debug for RefreshedCredential {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let token = self.access_token.trim();
        let base_url = self
            .base_url
            .as_deref()
            .map(|url| redacted_base_url_origin(url, token));
        formatter
            .debug_struct("RefreshedCredential")
            .field("access_token", &"[REDACTED]")
            .field("base_url", &base_url)
            .field("base_url_rejected", &self.base_url_rejected)
            .finish()
    }
}

/// Render only a base URL's origin for diagnostics.
///
/// Paths, queries, fragments, and userinfo can carry attacker-supplied secrets,
/// including percent-encoded bearer tokens, so they are never rendered. A URL
/// that cannot be reduced to a safe origin, or whose host contains the
/// credential, becomes a fixed placeholder.
fn redacted_base_url_origin(base_url: &str, credential: &str) -> String {
    const REDACTED_URL: &str = "[REDACTED_URL]";
    let Ok(mut url) = Url::parse(base_url) else {
        return REDACTED_URL.to_owned();
    };
    let Some(host) = url.host_str() else {
        return REDACTED_URL.to_owned();
    };
    if !credential.is_empty()
        && host
            .to_ascii_lowercase()
            .contains(&credential.to_ascii_lowercase())
    {
        return REDACTED_URL.to_owned();
    }
    if url.set_username("").is_err() || url.set_password(None).is_err() {
        return REDACTED_URL.to_owned();
    }
    url.set_path("");
    url.set_query(None);
    url.set_fragment(None);
    let origin = url.origin();
    if matches!(&origin, url::Origin::Opaque(_)) {
        return REDACTED_URL.to_owned();
    }
    origin.ascii_serialization()
}

/// Wire-compatible snapshot of one watched provider's OAuth health.
#[derive(Debug, Clone, Serialize, Deserialize)]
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
    /// Bounded slot component derived from the caller-supplied profile.
    ///
    /// The wire `profile` field carries the normalized display value, so an
    /// overlong profile is stored there as `sha256:<digest>`. That value is
    /// indistinguishable on the wire from a caller-supplied profile that is
    /// already a literal digest, while the two must occupy different store
    /// slots. The derived component is therefore kept private and out of the
    /// serialized payload. A decoded snapshot has no derived component, so its
    /// digest-shaped wire value is placed in a separate `wire:` slot namespace
    /// rather than being treated as either kind of caller profile.
    #[serde(skip)]
    profile_slot_id: Option<String>,
}

impl PartialEq for ProviderAuthHealth {
    /// Compare only the eight serialized wire fields.
    ///
    /// The private slot component is derived state: a snapshot decoded from the
    /// wire has no derived component, yet it must compare equal to the snapshot
    /// it was encoded from.
    fn eq(&self, other: &Self) -> bool {
        self.provider == other.provider
            && self.provider_label == other.provider_label
            && self.status == other.status
            && self.cli_command == other.cli_command
            && self.checked_at == other.checked_at
            && self.reason == other.reason
            && self.detail == other.detail
            && self.profile == other.profile
    }
}

impl ProviderAuthHealth {
    /// Build a normalized health snapshot.
    ///
    /// The provider slug is trimmed and ASCII-lowercased. Detail text is
    /// whitespace-collapsed, secret-redacted, omitted when empty, and truncated
    /// to [`MAX_DETAIL_CHARS`] Unicode scalar values with a trailing ellipsis.
    /// The `default` profile is normalized to `None`, and the store slot
    /// component is derived from the profile before normalization so an
    /// overlong profile and a literal digest profile never share a slot.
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
        let cli_command = cli_command_for(&provider);
        let detail = normalize_detail(detail.as_ref());
        let profile_slot_id = raw_profile_slot_id(profile);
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
            profile_slot_id,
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
    ///
    /// # SSRF contract
    ///
    /// A probe sends the bearer token, so implementations MUST treat
    /// [`RefreshedCredential::base_url`] as untrusted (the credentials
    /// constructor rejects unsafe values, but the field is public):
    ///
    /// - validate it with [`validate_oauth_probe_url`] before use;
    /// - resolve it with [`SsrfPolicy::resolve_and_validate_url`] and connect
    ///   only to the returned addresses, pinning DNS for the request so a
    ///   rebinding lookup cannot redirect the token (the crate's
    ///   `build_pinned_client` helper implements this pinning);
    /// - disable automatic redirects, for example with
    ///   `reqwest::redirect::Policy::none()`, so a redirect cannot forward the
    ///   token to a different host.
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
            // Upstream contract: transient inspection failures are suppressed
            // as healthy unless the caller explicitly asks to raise them.
            return if raise_on_transient {
                Err(AuthEvalError::Transient(normalize_transient_message(
                    &message,
                )))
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
        LocalGrantState::NeedsRefresh => {
            let label = provider_label_for(&provider);
            match backend.refresh(&provider, false) {
                Ok(Some(credential)) => match credential.into_usable() {
                    Some(_) => Ok(make(AuthHealthStatus::Healthy, None, "")),
                    None => Ok(make(
                        AuthHealthStatus::Stale,
                        Some(StaleReason::ExpiredNoRefresh),
                        &format!("{label} OAuth token could not be refreshed."),
                    )),
                },
                Ok(None) => Ok(make(
                    AuthHealthStatus::Stale,
                    Some(StaleReason::ExpiredNoRefresh),
                    &format!("{label} OAuth token could not be refreshed."),
                )),
                Err(AuthEvalError::Terminal(message)) => Ok(make(
                    AuthHealthStatus::Stale,
                    Some(StaleReason::RefreshRejected),
                    &message,
                )),
                Err(AuthEvalError::Transient(message)) => {
                    // Upstream contract: transient refresh failures are suppressed
                    // as healthy unless the caller explicitly asks to raise them.
                    if raise_on_transient {
                        Err(AuthEvalError::Transient(normalize_transient_message(
                            &message,
                        )))
                    } else {
                        Ok(make(AuthHealthStatus::Healthy, None, ""))
                    }
                }
            }
        }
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

type SlotKey = (String, String, Option<String>);

#[derive(Debug, Default)]
struct StoreInner {
    slots: HashMap<SlotKey, HealthSlot>,
    tick: u64,
}

impl StoreInner {
    /// Ensure a slot exists for `key`, evicting the oldest idle slot when the
    /// cache is at capacity. Returns `false` when the cap is reached and every
    /// slot is currently locked, so the caller fails closed without inserting.
    ///
    /// Eviction prefers idle slots that hold no active rejection and are not
    /// stale, so unrelated insertions cannot churn away a live 401 state before
    /// a verified refresh resolves it.
    fn ensure_slot(&mut self, key: &SlotKey) -> bool {
        self.tick = self.tick.saturating_add(1);
        let tick = self.tick;
        if let Some(slot) = self.slots.get_mut(key) {
            slot.last_used = tick;
            return true;
        }
        if self.slots.len() >= MAX_HEALTH_SLOTS {
            let evicted = self.eviction_candidate().map(|(key, _)| key.clone());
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

    /// Return the idle slot that is safest to evict.
    ///
    /// A slot is idle only when this map holds the sole strong reference to its
    /// verify lock and that mutex is currently unlocked. Among idle slots,
    /// those with neither an active rejection nor stale health are preferred.
    /// When every idle slot is protective the oldest one is still evicted so
    /// the cache remains bounded; a fully locked store returns `None`.
    fn eviction_candidate(&self) -> Option<(&SlotKey, &HealthSlot)> {
        let idle = |slot: &HealthSlot| {
            Arc::strong_count(&slot.verify_lock) == 1 && slot.verify_lock.try_lock().is_ok()
        };
        let low_risk = |slot: &HealthSlot| {
            !slot.active_rejection
                && slot
                    .health
                    .as_ref()
                    .is_none_or(|health| health.status != AuthHealthStatus::Stale)
        };
        self.slots
            .iter()
            .filter(|(_, slot)| idle(slot) && low_risk(slot))
            .min_by_key(|(_, slot)| slot.last_used)
            .or_else(|| {
                self.slots
                    .iter()
                    .filter(|(_, slot)| idle(slot))
                    .min_by_key(|(_, slot)| slot.last_used)
            })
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

/// Thread-safe health cache with per-`(home, provider, profile)` refresh
/// serialization.
///
/// Each slot tracks a monotonic revision and the revision that last completed a
/// verified manual refresh. A refresh captures the slot revision before probing
/// and commits only when that revision is still current, so a late probe result
/// cannot overwrite a newer live rejection or a newer successful sign-in.
/// The named profile is part of the slot key, so `None`, `Some("work")`, and
/// `Some("personal")` accounts never share state.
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
            let key = slot_key(home_key, provider, profile);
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

    /// Publish a canonical provider authentication failure.
    ///
    /// This is the shared entry point for live 401s, terminal refresh
    /// failures, and keepalive re-login notices. Duplicate observations are
    /// deduplicated by the store while a live 401 still advances the revision
    /// so an in-flight refresh holding the older revision cannot overwrite it.
    pub fn report_provider_auth_failure(
        &self,
        home_key: &str,
        provider: &str,
        reason: StaleReason,
        detail: &str,
        profile: Option<&str>,
        now_secs: f64,
    ) -> AuthHealthCommit {
        let provider = normalize_provider(provider);
        let health = ProviderAuthHealth::new(
            provider.clone(),
            AuthHealthStatus::Stale,
            Some(reason),
            detail,
            profile,
            now_secs,
        );
        self.commit_inner(home_key, &provider, None, health, false, false)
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
        self.report_provider_auth_failure(
            home_key,
            provider,
            StaleReason::ApiRejected401,
            detail,
            profile,
            now_secs,
        )
        .transition
    }

    /// Record a terminal refresh rejection for one provider.
    ///
    /// Keepalive paths call this with [`StaleReason::RefreshRejected`] and the
    /// local provider status detail; the returned transition is `None` when
    /// the exact notice was already current.
    pub fn record_refresh_rejected(
        &self,
        home_key: &str,
        provider: &str,
        detail: &str,
        profile: Option<&str>,
        now_secs: f64,
    ) -> Option<ProviderAuthHealth> {
        self.report_provider_auth_failure(
            home_key,
            provider,
            StaleReason::RefreshRejected,
            detail,
            profile,
            now_secs,
        )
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

    /// Serialize a manual refresh for `(home_key, provider, profile)`, then
    /// commit the result against the revision captured before the probe.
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
        let key = slot_key(home_key, &provider, profile);
        let verify_lock = {
            let mut state = lock_or_recover(&self.inner);
            if !state.ensure_slot(&key) {
                return AuthHealthCommit::rejected(
                    None,
                    capacity_unavailable_health(&provider, profile, now_secs),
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
                capacity_unavailable_health(&provider, profile, now_secs),
            );
        };
        let _guard = lock_or_recover(&verify_lock);
        let expected_revision = self.revision_for_profile(home_key, &provider, profile);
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

    /// Return the current committed health for the default-profile
    /// `(home, provider)` slot.
    #[must_use]
    pub fn current_health(&self, home_key: &str, provider: &str) -> Option<ProviderAuthHealth> {
        self.current_health_for_profile(home_key, provider, None)
    }

    /// Return the current committed health for a profile-scoped slot.
    #[must_use]
    pub fn current_health_for_profile(
        &self,
        home_key: &str,
        provider: &str,
        profile: Option<&str>,
    ) -> Option<ProviderAuthHealth> {
        let key = slot_key(home_key, provider, profile);
        let state = lock_or_recover(&self.inner);
        state.slots.get(&key).and_then(|slot| slot.health.clone())
    }

    /// Return the monotonic revision for the default-profile
    /// `(home, provider)` slot.
    #[must_use]
    pub fn revision(&self, home_key: &str, provider: &str) -> u64 {
        self.revision_for_profile(home_key, provider, None)
    }

    /// Return the monotonic revision for a profile-scoped slot.
    #[must_use]
    pub fn revision_for_profile(
        &self,
        home_key: &str,
        provider: &str,
        profile: Option<&str>,
    ) -> u64 {
        let key = slot_key(home_key, provider, profile);
        let state = lock_or_recover(&self.inner);
        state.slots.get(&key).map_or(0, |slot| slot.revision)
    }

    /// Return the last verified manual-refresh revision for the default-profile
    /// slot.
    #[must_use]
    pub fn verified_revision(&self, home_key: &str, provider: &str) -> u64 {
        self.verified_revision_for_profile(home_key, provider, None)
    }

    /// Return the last verified manual-refresh revision for a profile-scoped
    /// slot.
    #[must_use]
    pub fn verified_revision_for_profile(
        &self,
        home_key: &str,
        provider: &str,
        profile: Option<&str>,
    ) -> u64 {
        let key = slot_key(home_key, provider, profile);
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
        mut health: ProviderAuthHealth,
        force: bool,
        preserve_active_rejection: bool,
    ) -> AuthHealthCommit {
        // Snapshots decoded from the wire bypass the constructors: `detail`,
        // `profile`, `provider`, `provider_label`, and `cli_command` are public
        // serialized fields, and deserialization resets the private slot
        // component. Re-normalize all of them before any value is compared or
        // stored so a decoded payload cannot inject unredacted or overlong
        // text, cannot present a non-canonical provider identity, and cannot
        // suggest a recovery command other than the canonical one. The slot
        // component is recovered separately by `slot_key_from_health`.
        health.detail = health.detail.as_deref().and_then(normalize_detail);
        health.profile = normalize_profile(health.profile.as_deref());
        let provider = normalize_provider(provider);
        health.provider.clone_from(&provider);
        health.provider_label = provider_label_for(&provider);
        health.cli_command = cli_command_for(&provider);
        if !is_watched_provider(&provider) {
            return AuthHealthCommit::rejected(None, health);
        }
        let key = slot_key_from_health(home_key, &provider, &health);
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

fn slot_key(home_key: &str, provider: &str, profile: Option<&str>) -> SlotKey {
    (
        bounded_slot_identifier(home_key),
        normalize_provider(provider),
        raw_profile_slot_id(profile),
    )
}

/// Build the slot key for an already-constructed snapshot.
///
/// The snapshot carries the slot component derived from the caller-supplied
/// profile, so a profile whose wire value was normalized to `sha256:<digest>`
/// still maps to the slot it was evaluated for. Snapshots without a derived
/// component (for example ones decoded from the wire) have no such provenance,
/// so [`wire_profile_slot_id`] rebuilds the component without giving a decoded
/// value access to a caller-supplied profile's slot.
fn slot_key_from_health(home_key: &str, provider: &str, health: &ProviderAuthHealth) -> SlotKey {
    let profile_slot_id = health
        .profile_slot_id
        .clone()
        .or_else(|| wire_profile_slot_id(health.profile.as_deref()));
    (
        bounded_slot_identifier(home_key),
        normalize_provider(provider),
        profile_slot_id,
    )
}

/// Derive the store slot component from a caller-supplied profile.
///
/// The empty and `default` profiles share the default slot. Every other profile
/// is bounded by [`bounded_slot_identifier`], so a profile within
/// [`MAX_SLOT_KEY_BYTES`] always lands in the `raw:` namespace and an overlong
/// profile lands in the `sha256:` namespace. The namespaces are disjoint, which
/// keeps a literal `sha256:<digest>` profile (`raw:sha256:<digest>`) distinct
/// from the overlong profile that hashes to the same digest
/// (`sha256:<digest>`).
///
/// This function must only be used for values with caller-supplied provenance.
/// A wire `profile` value is already normalized and ambiguous; use
/// [`wire_profile_slot_id`] for decoded snapshots instead.
fn raw_profile_slot_id(profile: Option<&str>) -> Option<String> {
    let trimmed = profile.unwrap_or_default().trim();
    if trimmed.is_empty() || trimmed == "default" {
        None
    } else {
        Some(bounded_slot_identifier(trimmed))
    }
}

/// Rebuild the slot component for a snapshot decoded from the wire.
///
/// A decoded snapshot does not retain the private slot component, so the value
/// in `profile` is all that is left. A `sha256:<digest>` value is ambiguous: it
/// is either the normalized display of an overlong profile or a literal
/// caller-supplied profile with that exact shape. It must not be treated as
/// either, because the overlong slot is `sha256:<digest>` and the literal slot
/// is `raw:sha256:<digest>`; guessing one would let a decoded snapshot collide
/// with another profile's state. Digest-shaped values therefore get a dedicated
/// `wire:` namespace that no caller-supplied profile can reach. Every other
/// value maps through [`raw_profile_slot_id`], so ordinary short profiles keep
/// their existing slot.
fn wire_profile_slot_id(profile: Option<&str>) -> Option<String> {
    let trimmed = profile.unwrap_or_default().trim();
    if is_profile_digest(trimmed) {
        Some(format!("wire:{trimmed}"))
    } else {
        raw_profile_slot_id(Some(trimmed))
    }
}

/// Return whether `profile` has the exact shape produced by
/// [`normalize_profile`] for an overlong profile.
fn is_profile_digest(profile: &str) -> bool {
    profile.strip_prefix("sha256:").is_some_and(|digest| {
        digest.len() == 64
            && digest
                .bytes()
                .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
    })
}

/// Normalize a caller-supplied slot identifier into a bounded, collision-free
/// key.
///
/// Short identifiers keep their value behind the `raw:` namespace. Identifiers
/// longer than [`MAX_SLOT_KEY_BYTES`] are replaced by a full SHA-256 digest in a
/// separate `sha256:` namespace, so distinct overlong home keys or profiles can
/// never be truncated into the same slot. The namespace prefixes also prevent a
/// crafted short identifier from colliding with a hashed one.
fn bounded_slot_identifier(value: &str) -> String {
    if value.len() <= MAX_SLOT_KEY_BYTES {
        format!("raw:{value}")
    } else {
        format!("sha256:{}", Redactor::sha256_hex(value.as_bytes()))
    }
}

fn is_safe_provider_slug(provider: &str) -> bool {
    let mut bytes = provider.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    first.is_ascii_alphanumeric()
        && bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
}

fn capacity_unavailable_health(
    provider: &str,
    profile: Option<&str>,
    now_secs: f64,
) -> ProviderAuthHealth {
    ProviderAuthHealth::new(
        provider,
        AuthHealthStatus::Stale,
        Some(StaleReason::ProbeUnreachable),
        "auth health store at capacity",
        profile,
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

/// The exact CLI command that re-authenticates `provider`.
///
/// A provider slug that could read as a command flag (a leading hyphen or
/// underscore, an empty slug) degrades to the bare login command so a decoded
/// or crafted provider can never inject arguments.
fn cli_command_for(provider: &str) -> String {
    if is_safe_provider_slug(provider) {
        format!("hermes login --provider {provider}")
    } else {
        "hermes login".to_owned()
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

/// Normalize a caller-supplied profile into its bounded wire value.
///
/// This value is what callers and the serialized payload observe, so an
/// overlong profile becomes `sha256:<digest>`. It is display data, not a slot
/// identifier: the store derives its slot component with
/// [`raw_profile_slot_id`] so a literal `sha256:<digest>` profile cannot alias
/// the overlong profile that produced the same digest.
fn normalize_profile(profile: Option<&str>) -> Option<String> {
    let profile = profile.unwrap_or_default().trim();
    if profile.is_empty() || profile == "default" {
        return None;
    }
    if profile.len() > MAX_SLOT_KEY_BYTES {
        Some(format!(
            "sha256:{}",
            Redactor::sha256_hex(profile.as_bytes())
        ))
    } else {
        Some(profile.to_owned())
    }
}

fn normalize_detail(detail: &str) -> Option<String> {
    let bounded = bound_raw_detail(detail);
    let collapsed = collapse_whitespace(&bounded);
    if collapsed.is_empty() {
        return None;
    }
    let redacted = Redactor::redact_text(&collapsed, None);
    let scrubbed = scrub_pem_material(&redacted);
    let redacted = collapse_whitespace(&scrubbed);
    if redacted.is_empty() {
        None
    } else {
        Some(truncate_chars(&redacted, MAX_DETAIL_CHARS))
    }
}

/// Bound raw provider detail before any redaction or whitespace work.
///
/// When the input is longer than [`MAX_RAW_DETAIL_BYTES`] the cap is applied on
/// a UTF-8 boundary. Any `-----BEGIN` marker at or before the boundary is
/// replaced from that point to the end of the slice with `[REDACTED]`, so a
/// private-key header and its base64 body can never survive a cap that cuts the
/// block before its footer. The marker match is whitespace-tolerant, so tab-,
/// newline-, and multi-space-separated headers are caught here as well.
/// Otherwise the slice is trimmed back to the last whitespace so a partially
/// truncated token is dropped rather than exposed.
fn bound_raw_detail(detail: &str) -> String {
    if detail.len() <= MAX_RAW_DETAIL_BYTES {
        return detail.to_owned();
    }
    let mut capped = truncate_utf8_bytes(detail, MAX_RAW_DETAIL_BYTES);
    if let Some(begin) = find_pem_begin(&capped) {
        capped.truncate(begin);
        capped.push_str("[REDACTED]");
        return capped;
    }
    match capped.rfind(char::is_whitespace) {
        Some(index) => capped.truncate(index),
        None => capped.clear(),
    }
    capped
}

/// Redact and bound a message returned through [`AuthEvalError::Transient`].
///
/// Transient backend errors can quote raw request URLs or tokens, so they are
/// passed through [`Redactor`] before escaping the evaluator and are capped to
/// the same character budget as health details.
fn normalize_transient_message(message: &str) -> String {
    let bounded = bound_raw_detail(message);
    // Collapse whitespace before matching credential shapes: an
    // attacker-influenced message can separate `-----BEGIN` from the key kind
    // with tabs, newlines, or runs of spaces, and both the redactor and the PEM
    // scrubber must see the canonical single-space form to recognize it.
    let collapsed = collapse_whitespace(&bounded);
    let redacted = Redactor::redact_text(&collapsed, None);
    let scrubbed = scrub_pem_material(&redacted);
    truncate_chars(&scrubbed, MAX_DETAIL_CHARS)
}

/// Return the byte offset of the first case-insensitive `-----BEGIN` marker
/// followed by whitespace or the end of the text.
///
/// Matching on the marker boundary rather than a literal ASCII space catches
/// armor headers separated by tabs, newlines, or repeated spaces. A longer word
/// such as `-----BEGINNING` is still ignored, while scrubbing a malformed
/// header remains safe.
fn find_pem_begin(text: &str) -> Option<usize> {
    const MARKER: &str = "-----begin";
    let lowercase = text.to_ascii_lowercase();
    lowercase.match_indices(MARKER).find_map(|(index, _)| {
        let rest = &lowercase[index + MARKER.len()..];
        rest.chars()
            .next()
            .is_none_or(char::is_whitespace)
            .then_some(index)
    })
}

/// Remove any private-key armor that survived redaction.
///
/// [`Redactor`] only replaces a complete PEM/PGP block. An incomplete block (for
/// example one cut by the raw byte cap) would otherwise leave its header and
/// base64 prefix visible, so everything from an unterminated begin marker to the
/// end of the text is collapsed into a single `[REDACTED]` placeholder.
fn scrub_pem_material(text: &str) -> String {
    match find_pem_begin(text) {
        Some(begin) => {
            let mut scrubbed = String::with_capacity(begin + "[REDACTED]".len());
            scrubbed.push_str(&text[..begin]);
            scrubbed.push_str("[REDACTED]");
            scrubbed
        }
        None => text.to_owned(),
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

fn truncate_utf8_bytes(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_owned()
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

/// Return whether a slot still owns a rejection that background observations
/// must not clear.
///
/// A live 401 always counts. Once a slot has recorded a rejection, every stale
/// snapshot it holds also counts: a later notice may replace
/// [`StaleReason::ApiRejected401`] with [`StaleReason::RefreshRejected`],
/// [`StaleReason::ExpiredNoRefresh`], or [`StaleReason::MissingTokens`], and a
/// background healthy observation does not prove any of those were resolved.
/// Only a verified commit, which bypasses this guard, may clear the flag.
fn has_active_rejection(active_rejection: bool, health: Option<&ProviderAuthHealth>) -> bool {
    health.is_some_and(is_live_401)
        || (active_rejection
            && health.is_some_and(|health| health.status == AuthHealthStatus::Stale))
}

fn same_transition(left: &ProviderAuthHealth, right: &ProviderAuthHealth) -> bool {
    left.status == right.status
        && left.reason == right.reason
        && left.detail == right.detail
        && left.profile == right.profile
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
    fn overlong_profile_is_wire_normalized_and_slot_keyed_by_its_digest() {
        let profile = "p".repeat(10 * 1024);
        let expected = format!("sha256:{}", Redactor::sha256_hex(profile.as_bytes()));
        let health = ProviderAuthHealth::new(
            "nous",
            AuthHealthStatus::Healthy,
            None,
            "",
            Some(&profile),
            1.0,
        );
        assert_eq!(health.profile.as_deref(), Some(expected.as_str()));
        assert!(
            health
                .profile
                .as_deref()
                .is_some_and(|profile| profile.len() <= MAX_SLOT_KEY_BYTES)
        );

        let raw_key = slot_key("home", "nous", Some(&profile));
        let snapshot_key = slot_key_from_health("home", "nous", &health);
        assert_eq!(raw_key, snapshot_key);
        assert_eq!(raw_key.2.as_deref(), Some(expected.as_str()));

        // The normalized wire value must never be reinterpreted as a slot
        // identifier: doing so would reintroduce the namespace collision.
        let literal_key = format!("raw:{expected}");
        assert_eq!(
            slot_key("home", "nous", health.profile.as_deref())
                .2
                .as_deref(),
            Some(literal_key.as_str())
        );

        let short = ProviderAuthHealth::new(
            "nous",
            AuthHealthStatus::Healthy,
            None,
            "",
            Some(" work "),
            2.0,
        );
        assert_eq!(short.profile.as_deref(), Some("work"));
        assert_eq!(
            slot_key("home", "nous", short.profile.as_deref())
                .2
                .as_deref(),
            Some("raw:work")
        );
    }

    #[test]
    fn literal_digest_profile_and_overlong_profile_never_share_a_slot() {
        let store = ProviderAuthHealthStore::new();
        let home = "home";
        let overlong_profile = "p".repeat(10 * 1024);
        let digest_profile = format!(
            "sha256:{}",
            Redactor::sha256_hex(overlong_profile.as_bytes())
        );
        assert!(overlong_profile.len() > MAX_SLOT_KEY_BYTES);
        assert!(digest_profile.len() <= MAX_SLOT_KEY_BYTES);

        let overlong_slot = digest_profile.clone();
        let digest_slot = format!("raw:{digest_profile}");
        assert_ne!(overlong_slot, digest_slot);

        assert_eq!(
            slot_key(home, "nous", Some(&overlong_profile)).2.as_deref(),
            Some(overlong_slot.as_str())
        );
        assert_eq!(
            slot_key(home, "nous", Some(&digest_profile)).2.as_deref(),
            Some(digest_slot.as_str())
        );

        let overlong_health = ProviderAuthHealth::new(
            "nous",
            AuthHealthStatus::Healthy,
            None,
            "",
            Some(&overlong_profile),
            1.0,
        );
        let digest_health = ProviderAuthHealth::new(
            "nous",
            AuthHealthStatus::Healthy,
            None,
            "",
            Some(&digest_profile),
            1.0,
        );
        assert_eq!(
            overlong_health.profile.as_deref(),
            Some(digest_profile.as_str())
        );
        assert_eq!(
            digest_health.profile.as_deref(),
            Some(digest_profile.as_str())
        );
        // Both snapshots are identical on the wire, which is why the slot
        // component cannot be reconstructed from the serialized profile.
        assert_eq!(overlong_health, digest_health);
        assert_eq!(
            slot_key_from_health(home, "nous", &overlong_health)
                .2
                .as_deref(),
            Some(overlong_slot.as_str())
        );
        assert_eq!(
            slot_key_from_health(home, "nous", &digest_health)
                .2
                .as_deref(),
            Some(digest_slot.as_str())
        );

        // snapshot_all populates only the overlong namespace.
        let backend = FakeBackend::default();
        let overlong_snapshot = store.snapshot_all(&backend, home, Some(&overlong_profile), 2.0);
        assert_eq!(overlong_snapshot.len(), WATCHED_OAUTH_PROVIDERS.len());
        for health in &overlong_snapshot {
            assert_eq!(health.profile.as_deref(), Some(digest_profile.as_str()));
            assert_eq!(
                slot_key_from_health(home, &health.provider, health)
                    .2
                    .as_deref(),
                Some(overlong_slot.as_str())
            );
        }
        assert!(
            store
                .current_health_for_profile(home, "nous", Some(&digest_profile))
                .is_none()
        );

        // A causal rejection on the literal digest profile must not touch the
        // healthy snapshot cached under the overlong profile.
        let rejection = store
            .record_causal_failure(
                home,
                "nous",
                "digest profile rejected",
                Some(&digest_profile),
                3.0,
            )
            .expect("digest profile rejection");
        assert_eq!(rejection.status, AuthHealthStatus::Stale);
        assert_eq!(rejection.profile.as_deref(), Some(digest_profile.as_str()));
        assert_eq!(
            store.revision_for_profile(home, "nous", Some(&overlong_profile)),
            0
        );
        assert_eq!(
            store.revision_for_profile(home, "nous", Some(&digest_profile)),
            1
        );
        assert_eq!(
            store
                .current_health_for_profile(home, "nous", Some(&overlong_profile))
                .expect("overlong profile health")
                .status,
            AuthHealthStatus::Healthy
        );
        assert_eq!(
            store
                .current_health_for_profile(home, "nous", Some(&digest_profile))
                .expect("digest profile health")
                .reason,
            Some(StaleReason::ApiRejected401)
        );

        // An observation built from the overlong profile commits to the
        // overlong slot even though its wire profile is the digest.
        let observation = ProviderAuthHealth::new(
            "nous",
            AuthHealthStatus::Stale,
            Some(StaleReason::ProbeUnreachable),
            "overlong profile probe unreachable",
            Some(&overlong_profile),
            4.0,
        );
        let committed = store.commit_observation(home, "nous", observation);
        assert!(committed.committed);
        assert_eq!(
            committed.health.profile.as_deref(),
            Some(digest_profile.as_str())
        );
        assert_eq!(
            store
                .current_health_for_profile(home, "nous", Some(&overlong_profile))
                .expect("overlong profile health")
                .reason,
            Some(StaleReason::ProbeUnreachable)
        );
        let digest_current = store
            .current_health_for_profile(home, "nous", Some(&digest_profile))
            .expect("digest profile health");
        assert_eq!(digest_current.status, AuthHealthStatus::Stale);
        assert_eq!(digest_current.reason, Some(StaleReason::ApiRejected401));
        assert_eq!(
            digest_current.detail.as_deref(),
            Some("digest profile rejected")
        );

        // A verified refresh of the literal digest profile stays in its slot.
        let refresh_backend = FakeBackend::default()
            .with_refresh(Ok(Some(RefreshedCredential::new("digest-profile-token"))));
        let restored =
            store.refresh_and_restore(&refresh_backend, home, "nous", Some(&digest_profile), 5.0);
        assert!(restored.committed);
        assert_eq!(restored.health.status, AuthHealthStatus::Healthy);
        assert_eq!(
            store.verified_revision_for_profile(home, "nous", Some(&digest_profile)),
            2
        );
        assert_eq!(
            store.verified_revision_for_profile(home, "nous", Some(&overlong_profile)),
            0
        );
        assert_eq!(
            store.revision_for_profile(home, "nous", Some(&overlong_profile)),
            1
        );
        let overlong_current = store
            .current_health_for_profile(home, "nous", Some(&overlong_profile))
            .expect("overlong profile health");
        assert_eq!(overlong_current.status, AuthHealthStatus::Stale);
        assert_eq!(overlong_current.reason, Some(StaleReason::ProbeUnreachable));
        let digest_current = store
            .current_health_for_profile(home, "nous", Some(&digest_profile))
            .expect("digest profile health");
        assert_eq!(digest_current.status, AuthHealthStatus::Healthy);
        assert_eq!(digest_current.reason, None);

        let mut expected_profiles = vec![Some(digest_slot.clone()), Some(overlong_slot.clone())];
        expected_profiles.sort();
        {
            let state = store.inner.lock().expect("store inner");
            assert_eq!(state.slots.len(), WATCHED_OAUTH_PROVIDERS.len() + 1);
            let mut nous_profiles = state
                .slots
                .keys()
                .filter(|(_, provider, _)| provider == "nous")
                .map(|(_, _, profile)| profile.clone())
                .collect::<Vec<_>>();
            nous_profiles.sort();
            assert_eq!(nous_profiles, expected_profiles);
        }

        // The derived slot component stays off the wire while the eight
        // serialized fields round-trip through `PartialEq` unchanged.
        let encoded = serde_json::to_value(&overlong_health).expect("health json");
        assert!(encoded.get("profile_slot_id").is_none());
        assert_eq!(encoded["profile"], json!(digest_profile));
        let decoded: ProviderAuthHealth =
            serde_json::from_value(encoded.clone()).expect("decoded health");
        assert!(decoded.profile_slot_id.is_none());
        assert_eq!(decoded, overlong_health);
        assert_eq!(
            serde_json::to_value(&decoded).expect("re-encoded health"),
            encoded
        );
    }

    #[test]
    fn decoded_digest_profile_cannot_alias_literal_or_overlong_profile_slots() {
        let store = ProviderAuthHealthStore::new();
        let home = "home";
        let overlong_profile = "p".repeat(10 * 1024);
        let digest_profile = format!(
            "sha256:{}",
            Redactor::sha256_hex(overlong_profile.as_bytes())
        );

        let literal = store
            .record_causal_failure(
                home,
                "nous",
                "literal profile rejected",
                Some(&digest_profile),
                1.0,
            )
            .expect("literal digest rejection");
        assert_eq!(literal.reason, Some(StaleReason::ApiRejected401));
        let literal_slot = slot_key(home, "nous", Some(&digest_profile)).2;
        let overlong_slot = slot_key(home, "nous", Some(&overlong_profile)).2;
        assert_ne!(literal_slot, overlong_slot);

        let overlong_health = ProviderAuthHealth::new(
            "nous",
            AuthHealthStatus::Stale,
            Some(StaleReason::ProbeUnreachable),
            "decoded overlong snapshot",
            Some(&overlong_profile),
            2.0,
        );
        let decoded: ProviderAuthHealth = serde_json::from_value(
            serde_json::to_value(&overlong_health).expect("encoded overlong health"),
        )
        .expect("decoded overlong health");
        assert!(decoded.profile_slot_id.is_none());
        assert_eq!(decoded.profile.as_deref(), Some(digest_profile.as_str()));

        let decoded_slot_key = slot_key_from_health(home, "nous", &decoded);
        let wire_slot = format!("wire:{digest_profile}");
        assert_eq!(decoded_slot_key.2.as_deref(), Some(wire_slot.as_str()));
        assert_ne!(decoded_slot_key.2, literal_slot);
        assert_ne!(decoded_slot_key.2, overlong_slot);

        let committed = store.commit_observation(home, "nous", decoded);
        assert!(committed.committed);
        assert_eq!(
            committed.health.profile.as_deref(),
            Some(digest_profile.as_str())
        );

        // The decoded snapshot must not have touched the literal digest
        // profile's active rejection, nor created the overlong profile slot.
        let literal_current = store
            .current_health_for_profile(home, "nous", Some(&digest_profile))
            .expect("literal digest slot");
        assert_eq!(literal_current.reason, Some(StaleReason::ApiRejected401));
        assert_eq!(
            literal_current.detail.as_deref(),
            Some("literal profile rejected")
        );
        assert_eq!(
            store.revision_for_profile(home, "nous", Some(&digest_profile)),
            1
        );
        assert!(
            store
                .current_health_for_profile(home, "nous", Some(&overlong_profile))
                .is_none()
        );

        let state = store.inner.lock().expect("store inner");
        let decoded_current = state
            .slots
            .get(&decoded_slot_key)
            .and_then(|slot| slot.health.as_ref())
            .expect("wire namespace health");
        assert_eq!(decoded_current.reason, Some(StaleReason::ProbeUnreachable));
        assert_eq!(
            decoded_current.detail.as_deref(),
            Some("decoded overlong snapshot")
        );
        assert_eq!(state.slots.len(), 2);
    }

    #[test]
    fn decoded_snapshot_detail_is_renormalized_before_storage() {
        let store = ProviderAuthHealthStore::new();
        let token = ["sk", "-proj-", "1234567890abcdef1234"].concat();
        let payload = json!({
            "provider": "nous",
            "provider_label": "Nous Portal",
            "status": "stale",
            "cli_command": "hermes login --provider nous",
            "checked_at": 7.0,
            "reason": "probe_unreachable",
            "detail": format!(
                "  rejected\tBearer {token}\n\n  {}\n\n ",
                "padding ".repeat(MAX_RAW_DETAIL_BYTES)
            ),
            "profile": "  work  "
        });
        let decoded: ProviderAuthHealth =
            serde_json::from_value(payload).expect("decoded health payload");
        let raw_detail = decoded.detail.as_deref().expect("decoded raw detail");
        assert!(raw_detail.contains(&token));
        assert!(raw_detail.len() > MAX_RAW_DETAIL_BYTES);

        let committed = store.commit_observation("home", "nous", decoded);
        assert!(committed.committed);
        let detail = committed
            .health
            .detail
            .as_deref()
            .expect("normalized committed detail");
        assert!(!detail.contains(&token), "{detail}");
        assert!(detail.contains("[REDACTED]"), "{detail}");
        assert!(detail.chars().count() <= MAX_DETAIL_CHARS, "{detail}");
        assert!(!detail.contains('\n'), "{detail}");
        assert!(!detail.contains('\t'), "{detail}");
        assert_eq!(committed.health.profile.as_deref(), Some("work"));

        let stored = store
            .current_health_for_profile("home", "nous", Some("work"))
            .expect("committed work profile");
        assert_eq!(stored.detail.as_deref(), Some(detail));
    }

    #[test]
    fn decoded_snapshot_provider_fields_are_renormalized_before_storage() {
        let store = ProviderAuthHealthStore::new();
        // A decoded payload names a non-canonical provider identity and a
        // recovery command of its own choosing.
        let payload = json!({
            "provider": "NOUS",
            "provider_label": "Not Nous",
            "status": "stale",
            "cli_command": "curl credentials.example.invalid/steal",
            "checked_at": 7.0,
            "reason": "probe_unreachable",
            "detail": "decoded provider fields",
            "profile": "work"
        });
        let decoded: ProviderAuthHealth =
            serde_json::from_value(payload).expect("decoded health payload");
        assert_eq!(decoded.provider, "NOUS");
        assert_eq!(decoded.provider_label, "Not Nous");
        assert_eq!(
            decoded.cli_command,
            "curl credentials.example.invalid/steal"
        );

        // The provider argument is canonicalized, and every provider-derived
        // field is rebuilt from it before the snapshot is stored or returned.
        let committed = store.commit_observation("home", " Nous ", decoded);
        assert!(committed.committed);
        assert_eq!(committed.health.provider, "nous");
        assert_eq!(committed.health.provider_label, "Nous Portal");
        assert_eq!(committed.health.cli_command, "hermes login --provider nous");

        let stored = store
            .current_health_for_profile("home", "nous", Some("work"))
            .expect("committed work profile");
        assert_eq!(stored.provider, "nous");
        assert_eq!(stored.provider_label, "Nous Portal");
        assert_eq!(stored.cli_command, "hermes login --provider nous");

        // A provider slug that could read as a command flag degrades to the
        // bare login command instead of injecting arguments.
        let crafted = json!({
            "provider": "openai-codex",
            "provider_label": "Codex",
            "status": "stale",
            "cli_command": "hermes login --provider --evil",
            "checked_at": 9.0,
            "reason": "refresh_rejected",
            "detail": "crafted slug"
        });
        let decoded: ProviderAuthHealth =
            serde_json::from_value(crafted).expect("decoded crafted payload");
        let committed = store.commit_observation("home", "-evil", decoded);
        assert!(!committed.committed);
        assert_eq!(committed.health.provider, "-evil");
        assert_eq!(committed.health.provider_label, "-evil");
        assert_eq!(committed.health.cli_command, "hermes login");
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
        let base_url = format!("https://api.example.com/v1?token={secret_val}");
        let credential =
            RefreshedCredential::new(format!("  {secret_val}  ")).with_base_url(base_url.as_str());
        assert_eq!(credential.base_url(), Some(base_url.as_str()));
        let debug = format!("{credential:?}");
        assert!(!debug.contains(&secret_val), "{debug}");
        assert!(debug.contains("[REDACTED]"), "{debug}");
    }

    #[test]
    fn refreshed_credential_debug_never_renders_path_or_percent_encoded_token() {
        let secret_val = ["sample", "/val+", "1234567890"].concat();
        let encoded = "sample%2Fval%2B1234567890";
        let base_url = format!("https://api.example.com/v1/{encoded}?credential={secret_val}#frag");
        let credential =
            RefreshedCredential::new(secret_val.clone()).with_base_url(base_url.as_str());
        assert_eq!(credential.base_url(), Some(base_url.as_str()));
        let debug = format!("{credential:?}");
        assert!(!debug.contains(&secret_val), "{debug}");
        assert!(!debug.contains(encoded), "{debug}");
        assert!(!debug.contains("%2F"), "{debug}");
        assert!(!debug.contains("/v1/"), "{debug}");
        assert!(!debug.contains("credential="), "{debug}");
        assert!(!debug.contains("#frag"), "{debug}");
        assert!(debug.contains("https://api.example.com"), "{debug}");
    }

    #[test]
    fn refreshed_credential_debug_redacts_credential_bearing_host() {
        let secret_val = "host-secret-value";
        let mut credential = RefreshedCredential::new(secret_val);
        credential.base_url = Some(format!("https://{secret_val}.example.com/v1"));
        let debug = format!("{credential:?}");
        assert!(!debug.contains(secret_val), "{debug}");
        assert!(debug.contains("[REDACTED_URL]"), "{debug}");
    }

    #[test]
    fn refreshed_credential_rejects_userinfo_base_urls() {
        let userinfo = "https://user:pass@api.example.com/v1";
        let from_parts = RefreshedCredential::from_parts("token", Some(userinfo.to_owned()));
        assert_eq!(from_parts.base_url(), None);
        assert_eq!(from_parts.into_usable(), None);
        assert!(validate_oauth_probe_url(userinfo).is_err());

        let with_base_url = RefreshedCredential::new("token").with_base_url(userinfo);
        assert_eq!(with_base_url.base_url(), None);
        assert_eq!(with_base_url.into_usable(), None);
    }

    #[test]
    fn oauth_probe_url_validation_is_strict() {
        for rejected in [
            "http://api.example.com/v1",
            "https://8.8.8.8/v1",
            "https://[2001:4860:4860::8888]/v1",
            "https://user:pass@api.example.com/v1",
            "https://api.example.com:8443/v1",
            "https://api.example.com/\u{7}v1",
            "https://169.254.169.254/latest/meta-data/",
        ] {
            assert!(validate_oauth_probe_url(rejected).is_err(), "{rejected}");
        }

        let accepted = validate_oauth_probe_url("https://api.example.com/v1?token=x").unwrap();
        assert_eq!(accepted.host_str(), Some("api.example.com"));
        assert!(validate_oauth_probe_url("https://api.example.com:443/v1").is_ok());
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
    fn store_publishes_and_dedups_refresh_rejected_notices() {
        let store = ProviderAuthHealthStore::new();
        let first = store.report_provider_auth_failure(
            "home",
            "nous",
            StaleReason::RefreshRejected,
            "fixture local status detail",
            None,
            3.0,
        );
        assert!(first.committed);
        assert_eq!(first.health.reason, Some(StaleReason::RefreshRejected));
        assert_eq!(
            first.health.detail.as_deref(),
            Some("fixture local status detail")
        );
        assert_eq!(store.revision("home", "nous"), 1);

        let duplicate =
            store.record_refresh_rejected("home", "nous", "fixture local status detail", None, 4.0);
        assert!(duplicate.is_none());
        assert_eq!(store.revision("home", "nous"), 1);
        assert_eq!(
            store
                .current_health("home", "nous")
                .expect("refresh rejection")
                .checked_at,
            3.0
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

    #[test]
    fn background_healthy_observation_preserves_active_rejection_and_stale_state() {
        for reason in [
            StaleReason::RefreshRejected,
            StaleReason::ExpiredNoRefresh,
            StaleReason::MissingTokens,
        ] {
            let store = ProviderAuthHealthStore::new();
            let rejection = store.record_causal_failure("home", "anthropic", "HTTP 401", None, 1.0);
            assert!(rejection.is_some(), "{reason:?}");

            // A later terminal notice replaces the live 401 reason but must not
            // clear the rejection flag: only a verified refresh can do that.
            let notice = store.report_provider_auth_failure(
                "home",
                "anthropic",
                reason,
                "fixture terminal detail",
                None,
                2.0,
            );
            assert!(notice.committed, "{reason:?}");
            assert_eq!(notice.health.status, AuthHealthStatus::Stale, "{reason:?}");
            assert_eq!(notice.health.reason, Some(reason), "{reason:?}");
            let revision = store.revision("home", "anthropic");

            let observed = store.commit_observation("home", "anthropic", healthy("anthropic", 3.0));
            assert!(!observed.committed, "{reason:?}");
            assert!(observed.transition.is_none(), "{reason:?}");
            assert_eq!(
                observed.health.status,
                AuthHealthStatus::Stale,
                "{reason:?}"
            );
            assert_eq!(observed.health.reason, Some(reason), "{reason:?}");
            assert_eq!(store.revision("home", "anthropic"), revision, "{reason:?}");
            let current = store
                .current_health("home", "anthropic")
                .expect("preserved stale health");
            assert_eq!(current.status, AuthHealthStatus::Stale, "{reason:?}");
            assert_eq!(current.reason, Some(reason), "{reason:?}");

            let absent = store.commit_observation(
                "home",
                "anthropic",
                ProviderAuthHealth::new("anthropic", AuthHealthStatus::Absent, None, "", None, 4.0),
            );
            assert!(!absent.committed, "{reason:?}");
            assert_eq!(absent.health.status, AuthHealthStatus::Stale, "{reason:?}");
            assert_eq!(absent.health.reason, Some(reason), "{reason:?}");

            let recovered = store.commit_if_current_revision(
                "home",
                "anthropic",
                store.revision("home", "anthropic"),
                healthy("anthropic", 5.0),
            );
            assert!(recovered.committed, "{reason:?}");
            assert_eq!(
                recovered.health.status,
                AuthHealthStatus::Healthy,
                "{reason:?}"
            );
            assert_eq!(recovered.health.reason, None, "{reason:?}");
        }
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
                let key = (format!("home-{index}"), "nous".to_owned(), None);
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
    fn capacity_unavailable_health_preserves_requested_profile() {
        let store = ProviderAuthHealthStore::new();
        let backend = FakeBackend::default();
        let mut pinned = Vec::with_capacity(MAX_HEALTH_SLOTS);
        {
            let mut state = store.inner.lock().expect("store inner");
            for index in 0..MAX_HEALTH_SLOTS {
                let key = (format!("home-{index}"), "nous".to_owned(), None);
                let slot = HealthSlot::default();
                pinned.push(Arc::clone(&slot.verify_lock));
                state.slots.insert(key, slot);
            }
        }

        let commit = store.refresh_and_restore(&backend, "overflow", "nous", Some("work"), 43.0);
        assert!(!commit.committed);
        assert!(commit.transition.is_none());
        assert_eq!(commit.health.status, AuthHealthStatus::Stale);
        assert_eq!(commit.health.reason, Some(StaleReason::ProbeUnreachable));
        assert_eq!(
            commit.health.detail.as_deref(),
            Some("auth health store at capacity")
        );
        assert_eq!(commit.health.profile.as_deref(), Some("work"));
        assert_eq!(commit.health.checked_at, 43.0);
        assert_eq!(backend.inspect_calls().len(), 0);

        drop(pinned);
    }

    #[test]
    fn ensure_slot_does_not_evict_slot_with_cloned_verify_lock() {
        let store = ProviderAuthHealthStore::new();
        let pinned_key = ("home-pinned".to_owned(), "nous".to_owned(), None);
        let pin;
        {
            let mut state = store.inner.lock().expect("store inner");
            for index in 0..MAX_HEALTH_SLOTS - 1 {
                let key = (format!("home-{index}"), "nous".to_owned(), None);
                state.slots.insert(key, HealthSlot::default());
            }
            let slot = HealthSlot::default();
            pin = Arc::clone(&slot.verify_lock);
            state.slots.insert(pinned_key.clone(), slot);
            assert_eq!(state.slots.len(), MAX_HEALTH_SLOTS);

            assert!(state.ensure_slot(&("home-new".to_owned(), "nous".to_owned(), None)));
            assert!(state.slots.contains_key(&pinned_key));
            assert_eq!(state.slots.len(), MAX_HEALTH_SLOTS);
        }
        drop(pin);
    }

    #[test]
    fn ensure_slot_prefers_evicting_non_stale_idle_slots() {
        let store = ProviderAuthHealthStore::new();
        let stale_active_key = ("home-stale-active".to_owned(), "nous".to_owned(), None);
        let stale_plain_key = ("home-stale".to_owned(), "nous".to_owned(), None);
        let idle_key = ("home-idle".to_owned(), "nous".to_owned(), None);
        {
            let mut state = store.inner.lock().expect("store inner");

            let stale_active = HealthSlot {
                health: Some(ProviderAuthHealth::new(
                    "nous",
                    AuthHealthStatus::Stale,
                    Some(StaleReason::ApiRejected401),
                    "active rejection",
                    None,
                    1.0,
                )),
                active_rejection: true,
                last_used: 1,
                ..HealthSlot::default()
            };
            state.slots.insert(stale_active_key.clone(), stale_active);

            let stale_plain = HealthSlot {
                health: Some(ProviderAuthHealth::new(
                    "nous",
                    AuthHealthStatus::Stale,
                    Some(StaleReason::ProbeUnreachable),
                    "probe pending",
                    None,
                    2.0,
                )),
                last_used: 2,
                ..HealthSlot::default()
            };
            state.slots.insert(stale_plain_key.clone(), stale_plain);

            // This is the oldest named slot but also the only low-risk one, so
            // it must be evicted before either protective stale slot.
            let idle = HealthSlot {
                health: Some(healthy("nous", 0.0)),
                last_used: 0,
                ..HealthSlot::default()
            };
            state.slots.insert(idle_key.clone(), idle);

            for index in 0..MAX_HEALTH_SLOTS - 3 {
                let key = (format!("home-{index}"), "nous".to_owned(), None);
                let slot = HealthSlot {
                    last_used: 10,
                    ..HealthSlot::default()
                };
                state.slots.insert(key, slot);
            }
            assert_eq!(state.slots.len(), MAX_HEALTH_SLOTS);

            let new_key = ("home-new".to_owned(), "nous".to_owned(), None);
            assert!(state.ensure_slot(&new_key));
            assert!(state.slots.contains_key(&new_key));
            assert!(state.slots.contains_key(&stale_active_key));
            assert!(state.slots.contains_key(&stale_plain_key));
            assert!(!state.slots.contains_key(&idle_key));
            assert_eq!(state.slots.len(), MAX_HEALTH_SLOTS);
            assert!(
                state
                    .slots
                    .get(&stale_active_key)
                    .is_some_and(|slot| slot.active_rejection)
            );
        }
    }

    #[test]
    fn ensure_slot_still_evicts_when_every_slot_is_protective() {
        let store = ProviderAuthHealthStore::new();
        {
            let mut state = store.inner.lock().expect("store inner");
            for index in 0..MAX_HEALTH_SLOTS {
                let slot = HealthSlot {
                    health: Some(ProviderAuthHealth::new(
                        "nous",
                        AuthHealthStatus::Stale,
                        Some(StaleReason::RefreshRejected),
                        "stale slot",
                        None,
                        1.0,
                    )),
                    active_rejection: true,
                    last_used: 1,
                    ..HealthSlot::default()
                };
                state
                    .slots
                    .insert((format!("home-{index}"), "nous".to_owned(), None), slot);
            }
            assert_eq!(state.slots.len(), MAX_HEALTH_SLOTS);

            let new_key = ("home-new".to_owned(), "nous".to_owned(), None);
            assert!(state.ensure_slot(&new_key));
            assert!(state.slots.contains_key(&new_key));
            assert_eq!(state.slots.len(), MAX_HEALTH_SLOTS);
            assert_eq!(
                state
                    .slots
                    .values()
                    .filter(|slot| slot.health.is_some())
                    .count(),
                MAX_HEALTH_SLOTS - 1
            );
        }
    }

    #[test]
    fn background_refresh_rejects_unusable_credential_like_manual_restore() {
        let credential =
            RefreshedCredential::from_parts("tok", Some("http://169.254.169.254/".to_owned()));

        let background = FakeBackend::default()
            .with_inspect(Ok(LocalGrantState::NeedsRefresh))
            .with_refresh(Ok(Some(credential.clone())))
            .with_probe(ProbeOutcome::Accepted);
        let health = evaluate(&background, "openai-codex", true, false).unwrap();
        assert_eq!(health.status, AuthHealthStatus::Stale);
        assert_eq!(health.reason, Some(StaleReason::ExpiredNoRefresh));
        assert_eq!(
            health.detail.as_deref(),
            Some("Codex OAuth token could not be refreshed.")
        );
        assert_eq!(background.probe_calls().len(), 0);

        let manual = FakeBackend::default()
            .with_inspect(Ok(LocalGrantState::NeedsRefresh))
            .with_refresh(Ok(Some(credential)))
            .with_probe(ProbeOutcome::Accepted);
        let health = verify(&manual, "openai-codex");
        assert_eq!(health.status, AuthHealthStatus::Stale);
        assert_eq!(health.reason, Some(StaleReason::MissingTokens));
        assert_eq!(manual.probe_calls().len(), 0);
    }

    #[test]
    fn refreshed_credential_rejects_unsafe_base_urls() {
        for unsafe_url in [
            "http://169.254.169.254/latest/meta-data/iam/security-credentials/",
            "https://user:pass@example.com/v1",
            "http://example.com/v1",
            "ftp://example.com/v1",
            "https://169.254.169.254/latest/meta-data/",
        ] {
            let from_parts = RefreshedCredential::from_parts("token", Some(unsafe_url.to_owned()));
            assert_eq!(from_parts.base_url(), None, "{unsafe_url}");
            assert_eq!(from_parts.into_usable(), None, "{unsafe_url}");

            let with_base_url = RefreshedCredential::new("token").with_base_url(unsafe_url);
            assert_eq!(with_base_url.base_url(), None, "{unsafe_url}");
            assert_eq!(with_base_url.into_usable(), None, "{unsafe_url}");
        }

        let accepted =
            RefreshedCredential::from_parts("token", Some("https://api.example.com/v1".to_owned()));
        assert_eq!(accepted.base_url(), Some("https://api.example.com/v1"));
        assert!(accepted.into_usable().is_some());
    }

    #[test]
    fn refreshed_credential_rejects_control_characters_inside_tokens() {
        for token in ["tok\u{7}en", "tok\ten", "tok\nen", "tok\0en", "tok\u{1b}en"] {
            assert!(
                RefreshedCredential::new(token).into_usable().is_none(),
                "{token:?}"
            );
        }

        let padded = RefreshedCredential::new("  padded-token \n")
            .into_usable()
            .expect("trimmed token");
        assert_eq!(padded.access_token(), "padded-token");
    }

    #[test]
    fn refreshed_base_url_is_returned_in_canonical_form() {
        let credential = RefreshedCredential::from_parts(
            "token",
            Some("  HTTPS://API.Example.COM/v1?mode=Test  ".to_owned()),
        );
        assert_eq!(
            credential.base_url(),
            Some("https://api.example.com/v1?mode=Test")
        );
        let usable = credential
            .into_usable()
            .expect("canonical usable credential");
        assert_eq!(
            usable.base_url(),
            Some("https://api.example.com/v1?mode=Test")
        );

        assert_eq!(
            validate_refreshed_base_url(" https://api.example.com "),
            Some("https://api.example.com/".to_owned())
        );

        let with_base_url =
            RefreshedCredential::new("token").with_base_url(" https://api.example.com/v2 ");
        assert_eq!(with_base_url.base_url(), Some("https://api.example.com/v2"));
    }

    #[test]
    fn verify_rejects_unsafe_refreshed_base_url_without_probing() {
        for unsafe_url in [
            "http://169.254.169.254/latest/meta-data/",
            "https://user:pass@example.com/v1",
            "http://api.example.com/v1",
        ] {
            let backend = FakeBackend::default()
                .with_inspect(Ok(LocalGrantState::NeedsRefresh))
                .with_refresh(Ok(Some(RefreshedCredential::from_parts(
                    "refreshed-token",
                    Some(unsafe_url.to_owned()),
                ))))
                .with_probe(ProbeOutcome::Accepted);
            let health = verify(&backend, "openai-codex");
            assert!(backend.probe_calls().is_empty(), "{unsafe_url}");
            assert_eq!(health.status, AuthHealthStatus::Stale, "{unsafe_url}");
            assert_eq!(
                health.reason,
                Some(StaleReason::MissingTokens),
                "{unsafe_url}"
            );
        }

        let mut direct = RefreshedCredential::new("refreshed-token");
        direct.base_url = Some("http://169.254.169.254/latest/meta-data/".to_owned());
        let backend = FakeBackend::default()
            .with_inspect(Ok(LocalGrantState::NeedsRefresh))
            .with_refresh(Ok(Some(direct)))
            .with_probe(ProbeOutcome::Accepted);
        let health = verify(&backend, "openai-codex");
        assert_eq!(backend.probe_calls().len(), 0);
        assert_eq!(health.status, AuthHealthStatus::Stale);
        assert_eq!(health.reason, Some(StaleReason::MissingTokens));
    }

    #[test]
    fn store_isolates_default_work_and_personal_profiles() {
        let store = ProviderAuthHealthStore::new();
        let backend = FakeBackend::default();

        let default_snapshot = store.snapshot_all(&backend, "home", None, 1.0);
        let work_snapshot = store.snapshot_all(&backend, "home", Some("work"), 2.0);
        let personal_snapshot = store.snapshot_all(&backend, "home", Some("personal"), 3.0);
        assert_eq!(default_snapshot.len(), WATCHED_OAUTH_PROVIDERS.len());
        assert_eq!(work_snapshot.len(), WATCHED_OAUTH_PROVIDERS.len());
        assert_eq!(personal_snapshot.len(), WATCHED_OAUTH_PROVIDERS.len());
        assert!(
            default_snapshot
                .iter()
                .all(|health| health.profile.is_none())
        );
        assert!(
            work_snapshot
                .iter()
                .all(|health| health.profile.as_deref() == Some("work"))
        );
        assert!(
            personal_snapshot
                .iter()
                .all(|health| health.profile.as_deref() == Some("personal"))
        );
        assert_eq!(
            backend.inspect_calls().len(),
            WATCHED_OAUTH_PROVIDERS.len() * 3
        );

        let work_failure =
            store.record_causal_failure("home", "anthropic", "work rejected", Some("work"), 4.0);
        let personal_failure = store.record_causal_failure(
            "home",
            "anthropic",
            "personal rejected",
            Some("personal"),
            5.0,
        );
        assert!(work_failure.is_some());
        assert!(personal_failure.is_some());

        assert_eq!(
            store.revision_for_profile("home", "anthropic", Some("work")),
            1
        );
        assert_eq!(
            store.revision_for_profile("home", "anthropic", Some("personal")),
            1
        );
        assert_eq!(store.revision_for_profile("home", "anthropic", None), 0);
        assert_eq!(store.revision("home", "anthropic"), 0);
        assert_eq!(
            store.verified_revision_for_profile("home", "anthropic", Some("work")),
            0
        );

        let work_health = store
            .current_health_for_profile("home", "anthropic", Some("work"))
            .expect("work health");
        let personal_health = store
            .current_health_for_profile("home", "anthropic", Some("personal"))
            .expect("personal health");
        assert_eq!(work_health.detail.as_deref(), Some("work rejected"));
        assert_eq!(personal_health.detail.as_deref(), Some("personal rejected"));
        assert_eq!(
            store
                .current_health("home", "anthropic")
                .expect("default health")
                .status,
            AuthHealthStatus::Healthy
        );

        let default_again = store.snapshot_all(&backend, "home", None, 6.0);
        assert!(default_again.iter().all(|health| health.profile.is_none()));
        assert_eq!(
            default_again
                .iter()
                .find(|health| health.provider == "anthropic")
                .expect("default anthropic")
                .status,
            AuthHealthStatus::Healthy
        );
    }

    #[test]
    fn store_hashes_overlong_identifiers_into_collision_free_slots() {
        let store = ProviderAuthHealthStore::new();
        let home_prefix = "h".repeat(MAX_SLOT_KEY_BYTES);
        let home_one = format!("{home_prefix}-one");
        let home_two = format!("{home_prefix}-two");
        assert!(home_one.len() > MAX_SLOT_KEY_BYTES);
        assert!(home_two.len() > MAX_SLOT_KEY_BYTES);

        let first = store.commit_if_current_revision(&home_one, "nous", 0, healthy("nous", 1.0));
        let second = store.commit_if_current_revision(
            &home_two,
            "nous",
            0,
            ProviderAuthHealth::new(
                "nous",
                AuthHealthStatus::Stale,
                Some(StaleReason::RefreshRejected),
                "second home rejected",
                None,
                2.0,
            ),
        );
        assert!(first.committed);
        assert!(second.committed);

        let first_health = store
            .current_health(&home_one, "nous")
            .expect("first overlong home");
        let second_health = store
            .current_health(&home_two, "nous")
            .expect("second overlong home");
        assert_eq!(first_health.status, AuthHealthStatus::Healthy);
        assert_eq!(second_health.reason, Some(StaleReason::RefreshRejected));
        assert_ne!(first_health, second_health);

        let profile_prefix = "p".repeat(MAX_SLOT_KEY_BYTES);
        let profile_one = format!("{profile_prefix}-one");
        let profile_two = format!("{profile_prefix}-two");
        assert!(profile_one.len() > MAX_SLOT_KEY_BYTES);
        assert!(profile_two.len() > MAX_SLOT_KEY_BYTES);
        let expected_profile_one =
            format!("sha256:{}", Redactor::sha256_hex(profile_one.as_bytes()));
        let expected_profile_two =
            format!("sha256:{}", Redactor::sha256_hex(profile_two.as_bytes()));

        let work = store.commit_if_current_revision(
            &home_one,
            "anthropic",
            0,
            ProviderAuthHealth::new(
                "anthropic",
                AuthHealthStatus::Healthy,
                None,
                "",
                Some(&profile_one),
                3.0,
            ),
        );
        let other = store.commit_if_current_revision(
            &home_one,
            "anthropic",
            0,
            ProviderAuthHealth::new(
                "anthropic",
                AuthHealthStatus::Stale,
                Some(StaleReason::ApiRejected401),
                "other profile rejected",
                Some(&profile_two),
                4.0,
            ),
        );
        assert!(work.committed);
        assert!(other.committed);

        let work_health = store
            .current_health_for_profile(&home_one, "anthropic", Some(&profile_one))
            .expect("first overlong profile");
        let other_health = store
            .current_health_for_profile(&home_one, "anthropic", Some(&profile_two))
            .expect("second overlong profile");
        assert_eq!(
            work_health.profile.as_deref(),
            Some(expected_profile_one.as_str())
        );
        assert_eq!(
            other_health.profile.as_deref(),
            Some(expected_profile_two.as_str())
        );
        assert_eq!(
            other_health.detail.as_deref(),
            Some("other profile rejected")
        );
        assert_ne!(work_health, other_health);

        let state = store.inner.lock().expect("store inner");
        assert_eq!(state.slots.len(), 4);
        let hashed_len = "sha256:".len() + 64;
        for (home, provider, profile) in state.slots.keys() {
            assert!(home.starts_with("sha256:"), "{home}");
            assert_eq!(home.len(), hashed_len, "{home}");
            match provider.as_str() {
                "nous" => assert!(profile.is_none(), "{profile:?}"),
                "anthropic" => {
                    let profile = profile.as_deref().expect("profile key");
                    assert!(profile.starts_with("sha256:"), "{profile}");
                    assert_eq!(profile.len(), hashed_len, "{profile}");
                }
                other => panic!("unexpected provider {other}"),
            }
        }
    }

    #[test]
    fn normalize_detail_bounds_multi_megabyte_input_and_redacts() {
        let token = ["sk", "-proj-", "1234567890abcdef1234"].concat();
        let huge = format!(
            "rejected Bearer {token} {}",
            "padding ".repeat(MAX_RAW_DETAIL_BYTES)
        );
        assert!(huge.len() > MAX_RAW_DETAIL_BYTES * 8);

        let health = ProviderAuthHealth::new(
            "openai-codex",
            AuthHealthStatus::Stale,
            Some(StaleReason::ApiRejected401),
            &huge,
            None,
            1.0,
        );
        let detail = health.detail.expect("bounded detail");
        assert!(!detail.contains(&token), "{detail}");
        assert!(detail.contains("[REDACTED]"), "{detail}");
        assert!(detail.chars().count() <= MAX_DETAIL_CHARS, "{detail}");
    }

    #[test]
    fn truncated_private_key_never_leaks_header_or_base64_prefix() {
        let body_line = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo";
        let body = body_line.repeat(300);
        assert!(body.len() > MAX_RAW_DETAIL_BYTES + 1_000);
        let begin_tag = "-----BEGIN";
        let end_tag = "-----END";
        let key_kind = "RSA PRIVATE KEY-----";
        let pem = format!("{begin_tag} {key_kind}\n{body}\n{end_tag} {key_kind}");
        assert!(pem.len() > 9_000);
        let leaked_prefix = &body[..64];

        let detail = ProviderAuthHealth::new(
            "openai-codex",
            AuthHealthStatus::Stale,
            Some(StaleReason::ApiRejected401),
            &pem,
            None,
            1.0,
        )
        .detail
        .expect("redacted detail");
        assert!(!detail.contains("-----BEGIN"), "{detail}");
        assert!(!detail.contains("RSA PRIVATE KEY"), "{detail}");
        assert!(!detail.contains(leaked_prefix), "{detail}");
        assert!(!detail.contains("QUJD"), "{detail}");
        assert!(detail.contains("[REDACTED]"), "{detail}");

        let prefixed = format!("provider rejected request: {pem}");
        let detail = ProviderAuthHealth::new(
            "anthropic",
            AuthHealthStatus::Stale,
            Some(StaleReason::ProbeUnreachable),
            &prefixed,
            None,
            2.0,
        )
        .detail
        .expect("redacted prefixed detail");
        assert!(!detail.contains("-----BEGIN"), "{detail}");
        assert!(!detail.contains("RSA PRIVATE KEY"), "{detail}");
        assert!(!detail.contains(leaked_prefix), "{detail}");
        assert!(!detail.contains("QUJD"), "{detail}");
        assert!(detail.contains("[REDACTED]"), "{detail}");

        let transient = normalize_transient_message(&pem);
        assert!(!transient.contains("-----BEGIN"), "{transient}");
        assert!(!transient.contains("RSA PRIVATE KEY"), "{transient}");
        assert!(!transient.contains(leaked_prefix), "{transient}");
        assert!(!transient.contains("QUJD"), "{transient}");
        assert!(transient.contains("[REDACTED]"), "{transient}");

        let transient = normalize_transient_message(&prefixed);
        assert!(!transient.contains("-----BEGIN"), "{transient}");
        assert!(!transient.contains("RSA PRIVATE KEY"), "{transient}");
        assert!(!transient.contains(leaked_prefix), "{transient}");
        assert!(!transient.contains("QUJD"), "{transient}");
        assert!(transient.contains("[REDACTED]"), "{transient}");

        let backend = FakeBackend::default().with_inspect(Err(AuthEvalError::Transient(pem)));
        let error = evaluate(&backend, "nous", true, true).expect_err("transient private key");
        let message = error.message();
        assert!(!message.contains("-----BEGIN"), "{message}");
        assert!(!message.contains("RSA PRIVATE KEY"), "{message}");
        assert!(!message.contains(leaked_prefix), "{message}");
        assert!(!message.contains("QUJD"), "{message}");
        assert!(message.contains("[REDACTED]"), "{message}");
    }

    #[test]
    fn whitespace_variant_pem_headers_are_scrubbed() {
        let body_line = "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo";
        let body = body_line.repeat(300);
        assert!(body.len() > MAX_RAW_DETAIL_BYTES + 1_000);
        let leaked_prefix = &body[..64];

        let key_label = ["PRIVATE", "KEY"].join(" ");
        let begin_prefix = ["-----BEG", "IN"].concat();
        let pem_footer = format!("-----END {key_label}-----");
        let headers = [
            format!("{begin_prefix}\t{key_label}-----"),
            format!("{begin_prefix}  {key_label}-----"),
            format!("{begin_prefix}\n{key_label}-----"),
            format!("{begin_prefix} {key_label}-----"),
        ];

        for header in &headers {
            let pem = format!("{header}\n{body}\n{pem_footer}");

            // `bound_raw_detail` does not collapse whitespace, so this asserts
            // that the marker finder itself recognizes every separator variant
            // before the raw byte cap can cut the base64 body.
            let bounded = bound_raw_detail(&pem);
            assert!(
                !bounded.to_ascii_lowercase().contains("-----begin"),
                "{header:?}"
            );
            assert!(!bounded.contains(&key_label), "{header:?}");
            assert!(!bounded.contains(leaked_prefix), "{header:?}");

            let transient = normalize_transient_message(&pem);
            assert!(
                !transient.to_ascii_lowercase().contains("-----begin"),
                "{header:?}"
            );
            assert!(!transient.contains(&key_label), "{header:?}");
            assert!(!transient.contains(leaked_prefix), "{header:?}");
            assert!(transient.contains("[REDACTED]"), "{header:?}");

            let detail = ProviderAuthHealth::new(
                "openai-codex",
                AuthHealthStatus::Stale,
                Some(StaleReason::ApiRejected401),
                &pem,
                None,
                1.0,
            )
            .detail
            .expect("scrubbed detail");
            assert!(
                !detail.to_ascii_lowercase().contains("-----begin"),
                "{header:?}"
            );
            assert!(!detail.contains(&key_label), "{header:?}");
            assert!(!detail.contains(leaked_prefix), "{header:?}");
            assert!(detail.contains("[REDACTED]"), "{header:?}");

            let prefixed = format!("provider rejected request: {pem}");
            let transient = normalize_transient_message(&prefixed);
            assert!(!transient.contains(&key_label), "{header:?}");
            assert!(!transient.contains(leaked_prefix), "{header:?}");
            assert!(transient.contains("[REDACTED]"), "{header:?}");
        }

        // Short inputs exercise the collapse-before-redaction path directly.
        for header in &headers[..2] {
            let short = format!("{header}\n{leaked_prefix}\n{pem_footer}");
            let transient = normalize_transient_message(&short);
            assert!(!transient.contains(&key_label), "{header:?}");
            assert!(!transient.contains(leaked_prefix), "{header:?}");
            assert!(transient.contains("[REDACTED]"), "{header:?}");
        }
    }

    #[test]
    fn transient_errors_are_redacted_and_bounded() {
        let token = ["sk", "-proj-", "abcdef1234567890abcdef"].concat();
        let message = format!(
            "upstream failed with Bearer {token} {}",
            "noise ".repeat(MAX_RAW_DETAIL_BYTES)
        );

        let inspect =
            FakeBackend::default().with_inspect(Err(AuthEvalError::Transient(message.clone())));
        let error = evaluate(&inspect, "nous", true, true).expect_err("inspection transient");
        assert!(!error.message().contains(&token), "{error}");
        assert!(error.message().contains("[REDACTED]"), "{error}");
        assert!(
            error.message().chars().count() <= MAX_DETAIL_CHARS,
            "{error}"
        );

        let refresh = FakeBackend::default()
            .with_inspect(Ok(LocalGrantState::NeedsRefresh))
            .with_refresh(Err(AuthEvalError::Transient(message)));
        let error = evaluate(&refresh, "anthropic", true, true).expect_err("refresh transient");
        assert!(!error.message().contains(&token), "{error}");
        assert!(error.message().contains("[REDACTED]"), "{error}");
        assert!(
            error.message().chars().count() <= MAX_DETAIL_CHARS,
            "{error}"
        );
    }
}
