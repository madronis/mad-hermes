//! Credential rotation and retry policy helpers for provider backends.
#![forbid(unsafe_code)]

use std::cmp::Reverse;
use std::collections::BTreeSet;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use reqwest::header::{HeaderMap, RETRY_AFTER};
use serde::{Deserialize, Serialize};
use time::format_description::well_known::Rfc2822;
use time::{Duration as TimeDuration, OffsetDateTime};
use zeroize::Zeroizing;

/// Provider reset wait beyond which a long first HTTP 429 may rotate immediately.
pub const LIVE_RETRY_WAIT_CAP: Duration = Duration::from_secs(60);

/// Maximum cooldown duration accepted from a provider `Retry-After` header (24 hours).
pub const MAX_RETRY_AFTER_COOLDOWN: Duration = Duration::from_hours(24);

/// Maximum Unicode scalar count retained in a recorded authentication failure reason.
const MAX_AUTH_ERROR_REASON_CHARS: usize = 160;

/// Authentication scheme used by a pooled provider credential.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CredentialAuthType {
    /// Static provider API key sent through the provider's native key header.
    #[default]
    ApiKey,
    /// OAuth access token obtained through a delegated authorization flow.
    OAuth,
    /// Pre-issued bearer token sent through the `Authorization` header.
    BearerToken,
}

/// Lifecycle state of one pooled provider credential.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CredentialState {
    /// Not dead and not in cooldown; still subject to opt-out, blank-key, and
    /// endpoint checks during selection.
    #[default]
    Active,
    /// Temporarily paused after rate limiting or quota exhaustion.
    Exhausted,
    /// Permanently unusable until an operator re-authenticates or replaces it.
    Dead,
}

/// Sanitized record of a terminal authentication failure for one credential.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CredentialAuthError {
    /// Short, sanitized, control-free failure description; never secret material.
    pub reason: String,
    /// Whether an operator must re-authenticate before the credential is usable again.
    pub relogin_required: bool,
    /// Unix timestamp in seconds when the failure was recorded.
    pub recorded_at_epoch_secs: i64,
}

impl CredentialAuthError {
    /// Builds a sanitized record scrubbed against all supplied `secrets` and
    /// standard credential patterns before and after stripping control, bidi,
    /// isolate, and line-separator characters.
    fn sanitized(reason: &str, secrets: &[&str], relogin_required: bool) -> Self {
        let initial = redact_pass(reason, secrets);
        let stripped: String = initial
            .chars()
            .filter(|character| !is_disallowed_reason_char(*character))
            .collect();
        let scrubbed = redact_pass(&stripped, secrets);
        Self {
            reason: scrubbed.chars().take(MAX_AUTH_ERROR_REASON_CHARS).collect(),
            relogin_required,
            recorded_at_epoch_secs: OffsetDateTime::now_utc().unix_timestamp(),
        }
    }
}

const fn is_disallowed_reason_char(character: char) -> bool {
    character.is_control()
        || matches!(
            character,
            '\u{061C}'
                | '\u{200E}'
                | '\u{200F}'
                | '\u{2028}'
                | '\u{2029}'
                | '\u{202A}'..='\u{202E}'
                | '\u{2066}'..='\u{2069}'
        )
}

fn redact_pass(input: &str, secrets: &[&str]) -> String {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for secret in secrets {
        if secret.is_empty() {
            continue;
        }
        for (start, matched) in input.match_indices(secret) {
            spans.push((start, start + matched.len()));
        }
    }
    let replaced = if spans.is_empty() {
        input.to_owned()
    } else {
        spans.sort_unstable_by_key(|&(start, end)| (start, Reverse(end)));
        let mut out = String::with_capacity(input.len());
        let mut cursor = 0;
        let mut pos = 0;
        while pos < spans.len() {
            let (start, mut end) = spans[pos];
            pos += 1;
            while pos < spans.len() && spans[pos].0 < end {
                end = end.max(spans[pos].1);
                pos += 1;
            }
            out.push_str(&input[cursor..start]);
            out.push_str("[REDACTED]");
            cursor = end;
        }
        out.push_str(&input[cursor..]);
        out
    };
    crate::scrub_text(&replaced, None)
}

fn collect_pool_secrets(entries: &[CredentialEntry]) -> Vec<&str> {
    let mut secrets = Vec::with_capacity(entries.len().saturating_mul(2));
    for entry in entries {
        let raw = entry.key.as_str();
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        secrets.push(raw);
        if trimmed != raw {
            secrets.push(trimmed);
        }
    }
    secrets.sort_unstable();
    secrets.dedup();
    secrets
        .sort_unstable_by(|left, right| right.len().cmp(&left.len()).then_with(|| left.cmp(right)));
    secrets
}

/// Aggregate health counts for every credential in a pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CredentialPoolSummary {
    /// Total number of credentials tracked by the pool.
    pub total: usize,
    /// Number of credentials currently active.
    pub active: usize,
    /// Number of credentials temporarily exhausted by an active cooldown.
    pub exhausted: usize,
    /// Number of credentials marked permanently dead.
    pub dead: usize,
    /// Whether every credential is dead, opted out, blank, or holds an expired
    /// OAuth grant, and at least one dead credential needs re-authentication.
    pub relogin_required: bool,
    /// Whether at least one dead credential requires operator re-authentication.
    pub any_relogin_required: bool,
}

/// Non-secret snapshot of one credential-pool row.
///
/// The snapshot deliberately omits the credential value. Callers use it to
/// distinguish permanently dead rows from temporary cooldowns and expired
/// OAuth grants without being able to serialize a pool secret.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CredentialPoolEntry {
    /// Lifecycle state at the snapshot time; dead takes precedence over cooldown.
    pub state: CredentialState,
    /// Authentication scheme used by the row.
    pub auth_type: CredentialAuthType,
    /// Whether the owner opted the row out of selection.
    pub opted_out: bool,
    /// Whether the row holds no non-whitespace credential value.
    pub blank: bool,
    /// Whether an OAuth grant has a positive expiry at or before the snapshot time.
    pub oauth_expired: bool,
}

impl CredentialPoolEntry {
    /// Return whether the row is permanently dead.
    #[must_use]
    pub fn is_dead(self) -> bool {
        self.state == CredentialState::Dead
    }

    /// Return whether the row is temporarily cooling down, rather than dead.
    #[must_use]
    pub fn is_exhausted(self) -> bool {
        self.state == CredentialState::Exhausted
    }

    /// Return whether the row uses an OAuth grant.
    #[must_use]
    pub fn is_oauth(self) -> bool {
        self.auth_type == CredentialAuthType::OAuth
    }

    /// Return whether the row can serve a request at the snapshot time.
    #[must_use]
    pub fn is_available(self) -> bool {
        self.state == CredentialState::Active
            && !self.opted_out
            && !self.blank
            && !self.oauth_expired
    }
}

/// One credential and the constraints under which it may serve a provider session.
#[derive(Clone)]
pub struct PooledCredential {
    key: Zeroizing<String>,
    base_url: Option<String>,
    opted_out: bool,
    auth_type: CredentialAuthType,
    dead: bool,
    last_auth_error: Option<CredentialAuthError>,
    expires_at_epoch_secs: Option<i64>,
    id: Option<String>,
}

/// Returns `raw` with URL userinfo, query, fragment, and embedded secret patterns
/// or credential values scrubbed so debug output cannot leak secrets.
fn debug_redacted_base_url(raw: &str, key: &str) -> String {
    let rendered = if let Ok(mut parsed) = url::Url::parse(raw) {
        if parsed.host().is_none() && raw.contains('@') {
            return "[REDACTED]".to_owned();
        }
        if (!parsed.username().is_empty() || parsed.password().is_some())
            && (parsed.set_password(None).is_err() || parsed.set_username("").is_err())
        {
            return "[REDACTED]".to_owned();
        }
        parsed.set_query(None);
        parsed.set_fragment(None);
        parsed.to_string()
    } else {
        if raw.contains('@') {
            return "[REDACTED]".to_owned();
        }
        raw.to_owned()
    };
    let trimmed = key.trim();
    let mut secrets: Vec<&str> = Vec::with_capacity(2);
    if !trimmed.is_empty() {
        secrets.push(key);
        if trimmed != key {
            secrets.push(trimmed);
        }
        secrets.sort_unstable_by(|left, right| {
            right.len().cmp(&left.len()).then_with(|| left.cmp(right))
        });
    }
    redact_pass(&rendered, &secrets)
}

impl std::fmt::Debug for PooledCredential {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let base_url = self
            .base_url
            .as_deref()
            .map(|url| debug_redacted_base_url(url, self.key.as_str()));
        formatter
            .debug_struct("PooledCredential")
            .field("key", &"[REDACTED]")
            .field("base_url", &base_url)
            .field("opted_out", &self.opted_out)
            .field("auth_type", &self.auth_type)
            .field("dead", &self.dead)
            .field("last_auth_error", &self.last_auth_error)
            .field("expires_at_epoch_secs", &self.expires_at_epoch_secs)
            .field("id", &self.id)
            .finish()
    }
}

/// Production Nous inference hosts: sign-in stores what the Portal names on either of them.
pub const NOUS_INFERENCE_HOSTS: [&str; 2] = [
    "inference-api.nousresearch.com",
    "welcome-api.nousresearch.com",
];
/// Inference endpoint a signed-in Nous account uses by default.
pub const DEFAULT_NOUS_INFERENCE_URL: &str = "https://inference-api.nousresearch.com/v1";
/// Inference endpoint an anonymous (guest) sign-in uses by default; the paid host refuses it.
pub const DEFAULT_NOUS_WELCOME_URL: &str = "https://welcome-api.nousresearch.com/v1";

/// The `(scheme, host, port)` of `url` when an HTTP request can be sent to it.
fn http_origin(url: &str) -> Option<(String, String, u16)> {
    let parsed = url::Url::parse(url.trim()).ok()?;
    let scheme = parsed.scheme().to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return None;
    }
    let host = parsed
        .host_str()?
        .trim_end_matches('.')
        .to_ascii_lowercase();
    if host.is_empty() {
        return None;
    }
    Some((scheme, host, parsed.port_or_known_default()?))
}

/// Which inference URL a Nous sign-in stored may receive its bearer.
///
/// `stored` is the `inference_base_url` of a stored sign-in or pool row;
/// `None` when the row has none. The profile's `NOUS_INFERENCE_BASE_URL`
/// (`override_url`) wins over any stored URL, as it does when a session first
/// picks its route: otherwise a key rotation would move a session on a staging
/// host to production. `unscoped` says the caller could not read its
/// profile's override (a multiplexed call without the profile's secret
/// scope): a URL no request can use, or plain http to a production host, is
/// then taken as stored, and nothing is overridden. Without an override, an
/// https URL on a production host is taken as stored, any port included; any
/// other URL gives the production default, or the guest host for an
/// anonymous sign-in, which the paid host refuses.
///
/// Checked where a request takes its destination and never written back:
/// profiles that share the root sign-in have different overrides.
#[must_use]
pub fn usable_inference_url(
    stored: Option<&str>,
    override_url: Option<&str>,
    unscoped: bool,
    guest: bool,
) -> Option<String> {
    let stored = stored.map(str::trim).filter(|stored| !stored.is_empty())?;
    let origin = http_origin(stored);
    let override_url = if unscoped {
        match &origin {
            Some((scheme, host, _))
                if scheme == "https" || !NOUS_INFERENCE_HOSTS.contains(&host.as_str()) =>
            {
                return Some(stored.to_owned());
            }
            _ => None,
        }
    } else {
        override_url
    };
    if let Some(override_url) = override_url
        && http_origin(override_url).is_some()
    {
        return Some(override_url.trim().trim_end_matches('/').to_owned());
    }
    if let Some((scheme, host, _)) = &origin
        && scheme == "https"
        && NOUS_INFERENCE_HOSTS.contains(&host.as_str())
    {
        return Some(stored.to_owned());
    }
    Some(
        if guest {
            DEFAULT_NOUS_WELCOME_URL
        } else {
            DEFAULT_NOUS_INFERENCE_URL
        }
        .to_owned(),
    )
}

/// Whether `base_url` is the stored Nous route or the one a request may use from it.
#[must_use]
pub fn is_nous_route(
    base_url: &str,
    stored: Option<&str>,
    override_url: Option<&str>,
    unscoped: bool,
    guest: bool,
) -> bool {
    let normalized = base_url.trim().trim_end_matches('/');
    let stored_route = stored.map(|stored| stored.trim().trim_end_matches('/'));
    stored_route == Some(normalized)
        || usable_inference_url(stored, override_url, unscoped, guest)
            .is_some_and(|usable| usable.trim_end_matches('/') == normalized)
}

impl PooledCredential {
    /// The base URL a Nous row's requests use, after checking the URL stored with the row.
    #[must_use]
    pub fn runtime_base_url(
        &self,
        override_url: Option<&str>,
        unscoped: bool,
        guest: bool,
    ) -> Option<String> {
        usable_inference_url(self.base_url.as_deref(), override_url, unscoped, guest)
    }

    /// Construct an endpoint-unconstrained, opted-in credential.
    pub fn new(key: Zeroizing<String>) -> Self {
        Self {
            key,
            base_url: None,
            opted_out: false,
            auth_type: CredentialAuthType::ApiKey,
            dead: false,
            last_auth_error: None,
            expires_at_epoch_secs: None,
            id: None,
        }
    }

    /// Tag this credential with its durable pool-row identity.
    #[must_use]
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// Returns the durable pool-row identity, when the row carries one.
    #[must_use]
    pub fn id(&self) -> Option<&str> {
        self.id.as_deref()
    }

    /// Restrict this credential to a provider base URL or one of its descendants.
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        let normalized = base_url.into();
        let normalized = normalized.trim().trim_end_matches('/').to_owned();
        self.base_url = (!normalized.is_empty()).then_some(normalized);
        self
    }

    /// Mark whether the credential's owner opted it out of pool selection.
    #[must_use]
    pub fn with_opted_out(mut self, opted_out: bool) -> Self {
        self.opted_out = opted_out;
        self
    }

    /// Select the authentication scheme used when presenting this credential.
    #[must_use]
    pub fn with_auth_type(mut self, auth_type: CredentialAuthType) -> Self {
        self.auth_type = auth_type;
        self
    }

    /// Record the OAuth grant expiry as Unix epoch seconds.
    ///
    /// Non-positive values are ignored so a sentinel zero cannot make a grant
    /// look expired before it was ever refreshed. API-key credentials do not
    /// use this field.
    #[must_use]
    pub fn with_expires_at_epoch_secs(mut self, expires_at_epoch_secs: i64) -> Self {
        self.expires_at_epoch_secs = (expires_at_epoch_secs > 0).then_some(expires_at_epoch_secs);
        self
    }

    /// Returns the OAuth grant expiry as Unix epoch seconds, when configured.
    #[must_use]
    pub fn expires_at_epoch_secs(&self) -> Option<i64> {
        self.expires_at_epoch_secs
    }

    /// Returns the authentication scheme used when presenting this credential.
    #[must_use]
    pub fn auth_type(&self) -> CredentialAuthType {
        self.auth_type
    }

    /// Returns whether this credential is marked permanently dead.
    #[must_use]
    pub fn is_dead(&self) -> bool {
        self.dead
    }

    /// Returns the last recorded authentication failure, when one was retained.
    #[must_use]
    pub fn last_auth_error(&self) -> Option<&CredentialAuthError> {
        self.last_auth_error.as_ref()
    }
}

/// Thread-safe round-robin pool of provider credentials.
pub struct CredentialPool {
    /// Credential entries and rotation cursor.
    state: Mutex<PoolState>,
    /// Monotonic and wall-clock anchor used by instant-based state and summary queries.
    clock_origin: ClockOrigin,
}

impl std::fmt::Debug for CredentialPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CredentialPool")
            .field("len", &self.len())
            .finish()
    }
}

/// Mutable credential-pool state.
struct PoolState {
    /// Credentials in rotation order.
    entries: Vec<CredentialEntry>,
    /// Index of the next candidate to inspect.
    cursor: usize,
    /// Rows that are the default profile's, read through the root fallback.
    lent_ids: BTreeSet<String>,
    /// Whether this pool still inherits the default profile's logins. Turning
    /// it off after rows were loaded ends the lending: they may no longer be
    /// used, refreshed, or saved.
    inherits_default_logins: bool,
}

/// Pair of monotonic and wall-clock readings captured when a pool was created.
#[derive(Debug, Clone, Copy)]
struct ClockOrigin {
    /// Monotonic reading captured at pool creation.
    instant: Instant,
    /// Wall-clock reading captured at pool creation.
    utc: OffsetDateTime,
}

impl ClockOrigin {
    /// Captures the current monotonic and wall-clock readings.
    fn now() -> Self {
        Self {
            instant: Instant::now(),
            utc: OffsetDateTime::now_utc(),
        }
    }

    /// Converts a caller-supplied monotonic instant into pool wall-clock time.
    fn utc_at(self, instant: Instant) -> OffsetDateTime {
        let elapsed = instant.saturating_duration_since(self.instant);
        TimeDuration::try_from(elapsed)
            .ok()
            .and_then(|delta| self.utc.checked_add(delta))
            .unwrap_or_else(|| time::PrimitiveDateTime::MAX.assume_utc())
    }
}

/// A credential plus its optional cooldown deadline and terminal failure state.
struct CredentialEntry {
    /// Secret API key, zeroized when dropped.
    key: Zeroizing<String>,
    /// Instant after which the credential may be reused.
    cooldown_until: Option<OffsetDateTime>,
    /// Provider base URL this credential is allowed to serve.
    base_url: Option<String>,
    /// Whether the credential's owner removed it from pool selection.
    opted_out: bool,
    /// Authentication scheme used when presenting this credential.
    auth_type: CredentialAuthType,
    /// Whether an authentication failure permanently disabled this credential.
    dead: bool,
    /// Sanitized record of the failure that marked this credential dead.
    last_auth_error: Option<CredentialAuthError>,
    /// Optional OAuth grant expiry as Unix epoch seconds.
    expires_at_epoch_secs: Option<i64>,
    /// Durable pool-row identity, when the row carries one.
    id: Option<String>,
}

impl CredentialEntry {
    /// Return whether this row is an OAuth grant whose positive expiry has passed.
    fn oauth_expired_at(&self, now_epoch_secs: i64) -> bool {
        self.auth_type == CredentialAuthType::OAuth
            && self
                .expires_at_epoch_secs
                .is_some_and(|expires_at| expires_at > 0 && expires_at <= now_epoch_secs)
    }
    fn serves_endpoint(&self, session_endpoint: &str) -> bool {
        let Some(base_url) = self.base_url.as_deref() else {
            return true;
        };
        let (Ok(base), Ok(endpoint)) = (
            reqwest::Url::parse(base_url),
            reqwest::Url::parse(session_endpoint.trim()),
        ) else {
            return false;
        };
        if base.scheme() != endpoint.scheme()
            || base.port_or_known_default() != endpoint.port_or_known_default()
            || base.username() != endpoint.username()
            || base.password() != endpoint.password()
        {
            return false;
        }
        let (Some(base_host), Some(endpoint_host)) = (base.host_str(), endpoint.host_str()) else {
            return false;
        };
        if !base_host.eq_ignore_ascii_case(endpoint_host) {
            return false;
        }
        let base_path = base.path().trim_end_matches('/');
        let endpoint_path = endpoint.path().trim_end_matches('/');
        endpoint_path == base_path
            || endpoint_path
                .strip_prefix(base_path)
                .is_some_and(|suffix| suffix.starts_with('/'))
    }

    fn usable_at(&self, now: OffsetDateTime) -> bool {
        !self.dead
            && !self.opted_out
            && !self.key.trim().is_empty()
            && !self.oauth_expired_at(now.unix_timestamp())
            && self
                .cooldown_until
                .as_ref()
                .is_none_or(|until| until <= &now)
    }

    /// Returns the lifecycle state of this entry at `now`, with `dead` taking precedence.
    fn state_at(&self, now: OffsetDateTime) -> CredentialState {
        if self.dead {
            CredentialState::Dead
        } else if self
            .cooldown_until
            .as_ref()
            .is_some_and(|until| until > &now)
        {
            CredentialState::Exhausted
        } else {
            CredentialState::Active
        }
    }
}

/// Records a sanitized terminal failure on `entry` and clears any active cooldown.
fn apply_dead_entry(entry: &mut CredentialEntry, auth_error: CredentialAuthError) {
    entry.last_auth_error = Some(auth_error);
    entry.dead = true;
    entry.cooldown_until = None;
}

/// Whether the lending has ended: lent rows exist and inheritance is off.
fn lending_ended(state: &PoolState) -> bool {
    !state.inherits_default_logins
        && state.entries.iter().any(|entry| {
            entry
                .id
                .as_ref()
                .is_some_and(|id| state.lent_ids.contains(id))
        })
}

/// Whether `entry` may serve a request: not a lent row whose lending ended.
fn row_is_lent(state: &PoolState, entry: &CredentialEntry) -> bool {
    lending_ended(state)
        && entry
            .id
            .as_ref()
            .is_some_and(|id| state.lent_ids.contains(id))
}

impl CredentialPool {
    /// Creates an endpoint-unconstrained pool from the supplied API keys.
    pub fn new(keys: Vec<Zeroizing<String>>) -> Self {
        Self::from_credentials(keys.into_iter().map(PooledCredential::new).collect())
    }

    /// Creates a pool whose entries retain their endpoint and opt-out constraints.
    pub fn from_credentials(credentials: Vec<PooledCredential>) -> Self {
        let entries = credentials
            .into_iter()
            .map(|credential| CredentialEntry {
                key: credential.key,
                cooldown_until: None,
                base_url: credential.base_url,
                opted_out: credential.opted_out,
                auth_type: credential.auth_type,
                dead: credential.dead,
                last_auth_error: credential.last_auth_error,
                expires_at_epoch_secs: credential.expires_at_epoch_secs,
                id: credential.id,
            })
            .collect();

        Self {
            state: Mutex::new(PoolState {
                entries,
                cursor: 0,
                lent_ids: BTreeSet::new(),
                inherits_default_logins: true,
            }),
            clock_origin: ClockOrigin::now(),
        }
    }

    /// Record which rows are the default profile's, read through the root
    /// fallback (`load_pool`'s lending snapshot).
    ///
    /// A row that names a source (`env:VAR`) is filled from this profile's
    /// environment, so callers never lend it; the ids here are the rest.
    pub fn set_lent_ids(&self, ids: BTreeSet<String>) {
        let mut state = self.lock_state();
        state.lent_ids = ids;
    }

    /// Record whether this pool still inherits the default profile's logins.
    ///
    /// `auth.inherit_default_logins` turned off after this pool loaded rows of
    /// the default profile ends the lending: they may no longer be used,
    /// refreshed, or saved (a save would put a copy of that login in this
    /// profile). The default profile itself always inherits, so the key does
    /// nothing there.
    pub fn set_inherits_default_logins(&self, inherits: bool) {
        let mut state = self.lock_state();
        state.inherits_default_logins = inherits;
    }

    /// Whether the lending has ended: lent rows exist and inheritance is off.
    #[must_use]
    pub fn lending_ended(&self) -> bool {
        let state = self.lock_state();
        lending_ended(&state)
    }

    /// The row ids a save writes: none of the lent rows, nor an own login
    /// seeded over one of them, once this profile stopped inheriting.
    #[must_use]
    pub fn savable_ids(&self) -> Vec<String> {
        let state = self.lock_state();
        let lending_ended = lending_ended(&state);
        state
            .entries
            .iter()
            .filter_map(|entry| entry.id.as_ref())
            .filter(|id| !lending_ended || !state.lent_ids.contains(*id))
            .cloned()
            .collect()
    }

    /// Returns the next usable endpoint-unconstrained credential in round-robin order.
    ///
    /// Keys whose cooldown has elapsed become eligible again automatically. Dead
    /// credentials and expired OAuth grants are never returned. Returns `None` when
    /// the pool is empty, every key is cooling down, or every key is dead or
    /// expired.
    pub fn next_key(&self) -> Option<Zeroizing<String>> {
        self.next_key_inner(None, &[])
    }

    /// Returns the next usable credential that serves `session_endpoint`.
    ///
    /// Dead credentials and expired OAuth grants are never returned.
    pub fn next_key_for_endpoint(&self, session_endpoint: &str) -> Option<Zeroizing<String>> {
        self.next_key_inner(Some(session_endpoint), &[])
    }

    /// Return a non-secret snapshot of every pool row at the current time.
    #[must_use]
    pub fn entries(&self) -> Vec<CredentialPoolEntry> {
        self.entries_at_epoch_secs(OffsetDateTime::now_utc().unix_timestamp())
    }

    /// Return a non-secret snapshot of every pool row at `now_epoch_secs`.
    ///
    /// The snapshot is read-only and never advances the rotation cursor. Dead
    /// rows remain present so callers can distinguish an all-dead pool from an
    /// empty one; cooldown rows remain present and are classified as
    /// [`CredentialState::Exhausted`].
    #[must_use]
    pub fn entries_at_epoch_secs(&self, now_epoch_secs: i64) -> Vec<CredentialPoolEntry> {
        let state = self.lock_state();
        let now = OffsetDateTime::from_unix_timestamp(now_epoch_secs)
            .unwrap_or_else(|_| OffsetDateTime::now_utc());
        let evaluated_epoch_secs = now.unix_timestamp();
        state
            .entries
            .iter()
            .filter(|entry| !row_is_lent(&state, entry))
            .map(|entry| CredentialPoolEntry {
                state: entry.state_at(now),
                auth_type: entry.auth_type,
                opted_out: entry.opted_out,
                blank: entry.key.trim().is_empty(),
                oauth_expired: entry.oauth_expired_at(evaluated_epoch_secs),
            })
            .collect()
    }

    /// Return whether any non-dead row exists, including one in cooldown.
    #[must_use]
    pub fn has_non_dead(&self) -> bool {
        let state = self.lock_state();
        state
            .entries
            .iter()
            .filter(|entry| !row_is_lent(&state, entry))
            .any(|entry| !entry.dead)
    }

    /// Return whether any row can serve a request at the current time.
    ///
    /// Cooling-down rows are not available to an actual request, but remain
    /// eligible for human-facing provider pickers through [`Self::has_non_dead`].
    #[must_use]
    pub fn has_available(&self) -> bool {
        self.has_available_at_epoch_secs(OffsetDateTime::now_utc().unix_timestamp())
    }

    /// Return whether any row can serve a request at `now_epoch_secs`.
    ///
    /// A dead row, an opt-out, a blank value, an active cooldown, and an
    /// expired OAuth grant are all unavailable.
    #[must_use]
    pub fn has_available_at_epoch_secs(&self, now_epoch_secs: i64) -> bool {
        let state = self.lock_state();
        let now = OffsetDateTime::from_unix_timestamp(now_epoch_secs)
            .unwrap_or_else(|_| OffsetDateTime::now_utc());
        let evaluated_epoch_secs = now.unix_timestamp();
        state.entries.iter().any(|entry| {
            !row_is_lent(&state, entry)
                && !entry.dead
                && !entry.opted_out
                && !entry.key.trim().is_empty()
                && !entry.oauth_expired_at(evaluated_epoch_secs)
                && entry
                    .cooldown_until
                    .as_ref()
                    .is_none_or(|until| until <= &now)
        })
    }

    /// Return every non-dead API-key candidate in rotation order.
    ///
    /// This mirrors the optimistic API-key fallback path: the cursor row is
    /// tried first, followed by the remaining rows. Dead rows, opted-out rows,
    /// blank values, rows using a non-API-key authentication scheme (OAuth
    /// grants and bearer tokens), and rows constrained to a specific endpoint
    /// are skipped: an endpoint-constrained key may only serve that endpoint,
    /// so it must never leak to the provider's default or unrelated endpoints
    /// through an unconstrained candidate list. A cooling-down row is still
    /// returned because API-key fallback selection does not treat a rate limit
    /// as a signed-out credential; callers that need a request-ready key
    /// should use [`Self::next_key`] instead.
    #[must_use]
    pub fn api_key_candidates(&self) -> Vec<Zeroizing<String>> {
        let state = self.lock_state();
        let count = state.entries.len();
        let mut candidates = Vec::with_capacity(count);
        for offset in 0..count {
            let index = (state.cursor.saturating_add(offset)) % count;
            let Some(entry) = state.entries.get(index) else {
                continue;
            };
            if entry.dead
                || entry.opted_out
                || entry.key.trim().is_empty()
                || entry.base_url.is_some()
                || entry.auth_type != CredentialAuthType::ApiKey
                || row_is_lent(&state, entry)
            {
                continue;
            }
            candidates.push(Zeroizing::new(entry.key.as_str().to_owned()));
        }
        candidates
    }

    /// Returns the next usable credential serving `session_endpoint` while
    /// skipping every exact key in `excluded_keys`.
    ///
    /// Used by provider retry loops to avoid immediately reselecting a
    /// credential that failed earlier in the same call while a healthy sibling
    /// remains available. Excluded keys never advance the cursor unless a
    /// different usable key is selected.
    pub(crate) fn next_key_for_endpoint_excluding(
        &self,
        session_endpoint: &str,
        excluded_keys: &[&str],
    ) -> Option<Zeroizing<String>> {
        self.next_key_inner(Some(session_endpoint), excluded_keys)
    }

    /// Whether a usable credential serves `session_endpoint` and is not in
    /// `excluded_keys`, without advancing the cursor or mutating state.
    pub(crate) fn has_usable_key_for_endpoint_excluding(
        &self,
        session_endpoint: &str,
        excluded_keys: &[&str],
    ) -> bool {
        let state = self.lock_state();
        let now = OffsetDateTime::now_utc();
        state.entries.iter().any(|entry| {
            !row_is_lent(&state, entry)
                && entry.usable_at(now)
                && entry.serves_endpoint(session_endpoint)
                && !excluded_keys.contains(&entry.key.as_str())
        })
    }

    fn next_key_inner(
        &self,
        session_endpoint: Option<&str>,
        excluded_keys: &[&str],
    ) -> Option<Zeroizing<String>> {
        let mut state = self.lock_state();
        let now = OffsetDateTime::now_utc();
        let now_epoch_secs = now.unix_timestamp();
        let key_count = state.entries.len();

        for offset in 0..key_count {
            let index = (state.cursor + offset) % key_count;
            let lent = state
                .entries
                .get(index)
                .is_some_and(|entry| row_is_lent(&state, entry));
            let entry = &mut state.entries[index];
            let endpoint_mismatch = match session_endpoint {
                Some(endpoint) => !entry.serves_endpoint(endpoint),
                None => entry.base_url.is_some(),
            };
            let excluded = excluded_keys.contains(&entry.key.as_str());
            if entry.dead
                || entry.opted_out
                || entry.key.trim().is_empty()
                || endpoint_mismatch
                || excluded
                || entry.oauth_expired_at(now_epoch_secs)
                || lent
            {
                continue;
            }

            if entry
                .cooldown_until
                .as_ref()
                .is_some_and(|until| until <= &now)
            {
                entry.cooldown_until = None;
            }

            if entry.cooldown_until.is_none() {
                let key = Zeroizing::new(entry.key.as_str().to_owned());
                state.cursor = (index + 1) % key_count;
                return Some(key);
            }
        }

        None
    }

    /// Whether a long first HTTP 429 should rotate early instead of retrying the failed key.
    ///
    /// A distinct sibling must have a nonblank secret, differ from the failed key, serve the
    /// session endpoint, remain opted in and alive, hold no expired OAuth grant, and have no
    /// active cooldown. The sibling snapshot is strictly read-only: it never advances the
    /// cursor, clears cooldowns, refreshes credentials, or persists authentication state.
    pub fn should_rotate_first_429(
        &self,
        failed_key: &str,
        session_endpoint: &str,
        reset_delay: Option<Duration>,
    ) -> bool {
        if reset_delay.is_none_or(|delay| delay <= LIVE_RETRY_WAIT_CAP) {
            return false;
        }
        let state = self.lock_state();
        let now = OffsetDateTime::now_utc();
        state.entries.iter().any(|entry| {
            !row_is_lent(&state, entry)
                && entry.key.as_str() != failed_key
                && entry.usable_at(now)
                && entry.serves_endpoint(session_endpoint)
        })
    }

    /// Marks every credential equal to `key` as unavailable for `cooldown`.
    ///
    /// Unknown keys are ignored. Unrepresentably large cooldowns remain active
    /// through the maximum representable UTC instant.
    pub fn mark_rate_limited(&self, key: &str, cooldown: Duration) {
        let cooldown_until = match TimeDuration::try_from(cooldown) {
            Ok(duration) => match OffsetDateTime::now_utc().checked_add(duration) {
                Some(until) => until,
                None => time::PrimitiveDateTime::MAX.assume_utc(),
            },
            Err(_) => time::PrimitiveDateTime::MAX.assume_utc(),
        };

        let mut state = self.lock_state();
        for entry in state
            .entries
            .iter_mut()
            .filter(|entry| !entry.dead && entry.key.as_str() == key)
        {
            entry.cooldown_until = Some(cooldown_until);
        }
    }

    /// Returns the shortest remaining cooldown among eligible, non-dead, unexpired
    /// credentials serving `session_endpoint`.
    pub(crate) fn next_cooldown_remaining(&self, session_endpoint: &str) -> Option<Duration> {
        self.next_cooldown_remaining_excluding(session_endpoint, &[])
    }

    /// Returns the shortest remaining cooldown among eligible, non-dead, unexpired
    /// credentials serving `session_endpoint` while skipping `excluded_keys`.
    pub(crate) fn next_cooldown_remaining_excluding(
        &self,
        session_endpoint: &str,
        excluded_keys: &[&str],
    ) -> Option<Duration> {
        let state = self.lock_state();
        let now = OffsetDateTime::now_utc();
        let now_epoch_secs = now.unix_timestamp();
        state
            .entries
            .iter()
            .filter(|entry| {
                !row_is_lent(&state, entry)
                    && !entry.dead
                    && !entry.opted_out
                    && !entry.key.trim().is_empty()
                    && !entry.oauth_expired_at(now_epoch_secs)
                    && entry.serves_endpoint(session_endpoint)
                    && !excluded_keys.contains(&entry.key.as_str())
            })
            .filter_map(|entry| entry.cooldown_until.as_ref())
            .filter(|until| *until > &now)
            .filter_map(|until| std::time::Duration::try_from(*until - now).ok())
            .min()
    }

    /// Returns `true` when no credential may serve this profile.
    ///
    /// Lent rows whose lending ended are not part of the pool's visible view,
    /// matching [`Self::entries`] and the selection APIs.
    pub fn is_empty(&self) -> bool {
        let state = self.lock_state();
        !state
            .entries
            .iter()
            .any(|entry| !row_is_lent(&state, entry))
    }

    /// Returns the number of credentials visible to this profile, including
    /// cooling-down keys and excluding lent rows whose lending ended.
    ///
    /// This matches [`Self::entries`] and the selection APIs; the raw stored
    /// row count includes ended lent rows and is not a usable pool size.
    pub fn len(&self) -> usize {
        let state = self.lock_state();
        state
            .entries
            .iter()
            .filter(|entry| !row_is_lent(&state, entry))
            .count()
    }

    /// Marks the credential at `index` permanently dead and records a sanitized failure.
    ///
    /// The reason is scrubbed against all non-blank raw and trimmed credentials
    /// currently in the pool as well as standard secret patterns, stripped of
    /// control, Unicode bidi/isolate, and line-separator characters (with a
    /// second redaction pass afterward to catch split secrets), and truncated to
    /// at most 160 `char`s. Marking a credential dead also clears any cooldown
    /// because `dead` supersedes [`CredentialState::Exhausted`], and preserves an
    /// existing `relogin_required` flag when the entry is already dead.
    ///
    /// Returns `false` when `index` is out of bounds.
    #[must_use]
    pub fn mark_dead(&self, index: usize, reason: &str, relogin_required: bool) -> bool {
        let mut state = self.lock_state();
        if index >= state.entries.len() {
            return false;
        }
        let merged_relogin = {
            let entry = &state.entries[index];
            relogin_required
                || (entry.dead
                    && entry
                        .last_auth_error
                        .as_ref()
                        .is_some_and(|error| error.relogin_required))
        };
        let auth_error = {
            let secrets = collect_pool_secrets(&state.entries);
            CredentialAuthError::sanitized(reason, &secrets, merged_relogin)
        };
        apply_dead_entry(&mut state.entries[index], auth_error);
        true
    }

    /// Marks every credential whose key exactly equals `key` permanently dead.
    ///
    /// The reason is sanitized once against all pool credentials and recorded on
    /// every matching slot. Marking a credential dead clears its cooldown, and an
    /// already-dead slot retains a previously recorded `relogin_required` flag.
    /// Empty keys and unknown keys are ignored.
    ///
    /// Returns the number of matching slots updated.
    #[must_use]
    pub fn mark_dead_by_key(&self, key: &str, reason: &str, relogin_required: bool) -> usize {
        if key.is_empty() {
            return 0;
        }
        let mut state = self.lock_state();
        let matching_indices: Vec<usize> = state
            .entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.key.as_str() == key)
            .map(|(index, _)| index)
            .collect();
        if matching_indices.is_empty() {
            return 0;
        }
        let (relogin_error, terminal_error) = {
            let secrets = collect_pool_secrets(&state.entries);
            (
                CredentialAuthError::sanitized(reason, &secrets, true),
                CredentialAuthError::sanitized(reason, &secrets, false),
            )
        };
        let mut updated: usize = 0;
        for index in matching_indices {
            let Some(entry) = state.entries.get_mut(index) else {
                continue;
            };
            let merged_relogin = relogin_required
                || (entry.dead
                    && entry
                        .last_auth_error
                        .as_ref()
                        .is_some_and(|error| error.relogin_required));
            let auth_error = if merged_relogin {
                relogin_error.clone()
            } else {
                terminal_error.clone()
            };
            apply_dead_entry(entry, auth_error);
            updated = updated.saturating_add(1);
        }
        updated
    }

    /// Returns a cloned copy of the last authentication failure for `index`.
    ///
    /// Returns `None` when `index` is out of bounds or the credential has no
    /// recorded authentication failure.
    #[must_use]
    pub fn last_auth_error_of(&self, index: usize) -> Option<CredentialAuthError> {
        let state = self.lock_state();
        state
            .entries
            .get(index)
            .and_then(|entry| entry.last_auth_error.clone())
    }

    /// Revives the credential at `index` after re-login, rotation, or reload.
    ///
    /// Clears the dead flag, the recorded authentication failure, and any cooldown.
    ///
    /// Returns `false` when `index` is out of bounds.
    #[must_use]
    pub fn clear_dead(&self, index: usize) -> bool {
        let mut state = self.lock_state();
        let Some(entry) = state.entries.get_mut(index) else {
            return false;
        };
        entry.dead = false;
        entry.last_auth_error = None;
        entry.cooldown_until = None;
        true
    }

    /// Returns the lifecycle state of the credential at `index` at monotonic instant `now`.
    ///
    /// The instant is resolved through the pool's creation-time `ClockOrigin`
    /// monotonic and wall-clock anchor, preserving deterministic tests.
    ///
    /// Returns `None` when `index` is out of bounds.
    #[must_use]
    pub fn state_of(&self, index: usize, now: Instant) -> Option<CredentialState> {
        let evaluated_at = self.clock_origin.utc_at(now);
        let state = self.lock_state();
        let entry = state.entries.get(index)?;
        Some(entry.state_at(evaluated_at))
    }

    /// Returns the authentication scheme configured for the credential at `index`.
    ///
    /// Returns `None` when `index` is out of bounds.
    #[must_use]
    pub fn auth_type_of(&self, index: usize) -> Option<CredentialAuthType> {
        self.lock_state()
            .entries
            .get(index)
            .map(|entry| entry.auth_type)
    }

    /// Returns the number of credentials marked permanently dead.
    #[must_use]
    pub fn dead_count(&self) -> usize {
        self.lock_state()
            .entries
            .iter()
            .filter(|entry| entry.dead)
            .count()
    }

    /// Returns `true` only when the pool is nonempty and every credential is dead.
    #[must_use]
    pub fn all_dead(&self) -> bool {
        let state = self.lock_state();
        !state.entries.is_empty() && state.entries.iter().all(|entry| entry.dead)
    }

    /// Returns aggregate health counts evaluated at live `OffsetDateTime::now_utc()`.
    ///
    /// Cooldowns are compared against the live wall clock, matching
    /// [`Self::next_key`] and [`Self::mark_rate_limited`]. Use
    /// [`Self::summary_at`] for deterministic monotonic-instant queries.
    #[must_use]
    pub fn summary(&self) -> CredentialPoolSummary {
        self.summary_at_utc(OffsetDateTime::now_utc())
    }

    /// Returns aggregate health counts evaluated at monotonic instant `now`.
    ///
    /// The instant is resolved through the pool's creation-time `ClockOrigin`
    /// monotonic and wall-clock anchor, preserving deterministic tests.
    #[must_use]
    pub fn summary_at(&self, now: Instant) -> CredentialPoolSummary {
        self.summary_at_utc(self.clock_origin.utc_at(now))
    }

    /// Returns aggregate health counts evaluated at wall-clock time `now`.
    fn summary_at_utc(&self, now: OffsetDateTime) -> CredentialPoolSummary {
        let state = self.lock_state();
        let now_epoch_secs = now.unix_timestamp();
        let mut summary = CredentialPoolSummary {
            total: state.entries.len(),
            ..CredentialPoolSummary::default()
        };
        let mut any_usable_or_exhausted = false;
        for entry in &state.entries {
            let entry_state = entry.state_at(now);
            match entry_state {
                CredentialState::Active => summary.active = summary.active.saturating_add(1),
                CredentialState::Exhausted => {
                    summary.exhausted = summary.exhausted.saturating_add(1);
                }
                CredentialState::Dead => {
                    summary.dead = summary.dead.saturating_add(1);
                    if entry
                        .last_auth_error
                        .as_ref()
                        .is_some_and(|error| error.relogin_required)
                    {
                        summary.any_relogin_required = true;
                    }
                }
            }
            // The state buckets stay backward compatible: an opted-out, blank,
            // or expired OAuth row can still count as Active or Exhausted even
            // though it can never serve a request, so it must not suppress the
            // re-login signal.
            if entry_state != CredentialState::Dead
                && !entry.opted_out
                && !entry.key.trim().is_empty()
                && !entry.oauth_expired_at(now_epoch_secs)
            {
                any_usable_or_exhausted = true;
            }
        }
        summary.relogin_required =
            summary.total > 0 && !any_usable_or_exhausted && summary.any_relogin_required;
        summary
    }

    /// Locks pool state, recovering the data if a thread panicked while holding it.
    fn lock_state(&self) -> MutexGuard<'_, PoolState> {
        match self.state.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

pub(crate) fn retry_after_delay(headers: &HeaderMap) -> Option<Duration> {
    let raw = headers.get(RETRY_AFTER)?.to_str().ok()?.trim();
    if raw.is_empty() {
        return None;
    }
    if let Ok(seconds) = raw.parse::<f64>() {
        if !seconds.is_finite() || seconds.is_sign_negative() {
            return None;
        }
        let capped = seconds.min(MAX_RETRY_AFTER_COOLDOWN.as_secs_f64());
        return Duration::try_from_secs_f64(capped)
            .ok()
            .map(|delay| delay.min(MAX_RETRY_AFTER_COOLDOWN));
    }
    let reset_at = OffsetDateTime::parse(raw, &Rfc2822).ok()?;
    let delay = std::time::Duration::try_from(reset_at - OffsetDateTime::now_utc())
        .unwrap_or(Duration::ZERO);
    Some(delay.min(MAX_RETRY_AFTER_COOLDOWN))
}

/// Retry limits and exponential-backoff bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetryConfig {
    /// Maximum number of retries after the initial attempt.
    pub max_retries: usize,
    /// Delay before the first retry, in milliseconds.
    pub base_delay_ms: u64,
    /// Maximum delay between attempts, in milliseconds.
    pub max_delay_ms: u64,
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_retries: 3,
            base_delay_ms: 500,
            max_delay_ms: 8_000,
        }
    }
}

/// Returns `true` when an HTTP status represents a transient provider failure.
///
/// Timeouts, throttling responses, and transient upstream or overload errors
/// are considered retryable; client and authentication errors are not.
pub fn is_retryable_status(status: u16) -> bool {
    matches!(status, 408 | 425 | 429 | 500 | 502 | 503 | 504 | 529)
}

/// Computes a deterministic exponential backoff delay for a zero-based attempt.
///
/// Attempt `0` uses `base_delay_ms`; each subsequent attempt doubles the delay
/// until `max_delay_ms` is reached. Extremely large attempts saturate safely.
pub fn compute_backoff(cfg: &RetryConfig, attempt: usize) -> Duration {
    let exponent = match u32::try_from(attempt) {
        Ok(value) => value.min(63),
        Err(_) => 63,
    };
    let multiplier = 1_u64 << exponent;
    let delay_ms = cfg
        .base_delay_ms
        .saturating_mul(multiplier)
        .min(cfg.max_delay_ms);
    Duration::from_millis(delay_ms)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    const AZURE: &str = "https://resource.example.test/openai/v1";
    const PUBLIC: &str = "https://api.example.test/v1";
    const SESSION: &str = "https://resource.example.test/openai/v1/chat/completions";

    fn key(value: &str) -> Zeroizing<String> {
        Zeroizing::new(value.to_owned())
    }

    fn azure(value: &str) -> PooledCredential {
        PooledCredential::new(key(value)).with_base_url(AZURE)
    }

    #[test]
    fn long_first_429_requires_a_distinct_usable_endpoint_sibling() {
        for sibling in [
            PooledCredential::new(key("public")).with_base_url(PUBLIC),
            azure(""),
            azure(" \t"),
            azure("key-az"),
            azure("sibling").with_opted_out(true),
        ] {
            let pool = CredentialPool::from_credentials(vec![azure("key-az"), sibling]);
            assert!(!pool.should_rotate_first_429(
                "key-az",
                SESSION,
                Some(Duration::from_secs(600))
            ));
            assert_eq!(
                pool.next_key_for_endpoint(SESSION)
                    .as_deref()
                    .map(String::as_str),
                Some("key-az")
            );
        }

        let pool = CredentialPool::from_credentials(vec![azure("key-az"), azure("sibling")]);
        pool.mark_rate_limited("sibling", Duration::from_secs(600));
        assert!(!pool.should_rotate_first_429("key-az", SESSION, Some(Duration::from_secs(600))));
    }

    #[test]
    fn early_rotation_snapshot_does_not_mutate_pool_state() {
        let pool = CredentialPool::from_credentials(vec![azure("key-az"), azure("sibling")]);
        assert_eq!(
            pool.next_key_for_endpoint(SESSION)
                .as_deref()
                .map(String::as_str),
            Some("key-az")
        );
        pool.mark_rate_limited("sibling", Duration::ZERO);
        let cursor = pool.lock_state().cursor;

        assert!(pool.should_rotate_first_429("key-az", SESSION, Some(Duration::from_secs(600))));
        assert!(!pool.should_rotate_first_429("key-az", SESSION, Some(LIVE_RETRY_WAIT_CAP)));

        let state = pool.lock_state();
        assert_eq!(state.cursor, cursor);
        assert!(state.entries[1].cooldown_until.is_some());
        drop(state);
        assert_eq!(
            pool.next_key_for_endpoint(SESSION)
                .as_deref()
                .map(String::as_str),
            Some("sibling")
        );
    }

    #[test]
    fn serves_endpoint_normalizes_urls_and_enforces_path_boundaries() {
        let uppercase_with_port = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("key-upper"))
                .with_base_url("HTTPS://RESOURCE.EXAMPLE.TEST:443/openai/v1/"),
        ]);
        assert_eq!(
            uppercase_with_port
                .next_key_for_endpoint(
                    "https://resource.example.test/openai/v1/chat/completions?api-version=2024-02-01"
                )
                .as_deref()
                .map(String::as_str),
            Some("key-upper")
        );
        assert_eq!(
            uppercase_with_port
                .next_key_for_endpoint(
                    "https://resource.example.test:443/openai/v1?api-version=2024-02-01"
                )
                .as_deref()
                .map(String::as_str),
            Some("key-upper")
        );
        assert!(
            uppercase_with_port
                .next_key_for_endpoint(
                    "https://resource.example.test:8443/openai/v1/chat/completions"
                )
                .is_none()
        );
        assert!(
            uppercase_with_port
                .next_key_for_endpoint("http://resource.example.test/openai/v1/chat/completions")
                .is_none()
        );

        let http_default_port = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("key-http")).with_base_url("http://LOCAL.EXAMPLE.TEST:80/v1"),
        ]);
        assert_eq!(
            http_default_port
                .next_key_for_endpoint("http://local.example.test/v1/chat/completions")
                .as_deref()
                .map(String::as_str),
            Some("key-http")
        );

        let public_v1 = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("key-v1")).with_base_url(PUBLIC),
        ]);
        assert_eq!(
            public_v1
                .next_key_for_endpoint("https://api.example.test/v1/chat/completions")
                .as_deref()
                .map(String::as_str),
            Some("key-v1")
        );
        assert!(
            public_v1
                .next_key_for_endpoint("https://api.example.test/v10")
                .is_none()
        );
        assert!(
            public_v1
                .next_key_for_endpoint("https://api.example.test/v10/chat/completions")
                .is_none()
        );
        assert!(public_v1.next_key_for_endpoint("not a valid url").is_none());

        let unparseable_base = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("key-bad")).with_base_url("not a valid url"),
        ]);
        assert!(
            unparseable_base
                .next_key_for_endpoint("not a valid url")
                .is_none()
        );
        assert!(unparseable_base.next_key_for_endpoint(SESSION).is_none());
    }

    #[test]
    fn mark_rate_limited_updates_all_duplicate_key_entries() {
        let pool = CredentialPool::from_credentials(vec![
            azure("key-az"),
            azure("sibling"),
            azure("sibling"),
        ]);
        pool.mark_rate_limited("sibling", Duration::from_secs(600));
        assert!(!pool.should_rotate_first_429("key-az", SESSION, Some(Duration::from_secs(600))));
        assert_eq!(
            pool.next_key_for_endpoint(SESSION)
                .as_deref()
                .map(String::as_str),
            Some("key-az")
        );
        assert_eq!(
            pool.next_key_for_endpoint(SESSION)
                .as_deref()
                .map(String::as_str),
            Some("key-az")
        );

        let dup_only = CredentialPool::from_credentials(vec![azure("key-az"), azure("key-az")]);
        dup_only.mark_rate_limited("key-az", Duration::from_secs(600));
        assert!(dup_only.next_key_for_endpoint(SESSION).is_none());
    }

    #[test]
    fn last_auth_error_of_reports_sanitized_dead_record_and_clears_on_revival() {
        let pool = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("primary-secret")),
            PooledCredential::new(key("sibling-secret")),
        ]);
        assert!(pool.last_auth_error_of(0).is_none());
        assert!(pool.last_auth_error_of(2).is_none());
        assert!(pool.last_auth_error_of(usize::MAX).is_none());

        assert!(pool.mark_dead(0, "rejected sibling-secret", true));
        let error = pool.last_auth_error_of(0).unwrap();
        assert_eq!(error.reason, "rejected [REDACTED]");
        assert!(error.relogin_required);
        assert!(error.recorded_at_epoch_secs > 0);

        assert!(pool.clear_dead(0));
        assert!(pool.last_auth_error_of(0).is_none());
    }

    #[test]
    fn mark_dead_by_key_updates_duplicates_and_preserves_relogin() {
        let pool = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("duplicate-key")),
            azure("untouched"),
            PooledCredential::new(key("duplicate-key")),
            PooledCredential::new(key("sibling-secret")),
        ]);
        pool.mark_rate_limited("duplicate-key", Duration::from_secs(600));
        {
            let state = pool.lock_state();
            assert!(state.entries[0].cooldown_until.is_some());
            assert!(state.entries[2].cooldown_until.is_some());
        }

        assert_eq!(pool.mark_dead_by_key("", "ignored", true), 0);
        assert_eq!(pool.mark_dead_by_key("missing", "ignored", true), 0);
        assert_eq!(
            pool.mark_dead_by_key("duplicate-key", "revoked sibling-secret", true),
            2
        );
        {
            let state = pool.lock_state();
            for index in [0, 2] {
                let entry = &state.entries[index];
                assert!(entry.dead);
                assert!(entry.cooldown_until.is_none());
                let error = entry.last_auth_error.as_ref().unwrap();
                assert_eq!(error.reason, "revoked [REDACTED]");
                assert!(error.relogin_required);
            }
            assert!(!state.entries[1].dead);
            assert!(!state.entries[3].dead);
        }
        assert_eq!(
            pool.state_of(1, Instant::now()),
            Some(CredentialState::Active)
        );

        assert_eq!(
            pool.mark_dead_by_key("duplicate-key", "still revoked", false),
            2
        );
        {
            let state = pool.lock_state();
            let error = state.entries[0].last_auth_error.as_ref().unwrap();
            assert_eq!(error.reason, "still revoked");
            assert!(error.relogin_required);
        }
    }

    #[test]
    fn debug_redacts_url_userinfo_and_preserves_plain_base_urls() {
        let credential = PooledCredential::new(key("debug-key"))
            .with_base_url("https://user:secretpass@proxy.example/v1");
        let rendered = format!("{credential:?}");
        assert!(!rendered.contains("user"));
        assert!(!rendered.contains("secretpass"));
        assert!(rendered.contains("proxy.example"));
        assert!(rendered.contains("https://proxy.example/v1"));

        let plain = PooledCredential::new(key("debug-key")).with_base_url("https://api.example/v1");
        let rendered = format!("{plain:?}");
        assert!(rendered.contains("https://api.example/v1"));

        assert_eq!(
            debug_redacted_base_url("not-a-url:secret@host", "debug-key"),
            "[REDACTED]"
        );

        let user_only =
            PooledCredential::new(key("debug-key")).with_base_url("https://user@proxy.example/v1");
        let rendered = format!("{user_only:?}");
        assert!(!rendered.contains("user"));
        assert!(rendered.contains("https://proxy.example/v1"));

        let pass_only = PooledCredential::new(key("debug-key"))
            .with_base_url("https://:secretpass@proxy.example/v1");
        let rendered = format!("{pass_only:?}");
        assert!(!rendered.contains("secretpass"));
        assert!(rendered.contains("https://proxy.example/v1"));

        let query = PooledCredential::new(key("debug-key"))
            .with_base_url("https://api.example/v1?api_key=supersecret123");
        let rendered = format!("{query:?}");
        assert!(!rendered.contains("supersecret123"));
        assert!(!rendered.contains("api_key"));
        assert!(rendered.contains("api.example"));
        assert!(rendered.contains("https://api.example/v1"));

        let full = PooledCredential::new(key("debug-key"))
            .with_base_url("https://user:pass@proxy.example/v1?token=secret123456#fragsecret");
        let rendered = format!("{full:?}");
        for leaked in ["user", "pass", "secret123456", "fragsecret"] {
            assert!(!rendered.contains(leaked), "{leaked} leaked in {rendered}");
        }
        assert!(rendered.contains("https://proxy.example/v1"));

        let path_key = PooledCredential::new(key("opaque-cred-xyz-99"))
            .with_base_url("https://api.example/opaque-cred-xyz-99/v1");
        let rendered = format!("{path_key:?}");
        assert!(!rendered.contains("opaque-cred-xyz-99"));
        assert!(rendered.contains("https://api.example/[REDACTED]/v1"));

        let padded_key = PooledCredential::new(key("  opaque-cred-xyz-99  "))
            .with_base_url("https://api.example/opaque-cred-xyz-99/v1");
        let rendered = format!("{padded_key:?}");
        assert!(!rendered.contains("opaque-cred-xyz-99"));
        assert!(rendered.contains("https://api.example/[REDACTED]/v1"));
    }

    #[test]
    fn next_key_returns_only_endpoint_unconstrained_credentials() {
        let pool = CredentialPool::from_credentials(vec![
            azure("scoped-only"),
            PooledCredential::new(key("public-only")).with_base_url(PUBLIC),
        ]);
        assert!(pool.next_key().is_none());
        assert_eq!(
            pool.next_key_for_endpoint(SESSION)
                .as_deref()
                .map(String::as_str),
            Some("scoped-only")
        );

        let mixed = CredentialPool::from_credentials(vec![
            azure("scoped-first"),
            PooledCredential::new(key("unconstrained-a")),
            PooledCredential::new(key("scoped-second")).with_base_url(PUBLIC),
            PooledCredential::new(key("unconstrained-b")),
        ]);
        assert_eq!(
            mixed.next_key().as_deref().map(String::as_str),
            Some("unconstrained-a")
        );
        assert_eq!(
            mixed.next_key().as_deref().map(String::as_str),
            Some("unconstrained-b")
        );
        assert_eq!(
            mixed.next_key().as_deref().map(String::as_str),
            Some("unconstrained-a")
        );
    }

    #[test]
    fn excluded_keys_skip_duplicates_and_keep_healthy_cursor_progress() {
        let pool = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("failed-a")),
            PooledCredential::new(key("failed-a")),
            PooledCredential::new(key("healthy-b")),
        ]);

        assert_eq!(
            pool.next_key_for_endpoint_excluding(SESSION, &["failed-a"])
                .as_deref()
                .map(String::as_str),
            Some("healthy-b")
        );
        assert!(pool.has_usable_key_for_endpoint_excluding(SESSION, &["healthy-b"]));
        assert!(!pool.has_usable_key_for_endpoint_excluding(SESSION, &["failed-a", "healthy-b"]));
        assert_eq!(
            pool.next_key_for_endpoint_excluding(SESSION, &["healthy-b"])
                .as_deref()
                .map(String::as_str),
            Some("failed-a")
        );
    }

    #[test]
    fn retry_after_accepts_seconds_and_http_dates() {
        let mut headers = HeaderMap::new();
        assert_eq!(retry_after_delay(&headers), None);

        headers.insert(RETRY_AFTER, "600".parse().unwrap());
        assert_eq!(retry_after_delay(&headers), Some(Duration::from_secs(600)));

        headers.insert(RETRY_AFTER, "1.5".parse().unwrap());
        assert_eq!(
            retry_after_delay(&headers),
            Some(Duration::from_millis(1500))
        );

        headers.insert(RETRY_AFTER, "0".parse().unwrap());
        assert_eq!(retry_after_delay(&headers), Some(Duration::ZERO));

        for invalid in [
            "",
            "   ",
            "-1",
            "-0",
            "NaN",
            "nan",
            "inf",
            "+inf",
            "-inf",
            "not-a-delay",
        ] {
            headers.insert(RETRY_AFTER, invalid.parse().unwrap());
            assert_eq!(
                retry_after_delay(&headers),
                None,
                "invalid Retry-After should return None: {invalid:?}"
            );
        }

        for huge in ["99999999999", "1e300"] {
            headers.insert(RETRY_AFTER, huge.parse().unwrap());
            assert_eq!(
                retry_after_delay(&headers),
                Some(MAX_RETRY_AFTER_COOLDOWN),
                "huge Retry-After should clamp to 24h: {huge:?}"
            );
        }

        let future_date = (OffsetDateTime::now_utc() + TimeDuration::seconds(600))
            .format(&Rfc2822)
            .unwrap();
        headers.insert(RETRY_AFTER, future_date.parse().unwrap());
        let parsed_future = retry_after_delay(&headers).unwrap();
        assert!(
            parsed_future > Duration::from_secs(580) && parsed_future <= Duration::from_secs(605),
            "unexpected parsed future HTTP-date delay: {parsed_future:?}"
        );

        for far_future in [
            "Thu, 31 Dec 2099 23:59:59 GMT".to_owned(),
            (OffsetDateTime::now_utc() + TimeDuration::days(30))
                .format(&Rfc2822)
                .unwrap(),
        ] {
            headers.insert(RETRY_AFTER, far_future.parse().unwrap());
            assert_eq!(
                retry_after_delay(&headers),
                Some(MAX_RETRY_AFTER_COOLDOWN),
                "far-future HTTP-date should clamp to 24h: {far_future:?}"
            );
        }

        for past_date in [
            "Sun, 06 Nov 1994 08:49:37 GMT".to_owned(),
            (OffsetDateTime::now_utc() - TimeDuration::seconds(60))
                .format(&Rfc2822)
                .unwrap(),
        ] {
            headers.insert(RETRY_AFTER, past_date.parse().unwrap());
            assert_eq!(
                retry_after_delay(&headers),
                Some(Duration::ZERO),
                "past HTTP-date should return Duration::ZERO: {past_date:?}"
            );
        }
    }

    #[test]
    fn mark_dead_excludes_slot_even_when_siblings_are_exhausted() {
        let pool = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("dead-key")),
            PooledCredential::new(key("exhausted-key")),
        ]);
        assert!(pool.mark_dead(0, "provider revoked credential", true));
        assert_eq!(
            pool.next_key().as_deref().map(String::as_str),
            Some("exhausted-key")
        );
        pool.mark_rate_limited("exhausted-key", Duration::from_secs(600));

        let now = Instant::now();
        assert_eq!(pool.state_of(0, now), Some(CredentialState::Dead));
        assert_eq!(pool.state_of(1, now), Some(CredentialState::Exhausted));
        assert!(pool.next_key().is_none());
        assert!(!pool.all_dead());

        pool.mark_rate_limited("exhausted-key", Duration::ZERO);
        for _ in 0..3 {
            assert_eq!(
                pool.next_key().as_deref().map(String::as_str),
                Some("exhausted-key")
            );
        }
    }

    #[test]
    fn all_dead_returns_none_and_reports_relogin_required_summary() {
        let pool = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("dead-relogin")).with_auth_type(CredentialAuthType::OAuth),
            PooledCredential::new(key("dead-terminal"))
                .with_auth_type(CredentialAuthType::BearerToken),
        ]);
        assert_eq!(pool.auth_type_of(0), Some(CredentialAuthType::OAuth));
        assert_eq!(pool.auth_type_of(1), Some(CredentialAuthType::BearerToken));
        assert_eq!(pool.auth_type_of(2), None);
        assert!(pool.mark_dead(0, "oauth refresh token revoked", true));
        assert!(pool.mark_dead(1, "credential disabled", false));

        assert!(pool.all_dead());
        assert_eq!(pool.dead_count(), 2);
        assert!(pool.next_key().is_none());
        assert!(pool.next_key_for_endpoint(SESSION).is_none());

        let summary = pool.summary();
        assert_eq!(summary.total, 2);
        assert_eq!(summary.active, 0);
        assert_eq!(summary.exhausted, 0);
        assert_eq!(summary.dead, 2);
        assert!(summary.any_relogin_required);
        assert!(summary.relogin_required);
        assert_eq!(
            pool.summary_at(Instant::now() + Duration::from_secs(1)),
            summary
        );

        let partially_revoked = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("dead-relogin")),
            PooledCredential::new(key("healthy")),
        ]);
        assert!(partially_revoked.mark_dead(0, "revoked", true));
        let partial = partially_revoked.summary();
        assert_eq!(partial.dead, 1);
        assert_eq!(partial.active, 1);
        assert!(partial.any_relogin_required);
        assert!(!partial.relogin_required);

        let all_dead_without_relogin =
            CredentialPool::from_credentials(vec![PooledCredential::new(key("dead-a"))]);
        assert!(all_dead_without_relogin.mark_dead(0, "disabled", false));
        assert!(all_dead_without_relogin.all_dead());
        assert!(!all_dead_without_relogin.summary().relogin_required);
    }

    #[test]
    fn clear_dead_and_reload_revive_credential() {
        let credential = PooledCredential::new(key("revived-key"))
            .with_auth_type(CredentialAuthType::BearerToken);
        assert_eq!(credential.auth_type(), CredentialAuthType::BearerToken);
        assert!(!credential.is_dead());
        assert!(credential.last_auth_error().is_none());

        let pool = CredentialPool::from_credentials(vec![credential]);
        assert!(pool.mark_dead(0, "401 invalid token", true));
        assert!(pool.all_dead());
        assert!(pool.next_key().is_none());
        assert_eq!(
            pool.state_of(0, Instant::now()),
            Some(CredentialState::Dead)
        );

        assert!(pool.clear_dead(0));
        assert!(!pool.all_dead());
        assert_eq!(pool.dead_count(), 0);
        let summary = pool.summary();
        assert_eq!(summary.dead, 0);
        assert_eq!(summary.active, 1);
        assert!(!summary.relogin_required);
        assert_eq!(
            pool.next_key().as_deref().map(String::as_str),
            Some("revived-key")
        );

        pool.mark_rate_limited("revived-key", Duration::from_secs(600));
        assert_eq!(
            pool.state_of(0, Instant::now()),
            Some(CredentialState::Exhausted)
        );
        assert!(pool.clear_dead(0));
        assert_eq!(
            pool.state_of(0, Instant::now()),
            Some(CredentialState::Active)
        );

        let reloaded =
            CredentialPool::from_credentials(vec![PooledCredential::new(key("rotated-key"))]);
        assert_eq!(reloaded.summary().active, 1);
        assert!(!reloaded.all_dead());
        assert_eq!(
            reloaded.next_key().as_deref().map(String::as_str),
            Some("rotated-key")
        );
    }

    #[test]
    fn mark_dead_sanitizes_reason_and_debug_never_leaks_secret() {
        const SECRET: &str = "sk-super-secret-debug-value";
        const REASON_CAP: usize = 160;

        let noisy_reason = format!(
            "revoked\u{0000} token\nwith\tcontrols\u{001b} and secret {SECRET} {}",
            "é".repeat(REASON_CAP * 2)
        );
        let credential =
            PooledCredential::new(key(SECRET)).with_auth_type(CredentialAuthType::OAuth);
        let pool = CredentialPool::from_credentials(vec![credential.clone()]);

        assert!(pool.mark_dead(0, &noisy_reason, true));

        {
            let state = pool.lock_state();
            let entry = &state.entries[0];
            let auth_error = entry.last_auth_error.as_ref().unwrap();
            assert!(entry.dead);
            assert!(auth_error.relogin_required);
            assert!(!auth_error.reason.chars().any(char::is_control));
            assert_eq!(auth_error.reason.chars().count(), REASON_CAP);
            assert!(!auth_error.reason.contains(SECRET));
            assert!(auth_error.recorded_at_epoch_secs > 0);
            assert!(!format!("{auth_error:?}").contains(SECRET));
        }

        let rendered_pool = format!("{pool:?}");
        assert!(!rendered_pool.contains(SECRET));
        let rendered_credential = format!("{credential:?}");
        assert!(!rendered_credential.contains(SECRET));
        assert!(rendered_credential.contains("[REDACTED]"));
    }

    #[test]
    fn out_of_bounds_index_returns_false_and_empty_pool_not_all_dead() {
        let empty = CredentialPool::new(Vec::new());
        assert!(!empty.mark_dead(0, "missing", true));
        assert!(!empty.clear_dead(0));
        assert!(empty.state_of(0, Instant::now()).is_none());
        assert_eq!(empty.dead_count(), 0);
        assert!(!empty.all_dead());
        assert_eq!(empty.summary(), CredentialPoolSummary::default());
        assert!(!empty.summary().relogin_required);
        assert!(!empty.summary().any_relogin_required);

        let pool = CredentialPool::new(vec![key("only-key")]);
        assert!(!pool.mark_dead(1, "missing", true));
        assert!(!pool.clear_dead(usize::MAX));
        assert!(pool.state_of(1, Instant::now()).is_none());
        assert_eq!(pool.dead_count(), 0);
        assert!(!pool.all_dead());

        assert!(pool.mark_dead(0, "revoked", true));
        assert!(pool.all_dead());
        assert!(pool.next_key().is_none());
        assert!(pool.summary().relogin_required);
    }

    #[test]
    fn mark_dead_redacts_standard_sibling_padded_split_and_boundary_secrets() {
        const SIBLING: &str = "opaque-sibling-secret";
        const PADDED_RAW: &str = "  padded-pool-token-xyz  ";
        const PADDED_TRIMMED: &str = "padded-pool-token-xyz";
        const BEARER_TOK: &str = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9";
        const SK_TOK: &str = "sk-proj-1234567890abcdef1234";
        const REFRESH_TOK: &str = "rtok_1234567890abcdef";

        let pool = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("primary-slot-token")),
            PooledCredential::new(key(SIBLING)),
            PooledCredential::new(key(PADDED_RAW)),
        ]);

        // (a) Standard secret shapes.
        let standard =
            format!("auth failed: Bearer {BEARER_TOK} key={SK_TOK} refresh_token={REFRESH_TOK}");
        assert!(pool.mark_dead(0, &standard, true));
        {
            let state = pool.lock_state();
            let reason = &state.entries[0].last_auth_error.as_ref().unwrap().reason;
            assert!(!reason.contains(BEARER_TOK), "{reason}");
            assert!(!reason.contains(SK_TOK), "{reason}");
            assert!(!reason.contains(REFRESH_TOK), "{reason}");
            assert!(reason.contains("[REDACTED]"), "{reason}");
        }

        // (b) Sibling opaque credential & (c) trimmed form of whitespace-padded key.
        let cross_slot = format!("echoed {SIBLING} and {PADDED_TRIMMED}");
        assert!(pool.mark_dead(0, &cross_slot, false));
        {
            let state = pool.lock_state();
            let reason = &state.entries[0].last_auth_error.as_ref().unwrap().reason;
            assert!(!reason.contains(SIBLING), "{reason}");
            assert!(!reason.contains(PADDED_TRIMMED), "{reason}");
            assert_eq!(reason, "echoed [REDACTED] and [REDACTED]");
        }

        // (d) Control-char-split secret, C1 controls, bidi override, and line separators.
        let split = "bad opaque\n-sibling-secret and sk-proj\u{0085}-1234567890abcdef1234 \
                     \u{009B}31m\u{202E}\u{2028}\u{2029}end";
        assert!(pool.mark_dead(0, split, false));
        {
            let state = pool.lock_state();
            let reason = &state.entries[0].last_auth_error.as_ref().unwrap().reason;
            assert!(!reason.contains(SIBLING), "{reason}");
            assert!(!reason.contains("opaque-sibling"), "{reason}");
            assert!(!reason.contains("1234567890abcdef"), "{reason}");
            assert!(!reason.chars().any(is_disallowed_reason_char), "{reason:?}");
            assert!(reason.contains("[REDACTED]"), "{reason}");
        }

        // (e) Secret straddling `MAX_AUTH_ERROR_REASON_CHARS` (160) is redacted before truncation.
        let boundary = format!("{} {SIBLING} tail", "a".repeat(154));
        assert!(pool.mark_dead(0, &boundary, false));
        {
            let state = pool.lock_state();
            let reason = &state.entries[0].last_auth_error.as_ref().unwrap().reason;
            assert_eq!(reason.chars().count(), MAX_AUTH_ERROR_REASON_CHARS);
            assert!(!reason.contains("opaque"), "{reason}");
            assert!(reason.ends_with("[REDA"), "{reason}");
        }
    }

    #[test]
    fn dead_siblings_block_early_rotation_and_cooldown_queries_and_keep_relogin() {
        let pool = CredentialPool::from_credentials(vec![azure("key-a"), azure("key-b")]);
        assert!(pool.mark_dead(1, "revoked", true));
        assert!(!pool.should_rotate_first_429("key-a", SESSION, Some(Duration::from_secs(600))));

        // Dead + Exhausted: `next_cooldown_remaining` returns only the exhausted sibling's delay.
        pool.mark_rate_limited("key-a", Duration::from_secs(120));
        let remaining = pool.next_cooldown_remaining(SESSION).unwrap();
        assert!(
            remaining > Duration::from_secs(100) && remaining <= Duration::from_secs(120),
            "{remaining:?}"
        );

        // Marking `key-a` dead clears its cooldown; all dead yields `None`.
        assert!(pool.mark_dead(0, "invalid", true));
        assert_eq!(pool.next_cooldown_remaining(SESSION), None);
        {
            let state = pool.lock_state();
            assert!(state.entries[0].cooldown_until.is_none());
        }

        // Subsequent `mark_rate_limited` leaves a dead slot Dead with no cooldown.
        pool.mark_rate_limited("key-a", Duration::from_secs(300));
        assert_eq!(
            pool.state_of(0, Instant::now()),
            Some(CredentialState::Dead)
        );
        assert_eq!(pool.next_cooldown_remaining(SESSION), None);
        {
            let state = pool.lock_state();
            assert!(state.entries[0].cooldown_until.is_none());
        }

        // A second `mark_dead(..., false)` does not downgrade `relogin_required`.
        assert!(pool.mark_dead(0, "still invalid", false));
        {
            let state = pool.lock_state();
            let auth_error = state.entries[0].last_auth_error.as_ref().unwrap();
            assert!(auth_error.relogin_required);
            assert_eq!(auth_error.reason, "still invalid");
        }
    }

    #[test]
    fn entries_and_api_key_candidates_skip_dead_but_keep_cooldown() {
        let pool = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("dead-key")),
            PooledCredential::new(key("cooling-key")),
            PooledCredential::new(key("live-key")),
        ]);
        assert!(pool.mark_dead(0, "revoked", true));
        pool.mark_rate_limited("cooling-key", Duration::from_secs(600));

        let entries = pool.entries();
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].state, CredentialState::Dead);
        assert_eq!(entries[1].state, CredentialState::Exhausted);
        assert_eq!(entries[2].state, CredentialState::Active);
        assert!(pool.has_non_dead());
        assert!(pool.has_available());

        let candidates = pool.api_key_candidates();
        assert_eq!(
            candidates
                .iter()
                .map(|key| key.as_str())
                .collect::<Vec<_>>(),
            vec!["cooling-key", "live-key"]
        );

        pool.mark_rate_limited("live-key", Duration::from_secs(600));
        assert!(!pool.has_available());
        assert_eq!(
            pool.api_key_candidates()
                .iter()
                .map(|key| key.as_str())
                .collect::<Vec<_>>(),
            vec!["cooling-key", "live-key"]
        );

        assert!(pool.mark_dead(1, "revoked", true));
        assert!(pool.mark_dead(2, "revoked", true));
        assert!(pool.all_dead());
        assert!(!pool.has_non_dead());
        assert_eq!(pool.api_key_candidates().len(), 0);
    }

    #[test]
    fn expired_oauth_grants_are_never_returned_by_key_rotation() {
        let past = OffsetDateTime::now_utc().unix_timestamp() - 3_600;
        let future = OffsetDateTime::now_utc().unix_timestamp() + 3_600;

        let pool = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("expired-grant"))
                .with_auth_type(CredentialAuthType::OAuth)
                .with_expires_at_epoch_secs(past),
            PooledCredential::new(key("live-grant"))
                .with_auth_type(CredentialAuthType::OAuth)
                .with_expires_at_epoch_secs(future),
        ]);
        assert_eq!(
            pool.next_key().as_deref().map(String::as_str),
            Some("live-grant")
        );
        assert_eq!(
            pool.next_key().as_deref().map(String::as_str),
            Some("live-grant")
        );

        let scoped = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("expired-scoped"))
                .with_base_url(AZURE)
                .with_auth_type(CredentialAuthType::OAuth)
                .with_expires_at_epoch_secs(past),
        ]);
        assert!(scoped.next_key_for_endpoint(SESSION).is_none());

        // A non-OAuth credential ignores the OAuth expiry field entirely.
        let api_key_with_expiry = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("api-key-with-expiry"))
                .with_auth_type(CredentialAuthType::ApiKey)
                .with_expires_at_epoch_secs(past),
        ]);
        assert_eq!(
            api_key_with_expiry
                .next_key()
                .as_deref()
                .map(String::as_str),
            Some("api-key-with-expiry")
        );
    }

    #[test]
    fn expired_oauth_sibling_does_not_enable_early_429_rotation() {
        let past = OffsetDateTime::now_utc().unix_timestamp() - 3_600;
        let pool = CredentialPool::from_credentials(vec![
            azure("key-az"),
            PooledCredential::new(key("expired-sibling"))
                .with_auth_type(CredentialAuthType::OAuth)
                .with_expires_at_epoch_secs(past),
        ]);
        assert!(!pool.should_rotate_first_429("key-az", SESSION, Some(Duration::from_secs(600))));
        assert!(!pool.has_usable_key_for_endpoint_excluding(SESSION, &["key-az"]));

        // A sibling holding an unexpired grant still enables early rotation.
        let future = OffsetDateTime::now_utc().unix_timestamp() + 3_600;
        let unexpired = CredentialPool::from_credentials(vec![
            azure("key-az"),
            PooledCredential::new(key("live-sibling"))
                .with_auth_type(CredentialAuthType::OAuth)
                .with_expires_at_epoch_secs(future),
        ]);
        assert!(unexpired.should_rotate_first_429(
            "key-az",
            SESSION,
            Some(Duration::from_secs(600))
        ));
    }

    #[test]
    fn expired_oauth_grants_are_ignored_by_cooldown_queries() {
        let past = OffsetDateTime::now_utc().unix_timestamp() - 3_600;
        let future = OffsetDateTime::now_utc().unix_timestamp() + 3_600;
        let pool = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("expired-grant"))
                .with_auth_type(CredentialAuthType::OAuth)
                .with_expires_at_epoch_secs(past),
            PooledCredential::new(key("live-grant"))
                .with_auth_type(CredentialAuthType::OAuth)
                .with_expires_at_epoch_secs(future),
        ]);

        // An expired grant's cooldown must not be reported as recoverable.
        pool.mark_rate_limited("expired-grant", Duration::from_secs(600));
        assert_eq!(pool.next_cooldown_remaining(SESSION), None);

        // A live grant's cooldown is still reported, even beside an expired row.
        pool.mark_rate_limited("live-grant", Duration::from_secs(120));
        let remaining = pool.next_cooldown_remaining(SESSION).unwrap();
        assert!(
            remaining > Duration::from_secs(100) && remaining <= Duration::from_secs(120),
            "{remaining:?}"
        );
        assert_eq!(
            pool.next_cooldown_remaining_excluding(SESSION, &["live-grant"]),
            None
        );
    }

    #[test]
    fn api_key_candidates_skip_non_api_key_auth_types() {
        let pool = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("oauth-grant")).with_auth_type(CredentialAuthType::OAuth),
            PooledCredential::new(key("api-key-first")),
            PooledCredential::new(key("bearer-token"))
                .with_auth_type(CredentialAuthType::BearerToken),
            PooledCredential::new(key("api-key-second")),
        ]);
        assert_eq!(
            pool.api_key_candidates()
                .iter()
                .map(|key| key.as_str())
                .collect::<Vec<_>>(),
            vec!["api-key-first", "api-key-second"]
        );

        // The general rotation path still serves non-API-key credentials.
        assert_eq!(
            pool.next_key().as_deref().map(String::as_str),
            Some("oauth-grant")
        );
    }

    /// An endpoint-constrained row is never returned by the unconstrained
    /// candidate list: its key may only serve its own endpoint, so leaking it
    /// to the provider default or an unrelated endpoint would expose the
    /// credential outside its bound scope.
    #[test]
    fn api_key_candidates_skip_endpoint_constrained_rows() {
        let pool = CredentialPool::from_credentials(vec![
            azure("key-az"),
            PooledCredential::new(key("unscoped-key")),
        ]);
        assert_eq!(
            pool.api_key_candidates()
                .iter()
                .map(|key| key.as_str())
                .collect::<Vec<_>>(),
            vec!["unscoped-key"]
        );

        // The scoped row is still served for the endpoint it is bound to.
        assert_eq!(
            pool.next_key_for_endpoint(SESSION)
                .as_deref()
                .map(String::as_str),
            Some("key-az")
        );

        // A pool of only endpoint-constrained rows has no unconstrained
        // candidate for the provider default.
        let scoped = CredentialPool::from_credentials(vec![azure("scoped-only")]);
        assert_eq!(scoped.api_key_candidates().len(), 0);
    }

    #[test]
    fn summary_relogin_required_survives_opted_out_blank_and_expired_siblings() {
        let past = OffsetDateTime::now_utc().unix_timestamp() - 3_600;

        let opted_out = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("dead-relogin")),
            PooledCredential::new(key("opted-out-sibling")).with_opted_out(true),
        ]);
        assert!(opted_out.mark_dead(0, "refresh token revoked", true));
        let summary = opted_out.summary();
        assert_eq!(summary.active, 1);
        assert!(summary.any_relogin_required);
        assert!(summary.relogin_required);
        assert!(!opted_out.has_available());

        let blank = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("dead-relogin")),
            PooledCredential::new(key("   ")),
        ]);
        assert!(blank.mark_dead(0, "refresh token revoked", true));
        let summary = blank.summary();
        assert_eq!(summary.active, 1);
        assert!(summary.relogin_required);
        assert!(!blank.has_available());

        let expired = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("dead-relogin")),
            PooledCredential::new(key("expired-oauth-sibling"))
                .with_auth_type(CredentialAuthType::OAuth)
                .with_expires_at_epoch_secs(past),
        ]);
        assert!(expired.mark_dead(0, "refresh token revoked", true));
        let summary = expired.summary();
        assert_eq!(summary.active, 1);
        assert!(summary.relogin_required);
        assert!(!expired.has_available());

        // A sibling that is only cooling down still suppresses the re-login signal.
        let cooling = CredentialPool::from_credentials(vec![
            PooledCredential::new(key("dead-relogin")),
            PooledCredential::new(key("cooling-sibling")),
        ]);
        assert!(cooling.mark_dead(0, "refresh token revoked", true));
        cooling.mark_rate_limited("cooling-sibling", Duration::from_secs(600));
        let summary = cooling.summary();
        assert_eq!(summary.active, 0);
        assert_eq!(summary.exhausted, 1);
        assert!(!summary.relogin_required);
    }

    const STAGING: &str = "https://staging.nousresearch.example/v1";
    const OVERRIDE: &str = "https://override.example.test/v1";

    #[test]
    fn stored_inference_url_on_a_production_host_is_taken_as_is() {
        for stored in [
            "https://inference-api.nousresearch.com/v1",
            "https://inference-api.nousresearch.com:8443/v1",
            "https://welcome-api.nousresearch.com/v1",
            " https://Inference-API.nousresearch.com/v1 ",
        ] {
            assert_eq!(
                usable_inference_url(Some(stored), None, false, false).as_deref(),
                Some(stored.trim())
            );
        }
    }

    #[test]
    fn a_stored_url_off_the_production_hosts_gives_the_default() {
        assert_eq!(
            usable_inference_url(Some(STAGING), None, false, false).as_deref(),
            Some(DEFAULT_NOUS_INFERENCE_URL)
        );
        // A guest never falls back to the paid host, which refuses its token.
        assert_eq!(
            usable_inference_url(Some(STAGING), None, false, true).as_deref(),
            Some(DEFAULT_NOUS_WELCOME_URL)
        );
        // Plain http to a production host is not the stored route either.
        assert_eq!(
            usable_inference_url(
                Some("http://inference-api.nousresearch.com/v1"),
                None,
                false,
                false
            )
            .as_deref(),
            Some(DEFAULT_NOUS_INFERENCE_URL)
        );
        // A URL no request can be sent to.
        for broken in [
            "https://[",
            "ftp://inference-api.nousresearch.com/v1",
            "not a url",
        ] {
            assert_eq!(
                usable_inference_url(Some(broken), None, false, false).as_deref(),
                Some(DEFAULT_NOUS_INFERENCE_URL),
                "{broken}"
            );
        }
        assert_eq!(usable_inference_url(None, None, false, false), None);
        assert_eq!(usable_inference_url(Some("   "), None, false, false), None);
    }

    #[test]
    fn the_profile_override_wins_over_a_stored_url() {
        assert_eq!(
            usable_inference_url(Some(STAGING), Some(OVERRIDE), false, false).as_deref(),
            Some(OVERRIDE)
        );
        assert_eq!(
            usable_inference_url(
                Some("https://inference-api.nousresearch.com/v1"),
                Some("https://override.example.test/v1/"),
                false,
                false
            )
            .as_deref(),
            Some(OVERRIDE)
        );
        // An override no request can use is no override.
        assert_eq!(
            usable_inference_url(
                Some("https://inference-api.nousresearch.com/v1"),
                Some("  "),
                false,
                false
            )
            .as_deref(),
            Some("https://inference-api.nousresearch.com/v1")
        );
    }

    #[test]
    fn an_unscoped_call_keeps_a_stored_url_it_cannot_judge() {
        // https anywhere, or http off the production hosts: wrong in any
        // scope to replace, so the stored URL stands.
        assert_eq!(
            usable_inference_url(Some(STAGING), None, true, false).as_deref(),
            Some(STAGING)
        );
        assert_eq!(
            usable_inference_url(Some("http://staging.example.test/v1"), None, true, false)
                .as_deref(),
            Some("http://staging.example.test/v1")
        );
        // Plain http to a production host is replaced by the default.
        assert_eq!(
            usable_inference_url(
                Some("http://inference-api.nousresearch.com/v1"),
                None,
                true,
                false
            )
            .as_deref(),
            Some(DEFAULT_NOUS_INFERENCE_URL)
        );
        assert_eq!(
            usable_inference_url(Some("https://["), None, true, false).as_deref(),
            Some(DEFAULT_NOUS_INFERENCE_URL)
        );
    }

    #[test]
    fn a_pooled_credential_reports_its_checked_route() {
        let scoped = PooledCredential::new(Zeroizing::new("k".to_owned()))
            .with_base_url("https://inference-api.nousresearch.com/v1/");
        assert_eq!(
            scoped.runtime_base_url(None, false, false).as_deref(),
            Some("https://inference-api.nousresearch.com/v1")
        );
        let staging = PooledCredential::new(Zeroizing::new("k".to_owned())).with_base_url(STAGING);
        assert_eq!(
            staging
                .runtime_base_url(Some(OVERRIDE), false, false)
                .as_deref(),
            Some(OVERRIDE)
        );
        assert_eq!(
            staging.runtime_base_url(None, false, false).as_deref(),
            Some(DEFAULT_NOUS_INFERENCE_URL)
        );
        assert_eq!(
            PooledCredential::new(Zeroizing::new("k".to_owned()))
                .runtime_base_url(None, false, false),
            None
        );
    }

    #[test]
    fn a_nous_route_matches_the_stored_or_the_usable_endpoint() {
        let stored = "https://staging.nousresearch.example/v1";
        assert!(is_nous_route(stored, Some(stored), None, false, false));
        assert!(is_nous_route(
            DEFAULT_NOUS_INFERENCE_URL,
            Some(stored),
            None,
            false,
            false
        ));
        assert!(!is_nous_route(
            DEFAULT_NOUS_WELCOME_URL,
            Some(stored),
            None,
            false,
            false
        ));
        assert!(is_nous_route(
            "https://override.example.test/v1/",
            Some(stored),
            Some(OVERRIDE),
            false,
            false
        ));
        assert!(!is_nous_route(
            DEFAULT_NOUS_INFERENCE_URL,
            Some(stored),
            Some(OVERRIDE),
            false,
            false
        ));
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod lending_tests {
    use super::*;

    const OPEN_ENDPOINT: &str = "https://api.example.test/v1";

    fn owned_row(id: &str, value: &str) -> PooledCredential {
        PooledCredential::new(Zeroizing::new(value.to_owned())).with_id(id)
    }

    fn lent_pool() -> CredentialPool {
        let pool = CredentialPool::from_credentials(vec![
            owned_row("own-1", "own-key-aaaa"),
            owned_row("root-1", "root-key-bbbb"),
            owned_row("root-2", "root-key-cccc"),
        ]);
        pool.set_lent_ids(
            ["root-1".to_owned(), "root-2".to_owned()]
                .into_iter()
                .collect(),
        );
        pool
    }

    #[test]
    fn lent_rows_serve_while_the_profile_inherits() {
        let pool = lent_pool();
        assert_eq!(pool.len(), 3);
        assert!(pool.has_available());
        assert_eq!(pool.entries().len(), 3);
        assert!(pool.next_key().is_some());
        assert!(!pool.lending_ended());
        assert_eq!(pool.savable_ids(), vec!["own-1", "root-1", "root-2"]);
    }

    #[test]
    fn turning_inheritance_off_hides_and_saves_no_lent_row() {
        let pool = lent_pool();
        pool.set_inherits_default_logins(false);
        assert!(pool.lending_ended());
        // The own row still serves; the lent rows are gone from every read.
        assert_eq!(pool.entries().len(), 1);
        assert_eq!(pool.len(), 1, "len matches the visible entries");
        assert!(!pool.is_empty(), "one own row remains");
        assert!(pool.has_available());
        let next = pool.next_key().unwrap_or_default();
        assert_eq!(next.as_str(), "own-key-aaaa");
        assert_eq!(pool.savable_ids(), vec!["own-1"]);
        assert!(
            pool.api_key_candidates()
                .iter()
                .all(|key| key.as_str() != "root-key-bbbb")
        );
    }

    #[test]
    fn an_all_lent_pool_reads_as_empty_once_inheritance_is_off() {
        let pool = CredentialPool::from_credentials(vec![
            owned_row("root-1", "root-key-bbbb"),
            owned_row("root-2", "root-key-cccc"),
        ]);
        pool.set_lent_ids(
            ["root-1".to_owned(), "root-2".to_owned()]
                .into_iter()
                .collect(),
        );
        assert!(pool.has_available());
        pool.set_inherits_default_logins(false);
        assert!(!pool.has_available());
        assert!(!pool.has_non_dead());
        assert!(pool.next_key().is_none());
        assert_eq!(pool.entries(), Vec::<CredentialPoolEntry>::new());
        assert!(pool.is_empty());
        assert_eq!(pool.len(), 0);
        assert_eq!(pool.savable_ids(), Vec::<String>::new());
        assert!(
            pool.next_cooldown_remaining_excluding(OPEN_ENDPOINT, &[])
                .is_none(),
            "no lent row reports a cooldown"
        );
        assert!(!pool.should_rotate_first_429(
            "root-key-bbbb",
            OPEN_ENDPOINT,
            Some(Duration::from_secs(120))
        ));
    }

    #[test]
    fn untagged_rows_are_never_lent() {
        let pool = CredentialPool::from_credentials(vec![PooledCredential::new(Zeroizing::new(
            "plain-key-dddd".to_owned(),
        ))]);
        pool.set_lent_ids(["root-1".to_owned()].into_iter().collect());
        pool.set_inherits_default_logins(false);
        assert!(!pool.lending_ended(), "no row carries a lent id");
        assert!(pool.has_available());
        assert_eq!(pool.savable_ids(), Vec::<String>::new());
    }
}
