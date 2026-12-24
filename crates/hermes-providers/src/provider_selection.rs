//! API-key provider credential resolution, OpenRouter auto-detection, and
//! human-facing provider-pool usability.
//!
//! The functions here are pure with respect to the network and filesystem.
//! Callers supply environment lookups and an optional credential-pool view, so
//! tests and the CLI share the same DEAD-row, cooldown, and expired-OAuth
//! rules.

use std::fmt;

use hermes_core::SecretScope;
use time::OffsetDateTime;
use zeroize::Zeroizing;

use crate::pool::{CredentialPool, CredentialPoolEntry};

/// Environment variable carrying a native OpenRouter credential.
const OPENROUTER_API_KEY_ENV: &str = "OPENROUTER_API_KEY";
/// Legacy environment variable that may hold an OpenRouter-shaped key.
const OPENAI_API_KEY_ENV: &str = "OPENAI_API_KEY";
/// Prefix carried by OpenRouter API keys.
const OPENROUTER_KEY_PREFIX: &str = "sk-or-";
/// Minimum length of a usable configured secret.
const MIN_SECRET_LEN: usize = 4;

/// Exact placeholder values shipped in examples and accepted by older docs.
const PLACEHOLDER_SECRET_VALUES: &[&str] = &[
    "*",
    "**",
    "***",
    "changeme",
    "your_api_key",
    "your_api_key_here",
    "your-api-key",
    "placeholder",
    "example",
    "dummy",
    "null",
    "none",
];

/// Placeholder prefix shapes shipped in example configuration.
const PLACEHOLDER_KEY_PREFIXES: &[&str] = &["sk-", "ghp_", "hf_"];

/// Where a resolved provider secret came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderSecretSource {
    /// A declared environment variable with a usable value.
    Environment,
    /// A non-dead credential-pool row.
    CredentialPool,
}

/// Login state for an API-key provider.
///
/// The status intentionally carries only the resolved boolean; the credential
/// itself never leaves the resolver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ApiKeyProviderStatus {
    /// Whether a usable environment or credential-pool secret exists.
    pub logged_in: bool,
}

/// A resolved provider credential that zeroizes its value on drop.
#[derive(Clone, PartialEq, Eq)]
pub struct ProviderSecret {
    value: Zeroizing<String>,
    source: ProviderSecretSource,
}

impl ProviderSecret {
    /// Return the credential value.
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.value.as_str()
    }

    /// Return where the credential was resolved from.
    #[must_use]
    pub const fn source(&self) -> ProviderSecretSource {
        self.source
    }

    /// Consume the resolved secret while preserving zeroization.
    #[must_use]
    pub fn into_value(self) -> Zeroizing<String> {
        self.value
    }
}

impl fmt::Debug for ProviderSecret {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ProviderSecret")
            .field("value", &"[REDACTED]")
            .field("source", &self.source)
            .finish()
    }
}

/// Read-only credential-pool surface used by provider selection.
///
/// Every method has a conservative default so a legacy or minimal pool that
/// only exposes credential presence still works without panicking. An
/// implementation without row detail reports no usable entries rather than
/// treating an unknown row as live.
pub trait CredentialPoolView {
    /// Return whether the pool contains any credential rows.
    fn has_credentials(&self) -> bool {
        !self.entries().is_empty()
    }

    /// Return a non-secret snapshot of every row.
    fn entries(&self) -> Vec<CredentialPoolEntry> {
        Vec::new()
    }

    /// Return a non-secret snapshot of every row at `now_epoch_secs`.
    fn entries_at(&self, _now_epoch_secs: i64) -> Vec<CredentialPoolEntry> {
        self.entries()
    }

    /// Return whether a row can serve a request now.
    fn has_available(&self) -> bool {
        self.entries()
            .into_iter()
            .any(CredentialPoolEntry::is_available)
    }

    /// Return whether a row can serve a request at `now_epoch_secs`.
    fn has_available_at(&self, now_epoch_secs: i64) -> bool {
        self.entries_at(now_epoch_secs)
            .into_iter()
            .any(CredentialPoolEntry::is_available)
    }
}

/// Credential-pool surface that can expose API-key fallback candidates.
pub trait ApiKeyCredentialPool: CredentialPoolView {
    /// Return non-dead API-key candidates in pool preference order.
    ///
    /// The list is unconstrained: implementations skip rows bound to a
    /// specific endpoint, because such a key may only serve that endpoint and
    /// must never leak to the provider's default or unrelated endpoints.
    fn api_key_candidates(&self) -> Vec<Zeroizing<String>> {
        Vec::new()
    }
}

impl CredentialPoolView for CredentialPool {
    fn has_credentials(&self) -> bool {
        !CredentialPool::is_empty(self)
    }

    fn entries(&self) -> Vec<CredentialPoolEntry> {
        CredentialPool::entries(self)
    }

    fn entries_at(&self, now_epoch_secs: i64) -> Vec<CredentialPoolEntry> {
        CredentialPool::entries_at_epoch_secs(self, now_epoch_secs)
    }

    fn has_available(&self) -> bool {
        CredentialPool::has_available(self)
    }

    fn has_available_at(&self, now_epoch_secs: i64) -> bool {
        CredentialPool::has_available_at_epoch_secs(self, now_epoch_secs)
    }
}

impl ApiKeyCredentialPool for CredentialPool {
    fn api_key_candidates(&self) -> Vec<Zeroizing<String>> {
        CredentialPool::api_key_candidates(self)
    }
}

/// Return whether a configured secret is nonempty and not a known placeholder.
#[must_use]
pub fn has_usable_secret(value: &str) -> bool {
    let cleaned = value.trim();
    cleaned.chars().count() >= MIN_SECRET_LEN
        && !PLACEHOLDER_SECRET_VALUES
            .iter()
            .copied()
            .any(|placeholder| cleaned.eq_ignore_ascii_case(placeholder))
        && !is_placeholder_shape(cleaned)
}

/// Return whether a secret matches one of the placeholder shapes in examples.
fn is_placeholder_shape(value: &str) -> bool {
    let lowered = value.to_ascii_lowercase();
    if lowered.starts_with("your_") && lowered.ends_with("_here") {
        return true;
    }
    for &prefix in PLACEHOLDER_KEY_PREFIXES {
        if let Some(tail) = lowered.strip_prefix(prefix)
            && !tail.is_empty()
            && tail.chars().all(|character| character == 'x')
        {
            return true;
        }
    }
    let stripped: String = lowered
        .chars()
        .filter(|character| !matches!(character, ' ' | '-' | '_'))
        .collect();
    !stripped.is_empty() && stripped.chars().all(|character| character == 'x')
}

/// Return whether `value` carries the OpenRouter key prefix.
#[must_use]
pub fn looks_like_openrouter_key(value: &str) -> bool {
    value.trim().starts_with(OPENROUTER_KEY_PREFIX)
}

/// Return the trimmed value when it is usable and matches a known provider prefix.
fn usable_declared_secret(provider_id: &str, value: &str) -> Option<String> {
    let value = value.trim();
    if !has_usable_secret(value) {
        return None;
    }
    if provider_id.trim().eq_ignore_ascii_case("openrouter") && !looks_like_openrouter_key(value) {
        return None;
    }
    Some(value.to_owned())
}

/// Return whether a pool has at least one non-dead row.
///
/// An empty or legacy pool view without row detail reports `false`; it never
/// treats an unknown row as live.
#[must_use]
pub fn credential_pool_has_non_dead_entry(pool: &dyn CredentialPoolView) -> bool {
    pool.entries().into_iter().any(|entry| !entry.is_dead())
}

/// Return whether every row is an expired OAuth grant.
///
/// Mirrors the picker rule that a pool made entirely of terminal OAuth rows is
/// signed out even if those rows were not yet marked dead.
fn pool_is_all_expired_oauth(entries: &[CredentialPoolEntry]) -> bool {
    !entries.is_empty()
        && entries
            .iter()
            .all(|entry| entry.is_oauth() && entry.oauth_expired)
}

/// Return whether an OpenRouter credential is available from an environment
/// variable or a non-dead credential-pool row.
///
/// `read_env` is called for the native OpenRouter variable and the legacy
/// OpenAI variable; both must carry a usable OpenRouter-shaped key, matching
/// the prefix rule `resolve_api_key_provider_secret` enforces. A DEAD-only or
/// expired-OAuth-only pool is not a credential.
#[must_use]
pub fn openrouter_auto_detected<F>(read_env: F, pool: Option<&dyn CredentialPoolView>) -> bool
where
    F: Fn(&str) -> Option<String>,
{
    if read_env(OPENROUTER_API_KEY_ENV)
        .is_some_and(|value| usable_declared_secret("openrouter", &value).is_some())
    {
        return true;
    }
    if read_env(OPENAI_API_KEY_ENV)
        .is_some_and(|value| has_usable_secret(&value) && looks_like_openrouter_key(&value))
    {
        return true;
    }
    pool.is_some_and(|view| {
        let entries = view.entries();
        !pool_is_all_expired_oauth(&entries) && entries.iter().any(|entry| !entry.is_dead())
    })
}

/// Return whether a provider pool is usable at the current time.
///
/// `raw_pool_present` preserves a legacy opaque pool that has no inspectable
/// rows and does not claim credential presence. A human-facing picker
/// (`for_picker`) accepts a non-dead row even while it is cooling down because
/// a rate limit is not a signed-out account. A request path still requires a
/// currently available row. A pool made entirely of expired OAuth grants is
/// rejected in both modes.
#[must_use]
pub fn credential_pool_is_usable(
    pool: &dyn CredentialPoolView,
    raw_pool_present: bool,
    for_picker: bool,
) -> bool {
    credential_pool_is_usable_at(
        pool,
        raw_pool_present,
        for_picker,
        OffsetDateTime::now_utc().unix_timestamp(),
    )
}

/// Time-explicit form of [`credential_pool_is_usable`] for deterministic tests.
#[must_use]
pub fn credential_pool_is_usable_at(
    pool: &dyn CredentialPoolView,
    raw_pool_present: bool,
    for_picker: bool,
    now_epoch_secs: i64,
) -> bool {
    let entries = pool.entries_at(now_epoch_secs);
    if entries.is_empty() {
        return raw_pool_present && !pool.has_credentials();
    }
    if pool_is_all_expired_oauth(&entries) {
        return false;
    }
    if for_picker {
        entries.iter().any(|entry| !entry.is_dead())
    } else {
        pool.has_available_at(now_epoch_secs)
    }
}

/// Resolve an API-key provider secret from declared environment variables or
/// the credential pool.
///
/// Declared variables are checked in order first. The pool is a fallback;
/// DEAD, opted-out, and blank rows are skipped, rows constrained to a specific
/// endpoint are skipped because their key may only serve that endpoint, and a
/// declared provider prefix is enforced when one is known. An exhausted row
/// remains a candidate because only a permanent DEAD verdict proves the
/// credential unusable.
#[must_use]
pub fn resolve_api_key_provider_secret<F>(
    provider_id: &str,
    api_key_env_vars: &[&str],
    read_env: F,
    pool: Option<&dyn ApiKeyCredentialPool>,
) -> Option<ProviderSecret>
where
    F: Fn(&str) -> Option<String>,
{
    for variable in api_key_env_vars {
        if let Some(value) = read_env(variable)
            && let Some(value) = usable_declared_secret(provider_id, &value)
        {
            return Some(ProviderSecret {
                value: Zeroizing::new(value),
                source: ProviderSecretSource::Environment,
            });
        }
    }
    let pool = pool?;
    for candidate in pool.api_key_candidates() {
        if let Some(value) = usable_declared_secret(provider_id, candidate.as_str()) {
            return Some(ProviderSecret {
                value: Zeroizing::new(value),
                source: ProviderSecretSource::CredentialPool,
            });
        }
    }
    None
}

/// Return whether an API-key provider has any usable configured credential.
///
/// This is the status projection of [`resolve_api_key_provider_secret`], so a
/// DEAD-only pool reports signed out while an exhausted row remains configured.
#[must_use]
pub fn api_key_provider_status<F>(
    provider_id: &str,
    api_key_env_vars: &[&str],
    read_env: F,
    pool: Option<&dyn ApiKeyCredentialPool>,
) -> ApiKeyProviderStatus
where
    F: Fn(&str) -> Option<String>,
{
    ApiKeyProviderStatus {
        logged_in: resolve_api_key_provider_secret(provider_id, api_key_env_vars, read_env, pool)
            .is_some(),
    }
}

/// Scope-aware form of [`resolve_api_key_provider_secret`].
#[must_use]
pub fn resolve_api_key_provider_secret_from_scope(
    provider_id: &str,
    api_key_env_vars: &[&str],
    secrets: &SecretScope,
    pool: Option<&dyn ApiKeyCredentialPool>,
) -> Option<ProviderSecret> {
    resolve_api_key_provider_secret(
        provider_id,
        api_key_env_vars,
        |variable| secrets.get(variable).map(|value| value.as_str().to_owned()),
        pool,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool::{CredentialAuthType, CredentialState, PooledCredential};

    struct FakePool {
        entries: Vec<CredentialPoolEntry>,
    }

    impl CredentialPoolView for FakePool {
        fn entries(&self) -> Vec<CredentialPoolEntry> {
            self.entries.clone()
        }
    }

    fn row(state: CredentialState, auth_type: CredentialAuthType) -> CredentialPoolEntry {
        CredentialPoolEntry {
            state,
            auth_type,
            opted_out: false,
            blank: false,
            oauth_expired: false,
        }
    }

    #[test]
    fn dead_only_pool_is_unconfigured_across_autodetect_and_picker() {
        let dead = FakePool {
            entries: vec![row(CredentialState::Dead, CredentialAuthType::ApiKey)],
        };
        assert!(!openrouter_auto_detected(
            |_| None,
            Some(&dead as &dyn CredentialPoolView)
        ));
        assert!(!credential_pool_is_usable(&dead, false, true));
        assert!(!credential_pool_is_usable(&dead, false, false));
    }

    #[test]
    fn dead_and_live_pool_is_configured_everywhere() {
        let mixed = FakePool {
            entries: vec![
                row(CredentialState::Dead, CredentialAuthType::ApiKey),
                row(CredentialState::Active, CredentialAuthType::ApiKey),
            ],
        };
        assert!(openrouter_auto_detected(
            |_| None,
            Some(&mixed as &dyn CredentialPoolView)
        ));
        assert!(credential_pool_is_usable(&mixed, false, true));
        assert!(credential_pool_is_usable(&mixed, false, false));
    }

    #[test]
    fn exhausted_only_pool_stays_visible_to_autodetect_and_picker() {
        let exhausted = FakePool {
            entries: vec![row(CredentialState::Exhausted, CredentialAuthType::ApiKey)],
        };
        assert!(openrouter_auto_detected(
            |_| None,
            Some(&exhausted as &dyn CredentialPoolView)
        ));
        assert!(credential_pool_is_usable(&exhausted, false, true));
        assert!(!credential_pool_is_usable(&exhausted, false, false));
    }

    #[test]
    fn expired_oauth_pool_is_rejected_but_live_oauth_is_accepted() {
        let mut expired_row = row(CredentialState::Active, CredentialAuthType::OAuth);
        expired_row.oauth_expired = true;
        let expired = FakePool {
            entries: vec![expired_row],
        };
        assert!(!credential_pool_is_usable(&expired, false, true));
        assert!(!credential_pool_is_usable(&expired, false, false));

        let live = FakePool {
            entries: vec![row(CredentialState::Active, CredentialAuthType::OAuth)],
        };
        assert!(credential_pool_is_usable(&live, false, true));
        assert!(credential_pool_is_usable(&live, false, false));
    }

    #[test]
    fn minimal_pool_view_falls_back_without_treating_unknown_rows_as_live() {
        let minimal = FakePool {
            entries: Vec::new(),
        };
        assert!(!openrouter_auto_detected(
            |_| None,
            Some(&minimal as &dyn CredentialPoolView)
        ));
        assert!(!credential_pool_is_usable(&minimal, false, true));
        assert!(credential_pool_is_usable(&minimal, true, true));
    }

    #[test]
    fn openrouter_environment_and_legacy_shape_are_detected() {
        assert!(openrouter_auto_detected(
            |key| (key == OPENROUTER_API_KEY_ENV)
                .then(|| ["sk", "-or-v1-", "fixture1234"].concat()),
            None
        ));
        assert!(openrouter_auto_detected(
            |key| (key == OPENAI_API_KEY_ENV).then(|| "sk-or-fixture".to_owned()),
            None
        ));
        assert!(!openrouter_auto_detected(
            |key| (key == OPENAI_API_KEY_ENV).then(|| "fixture-openai-key".to_owned()),
            None
        ));
    }

    #[test]
    fn openrouter_auto_detection_requires_native_key_shape_and_live_oauth_rows() {
        // The native variable must carry an OpenRouter-shaped key, matching
        // the prefix rule resolve_api_key_provider_secret enforces.
        assert!(!openrouter_auto_detected(
            |key| (key == OPENROUTER_API_KEY_ENV).then(|| "fixture-openai-key".to_owned()),
            None
        ));

        // A pool made entirely of expired OAuth grants is signed out, exactly
        // like the picker and the status projection.
        let mut expired_row = row(CredentialState::Active, CredentialAuthType::OAuth);
        expired_row.oauth_expired = true;
        let expired_only = FakePool {
            entries: vec![expired_row],
        };
        assert!(!openrouter_auto_detected(
            |_| None,
            Some(&expired_only as &dyn CredentialPoolView)
        ));

        // A live OAuth row alongside the expired one keeps the provider
        // detected.
        let mixed = FakePool {
            entries: vec![
                expired_row,
                row(CredentialState::Active, CredentialAuthType::OAuth),
            ],
        };
        assert!(openrouter_auto_detected(
            |_| None,
            Some(&mixed as &dyn CredentialPoolView)
        ));
    }

    #[test]
    fn api_key_resolution_skips_dead_pool_rows_and_honors_environment_first() {
        let pool = CredentialPool::from_credentials(vec![
            PooledCredential::new(Zeroizing::new("fixture-dead-key".to_owned())),
            PooledCredential::new(Zeroizing::new("fixture-live-key".to_owned())),
        ]);
        assert!(pool.mark_dead(0, "fixture revoked", true));
        let pool_view: &dyn ApiKeyCredentialPool = &pool;
        assert!(api_key_provider_status("anthropic", &[], |_| None, Some(pool_view)).logged_in);
        let resolved = resolve_api_key_provider_secret("anthropic", &[], |_| None, Some(pool_view));
        assert_eq!(
            resolved.as_ref().map(ProviderSecret::as_str),
            Some("fixture-live-key")
        );
        assert_eq!(
            resolved.as_ref().map(ProviderSecret::source),
            Some(ProviderSecretSource::CredentialPool)
        );

        let from_env = resolve_api_key_provider_secret(
            "anthropic",
            &["FIXTURE_PROVIDER_KEY"],
            |key| (key == "FIXTURE_PROVIDER_KEY").then(|| "fixture-env-key".to_owned()),
            Some(pool_view),
        );
        assert_eq!(
            from_env.as_ref().map(ProviderSecret::as_str),
            Some("fixture-env-key")
        );
        assert_eq!(
            from_env.as_ref().map(ProviderSecret::source),
            Some(ProviderSecretSource::Environment)
        );
    }

    #[test]
    fn api_key_resolution_never_returns_a_dead_only_pool() {
        let pool = CredentialPool::from_credentials(vec![PooledCredential::new(Zeroizing::new(
            "fixture-dead-key".to_owned(),
        ))]);
        assert!(pool.mark_dead(0, "fixture revoked", true));
        let pool_view: &dyn ApiKeyCredentialPool = &pool;
        assert!(!api_key_provider_status("anthropic", &[], |_| None, Some(pool_view)).logged_in);
        assert!(
            resolve_api_key_provider_secret("anthropic", &[], |_| None, Some(pool_view)).is_none()
        );
    }

    #[test]
    fn exhausted_only_pool_stays_configured_but_is_not_request_ready() {
        let pool = CredentialPool::from_credentials(vec![PooledCredential::new(Zeroizing::new(
            "fixture-cooling-key".to_owned(),
        ))]);
        pool.mark_rate_limited("fixture-cooling-key", std::time::Duration::from_secs(600));
        let pool_view: &dyn ApiKeyCredentialPool = &pool;
        assert!(api_key_provider_status("anthropic", &[], |_| None, Some(pool_view)).logged_in);
        assert!(!credential_pool_is_usable(&pool, false, false));
        assert!(credential_pool_is_usable(&pool, false, true));
    }

    #[test]
    fn openrouter_dead_fallback_never_becomes_a_secret_candidate() {
        let pool = CredentialPool::from_credentials(vec![PooledCredential::new(Zeroizing::new(
            "sk-or-fixture-dead".to_owned(),
        ))]);
        assert!(pool.mark_dead(0, "fixture revoked", true));
        let pool_view: &dyn ApiKeyCredentialPool = &pool;
        assert!(
            resolve_api_key_provider_secret("openrouter", &[], |_| None, Some(pool_view)).is_none()
        );
    }

    #[test]
    fn expired_oauth_pool_rejects_picker_at_explicit_time() {
        let pool = CredentialPool::from_credentials(vec![
            PooledCredential::new(Zeroizing::new("fixture-expired-oauth".to_owned()))
                .with_auth_type(CredentialAuthType::OAuth)
                .with_expires_at_epoch_secs(1_000),
        ]);
        assert!(!credential_pool_is_usable_at(&pool, false, true, 2_000));
        assert!(credential_pool_is_usable_at(&pool, false, true, 500));
        assert!(credential_pool_is_usable_at(&pool, false, false, 500));
    }

    #[test]
    fn placeholder_and_prefix_validation_prevent_misdetection() {
        assert!(!has_usable_secret(""));
        assert!(!has_usable_secret("xxxx"));
        assert!(!has_usable_secret("your_api_key_here"));
        assert!(has_usable_secret("fixture-key"));
        assert!(looks_like_openrouter_key("sk-or-fixture"));
        assert!(!looks_like_openrouter_key("fixture-openai-key"));
    }
}
