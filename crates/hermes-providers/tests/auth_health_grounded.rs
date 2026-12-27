#![forbid(unsafe_code)]
//! Grounded integration tests for OAuth provider authentication health.

use std::cell::Cell;

use hermes_providers::auth_health::{
    AuthEvalError, AuthHealthStatus, LocalGrantState, OAuthHealthBackend, ProbeOutcome,
    ProviderAuthHealth, RefreshedCredential, StaleReason, evaluate_provider_auth_health,
    verify_and_restore_provider_auth,
};

const TOKEN: &str = "synthetic-access-token";
const REFRESH_DETAIL: &str = "Codex OAuth token could not be refreshed.";
const MISSING_TOKENS_DETAIL: &str = "No usable Codex OAuth token found. Sign in again.";

#[derive(Default)]
struct Calls {
    inspect: Cell<usize>,
    refresh: Cell<usize>,
    probe: Cell<usize>,
    last_force: Cell<Option<bool>>,
}

struct FakeBackend {
    grant: Result<LocalGrantState, AuthEvalError>,
    refresh_result: Result<Option<RefreshedCredential>, AuthEvalError>,
    probe_outcome: ProbeOutcome,
    calls: Calls,
}

impl FakeBackend {
    fn new(grant: Result<LocalGrantState, AuthEvalError>) -> Self {
        Self {
            grant,
            refresh_result: Ok(Some(RefreshedCredential::new(TOKEN))),
            probe_outcome: ProbeOutcome::Accepted,
            calls: Calls::default(),
        }
    }

    fn with_refresh(mut self, result: Result<Option<RefreshedCredential>, AuthEvalError>) -> Self {
        self.refresh_result = result;
        self
    }

    fn with_probe(mut self, outcome: ProbeOutcome) -> Self {
        self.probe_outcome = outcome;
        self
    }
}

impl OAuthHealthBackend for FakeBackend {
    fn inspect(&self, provider: &str) -> Result<LocalGrantState, AuthEvalError> {
        assert_eq!(provider, "openai-codex");
        self.calls.inspect.set(self.calls.inspect.get() + 1);
        self.grant.clone()
    }

    fn refresh(
        &self,
        provider: &str,
        force: bool,
    ) -> Result<Option<RefreshedCredential>, AuthEvalError> {
        assert_eq!(provider, "openai-codex");
        self.calls.refresh.set(self.calls.refresh.get() + 1);
        self.calls.last_force.set(Some(force));
        self.refresh_result.clone()
    }

    fn probe(&self, provider: &str, credential: &RefreshedCredential) -> ProbeOutcome {
        assert_eq!(provider, "openai-codex");
        assert_eq!(credential.access_token(), TOKEN);
        self.calls.probe.set(self.calls.probe.get() + 1);
        self.probe_outcome.clone()
    }
}

fn evaluate(
    backend: &FakeBackend,
    attempt_refresh: bool,
    raise_on_transient: bool,
) -> Result<ProviderAuthHealth, AuthEvalError> {
    evaluate_provider_auth_health(
        backend,
        "openai-codex",
        attempt_refresh,
        None,
        raise_on_transient,
        1_700_000_000.0,
    )
}

fn restore(backend: &FakeBackend) -> ProviderAuthHealth {
    verify_and_restore_provider_auth(backend, "openai-codex", None, 1_700_000_000.0)
}

fn health_from(result: Result<ProviderAuthHealth, AuthEvalError>) -> ProviderAuthHealth {
    let Ok(health) = result else {
        panic!("expected an evaluated auth health snapshot");
    };
    health
}

fn error_from(result: Result<ProviderAuthHealth, AuthEvalError>) -> AuthEvalError {
    let Err(error) = result else {
        panic!("expected an authentication evaluation error");
    };
    error
}

fn assert_health(
    health: &ProviderAuthHealth,
    status: AuthHealthStatus,
    reason: Option<StaleReason>,
    detail: Option<&str>,
) {
    assert_eq!(health.status, status);
    assert_eq!(health.reason, reason);
    assert_eq!(health.detail.as_deref(), detail);
}

fn assert_calls(backend: &FakeBackend, inspect: usize, refresh: usize, probe: usize) {
    assert_eq!(backend.calls.inspect.get(), inspect);
    assert_eq!(backend.calls.refresh.get(), refresh);
    assert_eq!(backend.calls.probe.get(), probe);
}

#[test]
fn stale_reason_strings_cover_every_variant() {
    assert_eq!(StaleReason::RefreshRejected.as_str(), "refresh_rejected");
    assert_eq!(StaleReason::ExpiredNoRefresh.as_str(), "expired_no_refresh");
    assert_eq!(StaleReason::ApiRejected401.as_str(), "api_rejected_401");
    assert_eq!(StaleReason::MissingTokens.as_str(), "missing_tokens");
    assert_eq!(StaleReason::ProbeUnreachable.as_str(), "probe_unreachable");
}

#[test]
fn auth_eval_error_classification_and_message_are_consistent() {
    let terminal = AuthEvalError::Terminal("grant revoked".to_owned());
    assert!(terminal.is_terminal());
    assert!(!terminal.is_transient());
    assert_eq!(terminal.message(), "grant revoked");

    let transient = AuthEvalError::Transient("temporarily unavailable".to_owned());
    assert!(!transient.is_terminal());
    assert!(transient.is_transient());
    assert_eq!(transient.message(), "temporarily unavailable");
}

#[test]
fn refreshed_credential_accessors_equality_and_debug_redaction() {
    let url = "https://api.example.invalid/v1";
    let from_parts = RefreshedCredential::from_parts(TOKEN, Some(url.to_owned()));
    let chained = RefreshedCredential::new(TOKEN).with_base_url(url);
    let token_only = RefreshedCredential::new(TOKEN);

    assert_eq!(from_parts.access_token(), TOKEN);
    assert_eq!(from_parts.token(), TOKEN);
    assert_eq!(from_parts.base_url(), Some(url));
    assert_eq!(from_parts, chained);
    assert_ne!(from_parts, token_only);
    assert_eq!(token_only.base_url(), None);
    assert_eq!(RefreshedCredential::from_parts(TOKEN, None), token_only);

    let debug = format!("{from_parts:?}");
    assert!(!debug.contains(TOKEN));
    assert!(debug.contains("[REDACTED]"));
}

#[test]
fn refreshed_credential_rejects_invalid_base_urls() {
    let blank_parts = RefreshedCredential::from_parts(TOKEN, Some(String::new()));
    let blank_chained = RefreshedCredential::new(TOKEN).with_base_url("");
    assert_eq!(blank_parts.base_url(), None);
    assert_eq!(blank_chained.base_url(), None);

    for credential in [blank_parts, blank_chained] {
        let backend =
            FakeBackend::new(Ok(LocalGrantState::Healthy)).with_refresh(Ok(Some(credential)));
        let health = restore(&backend);
        assert_health(&health, AuthHealthStatus::Healthy, None, None);
        assert_calls(&backend, 1, 1, 1);
        assert_eq!(backend.calls.last_force.get(), Some(true));
    }

    let unsafe_urls = [
        "http://api.example.invalid",
        "https://api.example.invalid/\u{7f}",
    ];
    for raw in unsafe_urls {
        let constructed = RefreshedCredential::from_parts(TOKEN, Some(raw.to_owned()));
        let chained = RefreshedCredential::new(TOKEN).with_base_url(raw);
        assert_eq!(constructed.base_url(), None);
        assert_eq!(chained.base_url(), None);
        assert_eq!(constructed.access_token(), TOKEN);
        assert_eq!(chained.access_token(), TOKEN);

        for credential in [constructed, chained] {
            let backend =
                FakeBackend::new(Ok(LocalGrantState::Healthy)).with_refresh(Ok(Some(credential)));
            let health = restore(&backend);
            assert_health(
                &health,
                AuthHealthStatus::Stale,
                Some(StaleReason::MissingTokens),
                Some(MISSING_TOKENS_DETAIL),
            );
            assert_calls(&backend, 1, 1, 0);
            assert_eq!(backend.calls.last_force.get(), Some(true));
        }
    }
}

#[test]
fn evaluate_health_without_refresh_covers_grant_states() {
    for attempt_refresh in [false, true] {
        let healthy = FakeBackend::new(Ok(LocalGrantState::Healthy));
        let health = health_from(evaluate(&healthy, attempt_refresh, false));
        assert_health(&health, AuthHealthStatus::Healthy, None, None);
        assert_calls(&healthy, 1, 0, 0);
        assert_eq!(healthy.calls.last_force.get(), None);

        let absent = FakeBackend::new(Ok(LocalGrantState::Absent));
        let health = health_from(evaluate(&absent, attempt_refresh, false));
        assert_health(&health, AuthHealthStatus::Absent, None, None);
        assert_calls(&absent, 1, 0, 0);
        assert_eq!(absent.calls.last_force.get(), None);

        let terminal = FakeBackend::new(Ok(LocalGrantState::Terminal("grant revoked".to_owned())));
        let health = health_from(evaluate(&terminal, attempt_refresh, false));
        assert_health(
            &health,
            AuthHealthStatus::Stale,
            Some(StaleReason::RefreshRejected),
            Some("grant revoked"),
        );
        assert_calls(&terminal, 1, 0, 0);
        assert_eq!(terminal.calls.last_force.get(), None);
    }

    let needs_refresh = FakeBackend::new(Ok(LocalGrantState::NeedsRefresh));
    let health = health_from(evaluate(&needs_refresh, false, false));
    assert_health(&health, AuthHealthStatus::Healthy, None, None);
    assert_calls(&needs_refresh, 1, 0, 0);
    assert_eq!(needs_refresh.calls.last_force.get(), None);
}

#[test]
fn evaluate_health_refresh_reports_success_and_missing_credentials() {
    let refreshed = FakeBackend::new(Ok(LocalGrantState::NeedsRefresh));
    let health = health_from(evaluate(&refreshed, true, false));
    assert_health(&health, AuthHealthStatus::Healthy, None, None);
    assert_calls(&refreshed, 1, 1, 0);
    assert_eq!(refreshed.calls.last_force.get(), Some(false));

    let none = FakeBackend::new(Ok(LocalGrantState::NeedsRefresh)).with_refresh(Ok(None));
    let health = health_from(evaluate(&none, true, false));
    assert_health(
        &health,
        AuthHealthStatus::Stale,
        Some(StaleReason::ExpiredNoRefresh),
        Some(REFRESH_DETAIL),
    );
    assert_calls(&none, 1, 1, 0);
    assert_eq!(none.calls.last_force.get(), Some(false));

    let unsafe_url =
        RefreshedCredential::from_parts(TOKEN, Some("http://api.example.invalid".to_owned()));
    let unusable =
        FakeBackend::new(Ok(LocalGrantState::NeedsRefresh)).with_refresh(Ok(Some(unsafe_url)));
    let health = health_from(evaluate(&unusable, true, false));
    assert_health(
        &health,
        AuthHealthStatus::Stale,
        Some(StaleReason::ExpiredNoRefresh),
        Some(REFRESH_DETAIL),
    );
    assert_calls(&unusable, 1, 1, 0);
    assert_eq!(unusable.calls.last_force.get(), Some(false));
}

#[test]
fn evaluate_health_refresh_errors_respect_raise_on_transient() {
    for raise_on_transient in [false, true] {
        let terminal = FakeBackend::new(Ok(LocalGrantState::NeedsRefresh))
            .with_refresh(Err(AuthEvalError::Terminal("refresh denied".to_owned())));
        let health = health_from(evaluate(&terminal, true, raise_on_transient));
        assert_health(
            &health,
            AuthHealthStatus::Stale,
            Some(StaleReason::RefreshRejected),
            Some("refresh denied"),
        );
        assert_calls(&terminal, 1, 1, 0);
        assert_eq!(terminal.calls.last_force.get(), Some(false));
    }

    let suppressed = FakeBackend::new(Ok(LocalGrantState::NeedsRefresh))
        .with_refresh(Err(AuthEvalError::Transient("network blip".to_owned())));
    let health = health_from(evaluate(&suppressed, true, false));
    assert_health(&health, AuthHealthStatus::Healthy, None, None);
    assert_calls(&suppressed, 1, 1, 0);
    assert_eq!(suppressed.calls.last_force.get(), Some(false));

    let raised = FakeBackend::new(Ok(LocalGrantState::NeedsRefresh))
        .with_refresh(Err(AuthEvalError::Transient("network blip".to_owned())));
    let error = error_from(evaluate(&raised, true, true));
    assert_eq!(error, AuthEvalError::Transient("network blip".to_owned()));
    assert_calls(&raised, 1, 1, 0);
    assert_eq!(raised.calls.last_force.get(), Some(false));
}

#[test]
fn evaluate_health_inspect_errors_respect_raise_on_transient() {
    let terminal = FakeBackend::new(Err(AuthEvalError::Terminal("inspect revoked".to_owned())));
    let health = health_from(evaluate(&terminal, false, false));
    assert_health(
        &health,
        AuthHealthStatus::Stale,
        Some(StaleReason::RefreshRejected),
        Some("inspect revoked"),
    );
    assert_calls(&terminal, 1, 0, 0);
    assert_eq!(terminal.calls.last_force.get(), None);

    let suppressed = FakeBackend::new(Err(AuthEvalError::Transient("lookup failed".to_owned())));
    let health = health_from(evaluate(&suppressed, false, false));
    assert_health(&health, AuthHealthStatus::Healthy, None, None);
    assert_calls(&suppressed, 1, 0, 0);
    assert_eq!(suppressed.calls.last_force.get(), None);

    let raised = FakeBackend::new(Err(AuthEvalError::Transient("lookup failed".to_owned())));
    let error = error_from(evaluate(&raised, false, true));
    assert_eq!(error, AuthEvalError::Transient("lookup failed".to_owned()));
    assert_calls(&raised, 1, 0, 0);
    assert_eq!(raised.calls.last_force.get(), None);
}

#[test]
fn verify_and_restore_absent_skips_refresh_and_probe() {
    let absent = FakeBackend::new(Ok(LocalGrantState::Absent));
    let health = restore(&absent);
    assert_health(&health, AuthHealthStatus::Absent, None, None);
    assert_calls(&absent, 1, 0, 0);
    assert_eq!(absent.calls.last_force.get(), None);
}

#[test]
fn verify_and_restore_probes_accepted_rejected_and_unknown() {
    for grant in [
        LocalGrantState::Healthy,
        LocalGrantState::NeedsRefresh,
        LocalGrantState::Terminal("needs sign-in".to_owned()),
    ] {
        let accepted = FakeBackend::new(Ok(grant.clone())).with_probe(ProbeOutcome::Accepted);
        let health = restore(&accepted);
        assert_health(&health, AuthHealthStatus::Healthy, None, None);
        assert_calls(&accepted, 1, 1, 1);
        assert_eq!(accepted.calls.last_force.get(), Some(true));

        let rejected = FakeBackend::new(Ok(grant.clone()))
            .with_probe(ProbeOutcome::Rejected("api rejected".to_owned()));
        let health = restore(&rejected);
        assert_health(
            &health,
            AuthHealthStatus::Stale,
            Some(StaleReason::ApiRejected401),
            Some("api rejected"),
        );
        assert_calls(&rejected, 1, 1, 1);
        assert_eq!(rejected.calls.last_force.get(), Some(true));

        let unknown = FakeBackend::new(Ok(grant))
            .with_probe(ProbeOutcome::Unknown("probe timed out".to_owned()));
        let health = restore(&unknown);
        assert_health(
            &health,
            AuthHealthStatus::Stale,
            Some(StaleReason::ProbeUnreachable),
            Some("probe timed out"),
        );
        assert_calls(&unknown, 1, 1, 1);
        assert_eq!(unknown.calls.last_force.get(), Some(true));
    }
}
