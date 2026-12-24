#![forbid(unsafe_code)]
//! Grounded integration tests for authentication health value types.

use hermes_providers::auth_health::{
    AuthEvalError, AuthHealthStatus, LocalGrantState, ProbeOutcome, RefreshedCredential,
    StaleReason,
};

#[test]
fn auth_health_status_variants_are_constructible() {
    assert!(matches!(
        AuthHealthStatus::Healthy,
        AuthHealthStatus::Healthy
    ));
    assert!(matches!(AuthHealthStatus::Stale, AuthHealthStatus::Stale));
    assert!(matches!(AuthHealthStatus::Absent, AuthHealthStatus::Absent));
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
fn probe_outcome_and_local_grant_state_preserve_payloads() {
    assert_eq!(ProbeOutcome::Accepted, ProbeOutcome::Accepted);
    assert_eq!(
        ProbeOutcome::Rejected("denied".to_owned()),
        ProbeOutcome::Rejected("denied".to_owned())
    );
    assert_eq!(
        ProbeOutcome::Unknown("unavailable".to_owned()),
        ProbeOutcome::Unknown("unavailable".to_owned())
    );
    assert_eq!(LocalGrantState::Absent, LocalGrantState::Absent);
    assert_eq!(LocalGrantState::Healthy, LocalGrantState::Healthy);
    assert_eq!(LocalGrantState::NeedsRefresh, LocalGrantState::NeedsRefresh);
    assert_eq!(
        LocalGrantState::Terminal("revoked".to_owned()),
        LocalGrantState::Terminal("revoked".to_owned())
    );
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
fn refreshed_credential_accessors_and_equality_use_synthetic_values() {
    let token = "synthetic-access-token";
    let url = "https://api.example.invalid/v1";
    let from_parts = RefreshedCredential::from_parts(token, Some(url.to_owned()));
    let with_url = RefreshedCredential::new(token).with_base_url(url);
    let without_url = RefreshedCredential::new(token);

    assert_eq!(from_parts.access_token(), token);
    assert_eq!(from_parts.token(), token);
    assert_eq!(from_parts.base_url(), Some(url));
    assert!(PartialEq::eq(&from_parts, &with_url));
    assert!(PartialEq::ne(&from_parts, &without_url));
    assert_eq!(without_url.base_url(), None);
    assert!(PartialEq::eq(
        &RefreshedCredential::from_parts(token, None),
        &without_url
    ));
}

#[test]
fn refreshed_credential_rejects_invalid_base_urls() {
    for raw in [
        "",
        "https://api.example.invalid/\u{7f}",
        "http://api.example.invalid",
    ] {
        let from_parts = RefreshedCredential::from_parts("synthetic-token", Some(raw.to_owned()));
        assert_eq!(from_parts.base_url(), None);

        let with_url = RefreshedCredential::new("synthetic-token").with_base_url(raw);
        assert_eq!(with_url.base_url(), None);
        assert_eq!(with_url.access_token(), "synthetic-token");
    }
}
