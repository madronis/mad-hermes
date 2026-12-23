#![forbid(unsafe_code)]
//! Deterministic integration tests for fast-mode service-tier eligibility.

use hermes_providers::{
    SERVICE_TIER_PRIORITY, is_official_openai_host, openai_fast_region_allows,
    resolve_service_tier_eligibility,
};

const OFFICIAL_BASE_URL: &str = "https://api.openai.com/v1";
const PROXY_BASE_URL: &str = "https://api.example.invalid/v1";
const US_REGIONAL_BASE_URL: &str = "https://us.api.openai.com/v1";
const EU_REGIONAL_BASE_URL: &str = "https://eu.api.openai.com/v1";
const SYNTHETIC_FAST_MODEL: &str = "o4-synthetic";
const SYNTHETIC_CODEX_MODEL: &str = "o4-codex-synthetic";

#[test]
fn service_tier_priority_has_stable_wire_value() {
    assert_eq!(SERVICE_TIER_PRIORITY, "priority");
}

#[test]
fn official_host_accepts_canonical_and_regional_endpoints() {
    assert!(is_official_openai_host(OFFICIAL_BASE_URL));
    assert!(is_official_openai_host(US_REGIONAL_BASE_URL));
    assert!(!is_official_openai_host("http://api.openai.com/v1"));
    assert!(!is_official_openai_host("https://api.openai.com:8443/v1"));
    assert!(!is_official_openai_host(PROXY_BASE_URL));
    assert!(!is_official_openai_host(""));
}

#[test]
fn fast_region_rejects_custom_hosts_and_empty_inputs() {
    assert!(!openai_fast_region_allows(
        PROXY_BASE_URL,
        SYNTHETIC_FAST_MODEL
    ));
    assert!(!openai_fast_region_allows("", SYNTHETIC_FAST_MODEL));
    assert!(!openai_fast_region_allows(OFFICIAL_BASE_URL, ""));
}

#[test]
fn fast_region_respects_regional_boundaries() {
    assert!(openai_fast_region_allows(
        US_REGIONAL_BASE_URL,
        SYNTHETIC_FAST_MODEL
    ));
    assert_eq!(
        resolve_service_tier_eligibility(
            "openai",
            Some(US_REGIONAL_BASE_URL),
            SYNTHETIC_FAST_MODEL
        ),
        Some(SERVICE_TIER_PRIORITY)
    );

    assert!(!openai_fast_region_allows(
        EU_REGIONAL_BASE_URL,
        SYNTHETIC_FAST_MODEL
    ));
    assert_eq!(
        resolve_service_tier_eligibility(
            "openai",
            Some(EU_REGIONAL_BASE_URL),
            SYNTHETIC_FAST_MODEL
        ),
        None
    );
}

#[test]
fn eligibility_grants_fast_models_on_official_and_default_routes() {
    for base_url in [Some(OFFICIAL_BASE_URL), None] {
        assert_eq!(
            resolve_service_tier_eligibility("openai", base_url, SYNTHETIC_FAST_MODEL),
            Some(SERVICE_TIER_PRIORITY)
        );
    }
}

#[test]
fn custom_provider_is_judged_as_openai_only_on_official_hosts() {
    assert_eq!(
        resolve_service_tier_eligibility("custom", Some(OFFICIAL_BASE_URL), SYNTHETIC_FAST_MODEL),
        Some(SERVICE_TIER_PRIORITY)
    );
    assert_eq!(
        resolve_service_tier_eligibility("custom", Some(PROXY_BASE_URL), SYNTHETIC_FAST_MODEL),
        None
    );
}

#[test]
fn eligibility_denies_non_openai_contexts_even_for_fast_models() {
    for (provider, base_url) in [
        ("synthetic-provider", Some(OFFICIAL_BASE_URL)),
        ("openai", Some(PROXY_BASE_URL)),
        ("openai", Some("http://api.openai.com/v1")),
        ("openai", Some("https://api.openai.com:8443/v1")),
    ] {
        assert_eq!(
            resolve_service_tier_eligibility(provider, base_url, SYNTHETIC_FAST_MODEL),
            None
        );
    }

    assert_eq!(
        resolve_service_tier_eligibility("openai", Some(OFFICIAL_BASE_URL), SYNTHETIC_CODEX_MODEL),
        None
    );
}
