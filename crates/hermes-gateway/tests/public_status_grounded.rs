#![forbid(unsafe_code)]
//! Grounded tests for public gateway status projection helpers.

use std::collections::HashSet;

use hermes_gateway::public_status::{
    classify_gateway_error, is_profile_platform_status_key, normalize_updated_at,
    public_platform_entry, status_platform_key_allowed, strip_private_platform_entry_keys,
};
use serde_json::{Value, json};

#[test]
fn public_entry_is_empty_for_non_object_values() {
    assert!(public_platform_entry(&Value::Null).is_empty());
    assert!(public_platform_entry(&json!(false)).is_empty());
    assert!(public_platform_entry(&json!([])).is_empty());
    assert!(public_platform_entry(&json!({})).is_empty());
}

#[test]
fn stripping_private_keys_preserves_an_empty_object() {
    let value = json!({});
    assert_eq!(strip_private_platform_entry_keys(&value), value);
}

#[test]
fn configured_status_keys_form_an_explicit_allowlist() {
    let configured = HashSet::from([String::from("status")]);
    assert!(status_platform_key_allowed("status", Some(&configured)));
    assert!(!status_platform_key_allowed("missing", Some(&configured)));
}

#[test]
fn blank_and_unrelated_profile_status_keys_are_rejected() {
    assert!(!is_profile_platform_status_key(""));
    assert!(!is_profile_platform_status_key("   "));
    assert!(!is_profile_platform_status_key("unrelated-key"));
}

#[test]
fn blank_gateway_errors_share_the_missing_error_classification() {
    let missing = classify_gateway_error(None);
    assert_ne!(missing, "");
    assert_eq!(classify_gateway_error(Some("")), missing);
    assert_eq!(classify_gateway_error(Some(" \t ")), missing);
}

#[test]
fn missing_and_malformed_updated_at_values_are_omitted() {
    let now_unix_secs = Some(1_700_000_000.0);
    assert_eq!(normalize_updated_at(&Value::Null, now_unix_secs), None);
    assert_eq!(normalize_updated_at(&json!({}), now_unix_secs), None);
    assert_eq!(
        normalize_updated_at(&json!({ "updated_at": null }), now_unix_secs),
        None
    );
    assert_eq!(
        normalize_updated_at(&json!({ "updated_at": {} }), now_unix_secs),
        None
    );
}
