#![forbid(unsafe_code)]
//! Grounded tests for public gateway status projection helpers.

use std::collections::HashSet;

use hermes_gateway::public_status::{
    classify_gateway_error, is_profile_platform_status_key, normalize_updated_at,
    public_platform_entry, status_platform_key_allowed, strip_private_platform_entry_keys,
};
use serde_json::{Map, Value, json};

#[test]
fn public_entry_is_empty_for_non_object_values() {
    assert_eq!(public_platform_entry(&Value::Null), Map::new());
    assert_eq!(public_platform_entry(&json!(false)), Map::new());
    assert_eq!(public_platform_entry(&json!([])), Map::new());
    assert_eq!(public_platform_entry(&json!({})), Map::new());
}

#[test]
fn stripping_private_keys_removes_writer_stamps_and_keeps_public_fields() {
    let empty = json!({});
    assert_eq!(strip_private_platform_entry_keys(&empty), empty);
    assert_eq!(strip_private_platform_entry_keys(&Value::Null), Value::Null);

    let populated = json!({
        "state": "connected",
        "error_code": "auth_failed",
        "needs_attention": false,
        "writer_pid": 4242,
        "writer_start_time": "2023-11-14T22:00:00Z"
    });
    assert_eq!(
        strip_private_platform_entry_keys(&populated),
        json!({
            "state": "connected",
            "error_code": "auth_failed",
            "needs_attention": false
        })
    );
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
fn public_platform_entry_projects_each_allowlisted_field() {
    let entry = json!({
        "state": "connected",
        "error_code": "auth_failed",
        "needs_attention": true,
        "retrying_since": "2023-11-14T22:13:20Z",
        "updated_at": "2023-11-14T23:13:20+01:00",
        "writer_pid": 4242,
        "writer_start_time": "2023-11-14T22:00:00Z",
        "detail": "internal diagnostics stay private"
    });
    assert_eq!(
        Value::Object(public_platform_entry(&entry)),
        json!({
            "state": "connected",
            "error_code": "auth_failed",
            "needs_attention": true,
            "retrying_since": "2023-11-14T22:13:20+00:00",
            "updated_at": "2023-11-14T23:13:20+01:00"
        })
    );
}

#[test]
fn public_platform_entry_retains_every_allowlisted_state() {
    for state in [
        "connected",
        "connecting",
        "disabled",
        "disconnected",
        "fatal",
        "paused",
        "retrying",
        "running",
        "ok",
    ] {
        let projected = public_platform_entry(&json!({ "state": state }));
        assert_eq!(projected.get("state").and_then(Value::as_str), Some(state));
    }
}

#[test]
fn public_platform_entry_maps_unrecognized_values_to_safe_omissions() {
    let entry = json!({
        "state": "hibernating",
        "error_code": "Auth Failed!",
        "needs_attention": "yes",
        "retrying_since": "not a timestamp",
        "updated_at": 1_700_000_000
    });
    assert_eq!(
        Value::Object(public_platform_entry(&entry)),
        json!({ "state": "unknown" })
    );
    assert_eq!(
        Value::Object(public_platform_entry(&json!({ "state": null }))),
        json!({})
    );
}

#[test]
fn public_platform_entry_keeps_boolean_needs_attention_flags() {
    for flag in [true, false] {
        let projected = public_platform_entry(&json!({ "needs_attention": flag }));
        assert_eq!(projected.get("needs_attention"), Some(&Value::Bool(flag)));
    }
}

#[test]
fn blank_gateway_errors_share_the_missing_error_classification() {
    let missing = classify_gateway_error(None);
    assert_ne!(missing, "");
    assert_eq!(classify_gateway_error(Some("")), missing);
    assert_eq!(classify_gateway_error(Some(" \t ")), missing);
}

#[test]
fn gateway_errors_classify_into_distinct_operational_classes() {
    let cases = [
        (Some("unauthorized token rejected"), "auth_failed"),
        (Some("FORBIDDEN by policy"), "auth_failed"),
        (Some("rate limit exceeded"), "rate_limited"),
        (Some("connection timed out"), "timeout"),
        (Some("dns name resolution failed"), "network_error"),
        (Some("invalid configuration value"), "invalid_config"),
        (Some("startup handshake failed"), "startup_failed"),
        (Some("fatal platform crash"), "platform_fatal"),
        (Some("nothing recognizable here"), "unknown"),
    ];
    for (raw, expected) in cases {
        assert_eq!(classify_gateway_error(raw), expected, "raw: {raw:?}");
    }
}

#[test]
fn updated_at_values_normalize_from_iso_strings_and_epoch_numbers() {
    let now_unix_secs = Some(1_700_100_000.0);
    assert_eq!(
        normalize_updated_at(&json!("2023-11-14T22:13:20Z"), now_unix_secs),
        Some(String::from("2023-11-14T22:13:20+00:00"))
    );
    assert_eq!(
        normalize_updated_at(&json!("2023-11-14T23:13:20+01:00"), now_unix_secs),
        Some(String::from("2023-11-14T23:13:20+01:00"))
    );
    assert_eq!(
        normalize_updated_at(&json!("2023-11-14t22:13:20.5z"), now_unix_secs),
        Some(String::from("2023-11-14T22:13:20.500000+00:00"))
    );
    assert_eq!(
        normalize_updated_at(&json!(1_700_000_000), now_unix_secs),
        Some(String::from("2023-11-14T22:13:20+00:00"))
    );
    assert_eq!(
        normalize_updated_at(&json!(1_700_000_000.25), now_unix_secs),
        Some(String::from("2023-11-14T22:13:20.250000+00:00"))
    );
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
    assert_eq!(normalize_updated_at(&json!(0), now_unix_secs), None);
    assert_eq!(
        normalize_updated_at(&json!(1_800_000_000), now_unix_secs),
        None
    );
}
