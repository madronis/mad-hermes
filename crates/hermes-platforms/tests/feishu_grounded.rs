#![forbid(unsafe_code)]
//! Deterministic integration tests for hermes_platforms::feishu validation and constants.

use hermes_platforms::feishu::{
    FEISHU_MAX_CLOCK_SKEW_SECS, FEISHU_MAX_MESSAGE_CHARS, FEISHU_MAX_RECEIVE_ID_BYTES,
    FEISHU_PLATFORM, validate_feishu_receive_id, validate_receive_id_type,
};

#[test]
fn feishu_platform_constant_is_stable() {
    assert_eq!(FEISHU_PLATFORM, "feishu");
}

#[test]
fn feishu_max_message_chars_is_four_thousand() {
    assert_eq!(FEISHU_MAX_MESSAGE_CHARS, 4_000);
}

#[test]
fn feishu_max_clock_skew_secs_is_one_hour() {
    assert_eq!(FEISHU_MAX_CLOCK_SKEW_SECS, 3_600);
}

#[test]
fn feishu_max_receive_id_bytes_is_256() {
    assert_eq!(FEISHU_MAX_RECEIVE_ID_BYTES, 256);
}

#[test]
fn validate_receive_id_type_accepts_open_id() {
    let result = validate_receive_id_type("open_id");
    assert!(result.is_ok());
    let value = result.unwrap_or("");
    assert_eq!(value, "open_id");
}

#[test]
fn validate_receive_id_type_accepts_union_id() {
    let result = validate_receive_id_type("union_id");
    assert!(result.is_ok());
    let value = result.unwrap_or("");
    assert_eq!(value, "union_id");
}

#[test]
fn validate_receive_id_type_accepts_user_id() {
    let result = validate_receive_id_type("user_id");
    assert!(result.is_ok());
    let value = result.unwrap_or("");
    assert_eq!(value, "user_id");
}

#[test]
fn validate_receive_id_type_rejects_unknown_type() {
    let result = validate_receive_id_type("phone_number");
    assert!(result.is_err());
}

#[test]
fn validate_receive_id_type_rejects_empty_string() {
    let result = validate_receive_id_type("");
    assert!(result.is_err());
}

#[test]
fn validate_receive_id_type_rejects_whitespace_only() {
    let result = validate_receive_id_type("   ");
    assert!(result.is_err());
}

#[test]
fn validate_feishu_receive_id_accepts_valid_open_id() {
    let result = validate_feishu_receive_id("open_id", "ou_abc123def456");
    assert!(result.is_ok());
    let value = result.unwrap_or("");
    assert_eq!(value, "ou_abc123def456");
}

#[test]
fn validate_feishu_receive_id_accepts_valid_union_id() {
    let result = validate_feishu_receive_id("union_id", "on_xyz789ghi012");
    assert!(result.is_ok());
    let value = result.unwrap_or("");
    assert_eq!(value, "on_xyz789ghi012");
}

#[test]
fn validate_feishu_receive_id_accepts_valid_user_id() {
    let result = validate_feishu_receive_id("user_id", "u_001");
    assert!(result.is_ok());
    let value = result.unwrap_or("");
    assert_eq!(value, "u_001");
}

#[test]
fn validate_feishu_receive_id_rejects_empty_receive_id() {
    let result = validate_feishu_receive_id("open_id", "");
    assert!(result.is_err());
}

#[test]
fn validate_feishu_receive_id_rejects_id_exceeding_max_bytes() {
    let long_id = format!("ou_{}", "a".repeat(FEISHU_MAX_RECEIVE_ID_BYTES));
    let result = validate_feishu_receive_id("open_id", &long_id);
    assert!(result.is_err());
}

#[test]
fn validate_feishu_receive_id_rejects_invalid_type() {
    let result = validate_feishu_receive_id("invalid_type", "ou_abc123");
    assert!(result.is_err());
}

#[test]
fn validate_feishu_receive_id_rejects_id_with_whitespace() {
    let result = validate_feishu_receive_id("open_id", "ou_abc 123");
    assert!(result.is_err());
}
