#![forbid(unsafe_code)]
//! Grounded boundary tests for Weixin identifier validation and platform constants.

use hermes_platforms::weixin::{
    validate_weixin_account_id, validate_weixin_openid, WEIXIN_MAX_CLOCK_SKEW_SECS,
    WEIXIN_MAX_ID_BYTES, WEIXIN_MAX_MESSAGE_CHARS, WEIXIN_MAX_WEBHOOK_BYTES, WEIXIN_PLATFORM,
};

#[test]
fn weixin_platform_constant_is_stable() {
    assert_eq!(WEIXIN_PLATFORM, "weixin");
}

#[test]
fn weixin_max_message_chars_is_2048() {
    assert_eq!(WEIXIN_MAX_MESSAGE_CHARS, 2_048);
}

#[test]
fn weixin_max_clock_skew_secs_is_300() {
    assert_eq!(WEIXIN_MAX_CLOCK_SKEW_SECS, 300);
}

#[test]
fn weixin_max_id_bytes_is_128() {
    assert_eq!(WEIXIN_MAX_ID_BYTES, 128);
}

#[test]
fn weixin_max_webhook_bytes_is_64kib() {
    assert_eq!(WEIXIN_MAX_WEBHOOK_BYTES, 64 * 1024);
}

#[test]
fn validate_weixin_openid_accepts_single_char() {
    let raw = "a";
    let result = validate_weixin_openid(raw);
    assert!(result.is_ok());
    assert_eq!(result.unwrap_or_default(), "a");
}

#[test]
fn validate_weixin_openid_accepts_max_length() {
    let raw = "a".repeat(WEIXIN_MAX_ID_BYTES);
    let result = validate_weixin_openid(&raw);
    assert!(result.is_ok());
    assert_eq!(result.unwrap_or_default(), raw.as_str());
}

#[test]
fn validate_weixin_openid_rejects_empty() {
    let result = validate_weixin_openid("");
    assert!(result.is_err());
}

#[test]
fn validate_weixin_openid_rejects_over_max_length() {
    let raw = "a".repeat(WEIXIN_MAX_ID_BYTES + 1);
    let result = validate_weixin_openid(&raw);
    assert!(result.is_err());
}

#[test]
fn validate_weixin_account_id_accepts_single_char() {
    let raw = "x";
    let result = validate_weixin_account_id(raw);
    assert!(result.is_ok());
    assert_eq!(result.unwrap_or_default(), "x");
}

#[test]
fn validate_weixin_account_id_accepts_max_length() {
    let raw = "x".repeat(WEIXIN_MAX_ID_BYTES);
    let result = validate_weixin_account_id(&raw);
    assert!(result.is_ok());
    assert_eq!(result.unwrap_or_default(), raw.as_str());
}

#[test]
fn validate_weixin_account_id_rejects_empty() {
    let result = validate_weixin_account_id("");
    assert!(result.is_err());
}

#[test]
fn validate_weixin_account_id_rejects_over_max_length() {
    let raw = "x".repeat(WEIXIN_MAX_ID_BYTES + 1);
    let result = validate_weixin_account_id(&raw);
    assert!(result.is_err());
}
