#![forbid(unsafe_code)]
//! Grounded boundary tests for WeCom identifier validation functions.

use hermes_platforms::wecom::{
    validate_wecom_chat_id, validate_wecom_party_id, validate_wecom_touser, validate_wecom_user_id,
    WECOM_MAX_ID_BYTES,
};

#[test]
fn user_id_accepts_single_byte() {
    let raw = "a";
    let result = validate_wecom_user_id(raw);
    assert!(result.is_ok());
    assert_eq!(result.unwrap_or_default(), "a");
}

#[test]
fn user_id_accepts_max_length() {
    let raw = "a".repeat(WECOM_MAX_ID_BYTES);
    let result = validate_wecom_user_id(&raw);
    assert!(result.is_ok());
    assert_eq!(result.unwrap_or_default(), raw.as_str());
}

#[test]
fn user_id_rejects_over_max_length() {
    let raw = "a".repeat(WECOM_MAX_ID_BYTES + 1);
    let result = validate_wecom_user_id(&raw);
    assert!(result.is_err());
}

#[test]
fn user_id_rejects_empty() {
    let result = validate_wecom_user_id("");
    assert!(result.is_err());
}

#[test]
fn party_id_accepts_single_byte() {
    let raw = "1";
    let result = validate_wecom_party_id(raw);
    assert!(result.is_ok());
    assert_eq!(result.unwrap_or_default(), "1");
}

#[test]
fn party_id_accepts_max_length() {
    let raw = "1".repeat(WECOM_MAX_ID_BYTES);
    let result = validate_wecom_party_id(&raw);
    assert!(result.is_ok());
    assert_eq!(result.unwrap_or_default(), raw.as_str());
}

#[test]
fn party_id_rejects_over_max_length() {
    let raw = "1".repeat(WECOM_MAX_ID_BYTES + 1);
    let result = validate_wecom_party_id(&raw);
    assert!(result.is_err());
}

#[test]
fn party_id_rejects_empty() {
    let result = validate_wecom_party_id("");
    assert!(result.is_err());
}

#[test]
fn chat_id_accepts_single_byte() {
    let raw = "c";
    let result = validate_wecom_chat_id(raw);
    assert!(result.is_ok());
    assert_eq!(result.unwrap_or_default(), "c");
}

#[test]
fn chat_id_accepts_max_length() {
    let raw = "c".repeat(WECOM_MAX_ID_BYTES);
    let result = validate_wecom_chat_id(&raw);
    assert!(result.is_ok());
    assert_eq!(result.unwrap_or_default(), raw.as_str());
}

#[test]
fn chat_id_rejects_over_max_length() {
    let raw = "c".repeat(WECOM_MAX_ID_BYTES + 1);
    let result = validate_wecom_chat_id(&raw);
    assert!(result.is_err());
}

#[test]
fn chat_id_rejects_empty() {
    let result = validate_wecom_chat_id("");
    assert!(result.is_err());
}

#[test]
fn touser_accepts_single_byte() {
    let raw = "u";
    let result = validate_wecom_touser(raw);
    assert!(result.is_ok());
    assert_eq!(result.unwrap_or_default(), "u");
}

#[test]
fn touser_accepts_max_length() {
    let raw = "u".repeat(WECOM_MAX_ID_BYTES);
    let result = validate_wecom_touser(&raw);
    assert!(result.is_ok());
    assert_eq!(result.unwrap_or_default(), raw);
}

#[test]
fn touser_rejects_over_max_length() {
    let raw = "u".repeat(WECOM_MAX_ID_BYTES + 1);
    let result = validate_wecom_touser(&raw);
    assert!(result.is_err());
}

#[test]
fn touser_rejects_empty() {
    let result = validate_wecom_touser("");
    assert!(result.is_err());
}
