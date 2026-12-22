#![forbid(unsafe_code)]
//! Grounded integration tests for DingTalk ID validation and webhook token verification.

use hermes_platforms::dingtalk::{
    validate_dingtalk_conversation_id, validate_dingtalk_staff_id, DINGTALK_MAX_ID_BYTES,
};

#[test]
fn validate_conversation_id_accepts_valid_bytes() {
    let id = "cid1234567890abcdef";
    let result = validate_dingtalk_conversation_id(id);
    assert!(result.is_ok());
    assert_eq!(result.unwrap_or_default(), id);
}

#[test]
fn validate_conversation_id_rejects_empty() {
    let result = validate_dingtalk_conversation_id("");
    assert!(result.is_err());
}

#[test]
fn validate_conversation_id_rejects_whitespace_only() {
    let result = validate_dingtalk_conversation_id("   ");
    assert!(result.is_err());
}

#[test]
fn validate_conversation_id_rejects_too_long() {
    let long_id = format!("c{}", "a".repeat(DINGTALK_MAX_ID_BYTES));
    let result = validate_dingtalk_conversation_id(&long_id);
    assert!(result.is_err());
}

#[test]
fn validate_conversation_id_accepts_max_length() {
    let max_id = format!("c{}", "a".repeat(DINGTALK_MAX_ID_BYTES - 1));
    let result = validate_dingtalk_conversation_id(&max_id);
    assert!(result.is_ok());
}

#[test]
fn validate_staff_id_accepts_valid_bytes() {
    let id = "staff_abc123";
    let result = validate_dingtalk_staff_id(id);
    assert!(result.is_ok());
    assert_eq!(result.unwrap_or_default(), id);
}

#[test]
fn validate_staff_id_rejects_empty() {
    let result = validate_dingtalk_staff_id("");
    assert!(result.is_err());
}

#[test]
fn validate_staff_id_rejects_whitespace_only() {
    let result = validate_dingtalk_staff_id("  \t ");
    assert!(result.is_err());
}

#[test]
fn validate_staff_id_rejects_too_long() {
    let long_id = format!("s{}", "b".repeat(DINGTALK_MAX_ID_BYTES));
    let result = validate_dingtalk_staff_id(&long_id);
    assert!(result.is_err());
}

#[test]
fn validate_staff_id_accepts_max_length() {
    let max_id = format!("s{}", "b".repeat(DINGTALK_MAX_ID_BYTES - 1));
    let result = validate_dingtalk_staff_id(&max_id);
    assert!(result.is_ok());
}

#[test]
fn validate_conversation_id_rejects_special_chars() {
    let result = validate_dingtalk_conversation_id("cid<>&\"'");
    assert!(result.is_err());
}

#[test]
fn validate_staff_id_rejects_special_chars() {
    let result = validate_dingtalk_staff_id("staff<>&\"'");
    assert!(result.is_err());
}
