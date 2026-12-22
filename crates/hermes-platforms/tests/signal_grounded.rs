#![forbid(unsafe_code)]
//! Deterministic boundary tests for Signal validation and webhook token verification.

use hermes_platforms::signal::{
    validate_signal_account, validate_signal_group_id, validate_signal_recipient,
    validate_signal_service_id, verify_webhook_bearer, verify_webhook_token,
};

#[test]
fn account_accepts_valid_phone_number() {
    let raw = "+15551234567";
    let result = validate_signal_account(raw);
    assert!(result.is_ok());
    assert_eq!(result.unwrap_or_default(), "+15551234567");
}

#[test]
fn account_rejects_empty_string() {
    let raw = "";
    let result = validate_signal_account(raw);
    assert!(result.is_err());
}

#[test]
fn account_rejects_invalid_characters() {
    let raw = "123-456-7890";
    let result = validate_signal_account(raw);
    assert!(result.is_err());
}

#[test]
fn group_id_accepts_valid_base64() {
    let raw = "AAAAAQ==";
    let result = validate_signal_group_id(raw);
    assert!(result.is_ok());
    assert_eq!(result.unwrap_or_default(), "AAAAAQ==");
}

#[test]
fn group_id_rejects_empty_string() {
    let raw = "";
    let result = validate_signal_group_id(raw);
    assert!(result.is_err());
}

#[test]
fn group_id_rejects_invalid_base64() {
    let raw = "invalid-base64!";
    let result = validate_signal_group_id(raw);
    assert!(result.is_err());
}

#[test]
fn service_id_accepts_valid_uuid() {
    let raw = "123e4567-e89b-12d3-a456-426614174000";
    let result = validate_signal_service_id(raw);
    assert!(result.is_ok());
    assert_eq!(
        result.unwrap_or_default(),
        "123e4567-e89b-12d3-a456-426614174000"
    );
}

#[test]
fn service_id_rejects_empty_string() {
    let raw = "";
    let result = validate_signal_service_id(raw);
    assert!(result.is_err());
}

#[test]
fn service_id_rejects_invalid_format() {
    let raw = "invalid-base64!";
    let result = validate_signal_service_id(raw);
    assert!(result.is_err());
}

#[test]
fn recipient_accepts_valid_phone_number() {
    let raw = "+15551234567";
    let result = validate_signal_recipient(raw);
    assert!(result.is_ok());
    assert_eq!(result.unwrap_or_default(), "+15551234567");
}

#[test]
fn recipient_rejects_empty_string() {
    let raw = "";
    let result = validate_signal_recipient(raw);
    assert!(result.is_err());
}

#[test]
fn recipient_rejects_invalid_characters() {
    let raw = "123-456-7890";
    let result = validate_signal_recipient(raw);
    assert!(result.is_err());
}

#[test]
fn webhook_token_accepts_matching_secret() {
    let secret = b"test-secret-value";
    let supplied = "test-secret-value";
    let verified = verify_webhook_token(secret, supplied);
    assert!(verified);
}

#[test]
fn webhook_token_rejects_mismatched_secret() {
    let secret = b"test-secret-value";
    let supplied = "wrong-secret-value";
    let verified = verify_webhook_token(secret, supplied);
    assert!(!verified);
}

#[test]
fn webhook_token_rejects_empty_supplied() {
    let secret = b"test-secret-value";
    let supplied = "";
    let verified = verify_webhook_token(secret, supplied);
    assert!(!verified);
}

#[test]
fn webhook_bearer_accepts_matching_header() {
    let secret = b"test-secret-value";
    let header = "Bearer test-secret-value";
    let verified = verify_webhook_bearer(secret, header);
    assert!(verified);
}

#[test]
fn webhook_bearer_rejects_mismatched_header() {
    let secret = b"test-secret-value";
    let header = "Bearer wrong-secret-value";
    let verified = verify_webhook_bearer(secret, header);
    assert!(!verified);
}

#[test]
fn webhook_bearer_rejects_missing_bearer_prefix() {
    let secret = b"test-secret-value";
    let header = "test-secret-value";
    let verified = verify_webhook_bearer(secret, header);
    assert!(!verified);
}

#[test]
fn webhook_bearer_rejects_empty_header() {
    let secret = b"test-secret-value";
    let header = "";
    let verified = verify_webhook_bearer(secret, header);
    assert!(!verified);
}
