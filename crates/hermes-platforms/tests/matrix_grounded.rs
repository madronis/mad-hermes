#![forbid(unsafe_code)]
//! Grounded integration tests for Matrix room-id validation and webhook token verification.

use hermes_platforms::matrix::{
    MATRIX_MAX_MESSAGE_CHARS, MATRIX_MAX_ROOM_ID_BYTES, validate_matrix_room_id,
    verify_webhook_bearer, verify_webhook_token,
};

#[test]
fn room_id_accepts_valid_short_id() {
    let raw = "!abc123:example.invalid";
    let result = validate_matrix_room_id(raw);
    assert!(result.is_ok());
    assert_eq!(result.unwrap_or_default(), raw);
}

#[test]
fn room_id_accepts_max_length_id() {
    let suffix = ":example.invalid";
    let body_len = MATRIX_MAX_ROOM_ID_BYTES - 1 - suffix.len();
    let body = "a".repeat(body_len);
    let raw = format!("!{body}{suffix}");
    assert_eq!(raw.len(), MATRIX_MAX_ROOM_ID_BYTES);
    let result = validate_matrix_room_id(&raw);
    assert!(result.is_ok());
    assert_eq!(result.unwrap_or_default(), raw.as_str());
}

#[test]
fn room_id_rejects_empty_string() {
    let result = validate_matrix_room_id("");
    assert!(result.is_err());
}

#[test]
fn room_id_rejects_missing_leading_bang() {
    let raw = "abc123:example.invalid";
    let result = validate_matrix_room_id(raw);
    assert!(result.is_err());
}

#[test]
fn room_id_rejects_missing_colon() {
    let raw = "!abc123example.invalid";
    let result = validate_matrix_room_id(raw);
    assert!(result.is_err());
}

#[test]
fn room_id_rejects_exceeding_max_bytes() {
    let suffix = ":example.invalid";
    let body_len = MATRIX_MAX_ROOM_ID_BYTES - suffix.len();
    let body = "a".repeat(body_len);
    let raw = format!("!{body}{suffix}");
    assert!(raw.len() > MATRIX_MAX_ROOM_ID_BYTES);
    let result = validate_matrix_room_id(&raw);
    assert!(result.is_err());
}

#[test]
fn room_id_rejects_empty_localpart() {
    let raw = "!:example.invalid";
    let result = validate_matrix_room_id(raw);
    assert!(result.is_err());
}

#[test]
fn room_id_rejects_empty_server_name() {
    let raw = "!abc123:";
    let result = validate_matrix_room_id(raw);
    assert!(result.is_err());
}

#[test]
fn message_chars_constant_is_expected_value() {
    assert_eq!(MATRIX_MAX_MESSAGE_CHARS, 4_096);
}

#[test]
fn room_id_bytes_constant_is_expected_value() {
    assert_eq!(MATRIX_MAX_ROOM_ID_BYTES, 255);
}

#[test]
fn webhook_token_accepts_matching_secret() {
    let secret = b"test-secret-value-001";
    let supplied = "test-secret-value-001";
    assert!(verify_webhook_token(secret, supplied));
}

#[test]
fn webhook_token_rejects_mismatched_secret() {
    let secret = b"test-secret-value-001";
    let supplied = "test-secret-value-002";
    assert!(!verify_webhook_token(secret, supplied));
}

#[test]
fn webhook_token_rejects_empty_supplied() {
    let secret = b"test-secret-value-001";
    assert!(!verify_webhook_token(secret, ""));
}

#[test]
fn webhook_bearer_accepts_valid_prefix() {
    let secret = b"test-secret-value-001";
    let header = "Bearer test-secret-value-001";
    assert!(verify_webhook_bearer(secret, header));
}

#[test]
fn webhook_bearer_rejects_missing_bearer_prefix() {
    let secret = b"test-secret-value-001";
    let header = "test-secret-value-001";
    assert!(!verify_webhook_bearer(secret, header));
}

#[test]
fn webhook_bearer_rejects_wrong_secret() {
    let secret = b"test-secret-value-001";
    let header = "Bearer test-secret-value-002";
    assert!(!verify_webhook_bearer(secret, header));
}

#[test]
fn webhook_bearer_rejects_empty_header() {
    let secret = b"test-secret-value-001";
    assert!(!verify_webhook_bearer(secret, ""));
}
