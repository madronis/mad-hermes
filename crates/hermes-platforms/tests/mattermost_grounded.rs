#![forbid(unsafe_code)]
//! Grounded integration tests for Mattermost identifier and webhook token validation.

use hermes_platforms::mattermost::{
    MATTERMOST_MAX_CHANNEL_ID_BYTES, validate_mattermost_channel_id, validate_mattermost_root_id,
    verify_webhook_bearer, verify_webhook_token,
};

#[test]
fn channel_id_accepts_exact_max_bytes() {
    let id = "a".repeat(MATTERMOST_MAX_CHANNEL_ID_BYTES);
    let result = validate_mattermost_channel_id(&id);
    assert!(result.is_ok());
    assert_eq!(result.unwrap_or_default(), id);
}

#[test]
fn channel_id_rejects_one_byte_over_max() {
    let id = "b".repeat(MATTERMOST_MAX_CHANNEL_ID_BYTES + 1);
    let result = validate_mattermost_channel_id(&id);
    assert!(result.is_err());
}

#[test]
fn channel_id_rejects_empty_string() {
    let result = validate_mattermost_channel_id("");
    assert!(result.is_err());
}

#[test]
fn channel_id_rejects_whitespace_only() {
    let id = "   ";
    let result = validate_mattermost_channel_id(id);
    assert!(result.is_err());
}

#[test]
fn channel_id_rejects_invalid_characters() {
    let id = "abc-123";
    let result = validate_mattermost_channel_id(id);
    assert!(result.is_err());
}

#[test]
fn root_id_accepts_exact_max_bytes() {
    let id = "c".repeat(MATTERMOST_MAX_CHANNEL_ID_BYTES);
    let result = validate_mattermost_root_id(&id);
    assert!(result.is_ok());
    assert_eq!(result.unwrap_or_default(), id);
}

#[test]
fn root_id_rejects_one_byte_over_max() {
    let id = "d".repeat(MATTERMOST_MAX_CHANNEL_ID_BYTES + 1);
    let result = validate_mattermost_root_id(&id);
    assert!(result.is_err());
}

#[test]
fn root_id_rejects_empty_string() {
    let result = validate_mattermost_root_id("");
    assert!(result.is_err());
}

#[test]
fn webhook_token_accepts_matching_secret() {
    let secret =
        b"test-secret-value-0000000000000000000000000000000000000000000000000000000000000000";
    let supplied =
        "test-secret-value-0000000000000000000000000000000000000000000000000000000000000000";
    let result = verify_webhook_token(secret, supplied);
    assert!(result);
}

#[test]
fn webhook_token_rejects_mismatched_secret() {
    let secret =
        b"test-secret-value-0000000000000000000000000000000000000000000000000000000000000000";
    let supplied =
        "wrong-secret-value-0000000000000000000000000000000000000000000000000000000000000000";
    let result = verify_webhook_token(secret, supplied);
    assert!(!result);
}

#[test]
fn webhook_token_rejects_empty_supplied() {
    let secret =
        b"test-secret-value-0000000000000000000000000000000000000000000000000000000000000000";
    let supplied = "";
    let result = verify_webhook_token(secret, supplied);
    assert!(!result);
}

#[test]
fn webhook_bearer_accepts_valid_header() {
    let secret =
        b"test-secret-value-0000000000000000000000000000000000000000000000000000000000000000";
    let header =
        "Bearer test-secret-value-0000000000000000000000000000000000000000000000000000000000000000";
    let result = verify_webhook_bearer(secret, header);
    assert!(result);
}

#[test]
fn webhook_bearer_rejects_missing_bearer_prefix() {
    let secret =
        b"test-secret-value-0000000000000000000000000000000000000000000000000000000000000000";
    let header =
        "test-secret-value-0000000000000000000000000000000000000000000000000000000000000000";
    let result = verify_webhook_bearer(secret, header);
    assert!(!result);
}

#[test]
fn webhook_bearer_rejects_wrong_token() {
    let secret =
        b"test-secret-value-0000000000000000000000000000000000000000000000000000000000000000";
    let header = "Bearer wrong-secret-value-0000000000000000000000000000000000000000000000000000000000000000";
    let result = verify_webhook_bearer(secret, header);
    assert!(!result);
}

#[test]
fn webhook_bearer_rejects_empty_header() {
    let secret =
        b"test-secret-value-0000000000000000000000000000000000000000000000000000000000000000";
    let header = "";
    let result = verify_webhook_bearer(secret, header);
    assert!(!result);
}
