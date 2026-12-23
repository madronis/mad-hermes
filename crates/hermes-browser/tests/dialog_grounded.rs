#![forbid(unsafe_code)]
//! Grounded integration tests for hermes_browser dialog validation and queue operations.

use hermes_browser::dialog::{
    DialogQueue, MAX_DIALOG_ID_BYTES, MAX_DIALOG_TEXT_BYTES, MAX_PENDING_DIALOGS, PendingDialog,
    validate_dialog_id,
};
use hermes_core::HermesError;

#[test]
fn validate_dialog_id_rejects_empty() {
    let result = validate_dialog_id("");
    assert!(
        matches!(&result, Err(HermesError::Validation(_))),
        "empty dialog id must be rejected as Validation: {result:?}"
    );
}

#[test]
fn validate_dialog_id_rejects_too_long() {
    let long_id = "a".repeat(MAX_DIALOG_ID_BYTES + 1);
    let result = validate_dialog_id(&long_id);
    assert!(
        matches!(&result, Err(HermesError::Validation(_))),
        "overlong dialog id must be rejected as Validation: {result:?}"
    );
}

#[test]
fn validate_dialog_id_rejects_invalid_first_char() {
    let result = validate_dialog_id("-invalid");
    assert!(
        matches!(&result, Err(HermesError::Validation(_))),
        "dialog id starting with punctuation must be rejected as Validation: {result:?}"
    );
}

#[test]
fn validate_dialog_id_accepts_valid_id() {
    let result = validate_dialog_id("valid-id_123");
    assert!(
        result.is_ok(),
        "valid dialog id must be accepted: {result:?}"
    );
}

#[test]
fn dialog_queue_push_and_len() {
    let mut queue = DialogQueue::new();
    assert_eq!(queue.len(), 0);

    let dialog = PendingDialog::new(
        "id-1",
        "alert",
        "message",
        "prompt",
        "https://example.invalid",
        "target-1",
    );
    let push_result = queue.push(dialog);
    assert!(push_result.is_ok());
    assert_eq!(queue.len(), 1);
}

#[test]
fn dialog_queue_rejects_duplicate_ids() {
    let mut queue = DialogQueue::new();
    let dialog1 = PendingDialog::new(
        "dup-id",
        "alert",
        "msg1",
        "prompt",
        "https://example.invalid",
        "target-1",
    );
    let dialog2 = PendingDialog::new(
        "dup-id",
        "confirm",
        "msg2",
        "prompt",
        "https://example.invalid",
        "target-2",
    );
    let first_push = queue.push(dialog1);
    assert!(first_push.is_ok());
    let result = queue.push(dialog2);
    assert!(
        matches!(&result, Err(HermesError::Conflict(_))),
        "duplicate dialog id must be rejected as Conflict: {result:?}"
    );
    assert_eq!(queue.len(), 1);
}

#[test]
fn dialog_queue_snapshot_returns_copies() {
    let mut queue = DialogQueue::new();
    let dialog = PendingDialog::new(
        "snap-id",
        "alert",
        "snapshot msg",
        "prompt",
        "https://example.invalid",
        "target-1",
    );
    let push_result = queue.push(dialog);
    assert!(push_result.is_ok());

    let mut snapshot = queue.snapshot();
    assert_eq!(snapshot.len(), 1);
    assert_eq!(
        snapshot.first().map(|entry| entry.id.as_str()),
        Some("snap-id")
    );

    snapshot.clear();
    snapshot.push(PendingDialog::new(
        "mutated-id",
        "confirm",
        "mutated snapshot entry",
        "prompt",
        "https://example.invalid",
        "target-2",
    ));
    assert_eq!(snapshot.len(), 1);
    assert_eq!(
        snapshot.first().map(|entry| entry.id.as_str()),
        Some("mutated-id")
    );

    let next_snapshot = queue.snapshot();
    assert_eq!(next_snapshot.len(), 1);
    assert_eq!(
        next_snapshot.first().map(|entry| entry.id.as_str()),
        Some("snap-id")
    );
    assert_eq!(queue.len(), 1);
}

#[test]
fn dialog_queue_pop_front_removes_oldest() {
    let mut queue = DialogQueue::new();
    let d1 = PendingDialog::new(
        "pop-1",
        "alert",
        "first",
        "prompt",
        "https://example.invalid",
        "target-1",
    );
    let d2 = PendingDialog::new(
        "pop-2",
        "alert",
        "second",
        "prompt",
        "https://example.invalid",
        "target-2",
    );
    let push1 = queue.push(d1);
    assert!(push1.is_ok());
    let push2 = queue.push(d2);
    assert!(push2.is_ok());

    let popped = queue.pop_front();
    assert_eq!(
        popped.as_ref().map(|entry| entry.id.as_str()),
        Some("pop-1")
    );
    assert_eq!(queue.len(), 1);
}

#[test]
fn dialog_queue_remove_by_id() {
    let mut queue = DialogQueue::new();
    let d1 = PendingDialog::new(
        "rem-1",
        "alert",
        "to remove",
        "prompt",
        "https://example.invalid",
        "target-1",
    );
    let d2 = PendingDialog::new(
        "rem-2",
        "alert",
        "to keep",
        "prompt",
        "https://example.invalid",
        "target-2",
    );
    let push1 = queue.push(d1);
    assert!(push1.is_ok());
    let push2 = queue.push(d2);
    assert!(push2.is_ok());

    let removed = queue.remove("rem-1");
    assert_eq!(
        removed.as_ref().map(|entry| entry.id.as_str()),
        Some("rem-1")
    );
    assert_eq!(queue.len(), 1);
    let remaining = queue.snapshot();
    assert_eq!(
        remaining.first().map(|entry| entry.id.as_str()),
        Some("rem-2")
    );
}

#[test]
fn dialog_queue_drain_empties_queue() {
    let mut queue = DialogQueue::new();
    let d1 = PendingDialog::new(
        "drain-1",
        "alert",
        "drain msg",
        "prompt",
        "https://example.invalid",
        "target-1",
    );
    let push_result = queue.push(d1);
    assert!(push_result.is_ok());
    assert_eq!(queue.len(), 1);

    let drained = queue.drain();
    assert_eq!(
        drained.first().map(|entry| entry.id.as_str()),
        Some("drain-1")
    );
    assert_eq!(queue.len(), 0);
}

#[test]
fn dialog_queue_overflow_exceeds_max_pending() {
    let mut queue = DialogQueue::new();
    for i in 0..MAX_PENDING_DIALOGS {
        let dialog = PendingDialog::new(
            format!("overflow-{i}"),
            "alert",
            "overflow msg",
            "prompt",
            "https://example.invalid",
            format!("target-{i}"),
        );
        let push_result = queue.push(dialog);
        assert!(push_result.is_ok());
    }
    assert_eq!(queue.len(), MAX_PENDING_DIALOGS);

    let extra = PendingDialog::new(
        "overflow-extra",
        "alert",
        "one too many",
        "prompt",
        "https://example.invalid",
        "target-extra",
    );
    let result = queue.push(extra);
    assert!(
        matches!(&result, Err(HermesError::Validation(_))),
        "full queue must be rejected as Validation: {result:?}"
    );
    assert_eq!(queue.len(), MAX_PENDING_DIALOGS);
}

#[test]
fn pending_dialog_bounded_validates_fields() {
    let valid = PendingDialog::new(
        "bounded-id",
        "alert",
        "bounded message",
        "bounded prompt",
        "https://example.invalid",
        "target-1",
    )
    .bounded()
    .unwrap_or_else(|error| panic!("valid dialog must be bounded: {error}"));
    assert_eq!(valid.id, "bounded-id");
    assert_eq!(valid.dialog_type, "alert");
    assert_eq!(valid.message, "bounded message");
    assert_eq!(valid.default_prompt, "bounded prompt");
    assert_eq!(valid.url, "https://example.invalid");
    assert_eq!(valid.target_id, "target-1");

    let at_limit = "x".repeat(MAX_DIALOG_TEXT_BYTES);
    let at_limit_dialog =
        PendingDialog::new("limit-id", "confirm", at_limit.clone(), "", "", "target-1")
            .bounded()
            .unwrap_or_else(|error| panic!("at-limit field must be accepted: {error}"));
    assert_eq!(at_limit_dialog.message, at_limit);

    let oversized_len = MAX_DIALOG_TEXT_BYTES + 16;
    let oversized = PendingDialog::new(
        "oversized-id",
        "prompt",
        "m".repeat(oversized_len),
        "p".repeat(oversized_len),
        "u".repeat(oversized_len),
        "t".repeat(oversized_len),
    )
    .bounded()
    .unwrap_or_else(|error| panic!("oversized fields must be truncated: {error}"));
    assert_eq!(oversized.message.len(), MAX_DIALOG_TEXT_BYTES);
    assert_eq!(oversized.default_prompt.len(), MAX_DIALOG_TEXT_BYTES);
    assert_eq!(oversized.url.len(), MAX_DIALOG_TEXT_BYTES);
    assert_eq!(oversized.target_id.len(), MAX_DIALOG_TEXT_BYTES);
    assert!(oversized.message.bytes().all(|byte| byte == b'm'));
    assert!(oversized.default_prompt.bytes().all(|byte| byte == b'p'));
    assert!(oversized.url.bytes().all(|byte| byte == b'u'));
    assert!(oversized.target_id.bytes().all(|byte| byte == b't'));

    for dialog_type in ["", "dismiss", "ALERT", "prompt ", "beforeunload\n"] {
        let result = PendingDialog::new(
            "type-id",
            dialog_type,
            "message",
            "",
            "https://example.invalid",
            "target-1",
        )
        .bounded();
        assert!(
            matches!(&result, Err(HermesError::Validation(_))),
            "dialog type {dialog_type:?} must be rejected as Validation: {result:?}"
        );
    }

    let invalid_id = PendingDialog::new(
        "",
        "alert",
        "message",
        "",
        "https://example.invalid",
        "target-1",
    )
    .bounded();
    assert!(
        matches!(&invalid_id, Err(HermesError::Validation(_))),
        "empty id must be rejected as Validation: {invalid_id:?}"
    );
}

#[test]
fn pending_dialog_is_prompt_checks_type() {
    let prompt_dialog = PendingDialog::new(
        "prompt-check",
        "prompt",
        "enter value",
        "default",
        "https://example.invalid",
        "target-1",
    );
    assert!(prompt_dialog.is_prompt());

    let alert_dialog = PendingDialog::new(
        "alert-check",
        "alert",
        "notice",
        "",
        "https://example.invalid",
        "target-2",
    );
    assert!(!alert_dialog.is_prompt());
}
