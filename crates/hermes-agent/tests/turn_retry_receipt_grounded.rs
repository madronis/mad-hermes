#![forbid(unsafe_code)]
//! Deterministic integration tests for bounded retry receipt accounting.

use hermes_agent::turn_retry_receipt::{
    MAX_RETRY_RECEIPTS, RetryCause, RetryOutcome, RetryReceipt, RetryReceiptLog,
};
use std::time::Duration;

#[test]
fn causes_and_outcomes_have_stable_spellings() {
    assert_eq!(RetryCause::InvalidToolArgs.as_str(), "invalid_tool_args");
    assert_eq!(
        RetryCause::InvalidToolArgs.label(),
        "invalid tool arguments"
    );
    assert_eq!(RetryCause::InvalidToolName.as_str(), "invalid_tool_name");
    assert_eq!(RetryCause::InvalidToolName.label(), "unknown tool name");
    assert_eq!(RetryCause::ProviderDelay.as_str(), "provider_delay");
    assert_eq!(RetryCause::ProviderDelay.label(), "provider retry wait");
    assert_eq!(RetryOutcome::Succeeded.as_str(), "succeeded");
    assert_eq!(RetryOutcome::Exhausted.as_str(), "exhausted");
    assert_eq!(RetryOutcome::Aborted.as_str(), "aborted");
}

#[test]
fn receipt_exposes_resolution_wait_and_description() {
    let receipt = RetryReceipt {
        cause: RetryCause::InvalidToolArgs,
        attempts: 2,
        discarded_chars: 7,
        delivered_chars: 3,
        waited_ms: 1_500,
        outcome: RetryOutcome::Succeeded,
        interrupt_issuer: None,
    };
    assert_eq!(receipt.resolution(), RetryOutcome::Succeeded);
    assert!((receipt.waited_seconds() - 1.5).abs() < f64::EPSILON);
    assert_eq!(
        receipt.describe(),
        "Retry succeeded: invalid tool arguments (2 attempts, waited 1.5s, 7 chars discarded, 3 already shown)"
    );
}

#[test]
fn attempts_accumulate_visible_chars_and_wait() {
    let mut log = RetryReceiptLog::new();
    assert!(!log.has_open(RetryCause::ProviderDelay));
    log.note_attempt(
        RetryCause::ProviderDelay,
        Some("  hé🙂  "),
        Some("hé"),
        true,
        Duration::from_millis(1_250),
    );
    log.note_attempt(
        RetryCause::ProviderDelay,
        Some("abcd"),
        Some("abcdef"),
        true,
        Duration::from_millis(250),
    );
    log.note_attempt(
        RetryCause::ProviderDelay,
        Some("not counted"),
        None,
        false,
        Duration::ZERO,
    );
    assert!(log.has_open(RetryCause::ProviderDelay));
    let Some(receipt) = log.resolve(RetryCause::ProviderDelay, RetryOutcome::Succeeded) else {
        panic!("open episode should resolve");
    };
    assert_eq!(receipt.attempts, 3);
    assert_eq!(receipt.discarded_chars, 1);
    assert_eq!(receipt.delivered_chars, 6);
    assert_eq!(receipt.waited_ms, 1_500);
}

#[test]
fn resolving_an_episode_closes_it_exactly_once() {
    let mut log = RetryReceiptLog::new();
    log.note_attempt(
        RetryCause::InvalidToolName,
        None,
        None,
        true,
        Duration::ZERO,
    );
    assert!(
        log.resolve(RetryCause::InvalidToolName, RetryOutcome::Exhausted)
            .is_some()
    );
    assert!(!log.has_open(RetryCause::InvalidToolName));
    assert!(
        log.resolve(RetryCause::InvalidToolName, RetryOutcome::Succeeded)
            .is_none()
    );
    let receipts = log.take_all();
    assert_eq!(receipts.len(), 1);
    assert!(
        matches!(receipts.first(), Some(receipt) if receipt.outcome == RetryOutcome::Exhausted)
    );
}

#[test]
fn close_open_and_take_all_drain_resolved_receipts() {
    let mut log = RetryReceiptLog::new();
    for cause in [
        RetryCause::InvalidToolArgs,
        RetryCause::InvalidToolName,
        RetryCause::ProviderDelay,
    ] {
        log.note_attempt(cause, None, None, false, Duration::ZERO);
    }
    assert!(
        log.resolve(RetryCause::InvalidToolArgs, RetryOutcome::Succeeded)
            .is_some()
    );
    let closed = log.close_open(RetryOutcome::Aborted);
    assert_eq!(closed.len(), 2);
    assert!(
        closed
            .iter()
            .all(|receipt| receipt.outcome == RetryOutcome::Aborted)
    );
    assert!(!log.has_open(RetryCause::InvalidToolName));
    assert!(!log.has_open(RetryCause::ProviderDelay));
    assert_eq!(log.take_all().len(), 3);
    assert_eq!(log.take_all(), Vec::<RetryReceipt>::new());
}

#[test]
fn excess_resolved_receipts_increase_dropped_count() {
    let mut log = RetryReceiptLog::new();
    for _ in 0..(MAX_RETRY_RECEIPTS + 2) {
        log.note_attempt(RetryCause::ProviderDelay, None, None, false, Duration::ZERO);
        assert!(
            log.resolve(RetryCause::ProviderDelay, RetryOutcome::Exhausted)
                .is_some()
        );
    }
    assert_eq!(log.dropped_receipts(), 2);
    assert_eq!(log.take_all().len(), MAX_RETRY_RECEIPTS);
}
