#![forbid(unsafe_code)]
//! Deterministic integration tests for bounded retry receipt accounting.

use std::time::Duration;

use hermes_agent::turn_retry_receipt::{
    MAX_RETRY_RECEIPTS, RetryCause, RetryOutcome, RetryReceipt, RetryReceiptLog,
};

#[test]
fn causes_and_outcomes_have_stable_spellings() {
    assert_eq!(RetryCause::InvalidToolArgs.as_str(), "invalid_tool_args");
    assert_eq!(RetryCause::InvalidToolName.as_str(), "invalid_tool_name");
    assert_eq!(RetryCause::ProviderDelay.as_str(), "provider_delay");
    assert_eq!(
        RetryCause::InvalidToolArgs.label(),
        "invalid tool arguments"
    );
    assert_eq!(RetryCause::InvalidToolName.label(), "unknown tool name");
    assert_eq!(RetryCause::ProviderDelay.label(), "provider retry wait");
    assert_eq!(RetryOutcome::Succeeded.as_str(), "succeeded");
    assert_eq!(RetryOutcome::Exhausted.as_str(), "exhausted");
    assert_eq!(RetryOutcome::Aborted.as_str(), "aborted");
}

#[test]
fn receipt_exposes_resolution_wait_and_description() {
    let receipt = RetryReceipt {
        cause: RetryCause::ProviderDelay,
        attempts: 1,
        discarded_chars: 0,
        delivered_chars: 0,
        waited_ms: 2_500,
        outcome: RetryOutcome::Succeeded,
    };
    assert_eq!(receipt.resolution(), RetryOutcome::Succeeded);
    assert!((receipt.waited_seconds() - 2.5).abs() < f64::EPSILON);
    assert_eq!(
        receipt.describe(),
        "Retry succeeded: provider retry wait (1 attempt, waited 2.5s)"
    );
}

#[test]
fn attempts_accumulate_counts_and_resolve_exactly_once() {
    let mut log = RetryReceiptLog::new();
    assert!(!log.has_open(RetryCause::InvalidToolArgs));
    log.note_attempt(
        RetryCause::InvalidToolArgs,
        Some("  héllo  "),
        Some("hé"),
        true,
        Duration::from_millis(1_250),
    );
    log.note_attempt(
        RetryCause::InvalidToolArgs,
        Some("abcd"),
        None,
        true,
        Duration::from_millis(250),
    );
    log.note_attempt(
        RetryCause::InvalidToolArgs,
        Some("ignored"),
        Some("ignored"),
        false,
        Duration::ZERO,
    );
    assert!(log.has_open(RetryCause::InvalidToolArgs));
    let Some(receipt) = log.resolve(RetryCause::InvalidToolArgs, RetryOutcome::Exhausted) else {
        panic!("open episode should resolve");
    };
    assert_eq!(receipt.attempts, 3);
    assert_eq!(receipt.discarded_chars, 7);
    assert_eq!(receipt.delivered_chars, 2);
    assert_eq!(receipt.waited_ms, 1_500);
    assert_eq!(
        receipt.describe(),
        "Retry exhausted: invalid tool arguments (3 attempts, waited 1.5s, 7 chars discarded, 2 already shown)"
    );
    assert!(
        log.resolve(RetryCause::InvalidToolArgs, RetryOutcome::Aborted)
            .is_none()
    );
    assert!(!log.has_open(RetryCause::InvalidToolArgs));
}

#[test]
fn close_open_closes_current_episodes_and_take_all_drains() {
    let mut log = RetryReceiptLog::new();
    log.note_attempt(RetryCause::ProviderDelay, None, None, false, Duration::ZERO);
    log.note_attempt(
        RetryCause::InvalidToolName,
        None,
        None,
        false,
        Duration::ZERO,
    );
    let closed = log.close_open(RetryOutcome::Aborted);
    assert_eq!(closed.len(), 2);
    assert!(
        closed
            .iter()
            .all(|item| item.outcome == RetryOutcome::Aborted)
    );
    assert!(!log.has_open(RetryCause::ProviderDelay));
    assert!(!log.has_open(RetryCause::InvalidToolName));
    assert_eq!(log.close_open(RetryOutcome::Exhausted), Vec::new());
    assert_eq!(log.take_all().len(), 2);
    assert_eq!(log.take_all(), Vec::new());
}

#[test]
fn resolved_receipts_beyond_the_bound_count_as_dropped() {
    let mut log = RetryReceiptLog::new();
    for _ in 0..=MAX_RETRY_RECEIPTS {
        log.note_attempt(
            RetryCause::InvalidToolName,
            None,
            None,
            false,
            Duration::ZERO,
        );
        assert!(
            log.resolve(RetryCause::InvalidToolName, RetryOutcome::Succeeded)
                .is_some()
        );
    }
    assert_eq!(log.dropped_receipts(), 1);
    assert_eq!(log.take_all().len(), MAX_RETRY_RECEIPTS);
    assert_eq!(log.dropped_receipts(), 1);
}
