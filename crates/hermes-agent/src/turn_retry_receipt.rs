//! Per-turn retry receipts.
//!
//! A receipt opens on the first retry of a cause, counts every attempt of that
//! episode, and closes exactly once with a structured outcome. Receipts carry
//! counts only, never discarded response text, so exposing them on the turn
//! result cannot replay content a user already saw.
//!
//! Both the per-receipt counters and the resolved list are bounded: a hostile
//! retry loop can extend an episode forever without growing turn state.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::time::Duration;

use serde::{Deserialize, Serialize};

/// Maximum number of closed receipts retained on one turn result.
pub const MAX_RETRY_RECEIPTS: usize = 12;
/// Maximum attempts counted inside one receipt.
pub const MAX_RETRY_ATTEMPTS: u32 = 65_535;
/// Maximum visible characters counted as discarded or delivered per receipt.
pub const MAX_RETRY_CHARS: u64 = 1 << 30;
/// Maximum provider wait accumulated per receipt, in milliseconds.
pub const MAX_RETRY_WAIT_MS: u64 = 86_400_000;

/// Why a retry episode started.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetryCause {
    /// Tool-call arguments were not a JSON object.
    InvalidToolArgs,
    /// A tool call named a tool the turn does not offer.
    InvalidToolName,
    /// The turn waited before retrying a provider request.
    ProviderDelay,
}

impl RetryCause {
    /// Stable wire spelling used on the turn result.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidToolArgs => "invalid_tool_args",
            Self::InvalidToolName => "invalid_tool_name",
            Self::ProviderDelay => "provider_delay",
        }
    }

    /// Human-facing label used in one-line status output.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::InvalidToolArgs => "invalid tool arguments",
            Self::InvalidToolName => "unknown tool name",
            Self::ProviderDelay => "provider retry wait",
        }
    }
}

/// How a retry episode ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetryOutcome {
    /// A later response or request went through.
    Succeeded,
    /// The recovery budget ran out and the turn failed.
    Exhausted,
    /// A user interrupt or shutdown ended the wait or turn first.
    Aborted,
}

impl RetryOutcome {
    /// Stable wire spelling used on the turn result.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Succeeded => "succeeded",
            Self::Exhausted => "exhausted",
            Self::Aborted => "aborted",
        }
    }
}

/// One closed retry episode.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetryReceipt {
    /// Cause that opened the episode.
    pub cause: RetryCause,
    /// Retries counted in the episode, saturated at [`MAX_RETRY_ATTEMPTS`].
    pub attempts: u32,
    /// Visible characters in thrown-away responses that never reached the user.
    #[serde(default)]
    pub discarded_chars: u64,
    /// Visible characters that were already streamed to the user.
    #[serde(default)]
    pub delivered_chars: u64,
    /// Milliseconds spent waiting before provider retries.
    #[serde(default)]
    pub waited_ms: u64,
    /// Final outcome of the episode.
    #[serde(alias = "resolution")]
    pub outcome: RetryOutcome,
}

impl RetryReceipt {
    /// Return the final outcome of the episode.
    #[must_use]
    pub const fn resolution(&self) -> RetryOutcome {
        self.outcome
    }

    /// Return the accumulated provider wait in seconds.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn waited_seconds(&self) -> f64 {
        self.waited_ms as f64 / 1_000.0
    }

    /// Render the one-line status description; counts only, never response text.
    #[must_use]
    pub fn describe(&self) -> String {
        let attempts = if self.attempts == 1 {
            "attempt"
        } else {
            "attempts"
        };
        let mut parts = vec![format!("{} {attempts}", self.attempts)];
        if self.waited_ms > 0 {
            parts.push(format!("waited {:.1}s", self.waited_seconds()));
        }
        if self.discarded_chars > 0 || self.delivered_chars > 0 {
            parts.push(format!(
                "{} chars discarded, {} already shown",
                self.discarded_chars, self.delivered_chars
            ));
        }
        format!(
            "Retry {}: {} ({})",
            self.outcome.as_str(),
            self.cause.label(),
            parts.join(", ")
        )
    }
}

/// Bounded per-turn retry receipt state.
#[derive(Debug, Default)]
pub struct RetryReceiptLog {
    open: HashMap<RetryCause, RetryReceipt>,
    resolved: Vec<RetryReceipt>,
    dropped_receipts: u32,
}

impl RetryReceiptLog {
    /// Create an empty log for a new turn.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Return how many closed receipts exceeded the retained-list bound.
    #[must_use]
    pub const fn dropped_receipts(&self) -> u32 {
        self.dropped_receipts
    }

    /// Return whether the log currently holds an open episode.
    #[must_use]
    pub fn has_open(&self, cause: RetryCause) -> bool {
        self.open.contains_key(&cause)
    }

    /// Book one retry.
    ///
    /// `response_text` belongs to a response the loop throws away when
    /// `discarded` is set. The visible portion already covered by
    /// `delivered_text` was streamed to the user; the rest never showed.
    pub fn note_attempt(
        &mut self,
        cause: RetryCause,
        response_text: Option<&str>,
        delivered_text: Option<&str>,
        discarded: bool,
        waited: Duration,
    ) {
        let receipt = self.open.entry(cause).or_insert_with(|| RetryReceipt {
            cause,
            attempts: 0,
            discarded_chars: 0,
            delivered_chars: 0,
            waited_ms: 0,
            outcome: RetryOutcome::Succeeded,
        });
        receipt.attempts = receipt.attempts.saturating_add(1).min(MAX_RETRY_ATTEMPTS);
        let waited_ms = u64::try_from(waited.as_millis()).unwrap_or(MAX_RETRY_WAIT_MS);
        receipt.waited_ms = receipt
            .waited_ms
            .saturating_add(waited_ms)
            .min(MAX_RETRY_WAIT_MS);
        if discarded {
            let _ = note_discarded_chars(receipt, response_text, delivered_text);
        }
    }

    /// Close the open episode for `cause`, if any.
    ///
    /// Closing the same cause again returns `None` and never rewrites the first
    /// resolution, so one episode produces one receipt. Resolved receipts past
    /// [`MAX_RETRY_RECEIPTS`] are counted in [`Self::dropped_receipts`] rather
    /// than silently discarded.
    pub fn resolve(&mut self, cause: RetryCause, outcome: RetryOutcome) -> Option<RetryReceipt> {
        let mut receipt = self.open.remove(&cause)?;
        receipt.outcome = outcome;
        if self.resolved.len() < MAX_RETRY_RECEIPTS {
            self.resolved.push(receipt.clone());
        } else {
            self.dropped_receipts = self.dropped_receipts.saturating_add(1);
        }
        Some(receipt)
    }

    /// Close every open episode with the turn's final outcome.
    ///
    /// Returns only the receipts closed by this call, so a caller that already
    /// announced a loop-level resolution does not announce it twice.
    pub fn close_open(&mut self, outcome: RetryOutcome) -> Vec<RetryReceipt> {
        let causes: Vec<RetryCause> = self.open.keys().copied().collect();
        let mut closed = Vec::new();
        for cause in causes {
            if let Some(receipt) = self.resolve(cause, outcome) {
                closed.push(receipt);
            }
        }
        closed
    }

    /// Take every receipt accumulated for the turn result.
    pub fn take_all(&mut self) -> Vec<RetryReceipt> {
        std::mem::take(&mut self.resolved)
    }
}

/// Accumulate discarded/delivered visible characters into one receipt.
///
/// Returns `false` without scanning when both counters already sit at
/// [`MAX_RETRY_CHARS`], so a hostile retry stream cannot keep paying an O(N)
/// `chars().count()` cost after the counters can no longer change.
fn note_discarded_chars(
    receipt: &mut RetryReceipt,
    response_text: Option<&str>,
    delivered_text: Option<&str>,
) -> bool {
    if receipt.delivered_chars >= MAX_RETRY_CHARS && receipt.discarded_chars >= MAX_RETRY_CHARS {
        return false;
    }
    let total = visible_chars(response_text);
    let delivered = visible_chars(delivered_text).min(total);
    receipt.delivered_chars = receipt
        .delivered_chars
        .saturating_add(delivered)
        .min(MAX_RETRY_CHARS);
    receipt.discarded_chars = receipt
        .discarded_chars
        .saturating_add(total.saturating_sub(delivered))
        .min(MAX_RETRY_CHARS);
    true
}

/// Count visible characters in a response carrier without retaining its text.
fn visible_chars(text: Option<&str>) -> u64 {
    let Some(text) = text else {
        return 0;
    };
    u64::try_from(text.trim().chars().count()).unwrap_or(MAX_RETRY_CHARS)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn one_episode_counts_attempts_wait_and_discarded_text_once() {
        let mut log = RetryReceiptLog::new();
        log.note_attempt(
            RetryCause::InvalidToolArgs,
            Some("discarded reply"),
            Some("discarded"),
            true,
            Duration::from_millis(150),
        );
        log.note_attempt(
            RetryCause::InvalidToolArgs,
            Some("kept reply"),
            None,
            false,
            Duration::from_millis(50),
        );
        assert!(log.has_open(RetryCause::InvalidToolArgs));

        let receipt = log
            .resolve(RetryCause::InvalidToolArgs, RetryOutcome::Succeeded)
            .unwrap();
        assert_eq!(receipt.cause, RetryCause::InvalidToolArgs);
        assert_eq!(receipt.attempts, 2);
        assert_eq!(receipt.waited_ms, 200);
        assert_eq!(receipt.delivered_chars, "discarded".chars().count() as u64);
        assert_eq!(
            receipt.discarded_chars,
            ("discarded reply".chars().count() - "discarded".chars().count()) as u64
        );
        assert_eq!(receipt.outcome, RetryOutcome::Succeeded);
        assert!(
            log.resolve(RetryCause::InvalidToolArgs, RetryOutcome::Exhausted)
                .is_none()
        );
        assert_eq!(log.take_all(), vec![receipt]);
        assert_eq!(log.take_all().len(), 0);
    }

    #[test]
    fn closing_open_episodes_uses_the_turn_outcome_without_rewriting() {
        let mut log = RetryReceiptLog::new();
        log.note_attempt(
            RetryCause::InvalidToolName,
            None,
            None,
            false,
            Duration::ZERO,
        );
        log.note_attempt(
            RetryCause::ProviderDelay,
            None,
            None,
            false,
            Duration::from_millis(1_250),
        );

        let closed = log.close_open(RetryOutcome::Aborted);
        assert_eq!(closed.len(), 2);
        assert!(
            closed
                .iter()
                .all(|receipt| receipt.outcome == RetryOutcome::Aborted)
        );
        assert_eq!(log.close_open(RetryOutcome::Exhausted).len(), 0);
        assert_eq!(log.take_all().len(), 2);
    }

    #[test]
    fn hostile_repetition_stays_bounded() {
        let mut log = RetryReceiptLog::new();
        for _ in 0..(MAX_RETRY_RECEIPTS + 5) {
            log.note_attempt(
                RetryCause::InvalidToolArgs,
                Some(&"x".repeat(64)),
                None,
                true,
                Duration::from_secs(3_600),
            );
            log.resolve(RetryCause::InvalidToolArgs, RetryOutcome::Exhausted);
        }
        let receipts = log.take_all();
        assert_eq!(receipts.len(), MAX_RETRY_RECEIPTS);
        assert!(receipts.iter().all(|receipt| receipt.attempts == 1
            && receipt.waited_ms == 3_600_000
            && receipt.discarded_chars == 64));

        for _ in 0..=u32::from(u16::MAX) {
            log.note_attempt(
                RetryCause::ProviderDelay,
                None,
                None,
                false,
                Duration::from_millis(u64::from(u32::MAX)),
            );
        }
        let receipt = log
            .resolve(RetryCause::ProviderDelay, RetryOutcome::Aborted)
            .unwrap();
        assert_eq!(receipt.attempts, MAX_RETRY_ATTEMPTS);
        assert_eq!(receipt.waited_ms, MAX_RETRY_WAIT_MS);
    }

    #[test]
    fn description_contains_counts_and_never_response_text() {
        let mut log = RetryReceiptLog::new();
        log.note_attempt(
            RetryCause::InvalidToolArgs,
            Some("secret response body"),
            Some("secret"),
            true,
            Duration::from_millis(40),
        );
        let receipt = log
            .resolve(RetryCause::InvalidToolArgs, RetryOutcome::Exhausted)
            .unwrap();
        let line = receipt.describe();
        assert_eq!(
            line,
            "Retry exhausted: invalid tool arguments (1 attempt, waited 0.0s, 14 chars discarded, 6 already shown)"
        );
        assert!(!line.contains("secret response body"));
        assert!(!line.contains("secret"));
    }

    #[test]
    fn receipt_serde_uses_stable_cause_and_outcome_spellings() {
        let receipt = RetryReceipt {
            cause: RetryCause::InvalidToolArgs,
            attempts: 3,
            discarded_chars: 40,
            delivered_chars: 2,
            waited_ms: 700,
            outcome: RetryOutcome::Exhausted,
        };
        assert_eq!(
            serde_json::to_value(&receipt).unwrap(),
            serde_json::json!({
                "cause": "invalid_tool_args",
                "attempts": 3,
                "discarded_chars": 40,
                "delivered_chars": 2,
                "waited_ms": 700,
                "outcome": "exhausted",
            })
        );
        let restored: RetryReceipt = serde_json::from_value(serde_json::json!({
            "cause": "provider_delay",
            "attempts": 1,
            "outcome": "aborted",
        }))
        .unwrap();
        assert_eq!(restored.discarded_chars, 0);
        assert_eq!(restored.delivered_chars, 0);
        assert_eq!(restored.waited_ms, 0);
        assert_eq!(restored.cause, RetryCause::ProviderDelay);
        assert_eq!(restored.outcome, RetryOutcome::Aborted);
    }

    #[test]
    fn saturated_char_counters_skip_further_visible_scans() {
        let mut receipt = RetryReceipt {
            cause: RetryCause::InvalidToolArgs,
            attempts: 1,
            discarded_chars: MAX_RETRY_CHARS,
            delivered_chars: MAX_RETRY_CHARS,
            waited_ms: 0,
            outcome: RetryOutcome::Exhausted,
        };
        let oversized = "x".repeat(64);
        assert!(!note_discarded_chars(
            &mut receipt,
            Some(&oversized),
            Some(&oversized)
        ));
        assert_eq!(receipt.discarded_chars, MAX_RETRY_CHARS);
        assert_eq!(receipt.delivered_chars, MAX_RETRY_CHARS);
    }

    #[test]
    fn dropped_receipts_are_counted_instead_of_silently_lost() {
        let mut log = RetryReceiptLog::new();
        for _ in 0..(MAX_RETRY_RECEIPTS + 5) {
            log.note_attempt(
                RetryCause::InvalidToolArgs,
                None,
                None,
                false,
                Duration::ZERO,
            );
            assert!(
                log.resolve(RetryCause::InvalidToolArgs, RetryOutcome::Succeeded)
                    .is_some()
            );
        }
        assert_eq!(log.take_all().len(), MAX_RETRY_RECEIPTS);
        assert_eq!(log.dropped_receipts(), 5);
    }
}
