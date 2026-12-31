//! Typed validation at the persisted compaction-state recovery boundary, and
//! the committed-history adoption a queued contender performs.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use hermes_core::{HermesError, HermesResult, Message};
use serde::{Deserialize, Serialize};

use crate::compaction::inflight_turn::is_internal_compaction_copy;
use crate::compaction::{CompactionPolicy, CompactionSession, GuardSnapshot};

/// Durable compaction state restored before a session admits new work.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PersistedCompactionState {
    /// Automatic-admission guard latches.
    pub guard: GuardSnapshot,
    /// Last measured prompt size, absent when the previous process never measured one.
    pub last_prompt_tokens: Option<usize>,
    /// Last measured compaction count, absent on older state records.
    pub compaction_count: Option<usize>,
}

impl PersistedCompactionState {
    /// Capture the live session without inventing measurements for missing fields.
    #[must_use]
    pub fn capture(session: &CompactionSession) -> Self {
        Self {
            guard: session.guard_snapshot,
            last_prompt_tokens: (session.last_prompt_tokens != 0)
                .then_some(session.last_prompt_tokens),
            compaction_count: (session.compaction_count != 0).then_some(session.compaction_count),
        }
    }

    /// Decode and validate one persisted JSON value.
    ///
    /// Unknown fields, malformed numbers, non-finite deadlines, negative
    /// deadlines, and a nonpositive recovery window are rejected rather than
    /// normalized into a different live session.
    ///
    /// # Errors
    ///
    /// Returns a validation error for malformed JSON, unknown fields, invalid
    /// numeric types, or state that fails [`PersistedCompactionState::validate`].
    pub fn from_json(raw: &str) -> HermesResult<Self> {
        let state: Self = serde_json::from_str(raw).map_err(|error| {
            HermesError::Validation(format!("invalid compaction state: {error}"))
        })?;
        state.validate()?;
        Ok(state)
    }

    /// Validate all persisted deadlines and counters.
    ///
    /// # Errors
    ///
    /// Returns a validation error for negative or non-finite deadlines and a
    /// nonpositive or non-finite recovery window.
    pub fn validate(&self) -> HermesResult<()> {
        for (name, value) in [
            (
                "summary_failure_cooldown_until",
                self.guard.summary_failure_cooldown_until,
            ),
            (
                "structural_no_op_backoff_until",
                self.guard.structural_no_op_backoff_until,
            ),
            (
                "anti_thrash_recovery_deadline",
                self.guard.anti_thrash_recovery_deadline,
            ),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(HermesError::Validation(format!(
                    "compaction state {name} must be finite and nonnegative"
                )));
            }
        }
        if !self.guard.anti_thrash_recovery_seconds.is_finite()
            || self.guard.anti_thrash_recovery_seconds <= 0.0
        {
            return Err(HermesError::Validation(
                "compaction state anti_thrash_recovery_seconds must be finite and positive"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    /// Restore a validated state into a new live compaction session.
    ///
    /// # Errors
    ///
    /// Returns a validation error when any persisted guard value is invalid.
    pub fn recover(self, policy: CompactionPolicy) -> HermesResult<CompactionSession> {
        self.validate()?;
        let mut session = CompactionSession::new(policy);
        session.guard_snapshot = self.guard;
        if let Some(last_prompt_tokens) = self.last_prompt_tokens {
            session.last_prompt_tokens = last_prompt_tokens;
        }
        if let Some(compaction_count) = self.compaction_count {
            session.compaction_count = compaction_count;
        }
        Ok(session)
    }
}

// --- committed-history adoption -------------------------------------------------
//
// A contender queued behind another holder's in-place commit holds pre-commit
// history. The commit may keep the row count (one huge reply became one summary
// row), so the row the turn starts at proves nothing; the uid lineage does.

/// Index of the row whose durable uid is `turn_uid`, searched newest first.
fn turn_row_index(messages: &[Message], turn_uid: &str) -> Option<usize> {
    messages
        .iter()
        .rposition(|message| message.uid.as_deref() == Some(turn_uid))
}

/// The committed prefix a turn keeps: every row that is not an observed
/// context-only copy, plus an observed copy the held replay still carried.
///
/// The gateway may have moved observed chatter into the current message's
/// context-only block; a row the held history no longer carries would be
/// replayed twice.
#[must_use]
pub fn replay_prefix(prefix: &[Message], held: &[Message]) -> Vec<Message> {
    let held_uids: BTreeSet<&str> = held.iter().filter_map(|m| m.uid.as_deref()).collect();
    prefix
        .iter()
        .filter(|message| {
            !is_internal_compaction_copy(message)
                || message
                    .uid
                    .as_deref()
                    .is_some_and(|uid| held_uids.contains(uid))
        })
        .cloned()
        .collect()
}

/// Whether adopting `adopted` over `held` must reset the read-dedup caches.
///
/// A history compacted elsewhere may have summarized earlier reads away, so a
/// reread returns them; a history the turn already held changed nothing.
#[must_use]
pub fn adopted_history_dropped_reads(held: &[Message], adopted: &[Message]) -> bool {
    held.len() != adopted.len()
        || held
            .iter()
            .zip(adopted.iter())
            .any(|(left, right)| left.uid != right.uid || left.content != right.content)
}

/// The rows a running turn goes on with once another holder's in-place commit
/// made its `held` transcript outdated: the session's committed rows before the
/// turn's own, then the turn's own rows.
///
/// Returns `None` (keep `held`) when there is no turn to resume, when the
/// turn's row is absent from either history, or when the committed tail from
/// the turn's start on is not exactly the turn's own rows: a row not saved yet,
/// another writer's row, or a summary merged into one of them (it keeps the
/// row's uid, and the turn's own row lacks it). Keeping `held` on any of those
/// leaves every later pass of the turn refused too, so an overflow still ends
/// as compression exhausted and a manual compaction reports a no-op.
///
/// `summarized_uids` holds the uids of the session's committed rows that carry
/// a compaction summary; a tail row naming one proves the turn's own row was
/// rewritten under it.
#[must_use]
pub fn release_to_committed_history(
    held: &[Message],
    live: &[Message],
    turn_uid: Option<&str>,
    summarized_uids: &BTreeSet<String>,
) -> Option<Vec<Message>> {
    let turn_uid = turn_uid?;
    let start = turn_row_index(held, turn_uid)?;
    let at = turn_row_index(live, turn_uid)?;
    let held_tail: Vec<Option<&str>> = held[start..].iter().map(|m| m.uid.as_deref()).collect();
    let live_tail: Vec<Option<&str>> = live[at..].iter().map(|m| m.uid.as_deref()).collect();
    if held_tail != live_tail {
        return None;
    }
    if held_tail
        .iter()
        .any(|uid| uid.is_some_and(|uid| summarized_uids.contains(uid)))
    {
        return None;
    }
    let mut adopted = replay_prefix(&live[..at], held);
    adopted.extend(held[start..].iter().cloned());
    Some(adopted)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod committed_history_tests {
    use std::collections::BTreeSet;

    use hermes_core::Message;
    use serde_json::json;

    use super::{adopted_history_dropped_reads, release_to_committed_history, replay_prefix};

    fn user_row(content: &str, uid: &str) -> Message {
        let mut message = Message::user(content);
        message.uid = Some(uid.to_owned());
        message
    }

    fn assistant_row(content: &str, uid: &str) -> Message {
        let mut message = Message::assistant(content, None, Vec::new());
        message.uid = Some(uid.to_owned());
        message
    }

    fn observed_copy(uid: &str) -> Message {
        let mut message = user_row("observed chatter", uid);
        let mut metadata = serde_json::Map::new();
        metadata.insert("model_only".to_owned(), json!(true));
        message.display_metadata = Some(metadata);
        message
    }

    #[test]
    fn turn_row_index_searches_newest_first() {
        let rows = vec![
            user_row("a", "u1"),
            user_row("b", "u2"),
            user_row("c", "u1"),
        ];
        assert_eq!(super::turn_row_index(&rows, "u1"), Some(2));
        assert_eq!(super::turn_row_index(&rows, "u2"), Some(1));
        assert_eq!(super::turn_row_index(&rows, "missing"), None);
    }

    #[test]
    fn replay_prefix_drops_observed_rows_the_held_replay_lost() {
        let prefix = vec![user_row("kept", "k1"), observed_copy("o1")];
        let held = vec![user_row("kept", "k1")];
        assert_eq!(replay_prefix(&prefix, &held).len(), 1);
        let held_with_copy = vec![user_row("kept", "k1"), observed_copy("o1")];
        assert_eq!(replay_prefix(&prefix, &held_with_copy).len(), 2);
    }

    #[test]
    fn adoption_splices_the_committed_prefix_under_the_turns_own_rows() {
        let held = vec![
            user_row("old", "h1"),
            user_row("ask", "turn"),
            assistant_row("draft", "a1"),
        ];
        let live = vec![
            user_row("old", "h1"),
            user_row("summary", "sum1"),
            user_row("ask", "turn"),
            assistant_row("draft", "a1"),
        ];
        let summarized = ["sum1".to_owned()].into_iter().collect();
        let adopted =
            release_to_committed_history(&held, &live, Some("turn"), &summarized).unwrap();
        assert_eq!(adopted.len(), 4);
        assert_eq!(adopted[0].uid.as_deref(), Some("h1"));
        assert_eq!(adopted[1].uid.as_deref(), Some("sum1"));
        assert_eq!(adopted[2].uid.as_deref(), Some("turn"));
        assert_eq!(adopted[3].uid.as_deref(), Some("a1"));
        assert!(adopted_history_dropped_reads(&held, &adopted));
    }

    #[test]
    fn adoption_refuses_a_merged_summary_or_foreign_tail() {
        let held = vec![user_row("ask", "turn"), assistant_row("draft", "a1")];
        // The committed row at the turn's position carries a summary: the
        // turn's own row lacks that uid, so the tails do not match.
        let live_merged = vec![user_row("summary", "sum1"), assistant_row("draft", "a1")];
        let summarized = ["sum1".to_owned()].into_iter().collect();
        assert!(
            release_to_committed_history(&held, &live_merged, Some("turn"), &summarized).is_none()
        );
        // Another writer's row after the turn's start: the tails differ.
        let live_foreign = vec![
            user_row("ask", "turn"),
            assistant_row("draft", "a1"),
            user_row("other", "x1"),
        ];
        assert!(
            release_to_committed_history(&held, &live_foreign, Some("turn"), &summarized).is_none()
        );
        // A summary landed on one of the turn's own rows.
        let live_summary_on_own = vec![user_row("ask", "turn"), user_row("draft", "sum1")];
        assert!(
            release_to_committed_history(&held, &live_summary_on_own, Some("turn"), &summarized)
                .is_none()
        );
    }

    #[test]
    fn adoption_needs_a_turn_and_a_matching_start() {
        let held = vec![user_row("ask", "turn")];
        let live = vec![user_row("ask", "turn")];
        let empty = BTreeSet::new();
        assert!(release_to_committed_history(&held, &live, None, &empty).is_none());
        assert!(
            release_to_committed_history(&held, &live, Some("absent"), &empty).is_none(),
            "no turn row in the held history"
        );
        let shifted = vec![user_row("ask", "turn"), user_row("newer", "n1")];
        assert!(release_to_committed_history(&held, &shifted, Some("turn"), &empty).is_none());
    }

    #[test]
    fn unchanged_history_reports_no_dropped_reads() {
        let held = vec![user_row("ask", "turn"), assistant_row("done", "a1")];
        assert!(!adopted_history_dropped_reads(&held, &held));
        let adopted = vec![user_row("ask", "turn")];
        assert!(adopted_history_dropped_reads(&held, &adopted));
    }
}
