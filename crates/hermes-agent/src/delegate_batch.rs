//! Shared fan-out batch types and the hard concurrency gate for one delegate_task call.
//!
//! `delegation.max_concurrent_children` is the hard limit for one call: a longer
//! task list is refused up front instead of queueing behind a rolling window.
//! Task keys, waiting lanes, and the spend ceiling went with that queueing;
//! settling every task once, late child cost, reload history, stop-before-start,
//! and the progress line are kept.

#![forbid(unsafe_code)]

use hermes_core::{HermesError, HermesResult};
use serde::{Deserialize, Serialize};

/// Maximum UTF-8 bytes in a fan-out call or task identifier.
pub const MAX_FANOUT_IDENTIFIER_BYTES: usize = 128;
/// Maximum UTF-8 bytes in one task goal.
pub const MAX_FANOUT_GOAL_BYTES: usize = 64 * 1024;
/// Maximum characters retained from a terminal summary or error.
pub const MAX_FANOUT_TEXT_CHARS: usize = 4_000;

/// Refuse a task list longer than the hard per-call concurrency cap.
///
/// Mirrors upstream `delegate_tool_tasks._normalize_task_list`: a longer list is
/// refused immediately, before any child is started or queued. Zero keeps the
/// upstream floor of one concurrent child.
pub fn refuse_overlong_task_list(count: usize, max_concurrent_children: usize) -> HermesResult<()> {
    let cap = max_concurrent_children.max(1);
    if count > cap {
        return Err(HermesError::Validation(format!(
            concat!(
                "Too many tasks: {} provided, but max_concurrent_children is {}. ",
                "Either reduce the task count, split into multiple delegate_task calls, ",
                "or increase delegation.max_concurrent_children."
            ),
            count, cap
        )));
    }
    Ok(())
}

/// Terminal lifecycle state of one accepted task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FanoutTaskStatus {
    /// Accepted but not admitted to a worker.
    Queued,
    /// Admitted and still executing.
    Running,
    /// Finished successfully.
    Completed,
    /// Finished with a task or startup failure.
    Failed,
    /// Reported timed out; its worker may still occupy a slot.
    TimedOut,
    /// Cancelled before start or cooperatively while running.
    Cancelled,
    /// Refused by its backend or admission policy.
    Refused,
    /// No trustworthy terminal entry could be recovered.
    Unknown,
}

/// Successful or unsuccessful value returned by one worker future.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FanoutTerminal {
    /// Worker completed with a bounded summary.
    Completed(String),
    /// Worker failed with a bounded error.
    Failed(String),
    /// Backend or admission refused the task.
    Refused(String),
    /// Worker stopped cooperatively.
    Cancelled(String),
}

/// Validated identity of one accepted task.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FanoutTaskIdentity {
    /// Permanent index from the input manifest.
    pub task_index: usize,
    /// Call-local identifier accepted by stop-by-id.
    pub child_id: String,
    /// Completion group. Ungrouped tasks each have a unique group.
    pub group: String,
    /// Original task goal.
    pub goal: String,
}

impl FanoutTaskIdentity {
    /// Create a recovery identity without scheduling it.
    #[must_use]
    pub fn recovered(task_index: usize, group: String, goal: String) -> Self {
        Self {
            task_index,
            child_id: format!("task-{task_index}"),
            group,
            goal,
        }
    }
}

/// Exactly one accepted task's durable result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FanoutTaskOutcome {
    /// Permanent manifest index; never inferred from result position.
    pub task_index: usize,
    /// Call-local child identifier.
    pub child_id: String,
    /// Completion group.
    pub group: String,
    /// Terminal state.
    pub status: FanoutTaskStatus,
    /// Bounded success summary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    /// Bounded failure, cancellation, or never-started reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Final cumulative whole-micro-dollar spend charged for this task.
    pub spend_micros: u64,
    /// Whether no worker was ever admitted.
    pub not_started: bool,
}

impl FanoutTaskOutcome {
    /// Build an outcome without losing its explicit manifest identity.
    #[must_use]
    pub fn from_terminal(
        identity: &FanoutTaskIdentity,
        terminal: FanoutTerminal,
        spend_micros: u64,
    ) -> Self {
        let (status, summary, error) = split_terminal(terminal);
        Self {
            task_index: identity.task_index,
            child_id: identity.child_id.clone(),
            group: identity.group.clone(),
            status,
            summary,
            error,
            spend_micros,
            not_started: false,
        }
    }

    /// Build a terminal entry for a task that never left the queue.
    #[must_use]
    pub fn never_started(
        identity: &FanoutTaskIdentity,
        status: FanoutTaskStatus,
        reason: &str,
    ) -> Self {
        Self {
            task_index: identity.task_index,
            child_id: identity.child_id.clone(),
            group: identity.group.clone(),
            status,
            summary: None,
            error: Some(bounded_text(reason)),
            spend_micros: 0,
            not_started: true,
        }
    }
}

fn split_terminal(terminal: FanoutTerminal) -> (FanoutTaskStatus, Option<String>, Option<String>) {
    match terminal {
        FanoutTerminal::Completed(summary) => (
            FanoutTaskStatus::Completed,
            Some(bounded_text(&summary)),
            None,
        ),
        FanoutTerminal::Failed(error) => {
            (FanoutTaskStatus::Failed, None, Some(bounded_text(&error)))
        }
        FanoutTerminal::Refused(reason) => {
            (FanoutTaskStatus::Refused, None, Some(bounded_text(&reason)))
        }
        FanoutTerminal::Cancelled(reason) => (
            FanoutTaskStatus::Cancelled,
            None,
            Some(bounded_text(&reason)),
        ),
    }
}

fn bounded_text(text: &str) -> String {
    text.chars().take(MAX_FANOUT_TEXT_CHARS).collect()
}

/// Complete call outcome, returned only after every accepted task settled and
/// every occupied worker slot observed its worker's real exit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FanoutCallOutcome {
    /// Stable call identity.
    pub call_id: String,
    /// Validated task identities for reload and recovery.
    pub task_identities: Vec<FanoutTaskIdentity>,
    /// Exactly one terminal result per accepted task, in manifest order.
    pub results: Vec<FanoutTaskOutcome>,
    /// Exact sum of all task spend, including late spend charged at slot release.
    pub total_spend_micros: u64,
    complete: bool,
}

impl FanoutCallOutcome {
    /// Return results only when this is a complete durable call outcome.
    #[must_use]
    pub fn durable_results(&self) -> Option<&[FanoutTaskOutcome]> {
        self.complete.then_some(self.results.as_slice())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn a_task_list_at_the_hard_cap_is_accepted() {
        refuse_overlong_task_list(10, 10).unwrap();
        refuse_overlong_task_list(0, 10).unwrap();
        refuse_overlong_task_list(1, 1).unwrap();
    }

    #[test]
    fn a_longer_task_list_is_refused_with_the_upstream_message() {
        let error = refuse_overlong_task_list(11, 10).unwrap_err();
        let text = error.to_string();
        assert!(
            text.contains("Too many tasks: 11 provided, but max_concurrent_children is 10."),
            "{text}"
        );
        assert!(
            text.contains("Either reduce the task count, split into multiple delegate_task calls"),
            "{text}"
        );
        assert!(
            text.contains("or increase delegation.max_concurrent_children."),
            "{text}"
        );
    }

    #[test]
    fn zero_children_floors_to_one_concurrent_child() {
        let error = refuse_overlong_task_list(2, 0).unwrap_err();
        assert!(
            error.to_string().contains("max_concurrent_children is 1."),
            "{error}"
        );
        refuse_overlong_task_list(1, 0).unwrap();
    }

    #[test]
    fn a_never_started_outcome_carries_its_reason_bounded() {
        let identity = FanoutTaskIdentity::recovered(3, "audits".to_owned(), "goal".to_owned());
        let outcome = FanoutTaskOutcome::never_started(
            &identity,
            FanoutTaskStatus::Cancelled,
            "Stopped before it started.",
        );
        assert_eq!(outcome.task_index, 3);
        assert_eq!(outcome.child_id, "task-3");
        assert_eq!(outcome.status, FanoutTaskStatus::Cancelled);
        assert_eq!(outcome.error.as_deref(), Some("Stopped before it started."));
        assert!(outcome.not_started);
        assert_eq!(outcome.spend_micros, 0);
    }
}
