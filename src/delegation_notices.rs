//! Rendering of async-delegation completion notices and fan-out status lines.
//!
//! A background fan-out reports through three surfaces: an early single-task
//! failure notice while siblings still run, a consolidated batch block when
//! the whole unit finishes, and one CLI completion line per child. Every
//! surface numbers a task by the call-wide index its dispatch manifest
//! preserved, keeps the manifest key next to it, and says why a task that
//! never started never ran.

use std::fmt::Write as _;

use hermes_storage::FailedDelegation;
use serde::Deserialize;

/// Statuses that read as finished without failing.
const DONE_STATUSES: [&str; 2] = ["completed", "success"];
/// Statuses that describe a child the run gave up on.
const FAILURE_STATUSES: [&str; 3] = ["failed", "error", "timeout"];
/// Maximum characters of a never-started reason shown on a CLI line.
const MAX_NEVER_STARTED_CHARS: usize = 160;
/// Maximum characters of failure detail inlined into an early notice.
const MAX_FAILURE_ERROR_CHARS: usize = 400;

/// The fail-fast trigger of one unit's group: which task's failure cancelled
/// the rest.
#[allow(clippy::struct_field_names)]
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct FailFastTrigger {
    /// Call-wide index of the task whose failure triggered the stop.
    pub trigger_task_index: usize,
    /// Manifest key of the triggering task, when it carried one.
    pub trigger_key: Option<String>,
    /// Status the triggering task failed with.
    pub trigger_status: Option<String>,
}

/// One finished task entry as the parent's result carries it.
#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub(crate) struct TaskOutcomeEntry {
    /// Call-wide dispatch position; a seeded interactive dispatch keeps it.
    #[serde(default)]
    pub task_index: Option<usize>,
    /// Manifest key, when the dispatch carried one.
    #[serde(default)]
    pub key: Option<String>,
    /// Terminal status.
    #[serde(default)]
    pub status: Option<String>,
    /// This task's goal, when the entry carries its own.
    #[serde(default)]
    pub goal: Option<String>,
    /// Summary text, when one was produced.
    #[serde(default)]
    pub summary: Option<String>,
    /// Failure or refusal detail.
    #[serde(default)]
    pub error: Option<String>,
    /// Why the task never started, when it never ran.
    #[serde(default)]
    pub not_started: bool,
    /// Real model-call count.
    #[serde(default)]
    pub api_calls: Option<u64>,
    /// Wall-clock seconds the task ran.
    #[serde(default)]
    pub duration_seconds: Option<u64>,
    /// Call-wide index of the task whose failure asked this one to stop.
    #[serde(default)]
    pub cancel_requested_by: Option<usize>,
}

impl TaskOutcomeEntry {
    fn resolved_task_index(&self) -> usize {
        self.task_index.unwrap_or(0)
    }

    fn status_text(&self) -> &str {
        self.status.as_deref().unwrap_or("?")
    }

    fn is_done(&self) -> bool {
        DONE_STATUSES.contains(&self.status_text())
    }

    fn is_failure(&self) -> bool {
        FAILURE_STATUSES.contains(&self.status_text())
    }

    fn cleaned_error(&self, cap: usize) -> String {
        self.error
            .as_deref()
            .unwrap_or_default()
            .trim()
            .replace('\n', " ")
            .chars()
            .take(cap)
            .collect()
    }

    fn never_started_reason(&self) -> Option<String> {
        if self.not_started {
            self.error
                .as_deref()
                .map(|error| error.chars().take(MAX_NEVER_STARTED_CHARS).collect())
        } else {
            None
        }
    }
}

/// The consolidated block of one finished fan-out unit.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct BatchDelegationNotice {
    /// Unit identifier.
    pub delegation_id: String,
    /// The whole call's goals; a task index indexes this list.
    pub goals: Vec<String>,
    /// This unit's settled tasks.
    pub results: Vec<TaskOutcomeEntry>,
    /// The group's fail-fast trigger, when one fired.
    pub fail_fast: Option<FailFastTrigger>,
    /// Unit-level failure, when nothing ran.
    pub error: Option<String>,
}

/// The lines explaining a batch's fail-fast trigger, or none.
///
/// The trigger names which task's failure cancelled the group's queued tasks
/// and asked its running ones to stop, while the finished results below are
/// kept.
///
/// Called by [`format_batch_delegation`] and, once the agent-side fan-out join
/// (the rolling-window delegation wave) feeds these surfaces, by the CLI
/// notice path directly.
#[allow(dead_code)]
pub(crate) fn fail_fast_lines(trigger: Option<&FailFastTrigger>) -> Vec<String> {
    let Some(trigger) = trigger else {
        return Vec::new();
    };
    let key = trigger
        .trigger_key
        .as_deref()
        .filter(|key| !key.trim().is_empty())
        .map_or_default(|key| format!(" (key={key})"));
    let status = trigger
        .trigger_status
        .as_deref()
        .unwrap_or("?")
        .trim()
        .replace('\n', " ");
    let index = trigger.trigger_task_index + 1;
    vec![
        String::new(),
        format!(
            "fail_fast: task {index}{key} failed (status={status}), so this group's queued tasks were cancelled \
             and its running ones asked to stop. Finished results below are kept."
        ),
    ]
}

/// One child's early failure notice inside a still-running fan-out.
///
/// The CLI surfaces this while the producing fan-out join (the rolling-window
/// delegation wave) is still landing; the contract and its rendering are
/// fixed here.
#[allow(dead_code)]
pub(crate) fn format_task_failure_notice(
    delegation_id: &str,
    entry: &TaskOutcomeEntry,
    goals: &[String],
    n_tasks: usize,
) -> String {
    let index = entry.resolved_task_index();
    let goal = goals
        .get(index)
        .map(String::as_str)
        .or(entry.goal.as_deref())
        .unwrap_or_default()
        .to_owned();
    let n = if n_tasks == 0 { goals.len() } else { n_tasks };
    let status = entry.status_text();
    let duration = entry
        .duration_seconds
        .map_or_else(|| "?".to_owned(), |seconds| seconds.to_string());
    let mut status_line = format!("Status: {status}   Duration: {duration}s");
    let error = entry.cleaned_error(MAX_FAILURE_ERROR_CHARS);
    if !error.is_empty() {
        let _ = write!(status_line, "\nError: {error}");
    }
    let mut lines = vec![
        format!("[ASYNC DELEGATION TASK FAILED - {delegation_id}, task {}/{n}]", index + 1),
        "One subagent in a background fan-out you dispatched has failed while its siblings are still running. \
The batch's consolidated results will still arrive when the last sibling finishes; this is an early warning \
so you can re-dispatch or investigate now instead of then."
            .to_owned(),
    ];
    if !goal.trim().is_empty() {
        lines.push(format!("Task: {goal}"));
    }
    if let Some(key) = entry.key.as_deref().filter(|key| !key.trim().is_empty()) {
        lines.push(format!("Key: {key}"));
    }
    lines.push(status_line);
    lines
        .into_iter()
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// The consolidated block for a fan-out unit that finished as one unit.
///
/// The CLI surfaces this while the producing fan-out join (the rolling-window
/// delegation wave) is still landing; the contract and its rendering are
/// fixed here.
#[allow(dead_code)]
pub(crate) fn format_batch_delegation(notice: &BatchDelegationNotice) -> String {
    let n = notice
        .goals
        .len()
        .max(
            notice
                .results
                .iter()
                .map(|result| result.resolved_task_index() + 1)
                .max()
                .unwrap_or(0),
        )
        .max(notice.results.len());
    let mut lines = vec![
        format!("[ASYNC DELEGATION BATCH COMPLETE - {}]", notice.delegation_id),
        "A background fan-out unit you dispatched earlier has finished; its consolidated results are below. \
Any other units from the same delegate_task call report separately as they finish."
            .to_owned(),
    ];
    if notice.results.is_empty() {
        if let Some(error) = notice
            .error
            .as_deref()
            .filter(|error| !error.trim().is_empty())
        {
            lines.push("--- ERROR ---".to_owned());
            lines.push(format!("The batch did not complete successfully: {error}"));
        }
        return lines.join("\n");
    }
    // The fail-fast trigger explains the per-task wall before it: which
    // task's failure cancelled the queued tasks and asked running ones to
    // stop, while finished results below are kept.
    lines.extend(fail_fast_lines(notice.fail_fast.as_ref()));
    let mut results: Vec<&TaskOutcomeEntry> = notice.results.iter().collect();
    results.sort_by_key(|result| result.resolved_task_index());
    for result in results {
        lines.push(String::new());
        lines.push(batch_task_header(result, &notice.goals, n));
        lines.extend(batch_task_body(result));
        if let Some(by) = result.cancel_requested_by {
            lines.push(format!(
                "It was asked to stop because task {} failed and the call set fail_fast.",
                by + 1
            ));
        }
    }
    lines.join("\n")
}

fn batch_task_header(result: &TaskOutcomeEntry, goals: &[String], n: usize) -> String {
    let index = result.resolved_task_index();
    let goal = goals
        .get(index)
        .map(String::as_str)
        .or(result.goal.as_deref())
        .unwrap_or_default();
    let icon = if result.is_done() { "✓" } else { "✗" };
    let mut header = format!("--- {icon} TASK {}/{n}", index + 1);
    if !goal.trim().is_empty() {
        let _ = write!(header, ": {goal}");
    }
    let _ = write!(header, "  (status={}", result.status_text());
    if let Some(key) = result.key.as_deref().filter(|key| !key.trim().is_empty()) {
        let _ = write!(header, ", key={key}");
    }
    if let Some(calls) = result.api_calls {
        let _ = write!(header, ", api_calls={calls}");
    }
    if let Some(seconds) = result.duration_seconds {
        let _ = write!(header, ", {seconds}s");
    }
    header.push_str(") ---");
    header
}

fn batch_task_body(result: &TaskOutcomeEntry) -> Vec<String> {
    let status = result.status_text();
    let summary = result.summary.as_deref().map_or_default(str::trim);
    let error = result.cleaned_error(MAX_FAILURE_ERROR_CHARS);
    if result.is_done() && !summary.is_empty() {
        return vec![summary.to_owned()];
    }
    let mut lines = Vec::new();
    if !summary.is_empty() {
        if !error.is_empty() {
            lines.push(format!("({status}: {error})"));
        }
        lines.push("Partial output:".to_owned());
        lines.push(summary.to_owned());
        return lines;
    }
    if error.is_empty() {
        lines.push(format!("(no summary - status={status})"));
    } else {
        lines.push(format!("(no summary - status={status}: {error})"));
    }
    lines
}

/// One CLI completion line for a finished child.
///
/// A failed or never-started child says why on the same line - a bare `x`
/// reads as silently dropped - and the slot keeps the task's call-wide index,
/// the one a seeded interactive dispatch preserved.
pub(crate) fn child_completion_line(
    entry: &TaskOutcomeEntry,
    label: &str,
    n_tasks: usize,
    batch_tag: Option<&str>,
) -> String {
    let index = entry.resolved_task_index() + 1;
    let n = if n_tasks == 0 { index } else { n_tasks };
    let slot = match batch_tag.filter(|tag| !tag.trim().is_empty()) {
        Some(tag) => format!("{tag} · {index}/{n}"),
        None => format!("{index}/{n}"),
    };
    let icon = if entry.is_done() { "✓" } else { "✗" };
    let duration = entry.duration_seconds.unwrap_or(0);
    let mut line = format!("{icon} [{slot}] {label}  ({duration}s)");
    let reason = completion_reason(entry);
    if !reason.is_empty() {
        let _ = write!(line, " - {reason}");
    }
    line
}

fn completion_reason(entry: &TaskOutcomeEntry) -> String {
    if let Some(reason) = entry.never_started_reason() {
        return reason;
    }
    if entry.is_failure() {
        return entry.cleaned_error(MAX_NEVER_STARTED_CHARS);
    }
    String::new()
}

/// One `/agents` line for a recently failed durable delegation task.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub(crate) fn failed_delegation_line(failed: &FailedDelegation, n_tasks: usize) -> String {
    let entry = TaskOutcomeEntry {
        task_index: Some(failed.task_index),
        status: Some(failed.status.clone()),
        error: failed.error.clone(),
        duration_seconds: failed.completed_at.map(|completed| {
            let elapsed = completed - failed.dispatched_at;
            if elapsed.is_finite() {
                elapsed.max(0.0) as u64
            } else {
                0
            }
        }),
        not_started: failed.status.eq_ignore_ascii_case("never_started")
            || failed.status.eq_ignore_ascii_case("refused"),
        ..TaskOutcomeEntry::default()
    };
    child_completion_line(
        &entry,
        &failed.goal,
        n_tasks.max(failed.task_index + 1),
        Some(&failed.delegation_id),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(status: &str, task_index: usize) -> TaskOutcomeEntry {
        TaskOutcomeEntry {
            task_index: Some(task_index),
            status: Some(status.to_owned()),
            ..TaskOutcomeEntry::default()
        }
    }

    #[test]
    fn a_single_task_failure_notice_names_its_key() {
        let result = TaskOutcomeEntry {
            task_index: Some(1),
            key: Some("beta".to_owned()),
            status: Some("error".to_owned()),
            error: Some("the model refused".to_owned()),
            duration_seconds: Some(12),
            ..TaskOutcomeEntry::default()
        };
        let notice = format_task_failure_notice(
            "deleg-7",
            &result,
            &["first goal".to_owned(), "second goal".to_owned()],
            2,
        );
        assert!(
            notice.starts_with("[ASYNC DELEGATION TASK FAILED - deleg-7, task 2/2]"),
            "{notice}"
        );
        assert!(notice.contains("Task: second goal"), "{notice}");
        assert!(notice.contains("Key: beta"), "{notice}");
        assert!(notice.contains("Status: error   Duration: 12s"), "{notice}");
        assert!(notice.contains("Error: the model refused"), "{notice}");
    }

    #[test]
    fn a_single_task_failure_notice_omits_an_absent_key() {
        let notice =
            format_task_failure_notice("deleg-8", &entry("failed", 0), &["goal".to_owned()], 1);
        assert!(!notice.contains("Key:"), "{notice}");
    }

    #[test]
    fn fail_fast_lines_name_the_triggering_task_key_and_status() {
        let trigger = FailFastTrigger {
            trigger_task_index: 2,
            trigger_key: Some("gamma".to_owned()),
            trigger_status: Some("error".to_owned()),
        };
        let lines = fail_fast_lines(Some(&trigger));
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0], "");
        assert!(
            lines[1].starts_with(
                "fail_fast: task 3 (key=gamma) failed (status=error), so this group's queued tasks"
            ),
            "{}",
            lines[1]
        );
        assert!(
            lines[1].ends_with("Finished results below are kept."),
            "{}",
            lines[1]
        );

        let bare = FailFastTrigger {
            trigger_task_index: 0,
            ..FailFastTrigger::default()
        };
        let lines = fail_fast_lines(Some(&bare));
        assert!(
            lines[1].contains("fail_fast: task 1 failed (status=?)"),
            "{}",
            lines[1]
        );
        assert_eq!(fail_fast_lines(None), Vec::<String>::new());
    }

    #[test]
    fn a_batch_header_carries_key_api_calls_and_duration() {
        let notice = BatchDelegationNotice {
            delegation_id: "deleg-9".to_owned(),
            goals: vec!["alpha goal".to_owned(), "beta goal".to_owned()],
            results: vec![
                TaskOutcomeEntry {
                    task_index: Some(1),
                    key: Some("beta".to_owned()),
                    status: Some("error".to_owned()),
                    error: Some("boom".to_owned()),
                    api_calls: Some(4),
                    duration_seconds: Some(7),
                    cancel_requested_by: Some(0),
                    ..TaskOutcomeEntry::default()
                },
                entry("completed", 0),
            ],
            fail_fast: Some(FailFastTrigger {
                trigger_task_index: 0,
                trigger_status: Some("error".to_owned()),
                ..FailFastTrigger::default()
            }),
            error: None,
        };
        let rendered = format_batch_delegation(&notice);
        assert!(
            rendered.contains("[ASYNC DELEGATION BATCH COMPLETE - deleg-9]"),
            "{rendered}"
        );
        assert!(
            rendered
                .contains("fail_fast: task 1 failed (status=error), so this group's queued tasks"),
            "{rendered}"
        );
        assert!(
            rendered
                .contains("✗ TASK 2/2: beta goal  (status=error, key=beta, api_calls=4, 7s) ---"),
            "{rendered}"
        );
        assert!(
            rendered
                .contains("It was asked to stop because task 1 failed and the call set fail_fast."),
            "{rendered}"
        );
        assert!(
            rendered.contains("✓ TASK 1/2: alpha goal  (status=completed) ---"),
            "{rendered}"
        );
    }

    #[test]
    fn a_batch_without_results_reports_its_unit_error() {
        let notice = BatchDelegationNotice {
            delegation_id: "deleg-10".to_owned(),
            error: Some("no worker could start".to_owned()),
            ..BatchDelegationNotice::default()
        };
        let rendered = format_batch_delegation(&notice);
        assert!(rendered.contains("--- ERROR ---"), "{rendered}");
        assert!(
            rendered.contains("The batch did not complete successfully: no worker could start"),
            "{rendered}"
        );
    }

    #[test]
    fn a_never_started_task_says_why_on_its_cli_completion_line() {
        let never_started = TaskOutcomeEntry {
            task_index: Some(4),
            status: Some("cancelled".to_owned()),
            error: Some("task 1 failed and the call set fail_fast".to_owned()),
            not_started: true,
            duration_seconds: Some(0),
            ..TaskOutcomeEntry::default()
        };
        let line = child_completion_line(&never_started, "run the audits", 5, Some("set 1"));
        assert_eq!(
            line,
            "✗ [set 1 · 5/5] run the audits  (0s) - task 1 failed and the call set fail_fast"
        );
    }

    #[test]
    fn a_failed_child_carries_its_error_and_a_done_child_stays_quiet() {
        let failed = TaskOutcomeEntry {
            task_index: Some(0),
            status: Some("error".to_owned()),
            error: Some("provider unreachable".to_owned()),
            duration_seconds: Some(3),
            ..TaskOutcomeEntry::default()
        };
        let line = child_completion_line(&failed, "first task", 3, None);
        assert_eq!(line, "✗ [1/3] first task  (3s) - provider unreachable");

        let done = TaskOutcomeEntry {
            task_index: Some(1),
            status: Some("completed".to_owned()),
            duration_seconds: Some(9),
            ..TaskOutcomeEntry::default()
        };
        assert_eq!(
            child_completion_line(&done, "second task", 3, None),
            "✓ [2/3] second task  (9s)"
        );
    }

    #[test]
    fn a_seeded_interactive_dispatch_keeps_its_async_task_index() {
        let seeded = TaskOutcomeEntry {
            task_index: Some(2),
            status: Some("completed".to_owned()),
            duration_seconds: Some(4),
            ..TaskOutcomeEntry::default()
        };
        let line = child_completion_line(&seeded, "kept index", 4, None);
        assert!(line.starts_with("✓ [3/4] kept index"), "{line}");
    }

    #[test]
    fn a_failed_delegation_line_numbers_by_its_durable_task_index() {
        let failed = FailedDelegation {
            delegation_id: "deleg-11".to_owned(),
            task_index: 2,
            status: "error".to_owned(),
            goal: "third goal".to_owned(),
            error: Some("late worker exit".to_owned()),
            dispatched_at: 100.0,
            completed_at: Some(112.0),
        };
        let line = failed_delegation_line(&failed, 4);
        assert!(
            line.starts_with("✗ [deleg-11 · 3/4] third goal  (12s) - late worker exit"),
            "{line}"
        );
    }
}
