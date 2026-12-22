//! Check receipts: what a subagent actually ran and how it ended, read from its
//! tool results rather than from its summary.
//!
//! A parent that only receives prose ("all tests pass") must either trust it or
//! run the suite again. The child transcript already holds the facts (each
//! terminal call's command and exit status, each edit's paths), so the result
//! carries them and the parent can rely on a check that passed on the code as
//! the child left it.
//!
//! One rule decides [`CheckReceiptStatus::Passed`]: exit 0 counts only for a
//! command made of checks (optionally after `cd` steps) joined by nothing but
//! `&&`. `pytest | tail`, `pytest || true`, `pytest a; pytest b` and every other
//! shell shape can exit 0 whatever the suite did, so those runs are reported as
//! [`CheckReceiptStatus::Unverified`], never as passed. A non-zero exit is a
//! failure in every shape. Whatever cannot be read or proven is reported as
//! unverified, and a check that no longer describes the returned tree is
//! reported as stale.

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};

use hermes_core::{Message, Role};
use hermes_security::Redactor;
use serde_json::Value;

/// Maximum number of check receipts kept for one subagent result.
pub const MAX_CHECK_RECEIPTS: usize = 6;

/// Maximum number of changed files listed for one subagent result.
pub const MAX_CHECK_RECEIPT_FILES: usize = 12;

/// Maximum number of characters kept for one receipt path or working directory.
pub const MAX_CHECK_RECEIPT_PATH_CHARS: usize = 200;

/// Maximum number of characters kept for one receipt command.
const MAX_CHECK_RECEIPT_COMMAND_CHARS: usize = 180;

/// Maximum number of characters kept for one receipt verdict line.
const MAX_CHECK_RECEIPT_VERDICT_CHARS: usize = 140;

/// Notice prefixed to the receipt block so a parent reads it correctly.
pub const CHECK_RECEIPT_NOTE: &str = concat!(
    "Recorded by Hermes from the subagent's own tool results (not from its summary). ",
    "A check marked passed and current already ran on the files as the subagent left them: ",
    "rely on it instead of running it again. Run a check yourself only when it is missing, ",
    "failed, unverified or stale, or after you or another subagent change files."
);

/// Tools that edit files directly and report the paths they touched.
const EDIT_TOOLS: &[&str] = &["patch", "patch_file", "write_file"];

/// Tools that can write files through calls this transcript never shows.
const OPAQUE_TOOLS: &[&str] = &["execute_code", "delegate_task"];

/// Test, lint, type-check and build runners whose exit status is a verdict.
const RUNNERS: &[&str] = &[
    "pytest", "py.test", "tox", "nox", "vitest", "jest", "mocha", "mypy", "pyright", "eslint",
    "ctest", "tsc",
];

/// Flags that ask a runner for information only, never for a verdict.
const INFO_ONLY_FLAGS: &[&str] = &[
    "--version",
    "--help",
    "-h",
    "--collect-only",
    "--co",
    "--list",
    "--fixtures",
    "--markers",
    "--setup-only",
    "--setup-plan",
    "--listTests",
    "--print-config",
    "--showConfig",
    "--notest",
    "--no-run",
    "-l",
];

/// Exit 0 with one of these says nothing about the tree: the runner was told to
/// ignore failures, skip work, or rewrite files.
const UNPROVING_FLAGS: &[&str] = &[
    "--exit-zero",
    "-i",
    "--ignore-errors",
    "--if-present",
    "--fix",
    "--unsafe-fixes",
    "--passWithNoTests",
    "--suppress-no-test-exit-code",
    "--watch",
    "--install-types",
];

/// Flags that let a check-shaped command rewrite the tree instead of only
/// judging it. A terminal call carrying one of these is an edit, not a check
/// whose earlier receipts still describe the returned files.
const MUTATING_FLAGS: &[&str] = &[
    "-i",
    "--fix",
    "--fix-only",
    "--unsafe-fixes",
    "--install-types",
    "--write",
    "--write-changes",
    "-w",
];

/// Downloader/launcher prefixes that still run the command that follows.
const LAUNCHERS: &[&str] = &["npx", "uvx", "bunx"];

/// Package managers whose `exec` still runs the command that follows.
const PACKAGE_MANAGERS: &[&str] = &["npm", "pnpm", "yarn", "bun"];

/// Shells that run a script named as their first argument.
const SHELLS: &[&str] = &["bash", "sh", "zsh"];

/// `uv run` options that do not consume the command that follows.
const UV_RUN_FLAGS: &[&str] = &[
    "--frozen",
    "--locked",
    "--no-sync",
    "--no-project",
    "--isolated",
    "--offline",
    "--active",
    "-q",
    "--quiet",
    "--all-extras",
    "--dev",
    "--no-dev",
    "--",
];

/// Stubs the compressor writes in place of a tool payload it removed.
const COMPACTED_PREFIXES: &[&str] = &[
    "[tool result pruned:",
    "[Old tool output cleared",
    "[old tool output cleared",
    "Tool execution was interrupted before completing.",
];

/// How one check ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckReceiptStatus {
    /// The shell proves the check's own exit status was 0.
    Passed,
    /// The check's own exit status was non-zero.
    Failed,
    /// The transcript cannot prove either outcome.
    Unverified,
}

impl CheckReceiptStatus {
    /// Short label used in rendered receipt lines.
    fn label(self) -> &'static str {
        match self {
            Self::Passed => "passed",
            Self::Failed => "FAILED",
            Self::Unverified => "UNVERIFIED (its own exit status was not captured)",
        }
    }
}

/// One check a subagent ran, as its transcript recorded it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckReceipt {
    /// Command as run, without leading `cd`/assignment setup steps.
    pub command: String,
    /// Working directory the command ran in, when the transcript names one.
    pub cwd: Option<String>,
    /// Exit code when the transcript carries one.
    pub exit_code: Option<i64>,
    /// Verdict proved by the shell shape and the recorded exit status.
    pub status: CheckReceiptStatus,
    /// Last verdict-looking output line, redacted and bounded.
    pub verdict: String,
    /// Whether the check ran after the child's last edit and within this run.
    pub current: bool,
}

/// Checks and files a subagent reported, extracted from its tool results.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SubagentChecksSummary {
    /// Check receipts, newest first-kept order of first arrival.
    pub runs: Vec<CheckReceipt>,
    /// Files the child changed, relative to [`Self::root`] when it is set.
    pub files_changed: Vec<String>,
    /// Common root of the changed files, when every path was absolute.
    pub root: Option<String>,
    /// Total number of changed files when the list is truncated.
    pub files_changed_total: Option<usize>,
    /// Whether sibling subagents shared this child's workspace.
    pub sibling_edits: bool,
}

impl SubagentChecksSummary {
    /// Render the notice lines for one child's receipts.
    ///
    /// The first line carries [`CHECK_RECEIPT_NOTE`]; each following line names
    /// one check with its verdict, exit status, command, working directory and
    /// verdict line.
    #[must_use]
    pub fn render_lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        if !self.runs.is_empty() {
            lines.push(format!("Checks it ran — {CHECK_RECEIPT_NOTE}"));
            for run in &self.runs {
                let reason = if self.sibling_edits {
                    "other subagents worked in the same workspace"
                } else {
                    "files changed after it"
                };
                let state = if run.current {
                    format!("{}, current", run.status.label())
                } else {
                    format!("{}, STALE ({reason})", run.status.label())
                };
                let location = run
                    .cwd
                    .as_deref()
                    .map_or_else(String::new, |cwd| format!(" (in {cwd})"));
                let exit = run
                    .exit_code
                    .map_or_else(|| "unknown".to_owned(), |code| code.to_string());
                let mut line = format!("  [{state}] exit {exit}: `{}`{location}", run.command);
                if !run.verdict.is_empty() {
                    line.push_str(" -> ");
                    line.push_str(&run.verdict);
                }
                lines.push(line);
            }
        }
        if !self.files_changed.is_empty() {
            let total = self.files_changed_total.unwrap_or(self.files_changed.len());
            let location = self
                .root
                .as_deref()
                .map_or_else(String::new, |root| format!(" under {root}"));
            let mut line = format!(
                "Files it changed ({total}){location}: {}",
                self.files_changed.join(", ")
            );
            if total > self.files_changed.len() {
                line.push_str(" …");
            }
            lines.push(line);
        }
        lines
    }
}

/// One tool call declared by an assistant turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckTranscriptCall {
    /// Durable call identity carried by both the call and its result, when the
    /// transcript has one.
    pub uid: Option<String>,
    /// Provider-assigned call identifier.
    pub id: String,
    /// Registered tool name.
    pub name: String,
    /// Structured call arguments.
    pub arguments: Value,
}

impl CheckTranscriptCall {
    /// Build a call that pairs only by provider id.
    #[must_use]
    pub fn new(id: impl Into<String>, name: impl Into<String>, arguments: Value) -> Self {
        Self {
            uid: None,
            id: id.into(),
            name: name.into(),
            arguments,
        }
    }
}

/// One transcript row reduced to what receipt extraction reads.
///
/// Row positions are transcript positions: [`build_receipts`] reports each run
/// at the index of the row that answered it, so a caller's `since` index keeps
/// its meaning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckTranscriptRow {
    /// An assistant turn and the tool calls it declared.
    ///
    /// A turn with no calls still closes every call left unanswered, so a later
    /// result can never answer an earlier turn's call through a reused id.
    Assistant {
        /// Declared calls, in declaration order.
        calls: Vec<CheckTranscriptCall>,
    },
    /// A tool result row answering one declared call.
    Tool {
        /// Durable call identity this result answers, when the transcript has one.
        uid: Option<String>,
        /// Provider-assigned identifier this result answers.
        call_id: Option<String>,
        /// Persisted tool payload.
        content: String,
    },
    /// Any other row; it neither declares nor answers a call.
    Ignored,
}

impl CheckTranscriptRow {
    /// Reduce a persisted transcript message to a receipt row.
    ///
    /// `Message` rows carry no durable per-call identity in this port, so their
    /// calls pair by provider id; a caller holding durable call uids (for
    /// example a replayed `action='continue'` history) builds rows directly.
    #[must_use]
    pub fn from_message(message: &Message) -> Self {
        match message.role {
            Role::Assistant => Self::Assistant {
                calls: message
                    .tool_calls
                    .iter()
                    .map(|call| CheckTranscriptCall {
                        uid: None,
                        id: call.id.clone(),
                        name: call.name.clone(),
                        arguments: call.arguments.clone(),
                    })
                    .collect(),
            },
            Role::Tool => Self::Tool {
                uid: None,
                call_id: message.tool_call_id.clone(),
                content: message.content.clone(),
            },
            Role::System | Role::User => Self::Ignored,
        }
    }
}

/// One subagent of a batch, reduced to what the shared-workspace rule needs.
#[derive(Debug)]
pub struct SharedWorkspaceEntry<'a> {
    /// Whether this subagent ran in its own isolated worktree.
    pub own_worktree: bool,
    /// The subagent's receipts, when it reported any.
    pub checks: Option<&'a mut SubagentChecksSummary>,
}

/// Build receipts from a persisted transcript.
///
/// `since` is the transcript index where this run's own messages start: a check
/// replayed from an earlier `action='continue'` run judged files the parent or
/// a sibling may have changed in between.
#[must_use]
pub fn build_receipts_from_messages(
    messages: &[Message],
    since: usize,
) -> Option<SubagentChecksSummary> {
    let rows: Vec<CheckTranscriptRow> = messages
        .iter()
        .map(CheckTranscriptRow::from_message)
        .collect();
    build_receipts(&rows, since)
}

/// Check runs and changed files found in a paired transcript.
struct CollectedRuns {
    /// Runs keyed by working directory and command, in arrival order.
    runs: Vec<(String, usize, CheckReceipt)>,
    /// Changed files, in first-seen order.
    files: Vec<String>,
    /// Transcript index of the last call that may have changed files.
    last_edit: Option<usize>,
}

/// Walk a paired transcript and collect each check run and changed file.
///
/// A repeated command keeps only its latest run so the parent sees the newest
/// verdict. `execute_code`/`delegate_task` count as edits because what they
/// wrote never appears in this transcript, and terminal formatters, fixers,
/// redirections or unrecognized shell commands count because they may write.
fn collect_runs(records: &[PairedRecord]) -> CollectedRuns {
    let mut runs: Vec<(String, usize, CheckReceipt)> = Vec::new();
    let mut files: Vec<String> = Vec::new();
    let mut last_edit: Option<usize> = None;
    for record in records {
        let name = record.name.as_str();
        if OPAQUE_TOOLS.contains(&name) {
            last_edit = Some(record.at);
        } else if EDIT_TOOLS.contains(&name) {
            let (changed, paths) = edited(record);
            if changed {
                last_edit = Some(record.at);
            }
            for path in paths {
                if !files.contains(&path) {
                    files.push(path);
                }
            }
        } else if name == "terminal" {
            let raw = record
                .arguments
                .get("command")
                .and_then(Value::as_str)
                .unwrap_or_default();
            // A formatter, fixer or unrecognized shell command may have written
            // files, so an earlier check can no longer describe the returned
            // tree. Read-only checks and inspections (`git status`, `ls`) do not
            // advance the edit point.
            if terminal_may_edit(raw) {
                last_edit = Some(record.at);
            }
            if !record.result.is_unanswered() {
                let view = match &record.result {
                    ToolOutcome::Read(view) => Some(view),
                    ToolOutcome::Unanswered | ToolOutcome::Unreadable => None,
                };
                if is_foreground_run(&record.arguments)
                    && let Some(row) = run_row(raw, &record.arguments, view)
                {
                    let key = format!(
                        "{}\u{0}{}",
                        workdir(&record.arguments).unwrap_or_default(),
                        collapse_whitespace(raw)
                    );
                    // Keep the latest run of a repeated command, in arrival order.
                    if let Some(position) =
                        runs.iter().position(|(existing, _, _)| existing == &key)
                    {
                        runs.remove(position);
                    }
                    runs.push((key, record.at, row));
                }
            }
        }
    }
    CollectedRuns {
        runs,
        files,
        last_edit,
    }
}

/// Build the receipts for one child transcript.
///
/// Returns `None` when the child ran no check and changed no file. A run is
/// `current` when no edit came after it and it belongs to this run: the tree it
/// judged is the tree the child returned. `execute_code` and `delegate_task`
/// count as edits too, since what they wrote is not in this transcript.
/// Background and still-running commands have no exit code and are left out
/// rather than guessed. A result that can no longer be read counts against
/// trust: an unreadable or unanswered edit makes earlier runs stale, and an
/// unreadable check replaces that command's earlier verdict with unverified.
#[must_use]
pub fn build_receipts(rows: &[CheckTranscriptRow], since: usize) -> Option<SubagentChecksSummary> {
    let records = pair_tool_calls(rows);
    let CollectedRuns {
        runs,
        files,
        last_edit,
    } = collect_runs(&records);
    if runs.is_empty() && files.is_empty() {
        return None;
    }
    let every: Vec<CheckReceipt> = runs
        .into_iter()
        .map(|(_, at, mut row)| {
            row.current = last_edit.is_none_or(|edit| at > edit) && at >= since;
            row
        })
        .collect();
    // Runs from before the last edit judged a tree that no longer exists: only
    // the newest one is kept, and only when nothing ran afterwards, so the
    // parent sees that the final tree is unchecked.
    let mut kept: Vec<CheckReceipt> = every.iter().filter(|row| row.current).cloned().collect();
    if kept.len() > MAX_CHECK_RECEIPTS {
        kept = kept.split_off(kept.len() - MAX_CHECK_RECEIPTS);
    }
    if kept.is_empty() {
        kept = every.last().cloned().into_iter().collect();
    }

    let total = files.len();
    let mut listed: Vec<String> = files
        .iter()
        .take(MAX_CHECK_RECEIPT_FILES)
        .map(|path| path_tail(path, MAX_CHECK_RECEIPT_PATH_CHARS))
        .collect();
    let mut root = None;
    if total > 1
        && files.iter().all(|path| Path::new(path).is_absolute())
        && let Some(common) = common_root(&files)
    {
        let text = common.to_string_lossy().to_string();
        if !text.is_empty() && text != "/" {
            listed = files
                .iter()
                .take(MAX_CHECK_RECEIPT_FILES)
                .map(|path| {
                    let relative = Path::new(path)
                        .strip_prefix(&common)
                        .map_or_else(|_| path.clone(), |rest| rest.to_string_lossy().to_string());
                    path_tail(&relative, MAX_CHECK_RECEIPT_PATH_CHARS)
                })
                .collect();
            root = Some(path_tail(&text, MAX_CHECK_RECEIPT_PATH_CHARS));
        }
    }

    Some(SubagentChecksSummary {
        runs: kept,
        files_changed: listed,
        root,
        files_changed_total: (total > MAX_CHECK_RECEIPT_FILES).then_some(total),
        sibling_edits: false,
    })
}

/// Drop `current` from every check that shares a workspace with a sibling.
///
/// Subagents reported together share the parent's workspace unless each got its
/// own worktree. With two or more in one workspace, no check is known to have
/// judged the files as all of them left them, so none stays current.
/// Deliberately not "did a sibling edit?": a transcript cannot answer that
/// (compaction, `execute_code`, a child that timed out), so this rule needs no
/// detection at all.
pub fn mark_shared_workspace(entries: &mut [SharedWorkspaceEntry<'_>]) {
    let shared = entries.iter().filter(|entry| !entry.own_worktree).count();
    if shared < 2 {
        return;
    }
    for entry in entries.iter_mut().filter(|entry| !entry.own_worktree) {
        if let Some(checks) = entry.checks.as_mut() {
            checks.sibling_edits = true;
            for run in &mut checks.runs {
                run.current = false;
            }
        }
    }
}

/// What one tool result said, as far as receipts read it.
///
/// Each flag is an independent fact the receipt rules consult, so they stay
/// separate fields rather than collapsing into one enum.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq)]
struct ResultView {
    /// Exit code when the payload carries one.
    exit_code: Option<i64>,
    /// Whether the payload was a structured object, so a missing exit code is
    /// an explicit "not captured" instead of a text rendering without a marker.
    structured: bool,
    /// Tool output used for the verdict line.
    output: String,
    /// Whether the tool itself reported a failure.
    failed: bool,
    /// Whether the run hit its deadline.
    timed_out: bool,
    /// Whether the tool reported that nothing changed.
    no_change: bool,
    /// Paths the tool reported as modified.
    files_modified: Vec<String>,
}

/// How a tool call was answered by the transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ToolOutcome {
    /// No result row answered this call.
    Unanswered,
    /// A result row exists but its payload was removed.
    Unreadable,
    /// A result row exists and its payload was read.
    Read(ResultView),
}

impl ToolOutcome {
    /// Whether the call is still waiting for a result.
    fn is_unanswered(&self) -> bool {
        matches!(self, Self::Unanswered)
    }
}

/// One tool call paired with the result that answered it.
#[derive(Debug, Clone)]
struct PairedRecord {
    /// Transcript index of the answering row (or the declaring turn).
    at: usize,
    name: String,
    arguments: Value,
    result: ToolOutcome,
}

/// Which identity a waiting call is queued under.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PairKey {
    /// Durable call identity carried by the call and its result.
    DurableUid,
    /// Provider-assigned call identifier.
    ProviderId,
}

/// Pair every tool call with its result, in the order the results arrived.
///
/// Calls wait in order under their durable uid and under their provider id (an
/// id repeated inside one response shares both, and its results arrive in call
/// order). A result row answers the oldest open call under its uid; a row whose
/// uid this transcript has never seen, or that has no uid, falls back to the
/// provider id. A row whose uid is known but has no open call left is a replay
/// and answers nothing. A call whose durable uid the transcript has already
/// seen is itself a replay of a closed call, so it never joins the waiting set
/// under either identity. Results follow their own assistant row, so a new
/// assistant row closes every call still open: a call left without a result can
/// never take a later turn's result for a reused id.
fn pair_tool_calls(rows: &[CheckTranscriptRow]) -> Vec<PairedRecord> {
    let mut waiting: HashMap<(PairKey, String), VecDeque<usize>> = HashMap::new();
    let mut seen_uids: HashSet<String> = HashSet::new();
    let mut records: Vec<PairedRecord> = Vec::new();
    for (index, row) in rows.iter().enumerate() {
        match row {
            CheckTranscriptRow::Assistant { calls } => {
                waiting.clear();
                for call in calls {
                    let uid = non_empty(call.uid.as_deref());
                    let replayed_uid = uid.is_some_and(|uid| !seen_uids.insert(uid.to_owned()));
                    records.push(PairedRecord {
                        at: index,
                        name: call.name.clone(),
                        arguments: call.arguments.clone(),
                        result: ToolOutcome::Unanswered,
                    });
                    let record_index = records.len().saturating_sub(1);
                    if let Some(uid) = uid
                        && !replayed_uid
                    {
                        waiting
                            .entry((PairKey::DurableUid, uid.to_owned()))
                            .or_default()
                            .push_back(record_index);
                    }
                    if !call.id.is_empty() && !replayed_uid {
                        waiting
                            .entry((PairKey::ProviderId, call.id.clone()))
                            .or_default()
                            .push_back(record_index);
                    }
                }
            }
            CheckTranscriptRow::Tool {
                uid,
                call_id,
                content,
            } => {
                let selected = match non_empty(uid.as_deref()) {
                    Some(uid) if seen_uids.contains(uid) => {
                        oldest_open(&mut waiting, &records, PairKey::DurableUid, uid)
                    }
                    _ => match non_empty(call_id.as_deref()) {
                        Some(call_id) => {
                            oldest_open(&mut waiting, &records, PairKey::ProviderId, call_id)
                        }
                        None => None,
                    },
                };
                if let Some(record_index) = selected
                    && let Some(record) = records.get_mut(record_index)
                {
                    record.at = index;
                    record.result = classify_result(content);
                }
            }
            CheckTranscriptRow::Ignored => {}
        }
    }
    records.sort_by_key(|record| record.at);
    records
}

/// Return the oldest still-unanswered call queued under `key`.
fn oldest_open(
    waiting: &mut HashMap<(PairKey, String), VecDeque<usize>>,
    records: &[PairedRecord],
    key: PairKey,
    value: &str,
) -> Option<usize> {
    let queue = waiting.get_mut(&(key, value.to_owned()))?;
    while let Some(&front) = queue.front() {
        let open = records
            .get(front)
            .is_some_and(|record| record.result.is_unanswered());
        if open {
            return Some(front);
        }
        queue.pop_front();
    }
    None
}

/// Read a persisted tool payload into a result view, or mark it unreadable.
///
/// A payload that starts like a JSON object but cannot be read says nothing
/// about the run, so it counts against trust instead of being re-read as plain
/// text; every other payload is the rendered tool output this port persists.
fn classify_result(content: &str) -> ToolOutcome {
    if is_compacted(content) {
        return ToolOutcome::Unreadable;
    }
    if content.trim_start().starts_with('{') {
        return match leading_json_object(content) {
            Some(object) => ToolOutcome::Read(structured_view(&object)),
            None => ToolOutcome::Unreadable,
        };
    }
    ToolOutcome::Read(rendered_view(content))
}

/// Whether `content` is a compressor stub, so its payload is gone.
fn is_compacted(content: &str) -> bool {
    let trimmed = content.trim_start();
    COMPACTED_PREFIXES
        .iter()
        .any(|prefix| trimmed.starts_with(prefix))
}

/// The payload's leading JSON object, or `None` when it does not start with one.
///
/// Guard notes are appended after the JSON object and compaction replaces the
/// payload with a stub: neither may read as an empty, successful result. Only
/// the object itself is parsed, so trailing text after it is ignored.
fn leading_json_object(content: &str) -> Option<Value> {
    let trimmed = content.trim_start();
    if !trimmed.starts_with('{') {
        return None;
    }
    let end = json_object_end(trimmed)?;
    let object: Value = serde_json::from_str(trimmed.get(..end)?).ok()?;
    object.is_object().then_some(object)
}

/// Byte index just past the object that starts at the beginning of `text`.
///
/// Braces inside JSON strings do not count, so a payload keeps parsing when its
/// output quotes shell syntax.
fn json_object_end(text: &str) -> Option<usize> {
    let mut depth = 0_usize;
    let mut in_string = false;
    let mut escaped = false;
    for (index, character) in text.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == '"' {
                in_string = false;
            }
            continue;
        }
        match character {
            '"' => in_string = true,
            '{' => depth = depth.saturating_add(1),
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(index.saturating_add(1));
                }
            }
            _ => {}
        }
    }
    None
}

/// Read a structured tool payload.
fn structured_view(object: &Value) -> ResultView {
    let exit_code = object.get("exit_code").and_then(Value::as_i64);
    let output = object
        .get("output")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let error = object.get("error").is_some_and(json_truthy);
    let explicit_failure = object.get("success").and_then(Value::as_bool) == Some(false)
        || object.get("ok").and_then(Value::as_bool) == Some(false);
    let status_failure = object.get("status").is_some_and(|status| {
        status.as_str().is_none_or(|status| {
            !matches!(
                status.to_ascii_lowercase().as_str(),
                "ok" | "success" | "succeeded"
            )
        })
    });
    let timed_out = object
        .get("timed_out")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let no_change = object
        .get("no_change")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let files_modified = object
        .get("files_modified")
        .and_then(Value::as_array)
        .map_or_else(Vec::new, |items| {
            items
                .iter()
                .filter_map(|item| item.as_str().map(str::to_owned))
                .collect()
        });
    ResultView {
        exit_code,
        structured: true,
        output,
        failed: error || explicit_failure || status_failure || timed_out,
        timed_out,
        no_change,
        files_modified,
    }
}

/// Read the rendered (non-JSON) tool payload this port persists.
///
/// Failed results carry a `[tool status: …]` header, non-zero exits a trailing
/// `[exit code N]` marker, and deadlines a `[command timed out]` marker. A
/// deadline leaves the exit status unknown rather than guessed.
fn rendered_view(content: &str) -> ResultView {
    let mut body = content;
    let mut failed = false;
    let mut timed_out = false;
    for (header, is_timeout) in [
        ("[tool status: error]", false),
        ("[tool status: timeout]", true),
        ("[tool status: denied]", false),
    ] {
        if let Some(rest) = content.strip_prefix(header) {
            failed = true;
            timed_out = is_timeout;
            body = rest.trim_start_matches(['\n', '\r']);
            break;
        }
    }
    if body.contains("[command timed out]") {
        timed_out = true;
    }
    let exit_code = trailing_exit_code(body).or(if failed || timed_out { None } else { Some(0) });
    ResultView {
        exit_code,
        structured: false,
        output: body.to_owned(),
        failed,
        timed_out,
        no_change: false,
        files_modified: Vec::new(),
    }
}

/// The last `[exit code N]` trailer in `body`.
fn trailing_exit_code(body: &str) -> Option<i64> {
    body.lines().rev().find_map(|line| {
        let digits = line.trim().strip_prefix("[exit code ")?.strip_suffix(']')?;
        digits.trim().parse::<i64>().ok()
    })
}

/// Whether a JSON payload counts as a set value.
fn json_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|float| float != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// Whether `record` may have changed files, and the paths it named.
///
/// An edit with no result, or one that can no longer be read, may have landed.
fn edited(record: &PairedRecord) -> (bool, Vec<String>) {
    match &record.result {
        ToolOutcome::Unanswered | ToolOutcome::Unreadable => (true, Vec::new()),
        ToolOutcome::Read(view) => {
            if view.failed || view.no_change {
                return (false, Vec::new());
            }
            let mut paths = view.files_modified.clone();
            if paths.is_empty()
                && let Some(path) = non_empty(record.arguments.get("path").and_then(Value::as_str))
            {
                paths.push(path.to_owned());
            }
            (true, paths)
        }
    }
}

/// What one check command's own shell status proves.
#[derive(Debug, Clone, PartialEq, Eq)]
struct OwnStatus {
    /// Whether the command runs a check at all.
    is_check: bool,
    /// `Some(true)` when exit 0 provably belongs to the check, `Some(false)` on
    /// a non-zero exit, `None` when the shell hid the check's status.
    passed: Option<bool>,
    /// Directory named by the `cd` step in front of the check.
    cd_target: Option<String>,
}

impl OwnStatus {
    /// The status of a command that runs no check.
    fn not_a_check() -> Self {
        Self {
            is_check: false,
            passed: None,
            cd_target: None,
        }
    }
}

/// Decide what `exit_code` proves about the checks in `raw`.
///
/// Exit 0 proves a pass for one shape only: checks, optionally after `cd`
/// steps, joined by nothing but `&&`. Any other shell syntax (a pipe, `;`, a
/// newline, `||`, a comment, a redirect, a trap, a trailing command) can put
/// some other command's status in the exit code, so it is never read more
/// cleverly than that. A non-zero exit is a failure in every shape.
fn own_status(raw: &str, exit_code: i64) -> OwnStatus {
    let raw = raw.trim();
    let Some(segments) = split_shell_segments(raw) else {
        return OwnStatus::not_a_check();
    };
    let check_indices: Vec<usize> = segments
        .iter()
        .enumerate()
        .filter(|(_, tokens)| is_check(tokens))
        .map(|(index, _)| index)
        .collect();
    let Some(&first_check) = check_indices.first() else {
        return OwnStatus::not_a_check();
    };
    let cd_target = segments
        .get(..first_check)
        .unwrap_or(&[])
        .iter()
        .rev()
        .find_map(|tokens| {
            let target = tokens.get(1)?;
            (tokens.len() == 2 && tokens.first().is_some_and(|token| token == "cd"))
                .then(|| target.clone())
        });
    if exit_code != 0 {
        return OwnStatus {
            is_check: true,
            passed: Some(false),
            cd_target,
        };
    }
    let without_joins = raw.replace("2>&1", "").replace("&&", "");
    let plain_syntax =
        !without_joins.chars().any(is_shell_syntax_character) && !without_joins.contains("$(");
    let plain_segments = segments.iter().enumerate().all(|(index, tokens)| {
        if index < first_check {
            // `cd` may only set the directory before the first check runs. A
            // `cd` after a check is a trailing command, not a harmless prefix.
            tokens.len() == 2 && tokens.first().is_some_and(|token| token == "cd")
        } else {
            check_indices.contains(&index)
                && !tokens
                    .iter()
                    .any(|token| UNPROVING_FLAGS.contains(&token.as_str()))
        }
    });
    let passed =
        plain_syntax && !has_opts_env(raw) && !has_opts_env_tokens(&segments) && plain_segments;
    OwnStatus {
        is_check: true,
        passed: passed.then_some(true),
        cd_target,
    }
}

/// Whether `character` can join commands or comments in a shell command.
fn is_shell_syntax_character(character: char) -> bool {
    matches!(
        character,
        '\n' | '\r' | '#' | ';' | '|' | '<' | '>' | '`' | '&'
    )
}

/// Whether `text` assigns an environment variable whose name carries `OPTS`.
///
/// `PYTEST_ADDOPTS=--co` and friends change what the runner does, so an exit 0
/// next to one proves nothing.
fn has_opts_env(text: &str) -> bool {
    let bytes = text.as_bytes();
    for index in 0..bytes.len() {
        let at_boundary = index == 0 || bytes.get(index - 1).is_some_and(u8::is_ascii_whitespace);
        if !at_boundary {
            continue;
        }
        let mut cursor = index;
        let mut names_opts = false;
        while bytes.get(cursor).is_some_and(|byte| is_word_byte(*byte)) {
            if bytes.get(cursor..cursor.saturating_add(4)) == Some(b"OPTS".as_slice()) {
                names_opts = true;
            }
            cursor = cursor.saturating_add(1);
        }
        if names_opts && bytes.get(cursor) == Some(&b'=') {
            return true;
        }
    }
    false
}

/// Whether any tokenized segment carries an environment assignment whose name
/// contains `OPTS`, case-insensitively.
///
/// Shell quotes are gone by the time segments are tokenized, so this catches
/// `env 'PYTEST_ADDOPTS=--collect-only' pytest`, which the raw-text scan above
/// cannot see.
fn has_opts_env_tokens(segments: &[Vec<String>]) -> bool {
    segments.iter().flatten().any(|token| {
        token
            .split_once('=')
            .map(|(name, _)| name)
            .is_some_and(|name| name.to_ascii_uppercase().contains("OPTS"))
    })
}

/// Whether `command`'s last line is a runner's verdict line.
fn looks_like_verdict(line: &str) -> bool {
    has_count_then_word(
        line,
        &[
            "passed",
            "failed",
            "error",
            "errors",
            "skipped",
            "deselected",
        ],
        false,
    ) || (line.starts_with("OK") && word_boundary_after(line, 2))
        || ran_tests(line)
        || line.contains("FAILED")
        || line.contains("All checks passed")
        || found_errors(line)
        || line.contains("test result:")
        || has_count_then_word(line, &["problem", "problems"], false)
}

/// Whether `line` starts with `Ran <n> test(s)`.
fn ran_tests(line: &str) -> bool {
    let Some(rest) = line.strip_prefix("Ran ") else {
        return false;
    };
    let digits = rest
        .len()
        .saturating_sub(rest.trim_start_matches(|c: char| c.is_ascii_digit()).len());
    rest.get(digits..)
        .is_some_and(|tail| tail.starts_with(" test"))
        && digits > 0
}

/// Whether `line` contains `Found <n> error(s)`.
fn found_errors(line: &str) -> bool {
    let mut from = 0;
    while let Some(found) = line.get(from..).and_then(|rest| rest.find("Found ")) {
        let after = from.saturating_add(found).saturating_add("Found ".len());
        let Some(rest) = line.get(after..) else {
            break;
        };
        let digits = rest
            .len()
            .saturating_sub(rest.trim_start_matches(|c: char| c.is_ascii_digit()).len());
        if digits > 0
            && rest
                .get(digits..)
                .is_some_and(|tail| tail.starts_with(" error"))
        {
            return true;
        }
        from = after;
    }
    false
}

/// Whether a verdict line reports failures over a clean exit status.
///
/// Downgrade only: a failure line overrides exit 0, never the other way round.
fn bad_verdict(line: &str) -> bool {
    has_count_then_word(line, &["failed", "error", "errors", "failing"], true)
        || has_word(line, "FAIL")
        || has_word(line, "FAILED")
        || has_word(line, "error")
        || has_word(line, "Error")
        || has_word(line, "ERROR")
        || line.contains("would be reformatted")
        || line.contains("Traceback (most recent call last)")
}

/// The verdict-looking line of `output`, redacted and bounded.
fn verdict_line(output: &str) -> String {
    let lines: Vec<&str> = output
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    let hit = lines
        .iter()
        .rev()
        .find(|line| looks_like_verdict(line))
        .or_else(|| lines.last())
        .copied()
        .unwrap_or_default();
    let trimmed = hit.trim_matches(|character: char| character == '=' || character == ' ');
    redacted_prefix(trimmed, MAX_CHECK_RECEIPT_VERDICT_CHARS)
}

/// One terminal call as a receipt row, or `None` when it was not a check.
fn run_row(raw: &str, arguments: &Value, result: Option<&ResultView>) -> Option<CheckReceipt> {
    if let Some(view) = result
        && view.structured
        && view.exit_code.is_none()
    {
        // A structured result without an exit code is an explicit "not
        // captured" (a background start, a spilled payload): no verdict.
        return None;
    }
    let exit_code = result.and_then(|view| view.exit_code);
    let own = own_status(raw, exit_code.unwrap_or(0));
    if !own.is_check {
        return None;
    }
    // A result that can no longer be read proves nothing: its command stays in
    // the receipts as unverified rather than as a pass to rely on.
    let mut status = CheckReceiptStatus::Unverified;
    let mut verdict = "(result no longer readable)".to_owned();
    if let Some(view) = result {
        verdict = verdict_line(&view.output);
        // A tool that reported a failure never passes, whatever shell shape
        // produced it; without a recorded exit status nothing is proven.
        status = if view.failed {
            CheckReceiptStatus::Failed
        } else if exit_code.is_none() {
            CheckReceiptStatus::Unverified
        } else {
            match own.passed {
                Some(true) => CheckReceiptStatus::Passed,
                Some(false) => CheckReceiptStatus::Failed,
                None => CheckReceiptStatus::Unverified,
            }
        };
        if status != CheckReceiptStatus::Failed && bad_verdict(&verdict) {
            status = CheckReceiptStatus::Failed;
        }
    }
    let command = collapse_whitespace(raw);
    let displayed = strip_setup_prefix(&command);
    let displayed = if displayed.is_empty() {
        command
    } else {
        displayed
    };
    let cwd = workdir(arguments)
        .map(str::to_owned)
        .or(own.cd_target)
        .filter(|value| !value.is_empty())
        .map(|value| short(&value, MAX_CHECK_RECEIPT_PATH_CHARS));
    Some(CheckReceipt {
        command: short(&displayed, MAX_CHECK_RECEIPT_COMMAND_CHARS),
        cwd,
        exit_code,
        status,
        verdict,
        current: false,
    })
}

/// The working directory a terminal call named.
fn workdir(arguments: &Value) -> Option<&str> {
    arguments
        .get("workdir")
        .and_then(Value::as_str)
        .or_else(|| arguments.get("cwd").and_then(Value::as_str))
        .filter(|value| !value.is_empty())
}

/// Whether a terminal call ran in the foreground to completion.
fn is_foreground_run(arguments: &Value) -> bool {
    let action = arguments
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("run");
    action == "run" && arguments.get("background").and_then(Value::as_bool) != Some(true)
}

/// Remove leading `cd` steps and environment assignments from a command.
fn strip_setup_prefix(command: &str) -> String {
    let mut rest = command;
    loop {
        if let Some(stripped) = strip_cd_step(rest) {
            rest = stripped;
            continue;
        }
        if let Some(stripped) = strip_assignment(rest) {
            rest = stripped;
            continue;
        }
        return rest.to_owned();
    }
}

/// Strip one leading `cd <dir> &&` or `cd <dir>;` step.
fn strip_cd_step(text: &str) -> Option<&str> {
    let after = text.strip_prefix("cd")?;
    if !after.starts_with(char::is_whitespace) {
        return None;
    }
    let after_space = after.trim_start();
    let dir_end = after_space
        .find(char::is_whitespace)
        .unwrap_or(after_space.len());
    if dir_end == 0 {
        return None;
    }
    let after_dir = after_space.get(dir_end..)?.trim_start();
    if let Some(rest) = after_dir.strip_prefix("&&") {
        return Some(rest.trim_start());
    }
    after_dir.strip_prefix(';').map(str::trim_start)
}

/// Strip one leading `NAME=value ` environment assignment.
fn strip_assignment(text: &str) -> Option<&str> {
    let bytes = text.as_bytes();
    let first = *bytes.first()?;
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return None;
    }
    let mut index = 1_usize;
    while bytes
        .get(index)
        .is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
    {
        index = index.saturating_add(1);
    }
    if bytes.get(index) != Some(&b'=') {
        return None;
    }
    index = index.saturating_add(1);
    while bytes
        .get(index)
        .is_some_and(|byte| !byte.is_ascii_whitespace() && *byte != b'\'' && *byte != b'"')
    {
        index = index.saturating_add(1);
    }
    if !bytes.get(index).is_some_and(u8::is_ascii_whitespace) {
        return None;
    }
    text.get(index..).map(str::trim_start)
}

/// Join a command's whitespace runs into single spaces.
fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Redact `text`, then keep at most `limit` characters.
fn redacted_prefix(text: &str, limit: usize) -> String {
    let redacted = Redactor::redact_text(text, None);
    redacted.chars().take(limit).collect()
}

/// Redact `text`, then bound it to `limit` characters keeping both ends.
///
/// Redaction runs first: a token split in half is no longer recognisable, so
/// truncating first would leak part of every secret that straddles the cut.
fn short(text: &str, limit: usize) -> String {
    let redacted = Redactor::redact_text(text, None);
    if redacted.chars().count() <= limit {
        return redacted;
    }
    let head = limit.saturating_div(2).saturating_sub(20);
    let tail = limit.saturating_div(2).saturating_add(15);
    let start: String = redacted.chars().take(head).collect();
    let end: String = redacted
        .chars()
        .rev()
        .take(tail)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    format!("{start} … {end}")
}

/// Keep at most the last `limit` characters of a path.
fn path_tail(path: &str, limit: usize) -> String {
    let count = path.chars().count();
    if count <= limit {
        return path.to_owned();
    }
    path.chars()
        .skip(count.saturating_sub(limit))
        .collect::<String>()
}

/// The deepest directory containing every path.
fn common_root(paths: &[String]) -> Option<PathBuf> {
    let first = paths.first()?;
    let mut root = PathBuf::from(first);
    for path in paths.iter().skip(1) {
        let candidate = Path::new(path);
        let mut shared = PathBuf::new();
        for (left, right) in root.components().zip(candidate.components()) {
            if left != right {
                break;
            }
            shared.push(left.as_os_str());
        }
        root = shared;
    }
    Some(root)
}

/// `text` unless it is empty.
fn non_empty(text: Option<&str>) -> Option<&str> {
    text.filter(|value| !value.is_empty())
}

/// Whether `byte` can appear in a word.
fn is_word_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

/// Whether a word starts at `index`.
fn word_boundary_before(line: &str, index: usize) -> bool {
    if index == 0 {
        return true;
    }
    !line
        .as_bytes()
        .get(index.saturating_sub(1))
        .is_some_and(|byte| is_word_byte(*byte))
}

/// Whether a word ends at `index`.
fn word_boundary_after(line: &str, index: usize) -> bool {
    !line
        .as_bytes()
        .get(index)
        .is_some_and(|byte| is_word_byte(*byte))
}

/// Whether `line` contains `word` as a whole word.
fn has_word(line: &str, word: &str) -> bool {
    let mut from = 0;
    while let Some(found) = line.get(from..).and_then(|rest| rest.find(word)) {
        let start = from.saturating_add(found);
        let end = start.saturating_add(word.len());
        if word_boundary_before(line, start) && word_boundary_after(line, end) {
            return true;
        }
        from = start.saturating_add(1);
    }
    false
}

/// Whether `line` holds `<number> <word>` for one of `words`.
///
/// `nonzero_leading_digit` requires the count not to start with `0`, which is
/// what separates `1 failed` from `0 failed`.
fn has_count_then_word(line: &str, words: &[&str], nonzero_leading_digit: bool) -> bool {
    let bytes = line.as_bytes();
    for &word in words {
        let mut from = 0;
        while let Some(found) = line.get(from..).and_then(|rest| rest.find(word)) {
            let start = from.saturating_add(found);
            let end = start.saturating_add(word.len());
            from = start.saturating_add(1);
            if !word_boundary_after(line, end) {
                continue;
            }
            if start == 0 || bytes.get(start.saturating_sub(1)) != Some(&b' ') {
                continue;
            }
            let digits_end = start.saturating_sub(1);
            let mut cursor = digits_end;
            while cursor > 0 && bytes.get(cursor - 1).is_some_and(u8::is_ascii_digit) {
                cursor -= 1;
            }
            if cursor == digits_end {
                continue;
            }
            if nonzero_leading_digit && bytes.get(cursor) == Some(&b'0') {
                continue;
            }
            if cursor > 0
                && bytes
                    .get(cursor - 1)
                    .is_some_and(|byte| is_word_byte(*byte))
            {
                continue;
            }
            return true;
        }
    }
    false
}

/// Which command stage the name of the agent uses to decide a check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Operator {
    /// `&&`
    AndAnd,
    /// `||`
    OrOr,
    /// `|&`
    PipeAmp,
    /// One-character operator such as `;`, `|` or `&`.
    Single(char),
}

impl Operator {
    /// Number of characters the operator occupies.
    fn width(self) -> usize {
        match self {
            Self::AndAnd | Self::OrOr | Self::PipeAmp => 2,
            Self::Single(_) => 1,
        }
    }
}

/// Split a command into its top-level segments.
///
/// Returns `None` for anything unparseable (unbalanced quotes, an empty
/// segment, a trailing operator other than `;`) so a caller never matches a
/// partial parse.
fn split_shell_segments(command: &str) -> Option<Vec<Vec<String>>> {
    let chars: Vec<char> = command.chars().collect();
    let mut raw_segments: Vec<(String, Option<Operator>)> = Vec::new();
    let mut start = 0_usize;
    let mut quote: Option<char> = None;
    let mut escaped = false;
    let mut index = 0_usize;
    while index < chars.len() {
        let character = chars.get(index).copied()?;
        if escaped || (character == '\\' && quote != Some('\'')) {
            escaped = !escaped;
            index = index.saturating_add(1);
            continue;
        }
        if quote.is_some() || character == '\'' || character == '"' {
            quote = if quote == Some(character) {
                None
            } else if quote.is_some() {
                quote
            } else {
                Some(character)
            };
            index = index.saturating_add(1);
            continue;
        }
        let operator = if starts_with_at(&chars, index, "&&") {
            Some(Operator::AndAnd)
        } else if starts_with_at(&chars, index, "||") {
            Some(Operator::OrOr)
        } else if starts_with_at(&chars, index, "|&") {
            Some(Operator::PipeAmp)
        } else if character == '\n' {
            Some(Operator::Single(';'))
        } else if matches!(character, ';' | '|')
            || (character == '&'
                && (index == 0
                    || !chars
                        .get(index - 1)
                        .is_some_and(|previous| matches!(previous, '<' | '>')))
                && !starts_with_at(&chars, index, "&>"))
        {
            Some(Operator::Single(character))
        } else {
            None
        };
        let Some(operator) = operator else {
            index = index.saturating_add(1);
            continue;
        };
        let raw: String = chars
            .get(start..index)
            .unwrap_or(&[])
            .iter()
            .collect::<String>()
            .trim()
            .to_owned();
        if raw.is_empty() {
            return None;
        }
        raw_segments.push((raw, Some(operator)));
        index = index.saturating_add(if character == '\n' {
            1
        } else {
            operator.width()
        });
        start = index;
    }
    if quote.is_some() || escaped {
        return None;
    }
    let trailing: String = chars
        .get(start..)
        .unwrap_or(&[])
        .iter()
        .collect::<String>()
        .trim()
        .to_owned();
    if !trailing.is_empty() {
        raw_segments.push((trailing, None));
    } else if raw_segments
        .last()
        .is_some_and(|(_, operator)| *operator != Some(Operator::Single(';')))
    {
        return None;
    }
    let mut segments = Vec::with_capacity(raw_segments.len());
    for (raw, _) in raw_segments {
        let tokens = split_words(&raw)?;
        if tokens.is_empty() {
            return None;
        }
        segments.push(tokens);
    }
    Some(segments)
}

/// Whether `chars[index..]` starts with the ASCII `needle`.
fn starts_with_at(chars: &[char], index: usize, needle: &str) -> bool {
    needle
        .chars()
        .enumerate()
        .all(|(offset, character)| chars.get(index.saturating_add(offset)) == Some(&character))
}

/// Split one shell segment into words, or `None` when it cannot be parsed.
fn split_words(raw: &str) -> Option<Vec<String>> {
    let mut words: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut in_word = false;
    let mut quote: Option<char> = None;
    let mut chars = raw.chars();
    while let Some(character) = chars.next() {
        match quote {
            Some('\'') => {
                if character == '\'' {
                    quote = None;
                } else {
                    current.push(character);
                }
            }
            Some(_) => {
                if character == '"' {
                    quote = None;
                } else if character == '\\' {
                    match chars.next() {
                        Some(next) if matches!(next, '"' | '\\' | '$' | '`') => current.push(next),
                        Some(next) => {
                            current.push('\\');
                            current.push(next);
                        }
                        None => return None,
                    }
                } else {
                    current.push(character);
                }
            }
            None => {
                if character == '\'' || character == '"' {
                    quote = Some(character);
                    in_word = true;
                } else if character == '\\' {
                    current.push(chars.next()?);
                    in_word = true;
                } else if character.is_whitespace() {
                    if in_word {
                        words.push(std::mem::take(&mut current));
                        in_word = false;
                    }
                } else {
                    current.push(character);
                    in_word = true;
                }
            }
        }
    }
    if quote.is_some() {
        return None;
    }
    if in_word {
        words.push(current);
    }
    Some(words)
}

/// Remove harmless command prefixes: environment assignments, `command`/`time`/
/// `noglob`, so the token that decides whether a segment is a check is the one
/// that actually runs.
fn strip_command_prefix(tokens: &[String]) -> Vec<String> {
    let mut index = usize::from(tokens.first().is_some_and(|token| token == "env"));
    while tokens
        .get(index)
        .is_some_and(|token| token.contains('=') && !token.starts_with('-'))
    {
        index = index.saturating_add(1);
    }
    while tokens
        .get(index)
        .is_some_and(|token| matches!(token.as_str(), "command" | "time" | "noglob"))
    {
        index = index.saturating_add(1);
    }
    tokens.get(index..).unwrap_or(&[]).to_vec()
}

/// Whether a segment's command (not an argument to grep, pip or cat) is a test,
/// lint, type or build run.
fn is_check(tokens: &[String]) -> bool {
    let stripped = strip_command_prefix(tokens);
    let mut index = 0_usize;
    if stripped.first().is_some_and(|token| token == "uv")
        && stripped.get(1).is_some_and(|token| token == "run")
    {
        index = 2;
        while stripped
            .get(index)
            .is_some_and(|token| UV_RUN_FLAGS.contains(&token.as_str()))
        {
            index = index.saturating_add(1);
        }
        if stripped
            .get(index)
            .is_some_and(|token| token.starts_with('-'))
        {
            // An option that takes a value (`--with pytest`): what follows is
            // not known to be the command.
            return false;
        }
    }
    let mut rest: &[String] = stripped.get(index..).unwrap_or(&[]);
    while let Some(head) = rest.first() {
        if LAUNCHERS.contains(&basename(head)) {
            rest = rest.get(1..).unwrap_or(&[]);
        } else if PACKAGE_MANAGERS.contains(&head.as_str())
            && rest.get(1).is_some_and(|token| token == "exec")
        {
            rest = rest.get(2..).unwrap_or(&[]);
        } else {
            break;
        }
    }
    if rest.len() > 1
        && SHELLS.contains(&rest[0].as_str())
        && !rest.get(1).is_some_and(|token| token.starts_with('-'))
    {
        rest = rest.get(1..).unwrap_or(&[]);
    }
    let Some(head_token) = rest.first() else {
        return false;
    };
    if rest
        .iter()
        .any(|token| INFO_ONLY_FLAGS.contains(&token.as_str()))
    {
        return false;
    }
    let head = basename(head_token).to_owned();
    let tail: &[String] = rest.get(1..).unwrap_or(&[]);
    if is_python_name(&head) {
        let first = tail
            .iter()
            .position(|token| !token.starts_with('-') || token == "-m" || token == "-c")
            .unwrap_or(tail.len());
        let module: Vec<&str> = tail
            .get(first..)
            .unwrap_or(&[])
            .iter()
            .take(2)
            .map(String::as_str)
            .collect();
        return module == ["-m", "pytest"] || module == ["-m", "unittest"];
    }
    if RUNNERS.contains(&head.as_str())
        || head == "run_tests.sh"
        || head_token.ends_with("scripts/check")
    {
        return true;
    }
    if head == "ruff"
        && tail.iter().any(|token| token == "format")
        && !tail
            .iter()
            .any(|token| token == "--check" || token == "--diff")
    {
        // Rewrites files: an edit, not a verdict.
        return false;
    }
    let mut words: Vec<&str> = tail
        .iter()
        .filter(|token| !token.starts_with('-'))
        .map(String::as_str)
        .collect();
    if PACKAGE_MANAGERS.contains(&head.as_str()) && words.first() == Some(&"run") {
        words.remove(0);
    }
    let Some(&first_word) = words.first() else {
        return false;
    };
    let subcommand = first_word.split(':').next().unwrap_or(first_word);
    subcommands(&head).contains(&subcommand)
}

/// Whether a terminal command may have written files.
///
/// Read-only checks and a short allowlist of inspection commands (`git status`,
/// `git diff`, `ls`, `cat`, `pwd`, `echo`, …) leave earlier checks describing
/// the same tree. Formatters, fixers, redirections, command substitutions and
/// every unrecognized shell command count as edits because they may write.
fn terminal_may_edit(raw: &str) -> bool {
    let raw = raw.trim();
    if raw.is_empty() {
        return false;
    }
    let without_fd_dup = raw.replace("2>&1", "");
    if without_fd_dup
        .chars()
        .any(|character| matches!(character, '<' | '>'))
        || raw.contains("$(")
        || raw.contains('`')
    {
        return true;
    }
    let Some(segments) = split_shell_segments(raw) else {
        return true;
    };
    segments
        .iter()
        .any(|tokens| terminal_segment_may_edit(tokens))
}

/// Whether one terminal segment may have written files.
fn terminal_segment_may_edit(tokens: &[String]) -> bool {
    if tokens.first().is_some_and(|token| token == "cd") {
        return false;
    }
    if is_check(tokens) {
        return tokens.iter().any(|token| token_has_mutating_flag(token));
    }
    !is_read_only_inspection(tokens)
}

/// Whether `token` carries a flag that rewrites files, including inside a
/// quoted environment assignment such as `PYTEST_ADDOPTS='--co --fix'`.
fn token_has_mutating_flag(token: &str) -> bool {
    token.split_whitespace().any(|word| {
        is_mutating_flag(word)
            || word
                .split_once('=')
                .is_some_and(|(_, value)| value.split_whitespace().any(is_mutating_flag))
    })
}

/// Whether `word` is one of [`MUTATING_FLAGS`], or that flag with a value.
fn is_mutating_flag(word: &str) -> bool {
    MUTATING_FLAGS.iter().any(|flag| {
        word == *flag
            || (flag.starts_with("--")
                && word
                    .strip_prefix(*flag)
                    .is_some_and(|rest| rest.starts_with('=')))
    })
}

/// Whether a segment only reads state and cannot write a file.
///
/// Only a bare system command name qualifies. A path-spelled executable
/// (`./ls`, `./cat foo`, `/tmp/ls`, `bin/git status`, `..\cat`) may be any
/// program, so it is never reduced to its basename and always counts as an
/// edit rather than as the inspection it imitates.
fn is_read_only_inspection(tokens: &[String]) -> bool {
    let stripped = strip_command_prefix(tokens);
    let Some(head) = stripped.first().map(String::as_str) else {
        return false;
    };
    if head.contains('/') || head.contains('\\') {
        return false;
    }
    if head == "git" {
        return is_git_inspection(&stripped);
    }
    if !matches!(
        head,
        "ls" | "cat"
            | "pwd"
            | "echo"
            | "true"
            | "false"
            | ":"
            | "head"
            | "tail"
            | "wc"
            | "grep"
            | "rg"
            | "stat"
            | "file"
    ) {
        return false;
    }
    !stripped.iter().any(|token| token_has_output_flag(token))
}

/// Whether a `git` segment is a read-only inspection and not an output-writing
/// command such as `git diff --output=<path>`.
fn is_git_inspection(tokens: &[String]) -> bool {
    let mut index = 1_usize;
    while let Some(token) = tokens.get(index) {
        if matches!(
            token.as_str(),
            "-C" | "-c" | "--git-dir" | "--work-tree" | "--namespace"
        ) {
            index = index.saturating_add(2);
            continue;
        }
        if ["--git-dir=", "--work-tree=", "--namespace="]
            .iter()
            .any(|prefix| token.starts_with(*prefix))
            || matches!(token.as_str(), "--no-pager" | "--paginate" | "-P")
        {
            index = index.saturating_add(1);
            continue;
        }
        if token.starts_with('-') {
            return false;
        }
        return matches!(
            token.as_str(),
            "status" | "diff" | "show" | "log" | "rev-parse" | "ls-files" | "grep" | "blame"
        ) && !tokens.iter().any(|token| token_has_output_flag(token));
    }
    false
}

/// Whether `token` is a git option that writes output to a file.
fn token_has_output_flag(token: &str) -> bool {
    token == "-o" || token == "--output" || token.starts_with("--output=")
}

/// The subcommands of `runner` whose exit code is a verdict on the tree.
fn subcommands(runner: &str) -> &'static [&'static str] {
    match runner {
        "cargo" => &["test", "check", "clippy", "build"],
        "go" => &["test", "vet", "build"],
        "ruff" => &["check", "format"],
        "make" => &["test", "check", "lint"],
        "mvn" => &["test", "verify"],
        "gradle" | "gradlew" => &["test", "check"],
        "dotnet" => &["test", "build"],
        "playwright" => &["test"],
        "npm" | "pnpm" | "yarn" | "bun" => &["test", "lint", "typecheck", "check", "build"],
        _ => &[],
    }
}

/// The final path component of `token`.
fn basename(token: &str) -> &str {
    token.rsplit('/').next().unwrap_or(token)
}

/// Whether `head` names a Python interpreter (`python`, `python3`, `python3.12`).
fn is_python_name(head: &str) -> bool {
    head.strip_prefix("python").is_some_and(|rest| {
        rest.chars()
            .all(|character| character.is_ascii_digit() || character == '.')
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_lines)]
mod tests {
    use serde_json::json;

    use super::*;

    /// A tool payload as one fixture step.
    #[derive(Clone)]
    enum Payload {
        /// A structured result the transcript stores as JSON.
        Json(Value),
        /// A rendered payload the transcript stores verbatim.
        Text(String),
    }

    /// One tool call plus the payload its result carried.
    #[derive(Clone)]
    struct Step {
        name: &'static str,
        arguments: Value,
        payload: Payload,
    }

    /// One transcript case and the run states it must report.
    type Case = (Vec<Step>, Option<(CheckReceiptStatus, bool)>);

    fn step(name: &'static str, arguments: Value, payload: Payload) -> Step {
        Step {
            name,
            arguments,
            payload,
        }
    }

    fn json_step(name: &'static str, arguments: Value, payload: Value) -> Step {
        step(name, arguments, Payload::Json(payload))
    }

    fn text_step(name: &'static str, arguments: Value, payload: &str) -> Step {
        step(name, arguments, Payload::Text(payload.to_owned()))
    }

    fn term(command: &str, exit_code: i64, output: &str) -> Step {
        json_step(
            "terminal",
            json!({ "command": command }),
            json!({ "exit_code": exit_code, "output": output }),
        )
    }

    fn transcript(steps: Vec<Step>) -> Vec<CheckTranscriptRow> {
        let mut rows = Vec::new();
        for (index, step) in steps.into_iter().enumerate() {
            let id = format!("c{index}");
            rows.push(CheckTranscriptRow::Assistant {
                calls: vec![CheckTranscriptCall::new(
                    id.clone(),
                    step.name,
                    step.arguments,
                )],
            });
            let content = match step.payload {
                Payload::Json(value) => value.to_string(),
                Payload::Text(text) => text,
            };
            rows.push(CheckTranscriptRow::Tool {
                uid: None,
                call_id: Some(id),
                content,
            });
        }
        rows
    }

    fn green_command() -> Step {
        term(
            "cd /w/repo && python -m pytest tests/a -q",
            0,
            "....\n3 passed in 0.3s",
        )
    }

    /// Build the receipts of a transcript that starts at index 0.
    fn build(rows: &[CheckTranscriptRow]) -> Option<SubagentChecksSummary> {
        build_receipts(rows, 0)
    }

    fn green_summary() -> SubagentChecksSummary {
        build(&transcript(vec![green_command()])).unwrap()
    }

    /// The status/current pairs of every reported run.
    fn states(summary: Option<SubagentChecksSummary>) -> Vec<(CheckReceiptStatus, bool)> {
        let Some(summary) = summary else {
            return Vec::new();
        };
        summary
            .runs
            .into_iter()
            .map(|run| (run.status, run.current))
            .collect()
    }

    #[test]
    fn a_check_proven_by_its_own_exit_status_is_passed_and_current() {
        let summary = green_summary();
        assert_eq!(summary.runs.len(), 1);
        let run = &summary.runs[0];
        assert_eq!(run.command, "python -m pytest tests/a -q");
        assert_eq!(run.cwd.as_deref(), Some("/w/repo"));
        assert_eq!(run.exit_code, Some(0));
        assert_eq!(run.status, CheckReceiptStatus::Passed);
        assert_eq!(run.verdict, "3 passed in 0.3s");
        assert!(run.current);
    }

    #[test]
    fn every_other_shell_shape_on_exit_zero_is_unverified() {
        for command in [
            "cargo test || true",
            "cargo test; echo ok",
            "cargo test | cat",
            "cargo test\necho done",
            "cargo test & echo done",
            "cargo test # note",
        ] {
            let summary = build(&transcript(vec![term(
                command,
                0,
                "test result: ok. 3 passed",
            )]));
            assert_eq!(
                states(summary),
                vec![(CheckReceiptStatus::Unverified, true)],
                "{command}"
            );
        }
        // `uv run --with pytest foo` runs `foo`, not pytest: the option consumes
        // the command, so the shape never proves a pass.
        let summary = build(&transcript(vec![term(
            "uv run --with pytest foo",
            0,
            "generated 3 files",
        )]));
        assert!(
            summary.as_ref().is_none_or(|summary| summary
                .runs
                .iter()
                .all(|run| run.status != CheckReceiptStatus::Passed)),
            "an option that consumes the command never proves a pass"
        );
    }

    #[test]
    fn only_a_check_whose_own_status_the_shell_proves_is_passed_and_current() {
        let edit = json_step(
            "patch",
            json!({ "path": "/w/repo/a.py" }),
            json!({ "success": true, "files_modified": ["/w/repo/a.py"] }),
        );
        let cases: Vec<Case> = vec![
            (
                vec![term("pytest tests/a | tail -3", 0, "3 passed in 1s")],
                Some((CheckReceiptStatus::Unverified, true)),
            ),
            (
                vec![term("pytest tests/a || true", 0, "3 passed in 1s")],
                Some((CheckReceiptStatus::Unverified, true)),
            ),
            (
                vec![term("pytest tests/a; pytest tests/b", 0, "3 passed in 1s")],
                Some((CheckReceiptStatus::Unverified, true)),
            ),
            (
                vec![term("go test ./... 2>&1 | tail -5", 0, "FAIL")],
                Some((CheckReceiptStatus::Failed, true)),
            ),
            (
                vec![term(
                    "pytest tests/a && ruff check .",
                    0,
                    "All checks passed!",
                )],
                Some((CheckReceiptStatus::Passed, true)),
            ),
            // Edited after the last run: the returned files are unchecked.
            (
                vec![green_command(), edit.clone()],
                Some((CheckReceiptStatus::Passed, false)),
            ),
            (
                vec![
                    green_command(),
                    text_step(
                        "patch",
                        json!({ "path": "/w/repo/a.py" }),
                        "[Old tool output cleared to save context space]",
                    ),
                ],
                Some((CheckReceiptStatus::Passed, false)),
            ),
            (
                vec![
                    green_command(),
                    json_step(
                        "patch",
                        json!({ "path": "/w/repo/a.py" }),
                        json!({ "success": false, "error": "no match" }),
                    ),
                ],
                Some((CheckReceiptStatus::Passed, true)),
            ),
            // Guard notes ride after the JSON; a failed or no-change patch is not
            // an edit, an unanswered one may be.
            (
                vec![
                    green_command(),
                    text_step(
                        "patch",
                        json!({ "path": "/w/repo/a.py" }),
                        "{\"success\": false, \"error\": \"no match\"}\n\n[Tool loop warning: 3 failures]",
                    ),
                ],
                Some((CheckReceiptStatus::Passed, true)),
            ),
            (
                vec![
                    green_command(),
                    json_step(
                        "patch",
                        json!({ "path": "/w/repo/a.py" }),
                        json!({ "success": true, "no_change": true, "files_modified": [] }),
                    ),
                ],
                Some((CheckReceiptStatus::Passed, true)),
            ),
            (
                vec![
                    green_command(),
                    json_step(
                        "patch",
                        json!({ "path": "/w/repo/a.py" }),
                        json!({ "success": true, "files_modified": ["/w/repo/a.py"] }),
                    ),
                ],
                // A patch after the run means the returned files are unchecked.
                Some((CheckReceiptStatus::Passed, false)),
            ),
            (
                vec![
                    // A newer run whose result was compacted away replaces the
                    // older pass instead of hiding behind it.
                    term("python -m pytest tests/a -q", 0, "3 passed"),
                    text_step(
                        "terminal",
                        json!({ "command": "python -m pytest tests/a -q" }),
                        "[tool result pruned: 9412 bytes]",
                    ),
                ],
                Some((CheckReceiptStatus::Unverified, true)),
            ),
            (
                vec![term("uv run pytest -q", 0, "3 passed")],
                Some((CheckReceiptStatus::Passed, true)),
            ),
            (
                vec![term("bash scripts/run_tests.sh tests/a", 0, "3 passed")],
                Some((CheckReceiptStatus::Passed, true)),
            ),
            // What execute_code or a nested subagent wrote is not in this
            // transcript, so a check before it is stale.
            (
                vec![
                    green_command(),
                    json_step(
                        "execute_code",
                        json!({ "code": "patch('a.py', 'x', 'y')" }),
                        json!({ "status": "success" }),
                    ),
                ],
                Some((CheckReceiptStatus::Passed, false)),
            ),
            // Told to ignore failures or to rewrite files, a runner's exit 0
            // proves nothing; python must be RUNNING pytest.
            (
                vec![term("ruff check --exit-zero --quiet .", 0, "")],
                Some((CheckReceiptStatus::Unverified, true)),
            ),
            (
                // `-i` may let the runner rewrite or ignore files: earlier
                // checks are stale even though this run is itself unverified.
                vec![term("make -i test", 0, "5 passed")],
                Some((CheckReceiptStatus::Unverified, false)),
            ),
            (
                vec![term("PYTEST_ADDOPTS=--co pytest", 0, "3 tests collected")],
                Some((CheckReceiptStatus::Unverified, true)),
            ),
            (vec![term("python script.py -m pytest", 0, "ok")], None),
            (vec![term("ruff format .", 0, "3 files reformatted")], None),
            (vec![term("pytest --version", 0, "pytest 8.0")], None),
            (vec![term("pytest --collect-only -q", 0, "3 tests")], None),
            (vec![term("pip install pytest", 0, "ok")], None),
            (vec![term("grep -rn pytest pyproject.toml", 0, "ok")], None),
            (vec![term("cat scripts/run_tests.sh", 0, "ok")], None),
        ];
        for (steps, expected) in cases {
            let summary = build(&transcript(steps));
            let expected = expected.map_or_default(|state| vec![state]);
            assert_eq!(states(summary), expected, "{expected:?}");
        }
    }

    #[test]
    fn a_quoted_opts_assignment_never_proves_a_pass() {
        for command in [
            "env 'PYTEST_ADDOPTS=--collect-only' pytest",
            "env \"pytest_addopts=--collect-only\" python -m pytest",
            "env PYTEST_ADDOPTS=--collect-only pytest",
            "'PYTEST_ADDOPTS=--collect-only' pytest",
        ] {
            let summary = build(&transcript(vec![term(command, 0, "3 tests collected")]));
            assert_eq!(
                states(summary),
                vec![(CheckReceiptStatus::Unverified, true)],
                "{command}"
            );
        }
    }

    #[test]
    fn no_joiner_of_a_red_check_to_a_harmless_command_reads_as_a_pass() {
        let checks = [
            "pytest -q",
            "go test ./...",
            "npx tsc --noEmit",
            "cargo build",
            "python -m unittest",
            "npm run test:unit",
        ];
        let trailers = ["true", "echo done", "tail -3", "tee log", "echo exit: $?"];
        for check in checks {
            for trailer in trailers {
                for joiner in [";", " ; ", "\n", " | ", " || ", " |& ", " & "] {
                    for command in [
                        format!("{check}{joiner}{trailer}"),
                        format!("cd /w/repo && {check}{joiner}{trailer}"),
                    ] {
                        let summary = build(&transcript(vec![term(&command, 0, "done")]));
                        assert!(
                            summary.as_ref().is_none_or(|summary| summary
                                .runs
                                .iter()
                                .all(|run| run.status != CheckReceiptStatus::Passed)),
                            "{command}"
                        );
                    }
                }
            }
            for comment in [
                "  # don't cache\necho done  # that's it",
                " # see C:\\\necho done",
            ] {
                let summary = build(&transcript(vec![term(
                    &format!("{check}{comment}"),
                    0,
                    "done",
                )]));
                assert!(
                    summary.as_ref().is_none_or(|summary| summary
                        .runs
                        .iter()
                        .all(|run| run.status != CheckReceiptStatus::Passed)),
                    "{check}{comment}"
                );
            }
            for proven in [
                check.to_owned(),
                format!("cd /w/repo && {check}"),
                format!("{check} 2>&1"),
                format!("{check} && ruff check ."),
            ] {
                assert_eq!(
                    states(build(&transcript(vec![term(&proven, 0, "done")]))),
                    vec![(CheckReceiptStatus::Passed, true)],
                    "{proven}"
                );
            }
        }
    }

    #[test]
    fn a_provider_id_repeated_inside_one_response_answers_its_own_call() {
        let rows = vec![
            CheckTranscriptRow::Assistant {
                calls: vec![
                    CheckTranscriptCall::new(
                        "c",
                        "terminal",
                        json!({ "command": "pytest tests/ok" }),
                    ),
                    CheckTranscriptCall::new(
                        "c",
                        "terminal",
                        json!({ "command": "pytest tests/broken" }),
                    ),
                ],
            },
            CheckTranscriptRow::Tool {
                uid: None,
                call_id: Some("c".to_owned()),
                content: json!({ "exit_code": 0, "output": "3 passed" }).to_string(),
            },
            CheckTranscriptRow::Tool {
                uid: None,
                call_id: Some("c".to_owned()),
                content: json!({ "exit_code": 1, "output": "1 failed" }).to_string(),
            },
        ];
        let summary = build(&rows).unwrap();
        assert_eq!(
            summary
                .runs
                .iter()
                .map(|run| (run.command.as_str(), run.status))
                .collect::<Vec<_>>(),
            vec![
                ("pytest tests/ok", CheckReceiptStatus::Passed),
                ("pytest tests/broken", CheckReceiptStatus::Failed),
            ]
        );
    }

    #[test]
    fn a_new_assistant_turn_closes_an_unanswered_call_so_a_reused_id_cannot_steal_a_later_result() {
        let mut rows = vec![CheckTranscriptRow::Assistant {
            calls: vec![CheckTranscriptCall::new(
                "c",
                "terminal",
                json!({ "command": "pytest tests/a" }),
            )],
        }];
        rows.extend(transcript(vec![term("ls tests/a", 0, "a.py")]));
        // The second turn reuses the same provider id as the first, unanswered one.
        if let Some(CheckTranscriptRow::Assistant { calls }) = rows.get_mut(1)
            && let Some(call) = calls.first_mut()
        {
            call.id = "c".to_owned();
        }
        if let Some(CheckTranscriptRow::Tool { call_id, .. }) = rows.get_mut(2) {
            *call_id = Some("c".to_owned());
        }
        assert!(build(&rows).is_none());
    }

    #[test]
    fn a_replayed_result_row_answers_no_call() {
        // A durable uid this transcript has already seen, with no open call left,
        // is a replay: it must not fall back to the provider id of a later call.
        let rows = vec![
            CheckTranscriptRow::Assistant {
                calls: vec![CheckTranscriptCall {
                    uid: Some("u1".to_owned()),
                    id: "c".to_owned(),
                    name: "terminal".to_owned(),
                    arguments: json!({ "command": "pytest tests/a" }),
                }],
            },
            CheckTranscriptRow::Assistant {
                calls: vec![CheckTranscriptCall::new(
                    "c",
                    "terminal",
                    json!({ "command": "ls tests/a" }),
                )],
            },
            CheckTranscriptRow::Tool {
                uid: Some("u1".to_owned()),
                call_id: Some("c".to_owned()),
                content: json!({ "exit_code": 0, "output": "a.py" }).to_string(),
            },
        ];
        assert!(build(&rows).is_none());
    }

    #[test]
    fn a_reused_durable_uid_cannot_reopen_a_closed_call_and_consume_its_replay() {
        let rows = vec![
            CheckTranscriptRow::Assistant {
                calls: vec![CheckTranscriptCall {
                    uid: Some("u1".to_owned()),
                    id: "first".to_owned(),
                    name: "terminal".to_owned(),
                    arguments: json!({ "command": "ls tests/a" }),
                }],
            },
            CheckTranscriptRow::Tool {
                uid: Some("u1".to_owned()),
                call_id: Some("first".to_owned()),
                content: json!({ "exit_code": 0, "output": "a.py" }).to_string(),
            },
            CheckTranscriptRow::Assistant {
                calls: vec![CheckTranscriptCall {
                    uid: Some("u1".to_owned()),
                    id: "second".to_owned(),
                    name: "terminal".to_owned(),
                    arguments: json!({ "command": "cargo test" }),
                }],
            },
            CheckTranscriptRow::Tool {
                uid: Some("u1".to_owned()),
                call_id: Some("second".to_owned()),
                content: json!({ "exit_code": 0, "output": "3 passed" }).to_string(),
            },
        ];
        assert!(
            build(&rows).is_none(),
            "a repeated durable uid must stay closed and its result must not attach"
        );
    }

    #[test]
    fn a_run_replayed_from_an_earlier_run_is_stale() {
        let mut rows = transcript(vec![green_command()]);
        rows.push(CheckTranscriptRow::Ignored);
        rows.push(CheckTranscriptRow::Ignored);
        let since = rows.len().saturating_sub(1);
        let summary = build_receipts(&rows, since).unwrap();
        assert_eq!(summary.runs.len(), 1);
        assert!(!summary.runs[0].current);
        assert!(summary.render_lines()[1].contains("STALE (files changed after it)"));
        assert!(build_receipts(&rows, 0).unwrap().runs[0].current);
    }

    #[test]
    fn a_durable_uid_pairing_ignores_a_mismatched_provider_id() {
        let rows = vec![
            CheckTranscriptRow::Assistant {
                calls: vec![CheckTranscriptCall {
                    uid: Some("u7".to_owned()),
                    id: "provider-7".to_owned(),
                    name: "terminal".to_owned(),
                    arguments: json!({ "command": "cargo test" }),
                }],
            },
            CheckTranscriptRow::Tool {
                uid: Some("u7".to_owned()),
                call_id: Some("different".to_owned()),
                content: json!({ "exit_code": 0, "output": "test result: ok. 3 passed" })
                    .to_string(),
            },
        ];
        let summary = build(&rows).unwrap();
        assert_eq!(summary.runs[0].status, CheckReceiptStatus::Passed);
    }

    #[test]
    fn secrets_are_redacted_before_the_verdict_and_command_are_truncated() {
        // Assembled at compile time so no single literal looks like a credential.
        let secret = concat!("sk-", "proj-", "receiptfixture", "0123456789abcdef");
        let verdict_output = format!("{} {} 1 failed, 2 passed in 0.3s", "a".repeat(125), secret);
        let summary = build(&transcript(vec![term("cargo test", 1, &verdict_output)]))
            .expect("a failing check");
        let verdict = &summary.runs[0].verdict;
        assert!(verdict.contains("[REDACTED]"), "{verdict}");
        assert!(!verdict.contains("receiptfixture"), "{verdict}");
        assert_eq!(verdict.chars().count(), MAX_CHECK_RECEIPT_VERDICT_CHARS);

        let command = format!("cargo test {} {secret} {}", "b".repeat(54), "c".repeat(200));
        let summary =
            build(&transcript(vec![term(&command, 0, "3 passed")])).expect("a passing check");
        let rendered = &summary.runs[0].command;
        // The head cut lands inside the token: truncating first would leave its
        // first characters behind, so only a redaction that ran first keeps the
        // placeholder and none of the token.
        assert!(rendered.contains("[RED"), "{rendered}");
        assert!(!rendered.contains("sk-"), "{rendered}");
        assert!(!rendered.contains("receiptfixture"), "{rendered}");
        assert!(rendered.chars().count() <= MAX_CHECK_RECEIPT_COMMAND_CHARS);
    }

    #[test]
    fn a_long_working_directory_is_redacted_and_capped() {
        let secret = concat!("sk-", "proj-", "cwd", "fixture0123456789abcdef");
        let cwd = format!("/w/{}/{secret}", "d".repeat(60));
        let summary = build(&transcript(vec![step(
            "terminal",
            json!({ "command": "cargo test", "workdir": cwd }),
            Payload::Json(json!({ "exit_code": 0, "output": "3 passed" })),
        )]))
        .expect("a passing check");
        let rendered = summary.runs[0].cwd.as_deref().unwrap();
        assert!(!rendered.contains("fixture0123456789"), "{rendered}");
        assert!(rendered.chars().count() <= MAX_CHECK_RECEIPT_PATH_CHARS);
    }

    #[test]
    fn every_edit_tool_after_a_check_makes_that_check_stale() {
        for name in [
            "write_file",
            "patch",
            "patch_file",
            "execute_code",
            "delegate_task",
        ] {
            let rows = transcript(vec![
                green_command(),
                json_step(
                    name,
                    json!({ "path": "/w/repo/a.py" }),
                    json!({ "ok": true }),
                ),
            ]);
            let summary = build(&rows).unwrap();
            assert!(!summary.runs[0].current, "{name}");
            assert_eq!(summary.runs[0].status, CheckReceiptStatus::Passed, "{name}");
        }
        // An unanswered edit may have landed.
        let mut rows = transcript(vec![green_command()]);
        rows.push(CheckTranscriptRow::Assistant {
            calls: vec![CheckTranscriptCall::new(
                "unanswered",
                "write_file",
                json!({ "path": "/w/repo/a.py", "content": "x" }),
            )],
        });
        assert!(!build(&rows).unwrap().runs[0].current);
    }

    #[test]
    fn a_mutating_terminal_command_after_a_check_makes_that_check_stale() {
        let cargo_test = term("cargo test", 0, "test result: ok. 3 passed");
        for command in ["ruff format .", "cargo fmt", "echo x > foo.rs"] {
            let rows = transcript(vec![cargo_test.clone(), term(command, 0, "done")]);
            let summary = build(&rows).expect("the check and its stale receipt");
            assert_eq!(summary.runs.len(), 1, "{command}");
            assert_eq!(summary.runs[0].command, "cargo test", "{command}");
            assert_eq!(
                summary.runs[0].status,
                CheckReceiptStatus::Passed,
                "{command}"
            );
            assert!(!summary.runs[0].current, "{command}");
        }

        // A fixer is check-shaped, so prove at the collection layer that it
        // advances the edit point past the earlier `cargo test`. The public
        // summary then must not offer any passed receipt.
        let rows = transcript(vec![
            cargo_test.clone(),
            term("ruff check --fix .", 0, "Fixed 1 error"),
        ]);
        let collected = collect_runs(&pair_tool_calls(&rows));
        let check_at = collected
            .runs
            .iter()
            .find_map(|(_, at, row)| (row.command == "cargo test").then_some(*at))
            .expect("the cargo test receipt");
        assert!(
            collected.last_edit.is_some_and(|edit| check_at < edit),
            "ruff check --fix must move last_edit past the earlier check"
        );
        assert!(
            build(&rows)
                .expect("a receipt row")
                .runs
                .iter()
                .all(|run| run.status != CheckReceiptStatus::Passed)
        );

        // Benign inspection between checks does not make an earlier pass stale.
        for command in [
            "git status --short",
            "git -C /w/repo diff --stat",
            "ls /w/repo",
            "cat /w/repo/a.py",
            "pwd",
            "echo ok",
        ] {
            let rows = transcript(vec![green_command(), term(command, 0, "ok")]);
            let summary = build(&rows).expect("the passing check");
            assert_eq!(summary.runs.len(), 1, "{command}");
            assert!(summary.runs[0].current, "{command}");
        }
    }

    #[test]
    fn a_path_spelled_inspection_command_makes_an_earlier_check_stale() {
        let cargo_test = term("cargo test", 0, "test result: ok. 3 passed");
        // A path-spelled executable is never the system command it imitates:
        // `./ls` may be any program that writes, so the earlier check is stale.
        for command in [
            "./ls",
            "./cat foo",
            "./git status",
            "/tmp/ls",
            "bin/git status",
            "'..\\cat' Cargo.toml",
        ] {
            assert!(terminal_may_edit(command), "{command}");
            let rows = transcript(vec![cargo_test.clone(), term(command, 0, "ok")]);
            let summary = build(&rows).expect("the check and its stale receipt");
            assert_eq!(summary.runs.len(), 1, "{command}");
            assert_eq!(summary.runs[0].command, "cargo test", "{command}");
            assert_eq!(
                summary.runs[0].status,
                CheckReceiptStatus::Passed,
                "{command}"
            );
            assert!(!summary.runs[0].current, "{command}");
        }
        // The bare system command names themselves stay read-only.
        for command in ["ls", "git status", "git diff --stat", "cat foo", "pwd"] {
            assert!(!terminal_may_edit(command), "{command}");
            let rows = transcript(vec![cargo_test.clone(), term(command, 0, "ok")]);
            let summary = build(&rows).expect("the passing check");
            assert_eq!(summary.runs.len(), 1, "{command}");
            assert_eq!(summary.runs[0].command, "cargo test", "{command}");
            assert_eq!(
                summary.runs[0].status,
                CheckReceiptStatus::Passed,
                "{command}"
            );
            assert!(summary.runs[0].current, "{command}");
        }
    }

    #[test]
    fn a_failed_or_no_change_edit_after_a_check_keeps_it_current() {
        let rows = transcript(vec![
            green_command(),
            json_step(
                "patch",
                json!({ "path": "/w/repo/a.py" }),
                json!({ "success": false, "error": "no match" }),
            ),
            json_step(
                "write_file",
                json!({ "path": "/w/repo/b.py" }),
                json!({ "success": true, "no_change": true }),
            ),
        ]);
        assert!(build(&rows).unwrap().runs[0].current);
    }

    #[test]
    fn changed_files_are_listed_under_their_common_root() {
        let rows = transcript(vec![
            green_command(),
            json_step(
                "patch",
                json!({ "path": "/w/repo/src/a.py" }),
                json!({ "success": true, "files_modified": ["/w/repo/src/a.py"] }),
            ),
            json_step(
                "write_file",
                json!({ "path": "/w/repo/src/b.py" }),
                json!({ "success": true, "files_modified": ["/w/repo/src/b.py"] }),
            ),
        ]);
        let summary = build(&rows).unwrap();
        assert_eq!(summary.root.as_deref(), Some("/w/repo/src"));
        assert_eq!(summary.files_changed, vec!["a.py", "b.py"]);
        assert_eq!(summary.files_changed_total, None);
        let lines = summary.render_lines();
        assert!(lines[0].starts_with("Checks it ran — "));
        assert!(lines[1].contains("[passed, STALE (files changed after it)] exit 0: `python -m pytest tests/a -q` (in /w/repo) -> 3 passed in 0.3s"), "{lines:?}");
        assert_eq!(
            lines[2],
            "Files it changed (2) under /w/repo/src: a.py, b.py"
        );
    }

    #[test]
    fn late_runs_are_capped_and_only_the_newest_stale_run_survives_an_edit() {
        let mut steps = Vec::new();
        for index in 0..(MAX_CHECK_RECEIPTS + 2) {
            steps.push(term(&format!("cargo test -p crate{index}"), 0, "3 passed"));
        }
        let summary = build(&transcript(steps)).unwrap();
        assert_eq!(summary.runs.len(), MAX_CHECK_RECEIPTS);
        assert_eq!(summary.runs[0].command, "cargo test -p crate2");

        let summary = build(&transcript(vec![
            term("cargo test", 0, "3 passed"),
            term("cargo test -p other", 0, "3 passed"),
            json_step(
                "execute_code",
                json!({ "code": "rewrite()" }),
                json!({ "status": "success" }),
            ),
        ]))
        .unwrap();
        assert_eq!(summary.runs.len(), 1);
        assert_eq!(summary.runs[0].command, "cargo test -p other");
        assert!(!summary.runs[0].current);
    }

    #[test]
    fn shared_workspace_batches_drop_current_without_guessing_who_edited() {
        let mut first = green_summary();
        let mut sibling = green_summary();
        let mut isolated = green_summary();
        let mut batch = vec![
            SharedWorkspaceEntry {
                own_worktree: false,
                checks: Some(&mut first),
            },
            SharedWorkspaceEntry {
                own_worktree: false,
                checks: Some(&mut sibling),
            },
            SharedWorkspaceEntry {
                own_worktree: true,
                checks: Some(&mut isolated),
            },
        ];
        mark_shared_workspace(&mut batch);
        assert!(first.sibling_edits);
        assert!(!first.runs[0].current);
        assert!(!sibling.runs[0].current);
        assert!(!isolated.sibling_edits);
        assert!(isolated.runs[0].current);
        assert!(
            first.render_lines()[1]
                .contains("STALE (other subagents worked in the same workspace)")
        );
        assert!(isolated.render_lines()[1].contains("[passed, current]"));

        // A lone subagent in the parent's workspace keeps its checks current.
        let mut lone = green_summary();
        let mut alone = vec![SharedWorkspaceEntry {
            own_worktree: false,
            checks: Some(&mut lone),
        }];
        mark_shared_workspace(&mut alone);
        assert!(!lone.sibling_edits);
        assert!(lone.runs[0].current);

        // A sibling with no receipts keeps the other's checks current when it is
        // the only other entry and still shares nothing.
        let mut quiet = green_summary();
        let mut entries: Vec<SharedWorkspaceEntry<'_>> = vec![SharedWorkspaceEntry {
            own_worktree: true,
            checks: None,
        }];
        entries.push(SharedWorkspaceEntry {
            own_worktree: false,
            checks: Some(&mut quiet),
        });
        mark_shared_workspace(&mut entries);
        assert!(quiet.runs[0].current);
    }

    #[test]
    fn a_rendered_transcript_yields_the_same_receipts_as_a_structured_one() {
        let rows = transcript(vec![
            text_step(
                "terminal",
                json!({ "command": "cd /w/repo && cargo test -q" }),
                "test result: ok. 3 passed; 0 failed",
            ),
            text_step(
                "terminal",
                json!({ "command": "cargo clippy -- -D warnings" }),
                "[tool status: error]\nwarning: unused import\n[exit code 101]",
            ),
        ]);
        let summary = build(&rows).unwrap();
        assert_eq!(summary.runs.len(), 2);
        assert_eq!(summary.runs[0].command, "cargo test -q");
        assert_eq!(summary.runs[0].cwd.as_deref(), Some("/w/repo"));
        assert_eq!(summary.runs[0].exit_code, Some(0));
        assert_eq!(summary.runs[0].status, CheckReceiptStatus::Passed);
        assert_eq!(summary.runs[1].status, CheckReceiptStatus::Failed);
        assert_eq!(summary.runs[1].exit_code, Some(101));
        assert!(summary.runs[1].current);
    }

    #[test]
    fn a_timed_out_check_is_never_reported_as_passed() {
        let rows = transcript(vec![text_step(
            "terminal",
            json!({ "command": "cargo test" }),
            "   Compiling hermes-core\n[command timed out]\n[exit code 137]",
        )]);
        let summary = build(&rows).unwrap();
        assert_eq!(summary.runs[0].status, CheckReceiptStatus::Failed);
        let rows = transcript(vec![text_step(
            "terminal",
            json!({ "command": "cargo test" }),
            "[command timed out]",
        )]);
        let summary = build(&rows).unwrap();
        assert_eq!(summary.runs[0].status, CheckReceiptStatus::Unverified);
        assert_eq!(summary.runs[0].exit_code, None);
    }

    #[test]
    fn a_structured_failure_or_timeout_never_becomes_a_passing_receipt() {
        for payload in [
            json!({ "timed_out": true, "exit_code": 0, "output": "3 passed" }),
            json!({ "status": "error", "exit_code": 0, "output": "3 passed" }),
            json!({ "ok": false, "exit_code": 0, "output": "3 passed" }),
        ] {
            let rows = transcript(vec![json_step(
                "terminal",
                json!({ "command": "cargo test" }),
                payload.clone(),
            )]);
            let summary = build(&rows).expect("a check row");
            assert_eq!(
                summary.runs[0].status,
                CheckReceiptStatus::Failed,
                "{payload}"
            );
        }
        for status in ["ok", "SUCCESS", "Succeeded"] {
            let rows = transcript(vec![json_step(
                "terminal",
                json!({ "command": "cargo test" }),
                json!({ "status": status, "exit_code": 0, "output": "3 passed" }),
            )]);
            let summary = build(&rows).expect("a check row");
            assert_eq!(
                summary.runs[0].status,
                CheckReceiptStatus::Passed,
                "{status}"
            );
        }
    }

    #[test]
    fn background_and_process_calls_are_left_out_rather_than_guessed() {
        let rows = transcript(vec![
            step(
                "terminal",
                json!({ "command": "cargo test", "action": "bg_start" }),
                Payload::Text("started background process 7".to_owned()),
            ),
            step(
                "terminal",
                json!({ "command": "cargo test", "background": true }),
                Payload::Json(json!({ "exit_code": 0, "output": "3 passed" })),
            ),
        ]);
        assert!(build(&rows).is_none());
    }

    #[test]
    fn a_payload_that_looks_like_json_but_cannot_be_read_proves_nothing() {
        let rows = transcript(vec![text_step(
            "terminal",
            json!({ "command": "cargo test" }),
            "{\"exit_code\": 0, \"output\": \"3 passed\"",
        )]);
        let summary = build(&rows).unwrap();
        assert_eq!(summary.runs[0].status, CheckReceiptStatus::Unverified);
        assert_eq!(summary.runs[0].exit_code, None);
        assert_eq!(summary.runs[0].verdict, "(result no longer readable)");
    }

    #[test]
    fn a_check_without_an_exit_code_in_a_structured_result_reports_nothing() {
        let rows = transcript(vec![json_step(
            "terminal",
            json!({ "command": "cargo test" }),
            json!({ "output": "running" }),
        )]);
        assert!(build(&rows).is_none());
    }

    #[test]
    fn the_same_command_replaces_its_earlier_run_in_place() {
        let rows = transcript(vec![
            term("cargo test", 1, "1 failed, 2 passed"),
            term("cargo test", 0, "3 passed in 0.3s"),
        ]);
        let summary = build(&rows).unwrap();
        assert_eq!(summary.runs.len(), 1);
        assert_eq!(summary.runs[0].status, CheckReceiptStatus::Passed);
        assert_eq!(summary.runs[0].verdict, "3 passed in 0.3s");
    }

    #[test]
    fn a_message_transcript_pairs_calls_with_results_by_provider_id() {
        let mut messages = Vec::new();
        let mut assistant = Message::assistant(
            "running the suite",
            None,
            vec![hermes_core::ToolCall {
                id: "call-1".to_owned(),
                name: "terminal".to_owned(),
                arguments: json!({ "command": "cd /w/repo && cargo test" }),
            }],
        );
        assistant.ensure_uid();
        messages.push(assistant);
        let mut result =
            Message::tool_result("call-1", "terminal", "test result: ok. 3 passed; 0 failed");
        result.ensure_uid();
        messages.push(result);
        let summary = build_receipts_from_messages(&messages, 0).unwrap();
        assert_eq!(summary.runs[0].command, "cargo test");
        assert_eq!(summary.runs[0].cwd.as_deref(), Some("/w/repo"));
        assert_eq!(summary.runs[0].status, CheckReceiptStatus::Passed);
        assert!(summary.runs[0].current);
    }

    #[test]
    fn a_check_outside_the_final_shape_is_never_passed_by_a_leading_cd_only() {
        // `cd` is only a setup prefix before the first check. A `cd` joined
        // after a check, with `&&` or `;`, is a trailing command whose status
        // the shell can hide behind the check.
        assert_eq!(
            states(build(&transcript(vec![term(
                "cargo test; cd /tmp",
                0,
                "3 passed"
            )]))),
            vec![(CheckReceiptStatus::Unverified, true)]
        );
        assert_eq!(
            states(build(&transcript(vec![term(
                "cargo test && cd /tmp",
                0,
                "3 passed"
            )]))),
            vec![(CheckReceiptStatus::Unverified, true)]
        );
        for command in [
            "cd /tmp && cargo test",
            "cd /tmp && cd /w/repo && cargo test && cargo clippy",
        ] {
            assert_eq!(
                states(build(&transcript(vec![term(command, 0, "3 passed")]))),
                vec![(CheckReceiptStatus::Passed, true)],
                "{command}"
            );
        }
    }
}
