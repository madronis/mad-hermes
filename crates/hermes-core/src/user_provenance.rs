//! Authoritative provenance for user-role transcript rows.
//!
//! A user-role row is not necessarily words a person wrote: producers deliver
//! background completions, liveness notices, hook wakes, and delegation
//! results as user rows, and legacy merges concatenate several source rows.
//! This module projects the genuine human text while preserving explicit
//! presentation declarations and merged constituent layouts.

#![forbid(unsafe_code)]

use std::borrow::Cow;

use serde_json::{Map, Value};

use crate::display_kinds::{
    NOTICE_PRESENTATION, PRESENTATION_KEY, USER_PRESENTATION, is_machinery_display_kind,
};
use crate::timestamps::strip_leading_timestamp_prefixes;
use crate::types::{Message, Role};

/// Metadata key recording the first constituent of a merged user row.
pub const MERGED_TURN_PREFIX: &str = "_merged_turn_prefix";

/// Metadata key recording every constituent span of a merged user row.
pub const MERGED_TURN_SPANS: &str = "_merged_turn_spans";

/// Header of a preserved active-task list injected across compaction.
pub const TODO_INJECTION_HEADER: &str =
    "[Your active task list was preserved across context compression]";

/// Runtime-only user prefixes that are not words a person wrote.
pub const EXTRA_RUNTIME_USER_PREFIXES: [&str; 3] = [
    "[System: The active model for this chat has changed to ",
    "Cronjob Response: ",
    "[System note: the language server reported problems in files you edited this turn,",
];

/// Request persisted when the tool-calling iteration cap is reached.
pub const MAX_ITERATIONS_SUMMARY_REQUEST: &str = "You've reached the maximum number of \
tool-calling iterations allowed. Please provide a final response summarizing what you've found \
and accomplished so far, without calling any more tools.";

const COMPRESSION_CONTINUATION_USER_CONTENT: &str = "Continue from the compressed conversation \
context above. This marker exists because no human user turn was available.";

const LEGACY_COMPRESSION_CONTINUATION_USER_CONTENT: &str = "Continue from the compressed \
conversation context above. This marker exists because the compacted transcript contained no \
preserved user turn.";

const REASONING_ONLY_NUDGE: &str = "[System: Your previous response contained only internal \
reasoning and never produced a visible answer or tool call. Do not keep thinking. Produce your \
final answer as plain text now (or make the tool call you were planning).]";

const ACK_CONTINUATION_NUDGE: &str = "[System: Continue now. Execute the required tool calls and \
only send your final answer after completing the task.]";

const DEGENERATE_FINAL_NUDGE: &str = "[System: Your previous message ended the turn with a \
fragment that is not a usable answer. If the task is unfinished, continue it and then give the \
complete answer. If that fragment WAS your complete answer, send it again exactly as before.]";

const DROPPED_TOOLCALL_NUDGE_CONTENT: &str = "Your previous turn indicated a tool call but none \
was included. Do not narrate a plan or restate intent \u{2014} issue the actual tool call now to \
continue the task.";

const EMPTY_TOOL_RESPONSE_NUDGE: &str = "You just executed tool calls but returned an empty \
response. Please process the tool results above and continue with the task.";

const LENGTH_CONTINUATION_NETWORK_STUB: &str = "[System: The previous response was cut off by a \
network error mid-stream \u{2014} a transport interruption, NOT a change in your capabilities. \
Your tools are still fully available; call them as normal and ignore any earlier claim that you \
lack tool access. Continue the task from where you left off. Do not restart or repeat prior \
text.]";

const LENGTH_CONTINUATION_OUTPUT_LIMIT: &str = "[System: Your previous response was truncated by \
the output length limit. Continue exactly where you left off. Do not restart or repeat prior \
text. Finish the answer directly.]";

const LEGACY_LENGTH_CONTINUATION_NETWORK_STUB: &str = "[System: The previous response was cut off \
by a network error mid-stream. Continue exactly where you left off. Do not restart or repeat \
prior text. Finish the answer directly.]";

const LENGTH_CONTINUATION_DROPPED_TOOLS_PREFIX: &str = "[System: Your previous tool call ";

const BACKGROUND_PROCESS_NOTIFICATION_PREFIX: &str = "[IMPORTANT: Background process ";

/// Opening text of a shell hook wake notice.
pub const HOOK_WAKE_PREFIX: &str = "[IMPORTANT: Shell hook wake.";

const TODO_INJECTION_HEADER_LINE: &str =
    "[Your active task list was preserved across context compression]\n";

const ASYNC_DELEGATION_PREFIX: &str = "[ASYNC DELEGATION";

/// Display metadata key marking an internally generated compaction summary carrier.
pub const COMPRESSED_SUMMARY_METADATA_KEY: &str = "_compressed_summary";

const TODO_SNAPSHOT_SYNTHETIC_KEY: &str = "_todo_snapshot_synthetic";

const SUMMARY_OPEN: &str = "<compressed_context>";

const SUMMARY_CLOSE: &str = "</compressed_context>";

/// Exact context-compaction handoff prefixes written by the reference
/// implementation. Lookalike prose that merely mentions the marker is not a
/// summary.
const SUMMARY_HANDOFF_PREFIXES: [&str; 3] = [
    "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] Earlier turns were compacted",
    "[CONTEXT COMPACTION - REFERENCE ONLY] Earlier turns were compacted",
    "[CONTEXT SUMMARY]:",
];

/// Delimiter introducing the summary inside a merged prior-context row.
///
/// Prior context is carried verbatim before the delimiter, so the row is only a
/// summary when a known handoff prefix follows it.
const MERGED_SUMMARY_DELIMITERS: [&str; 2] = [
    "[END OF PRIOR CONTEXT \u{2014} COMPACTION SUMMARY BELOW]",
    "[END OF PRIOR CONTEXT - COMPACTION SUMMARY BELOW]",
];

const EXACT_RUNTIME_USER_TEXTS: [&str; 11] = [
    COMPRESSION_CONTINUATION_USER_CONTENT,
    LEGACY_COMPRESSION_CONTINUATION_USER_CONTENT,
    MAX_ITERATIONS_SUMMARY_REQUEST,
    REASONING_ONLY_NUDGE,
    ACK_CONTINUATION_NUDGE,
    DEGENERATE_FINAL_NUDGE,
    DROPPED_TOOLCALL_NUDGE_CONTENT,
    EMPTY_TOOL_RESPONSE_NUDGE,
    LENGTH_CONTINUATION_NETWORK_STUB,
    LEGACY_LENGTH_CONTINUATION_NETWORK_STUB,
    LENGTH_CONTINUATION_OUTPUT_LIMIT,
];

const RUNTIME_USER_PREFIXES: [&str; 7] = [
    BACKGROUND_PROCESS_NOTIFICATION_PREFIX,
    HOOK_WAKE_PREFIX,
    TODO_INJECTION_HEADER_LINE,
    LENGTH_CONTINUATION_DROPPED_TOOLS_PREFIX,
    EXTRA_RUNTIME_USER_PREFIXES[0],
    EXTRA_RUNTIME_USER_PREFIXES[1],
    EXTRA_RUNTIME_USER_PREFIXES[2],
];

const LEGACY_BACKGROUND_BODIES: [&str; 4] = [
    "process results arrived while this session was busy.",
    "processes completed.",
    "processes completed for this session.",
    "subagent delegations completed for this session.",
];

/// Authoritative producer provenance tag for one user row before merging.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UserProvenanceTag {
    /// A person's words, declared explicitly by presentation metadata.
    User,
    /// A producer-delivered notice or machinery display row.
    Notice,
    /// No declaration; content heuristics decide.
    Legacy,
}

/// Authoritative provenance verdict and projected human text for one row.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct UserRowProvenance {
    /// Whether the row carries no genuine human input.
    pub is_synthetic: bool,
    /// Projected human text, never including runtime notices.
    pub human_text: String,
    /// Whether a validated merged layout contributed human text.
    pub has_merged_human: bool,
    /// Whether presentation metadata declared the row as user words.
    pub explicit_user: bool,
    /// Whether the row is a context-compression handoff summary.
    pub is_summary: bool,
}

/// Input view of one transcript row for provenance projection.
///
/// Build one from a typed [`Message`] with [`UserRowInput::from_message`], or
/// from a JSON transcript/store row with [`UserRowInput::from_json`]. Both
/// adapters read the durable `_merged_turn_spans` and `_merged_turn_prefix`
/// layout fields, and the JSON adapter additionally reads the
/// `_compressed_summary` and `_todo_snapshot_synthetic` metadata flags.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone)]
pub struct UserRowInput<'a> {
    /// Whether the row has the `user` role.
    pub is_user: bool,
    /// Best-effort text view of the row content.
    pub content: Cow<'a, str>,
    /// Whether the row content is a JSON string.
    ///
    /// A merged constituent layout is only recorded against string content, so
    /// structured content never projects merged spans. See
    /// [`merged_text_constituents`].
    pub content_is_string: bool,
    /// Persisted display kind, when present.
    pub display_kind: Option<&'a str>,
    /// Persisted display metadata, when present.
    pub display_metadata: Option<&'a Map<String, Value>>,
    /// Recorded merged constituent spans, when present.
    pub merged_turn_spans: Option<&'a Value>,
    /// Recorded merged constituent prefix, when present.
    pub merged_turn_prefix: Option<&'a str>,
    /// Whether the `_merged_turn_prefix` key exists at all.
    pub has_merged_turn_prefix: bool,
    /// Whether the row is a context-compression handoff.
    pub is_context_summary: bool,
    /// Whether the row carries `_todo_snapshot_synthetic: true`.
    pub todo_snapshot_synthetic: bool,
}

impl<'a> UserRowInput<'a> {
    /// Build a blank non-user row view.
    fn blank() -> Self {
        Self {
            is_user: false,
            content: Cow::Borrowed(""),
            content_is_string: false,
            display_kind: None,
            display_metadata: None,
            merged_turn_spans: None,
            merged_turn_prefix: None,
            has_merged_turn_prefix: false,
            is_context_summary: false,
            todo_snapshot_synthetic: false,
        }
    }

    /// Build a plain user row with no producer metadata.
    #[must_use]
    pub fn user(content: &'a str) -> Self {
        let mut row = Self::blank();
        row.is_user = true;
        row.content = Cow::Borrowed(content);
        row.content_is_string = true;
        row
    }

    /// Borrow a typed transcript message.
    ///
    /// Merged constituent metadata persisted in `display_metadata` is read here,
    /// so a typed row carries the same provenance as its stored JSON form.
    #[must_use]
    pub fn from_message(message: &'a Message) -> Self {
        let metadata = message.display_metadata.as_ref();
        Self {
            is_user: message.role == Role::User,
            content: Cow::Borrowed(message.content.as_str()),
            content_is_string: true,
            display_kind: message.display_kind.as_deref(),
            display_metadata: metadata,
            merged_turn_spans: metadata.and_then(|values| values.get(MERGED_TURN_SPANS)),
            merged_turn_prefix: metadata
                .and_then(|values| values.get(MERGED_TURN_PREFIX))
                .and_then(Value::as_str),
            has_merged_turn_prefix: metadata
                .is_some_and(|values| values.contains_key(MERGED_TURN_PREFIX)),
            is_context_summary: compressed_summary_flag(metadata)
                || starts_with_summary_marker(&message.content),
            todo_snapshot_synthetic: false,
        }
    }

    /// Borrow a JSON transcript or store row.
    ///
    /// Non-object input yields a blank non-user view, matching the classifier's
    /// default for a row that is not a mapping.
    #[must_use]
    pub fn from_json(row: &'a Value) -> Self {
        let Some(object) = row.as_object() else {
            return Self::blank();
        };
        let content = content_text(object.get("content"));
        let is_context_summary = object
            .get(COMPRESSED_SUMMARY_METADATA_KEY)
            .is_some_and(json_truthy)
            || starts_with_summary_marker(&content);
        Self {
            is_user: object.get("role").and_then(Value::as_str) == Some("user"),
            is_context_summary,
            content,
            content_is_string: matches!(object.get("content"), Some(Value::String(_))),
            display_kind: object.get("display_kind").and_then(Value::as_str),
            display_metadata: object.get("display_metadata").and_then(Value::as_object),
            merged_turn_spans: object.get(MERGED_TURN_SPANS),
            merged_turn_prefix: object.get(MERGED_TURN_PREFIX).and_then(Value::as_str),
            has_merged_turn_prefix: object.contains_key(MERGED_TURN_PREFIX),
            todo_snapshot_synthetic: object
                .get(TODO_SNAPSHOT_SYNTHETIC_KEY)
                .is_some_and(|value| value.as_bool() == Some(true)),
        }
    }
}

impl<'a> From<&'a Message> for UserRowInput<'a> {
    fn from(message: &'a Message) -> Self {
        Self::from_message(message)
    }
}

impl<'a> From<&'a Value> for UserRowInput<'a> {
    fn from(row: &'a Value) -> Self {
        Self::from_json(row)
    }
}

/// Return the authoritative producer tag for `input` before any merge.
#[must_use]
pub fn row_provenance_tag(input: &UserRowInput<'_>) -> UserProvenanceTag {
    let presentation = input
        .display_metadata
        .and_then(|metadata| metadata.get(PRESENTATION_KEY))
        .and_then(Value::as_str);
    if presentation == Some(USER_PRESENTATION) {
        return UserProvenanceTag::User;
    }
    if presentation == Some(NOTICE_PRESENTATION) || is_machinery_display_kind(input.display_kind) {
        return UserProvenanceTag::Notice;
    }
    UserProvenanceTag::Legacy
}

/// Return whether `text` is an async delegation result.
///
/// Delegation results remain actionable history, but they never start a task.
#[must_use]
pub fn is_delegation_text(text: &str) -> bool {
    strip_leading_timestamp_prefixes(text.trim_start())
        .trim_start()
        .starts_with(ASYNC_DELEGATION_PREFIX)
}

/// Return whether `text` is runtime scaffolding rather than human words.
///
/// Leading gateway timestamp prefixes are ignored before matching exact
/// recovery nudges, producer notice prefixes, and the legacy background notice
/// shapes.
#[must_use]
pub fn is_runtime_user_text(content: &str) -> bool {
    let text = strip_leading_timestamp_prefixes(content.trim_start()).trim();
    if text.is_empty() {
        return false;
    }
    has_legacy_background_notice(text)
        || EXACT_RUNTIME_USER_TEXTS.contains(&text)
        || RUNTIME_USER_PREFIXES
            .iter()
            .any(|prefix| text.starts_with(*prefix))
}

/// Return whether `text` cannot start a task because it is runtime or
/// delegation context.
#[must_use]
pub fn is_task_context_text(text: &str) -> bool {
    is_runtime_user_text(text) || is_delegation_text(text)
}

/// Return whether two consecutive user rows may be folded together.
///
/// Producer notices and delegation results stay separate from human folds.
/// Legacy model-switch wrappers and todo-only rows retain their editable merge
/// contract, and a synthetic todo snapshot may ride with a producer notice.
#[must_use]
pub fn can_fold_user_sources(left: &UserRowInput<'_>, right: &UserRowInput<'_>) -> bool {
    for (is_left, row) in [left, right].into_iter().enumerate() {
        let tag = row_provenance_tag(row);
        if tag == UserProvenanceTag::Notice {
            return is_left == 0
                && right.todo_snapshot_synthetic
                && row_provenance_tag(right) == UserProvenanceTag::Legacy
                && !right.has_merged_turn_prefix
                && right.merged_turn_prefix.is_none()
                && right.content.starts_with(TODO_INJECTION_HEADER);
        }
        let text = normalized_text(&row.content);
        let legacy_wrapper = tag == UserProvenanceTag::Legacy
            && (row.display_kind == Some("model_switch")
                || text.starts_with(TODO_INJECTION_HEADER));
        if legacy_wrapper {
            continue;
        }
        if is_runtime_user_text(text) || is_delegation_text(text) {
            return false;
        }
    }
    true
}

/// Return the recorded constituent texts of a merged user row.
///
/// A valid span tile layout wins. Otherwise a recorded prefix followed by a
/// blank line and the remaining content is accepted. `None` means the row is
/// unmerged, its content is not a JSON string, or the recorded layout is
/// malformed.
#[must_use]
pub fn merged_text_constituents(input: &UserRowInput<'_>) -> Option<Vec<String>> {
    if !input.content_is_string {
        return None;
    }
    let content = input.content.as_ref();
    if let Some(spans) = input.merged_turn_spans
        && let Some(parts) = span_texts(content, spans)
    {
        return Some(parts);
    }
    let prefix = input.merged_turn_prefix?;
    if prefix.is_empty() {
        return None;
    }
    let remainder = content.strip_prefix(prefix)?.strip_prefix("\n\n")?;
    Some(vec![prefix.to_owned(), remainder.to_owned()])
}

/// Project human text from `input` without mutating it.
///
/// Returns `(human_text, has_valid_merged_human, has_explicit_user)`. When
/// `for_task` is true, delegation results count as task context and are not
/// projected as human text.
#[must_use]
pub fn project_human_constituents(
    input: &UserRowInput<'_>,
    for_task: bool,
) -> (String, bool, bool) {
    match row_provenance_tag(input) {
        UserProvenanceTag::User => (input.content.to_string(), false, true),
        UserProvenanceTag::Notice => (String::new(), false, false),
        UserProvenanceTag::Legacy => {
            if let Some(parts) = merged_text_constituents(input) {
                let human_text = parts
                    .into_iter()
                    .filter(|part| !part.trim().is_empty() && !runtime_text_matches(part, for_task))
                    .collect::<Vec<_>>()
                    .join("\n\n");
                let has_merged_human = !human_text.trim().is_empty();
                return (human_text, has_merged_human, false);
            }
            let raw = input.content.as_ref();
            if runtime_text_matches(raw, for_task) {
                (String::new(), false, false)
            } else {
                (raw.to_owned(), false, false)
            }
        }
    }
}

/// Return the single authoritative provenance verdict for one user-role row.
///
/// Non-user rows yield the default verdict. A context summary is synthetic. A
/// validated merged layout with human text reports `has_merged_human`, and an
/// explicit user declaration always wins over content heuristics. Runtime-only
/// legacy rows are synthetic; delegation results are synthetic only when
/// `for_task` is true.
#[must_use]
pub fn classify_user_row_provenance(input: &UserRowInput<'_>, for_task: bool) -> UserRowProvenance {
    if !input.is_user {
        return UserRowProvenance::default();
    }
    if input.is_context_summary {
        return UserRowProvenance {
            is_synthetic: true,
            is_summary: true,
            ..UserRowProvenance::default()
        };
    }
    let (human_text, has_merged_human, explicit_user) = project_human_constituents(input, for_task);
    if has_merged_human {
        return UserRowProvenance {
            human_text,
            has_merged_human: true,
            explicit_user,
            ..UserRowProvenance::default()
        };
    }
    if explicit_user {
        return UserRowProvenance {
            human_text,
            explicit_user: true,
            ..UserRowProvenance::default()
        };
    }
    if row_provenance_tag(input) == UserProvenanceTag::Notice {
        return UserRowProvenance {
            is_synthetic: true,
            ..UserRowProvenance::default()
        };
    }
    let is_synthetic = !input.content.trim().is_empty() && human_text.trim().is_empty();
    UserRowProvenance {
        is_synthetic,
        human_text: if is_synthetic {
            String::new()
        } else {
            human_text
        },
        ..UserRowProvenance::default()
    }
}

/// Read-only projection of genuine human text from a user row.
#[must_use]
pub fn extract_human_user_text(input: &UserRowInput<'_>) -> String {
    classify_user_row_provenance(input, false).human_text
}

/// Select the runtime classifier for one projection mode.
fn runtime_text_matches(text: &str, for_task: bool) -> bool {
    if for_task {
        is_task_context_text(text)
    } else {
        is_runtime_user_text(text)
    }
}

/// Normalize content for merge-window checks.
fn normalized_text(content: &str) -> &str {
    strip_leading_timestamp_prefixes(content.trim_start()).trim()
}

/// Return whether a legacy background notice opens `text`.
fn has_legacy_background_notice(text: &str) -> bool {
    if let Some(rest) = text.strip_prefix("[IMPORTANT: ") {
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        if digits == 0 {
            return false;
        }
        let Some(rest) = rest.get(digits..) else {
            return false;
        };
        let Some(after) = rest.strip_prefix(" background ") else {
            return false;
        };
        return LEGACY_BACKGROUND_BODIES
            .iter()
            .any(|body| after.starts_with(*body));
    }
    let Some(rest) = text.strip_prefix("[Background process ") else {
        return false;
    };
    let Some(rest) = skip_non_whitespace(rest) else {
        return false;
    };
    let Some(rest) = rest.strip_prefix(" heartbeat #") else {
        return false;
    };
    let Some(rest) = skip_non_whitespace(rest) else {
        return false;
    };
    rest.starts_with(" \u{2014} still running after ")
}

/// Return the suffix starting at the first whitespace character, if any.
fn skip_non_whitespace(text: &str) -> Option<&str> {
    let end = text.find(char::is_whitespace)?;
    if end == 0 { None } else { text.get(end..) }
}

/// Return whether a metadata value is truthy in the source language.
fn json_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|value| value != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(object) => !object.is_empty(),
    }
}

/// Return whether display metadata carries the compressed-summary flag.
fn compressed_summary_flag(metadata: Option<&Map<String, Value>>) -> bool {
    metadata
        .and_then(|values| values.get(COMPRESSED_SUMMARY_METADATA_KEY))
        .is_some_and(json_truthy)
}

/// Return a best-effort text view of JSON content.
fn content_text(value: Option<&Value>) -> Cow<'_, str> {
    match value {
        Some(Value::String(text)) => Cow::Borrowed(text.as_str()),
        Some(Value::Array(parts)) => {
            let mut texts = Vec::with_capacity(parts.len());
            for part in parts {
                let text = match part {
                    Value::String(text) => Some(text.as_str()),
                    Value::Object(object) => object.get("text").and_then(Value::as_str),
                    _ => None,
                };
                if let Some(text) = text.filter(|text| !text.is_empty()) {
                    texts.push(text);
                }
            }
            Cow::Owned(texts.join("\n"))
        }
        Some(Value::Null) | None => Cow::Borrowed(""),
        Some(other) => Cow::Owned(other.to_string()),
    }
}

/// Return whether text opens with a known context-summary marker.
///
/// A summary is only recognized on exact evidence: an envelope must be closed,
/// a standalone handoff must use an upstream prefix, and a merged layout must
/// carry a known handoff after its prior-context delimiter. Prose that merely
/// mentions a marker stays ordinary human content.
fn starts_with_summary_marker(text: &str) -> bool {
    let trimmed = text.trim_start();
    if trimmed.starts_with(SUMMARY_OPEN) && trimmed.contains(SUMMARY_CLOSE) {
        return true;
    }
    if starts_with_handoff_prefix(trimmed) {
        return true;
    }
    MERGED_SUMMARY_DELIMITERS.iter().any(|delimiter| {
        trimmed
            .split_once(*delimiter)
            .is_some_and(|(_, summary)| starts_with_handoff_prefix(summary.trim_start()))
    })
}

/// Return whether `text` opens with an exact upstream compaction handoff.
fn starts_with_handoff_prefix(text: &str) -> bool {
    SUMMARY_HANDOFF_PREFIXES
        .iter()
        .any(|prefix| text.starts_with(*prefix))
}

/// Validate and split recorded merged span lengths.
fn span_texts(content: &str, spans: &Value) -> Option<Vec<String>> {
    let spans = spans.as_array()?;
    if spans.is_empty() {
        return None;
    }
    let mut rest = content;
    let mut texts = Vec::with_capacity(spans.len());
    for (index, span) in spans.iter().enumerate() {
        let pair = span.as_array()?;
        if pair.len() != 2 {
            return None;
        }
        let uid = pair.first()?;
        if !(uid.is_null() || uid.is_string()) {
            return None;
        }
        let length = usize::try_from(pair.get(1)?.as_u64()?).ok()?;
        if index > 0 {
            rest = rest.strip_prefix("\n\n")?;
        }
        let (head, tail) = split_at_char_count(rest, length)?;
        texts.push(head.to_owned());
        rest = tail;
    }
    rest.is_empty().then_some(texts)
}

/// Split `text` after `count` Unicode scalar values.
fn split_at_char_count(text: &str, count: usize) -> Option<(&str, &str)> {
    if count == 0 {
        return Some(("", text));
    }
    let mut boundary = 0_usize;
    let mut characters = text.char_indices();
    for _ in 0..count {
        let (index, character) = characters.next()?;
        boundary = index + character.len_utf8();
    }
    Some((text.get(..boundary)?, text.get(boundary..)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::display_kinds::MACHINERY_DISPLAY_KINDS;
    use serde_json::json;

    const HUMAN_TS: &str = "[Sat 2026-12-05 01:26:54 CST] ";
    const ISO_TS: &str = "[2026-12-05T01:26:54+0100] ";
    const WINDOWS_SPACED_TS: &str = "[Sat 2026-12-05 01:26:54 Pacific Standard Time] ";
    const WINDOWS_DOTTED_TS: &str = "[Sat 2026-12-05 01:26:54 W. Europe Standard Time] ";
    const BACKGROUND_NOTICE: &str =
        "[IMPORTANT: Background process proc_9 exited with code 1] build failed";

    fn input(value: &Value) -> UserRowInput<'_> {
        UserRowInput::from_json(value)
    }

    fn verdict(value: &Value, for_task: bool) -> UserRowProvenance {
        classify_user_row_provenance(&input(value), for_task)
    }

    #[test]
    fn timestamped_runtime_nudges_are_synthetic() {
        for prefix in ["", HUMAN_TS, ISO_TS, WINDOWS_SPACED_TS, WINDOWS_DOTTED_TS] {
            let text = format!("{prefix}{MAX_ITERATIONS_SUMMARY_REQUEST}");
            assert!(is_runtime_user_text(&text), "{prefix:?}");
            let row = json!({"role": "user", "content": text});
            let parsed = verdict(&row, false);
            assert!(parsed.is_synthetic, "{prefix:?}");
            assert_eq!(parsed.human_text, "");
        }
    }

    #[test]
    fn every_exact_runtime_nudge_and_prefix_is_recognized() {
        for text in EXACT_RUNTIME_USER_TEXTS {
            assert!(is_runtime_user_text(text), "{text}");
            assert!(is_runtime_user_text(&format!("{HUMAN_TS}{text}")));
        }
        for prefix in RUNTIME_USER_PREFIXES {
            assert!(is_runtime_user_text(&format!("{prefix}detail")), "{prefix}");
            assert!(is_runtime_user_text(&format!(
                "{WINDOWS_SPACED_TS}{prefix}rest"
            )));
        }
    }

    #[test]
    fn legacy_background_notice_shapes_are_recognized() {
        for text in [
            "[IMPORTANT: Background process proc_1 exited with code 0]",
            "[IMPORTANT: 2 background processes completed.",
            "[IMPORTANT: 2 background processes completed for this session.",
            "[IMPORTANT: 2 background process results arrived while this session was busy.",
            "[IMPORTANT: 2 background subagent delegations completed for this session.",
            "[Background process proc_1 heartbeat #3 \u{2014} still running after 10s",
        ] {
            assert!(is_runtime_user_text(&format!("{ISO_TS}{text}")), "{text}");
        }
        for text in [
            "[IMPORTANT: background process proc_1 exited with code 0]",
            "[IMPORTANT: 2 background tasks finished.",
            "[Background process  heartbeat #3 \u{2014} still running after 10s",
        ] {
            assert!(!is_runtime_user_text(text), "{text}");
        }
    }

    #[test]
    fn genuine_user_text_stays_human() {
        for text in [
            format!("Why did you say \"{MAX_ITERATIONS_SUMMARY_REQUEST}\"? Explain."),
            format!("{MAX_ITERATIONS_SUMMARY_REQUEST} and also rename the project"),
            format!("{ISO_TS}deploy log line: please fix the migration"),
            format!("{HUMAN_TS}please rename the project to hermes"),
            format!("{WINDOWS_SPACED_TS}please rename the project to hermes"),
            format!("{WINDOWS_DOTTED_TS}deploy status"),
        ] {
            assert!(!is_runtime_user_text(&text), "{text}");
        }
        let row = json!({"role": "user", "content": "deploy status"});
        assert!(!verdict(&row, false).is_synthetic);
        let notice = json!({"role": "user", "content": BACKGROUND_NOTICE});
        assert!(verdict(&notice, false).is_synthetic);
    }

    #[test]
    fn explicit_and_machinery_presentation_tags_win() {
        let literal = json!({
            "role": "user",
            "content": "Cronjob Response: this is a literal example",
            "display_metadata": {"presentation": USER_PRESENTATION},
        });
        let parsed = verdict(&literal, true);
        assert!(!parsed.is_synthetic);
        assert!(parsed.explicit_user);
        assert_eq!(
            parsed.human_text,
            "Cronjob Response: this is a literal example"
        );

        for kind in MACHINERY_DISPLAY_KINDS {
            let row = json!({"role": "user", "content": "undeclared internal notice", "display_kind": kind});
            assert!(verdict(&row, false).is_synthetic, "{kind}");
        }

        let notice = json!({
            "role": "user",
            "content": "human-looking words",
            "display_metadata": {"presentation": NOTICE_PRESENTATION},
        });
        let parsed = verdict(&notice, false);
        assert!(parsed.is_synthetic);
        assert_eq!(parsed.human_text, "");

        let overridden = json!({
            "role": "user",
            "content": "ship the release",
            "display_kind": MACHINERY_DISPLAY_KINDS[0],
            "display_metadata": {"presentation": USER_PRESENTATION},
        });
        let parsed = verdict(&overridden, true);
        assert!(!parsed.is_synthetic);
        assert_eq!(parsed.human_text, "ship the release");
    }

    #[test]
    fn merged_spans_and_prefix_project_only_human_constituents() {
        let notice = BACKGROUND_NOTICE;
        let followup = "Please apply the schema patch now";
        let content = format!("{notice}\n\n{followup}");
        let spans = json!({
            "role": "user",
            "content": content.clone(),
            "_merged_turn_spans": [[null, notice.len()], ["uid-user", followup.len()]],
        });
        let parsed = verdict(&spans, false);
        assert!(!parsed.is_synthetic);
        assert!(parsed.has_merged_human);
        assert_eq!(parsed.human_text, followup);
        assert_eq!(spans["content"].as_str(), Some(content.as_str()));

        let prefix = json!({
            "role": "user",
            "content": content.clone(),
            "_merged_turn_prefix": notice,
        });
        let parsed = verdict(&prefix, false);
        assert!(parsed.has_merged_human);
        assert_eq!(parsed.human_text, followup);

        let malformed = json!({
            "role": "user",
            "content": content,
            "_merged_turn_spans": [["uid", 999]],
            "_merged_turn_prefix": notice,
        });
        let parsed = verdict(&malformed, false);
        assert!(parsed.has_merged_human);
        assert_eq!(parsed.human_text, followup);
    }

    #[test]
    fn non_ascii_span_lengths_are_unicode_scalars() {
        let notice = BACKGROUND_NOTICE;
        let followup = "请部署";
        let content = format!("{notice}\n\n{followup}");
        let spans = json!({
            "role": "user",
            "content": content,
            "_merged_turn_spans": [[null, notice.len()], ["uid-user", followup.chars().count()]],
        });
        let parsed = verdict(&spans, false);
        assert!(parsed.has_merged_human);
        assert_eq!(parsed.human_text, followup);
    }

    #[test]
    fn delegation_results_are_context_not_task_start() {
        let text = "[ASYNC DELEGATION COMPLETED] child finished";
        assert!(!is_runtime_user_text(text));
        assert!(is_task_context_text(text));
        let row = json!({"role": "user", "content": text});
        let untasked = verdict(&row, false);
        assert!(!untasked.is_synthetic);
        assert_eq!(untasked.human_text, text);
        let tasked = verdict(&row, true);
        assert!(tasked.is_synthetic);
        assert_eq!(tasked.human_text, "");
    }

    #[test]
    fn can_fold_keeps_notices_and_delegations_separate() {
        let notice = json!({"role": "user", "content": BACKGROUND_NOTICE});
        let human = json!({"role": "user", "content": "Deploy staging"});
        let delegation = json!({"role": "user", "content": "[ASYNC DELEGATION COMPLETED] done"});

        assert!(!can_fold_user_sources(&input(&notice), &input(&human)));
        assert!(!can_fold_user_sources(&input(&human), &input(&notice)));
        assert!(!can_fold_user_sources(&input(&delegation), &input(&human)));
        assert!(!can_fold_user_sources(&input(&human), &input(&delegation)));
        assert!(can_fold_user_sources(&input(&human), &input(&human)));
    }

    #[test]
    fn can_fold_preserves_legacy_and_synthetic_wrappers() {
        let todo_content = format!("{TODO_INJECTION_HEADER}\n- task a");
        let synthetic_todo = json!({
            "role": "user",
            "content": todo_content,
            "_todo_snapshot_synthetic": true,
        });
        let notice = json!({
            "role": "user",
            "content": BACKGROUND_NOTICE,
            "display_metadata": {"presentation": "notice"},
        });
        assert!(can_fold_user_sources(
            &input(&notice),
            &input(&synthetic_todo)
        ));
        let prefixed_todo = json!({
            "role": "user",
            "content": todo_content,
            "_todo_snapshot_synthetic": true,
            "_merged_turn_prefix": "x",
        });
        assert!(!can_fold_user_sources(
            &input(&notice),
            &input(&prefixed_todo)
        ));

        let human = json!({"role": "user", "content": "Deploy staging"});
        let model_switch = json!({
            "role": "user",
            "content": EXTRA_RUNTIME_USER_PREFIXES[0],
            "display_kind": "model_switch",
        });
        let todo_row = json!({"role": "user", "content": todo_content});
        assert!(can_fold_user_sources(&input(&model_switch), &input(&human)));
        assert!(can_fold_user_sources(&input(&todo_row), &input(&human)));
    }

    #[test]
    fn summaries_and_malformed_layouts_keep_notice_provenance() {
        let summary = json!({
            "role": "user",
            "content": "anything",
            "_compressed_summary": true,
        });
        let parsed = verdict(&summary, false);
        assert!(parsed.is_synthetic);
        assert!(parsed.is_summary);
        assert_eq!(parsed.human_text, "");

        let marker = json!({
            "role": "user",
            "content": format!("{SUMMARY_OPEN}\nolder summary\n{SUMMARY_CLOSE}"),
        });
        assert!(verdict(&marker, false).is_summary);

        let notice_with_bad_spans = json!({
            "role": "user",
            "content": "notice body",
            "display_kind": MACHINERY_DISPLAY_KINDS[0],
            "display_metadata": {"presentation": NOTICE_PRESENTATION},
            "_merged_turn_spans": [["uid", 999]],
        });
        assert!(verdict(&notice_with_bad_spans, false).is_synthetic);
    }

    #[test]
    fn message_adapter_reads_typed_display_metadata() {
        let mut message = Message::user("hello");
        let mut metadata = Map::new();
        metadata.insert(PRESENTATION_KEY.to_owned(), json!(USER_PRESENTATION));
        message.display_metadata = Some(metadata);
        let parsed = classify_user_row_provenance(&UserRowInput::from_message(&message), true);
        assert!(!parsed.is_synthetic);
        assert!(parsed.explicit_user);
        assert_eq!(parsed.human_text, "hello");

        let null = Value::Null;
        let empty = UserRowInput::from_json(&null);
        let parsed = classify_user_row_provenance(&empty, false);
        assert!(!parsed.is_synthetic);
        assert_eq!(parsed.human_text, "");
    }

    #[test]
    fn summary_lookalikes_stay_human() {
        for content in [
            "[CONTEXT COMPACTION notes for my request",
            "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] Earlier turns were discussed",
            "[CONTEXT SUMMARY] missing the colon",
            "<compressed_context>unclosed",
            "<compressed_context>unclosed and never closed</compressed_context",
            "[END OF PRIOR CONTEXT \u{2014} COMPACTION SUMMARY BELOW]\n[PRIOR CONTEXT still mine]",
        ] {
            let row = json!({"role": "user", "content": content});
            let parsed = verdict(&row, true);
            assert!(!parsed.is_summary, "{content}");
            assert!(!parsed.is_synthetic, "{content}");
            assert_eq!(parsed.human_text, content, "{content}");
        }

        let explicit = json!({
            "role": "user",
            "content": "[CONTEXT COMPACTION notes for my request",
            "display_metadata": {"presentation": USER_PRESENTATION},
        });
        let parsed = verdict(&explicit, true);
        assert!(!parsed.is_summary);
        assert!(parsed.explicit_user);
        assert_eq!(
            parsed.human_text,
            "[CONTEXT COMPACTION notes for my request"
        );

        let explicit_unclosed = json!({
            "role": "user",
            "content": "<compressed_context>unclosed",
            "display_metadata": {"presentation": USER_PRESENTATION},
        });
        let parsed = verdict(&explicit_unclosed, false);
        assert!(!parsed.is_summary);
        assert!(parsed.explicit_user);
        assert_eq!(parsed.human_text, "<compressed_context>unclosed");
    }

    #[test]
    fn exact_upstream_summary_shapes_are_summaries() {
        let handoff_em_dash = "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] Earlier turns were \
compacted into this handoff";
        let handoff_ascii_dash = "[CONTEXT COMPACTION - REFERENCE ONLY] Earlier turns were \
compacted into this handoff";
        let merged_em_dash = format!(
            "[PRIOR CONTEXT]\nolder notes\n[END OF PRIOR CONTEXT \u{2014} COMPACTION SUMMARY \
BELOW]\n{handoff_em_dash}"
        );
        let merged_ascii_dash = format!(
            "[PRIOR CONTEXT]\nolder notes\n[END OF PRIOR CONTEXT - COMPACTION SUMMARY BELOW]\n\
{handoff_ascii_dash}"
        );
        for content in [
            format!("{SUMMARY_OPEN}\nolder summary\n{SUMMARY_CLOSE}"),
            format!("\n  {handoff_em_dash}"),
            handoff_ascii_dash.to_owned(),
            "[CONTEXT SUMMARY]: earlier turns".to_owned(),
            "[END OF PRIOR CONTEXT \u{2014} COMPACTION SUMMARY BELOW]\n[CONTEXT SUMMARY]: turns"
                .to_owned(),
            merged_em_dash,
            merged_ascii_dash,
        ] {
            let row = json!({"role": "user", "content": content});
            let parsed = verdict(&row, true);
            assert!(parsed.is_summary, "{content}");
            assert!(parsed.is_synthetic, "{content}");
            assert_eq!(parsed.human_text, "", "{content}");
        }
    }

    #[test]
    fn structured_content_never_projects_merged_layouts() {
        let notice = BACKGROUND_NOTICE;
        let followup = "Please apply the schema patch now";
        let content = format!("{notice}\n\n{followup}");
        let spans = json!([
            [null, notice.chars().count()],
            ["uid-user", followup.chars().count()],
        ]);

        let string_row = json!({
            "role": "user",
            "content": content,
            "_merged_turn_spans": spans,
        });
        let parsed = verdict(&string_row, false);
        assert!(parsed.has_merged_human);
        assert_eq!(parsed.human_text, followup);
        assert!(!parsed.is_synthetic);

        let parts_row = json!({
            "role": "user",
            "content": [content],
            "_merged_turn_spans": spans,
        });
        let parsed = verdict(&parts_row, false);
        assert!(!parsed.has_merged_human);
        assert!(parsed.is_synthetic);
        assert_eq!(parsed.human_text, "");

        let prefix_row = json!({
            "role": "user",
            "content": [content],
            "_merged_turn_prefix": notice,
        });
        let parsed = verdict(&prefix_row, false);
        assert!(!parsed.has_merged_human);
        assert!(parsed.is_synthetic);
        assert_eq!(parsed.human_text, "");
    }

    #[test]
    fn message_adapter_reads_merged_turn_metadata() {
        let notice = BACKGROUND_NOTICE;
        let followup = "Please apply the schema patch now";
        let content = format!("{notice}\n\n{followup}");
        let spans = json!([
            [null, notice.chars().count()],
            ["uid-user", followup.chars().count()],
        ]);
        for (key, value) in [
            (MERGED_TURN_SPANS, spans),
            (MERGED_TURN_PREFIX, json!(notice)),
        ] {
            let mut message = Message::user(content.clone());
            let mut metadata = Map::new();
            metadata.insert(key.to_owned(), value);
            message.display_metadata = Some(metadata);
            let input = UserRowInput::from_message(&message);
            assert_eq!(input.has_merged_turn_prefix, key == MERGED_TURN_PREFIX);
            let parsed = classify_user_row_provenance(&input, true);
            assert!(parsed.has_merged_human, "{key}");
            assert!(!parsed.is_synthetic, "{key}");
            assert_eq!(parsed.human_text, followup, "{key}");
        }

        let mut message = Message::user(content);
        let mut metadata = Map::new();
        metadata.insert(MERGED_TURN_PREFIX.to_owned(), json!(7));
        message.display_metadata = Some(metadata);
        let input = UserRowInput::from_message(&message);
        assert!(input.has_merged_turn_prefix);
        assert!(input.merged_turn_prefix.is_none());
        let parsed = classify_user_row_provenance(&input, true);
        assert!(!parsed.has_merged_human);
        assert!(parsed.is_synthetic);
    }

    #[test]
    fn python_information_separators_keep_timestamped_notices_runtime() {
        let separators = "\u{001C}\u{001D}\u{001E}\u{001F}";
        for prefix in [HUMAN_TS, ISO_TS, WINDOWS_SPACED_TS] {
            let prefix = prefix.trim_end();
            let text = format!("{prefix}{separators}{BACKGROUND_NOTICE}");
            assert!(is_runtime_user_text(&text), "{text}");
            let row = json!({"role": "user", "content": text});
            let parsed = verdict(&row, false);
            assert!(parsed.is_synthetic, "{text}");
            assert_eq!(parsed.human_text, "");
        }
    }

    #[test]
    fn unicode_digit_timestamps_keep_notices_runtime() {
        let fullwidth = "[Sat \u{FF12}\u{FF10}\u{FF12}\u{FF16}-\u{FF11}\u{FF12}-\u{FF10}\u{FF15} \
\u{FF10}\u{FF11}:\u{FF12}\u{FF16}:\u{FF15}\u{FF14} UTC]";
        for separator in [" ", "\u{001C}\u{001D}\u{001E}\u{001F}"] {
            let text = format!("{fullwidth}{separator}{BACKGROUND_NOTICE}");
            assert!(is_runtime_user_text(&text), "{text}");
            let row = json!({"role": "user", "content": text});
            let parsed = verdict(&row, false);
            assert!(parsed.is_synthetic, "{text}");
            assert_eq!(parsed.human_text, "");
        }
    }
}
