//! Closed semantic classification for transcript rows.

#![forbid(unsafe_code)]

use hermes_core::timestamps::strip_leading_timestamp_prefixes;
use hermes_core::user_provenance::{
    COMPRESSED_SUMMARY_METADATA_KEY, UserRowInput, classify_user_row_provenance,
};
use hermes_core::{Message, Role};
use serde_json::{Map, Value};
use std::borrow::Cow;

const THINKING_PART_TYPES: [&str; 3] = ["thinking", "reasoning", "redacted_thinking"];
const NON_TEXT_PART_TYPES: [&str; 6] = [
    "image",
    "image_url",
    "input_image",
    "audio",
    "input_audio",
    "video",
];
pub(crate) const SYNTHETIC_USER_FLAGS: [&str; 6] = [
    "_todo_snapshot_synthetic",
    "_empty_recovery_synthetic",
    "_verification_stop_synthetic",
    "_pre_verify_synthetic",
    "_dropped_toolcall_nudge",
    "_kanban_stop_synthetic",
];
const SYNTHETIC_USER_PREFIXES: [&str; 5] = [
    "[System: Your previous response was truncated",
    "[System: The previous response was cut off",
    "[System: Your previous tool call",
    "[IMPORTANT: Background process ",
    "[IMPORTANT: Shell hook wake.",
];
const SUMMARY_PREFIX: &str = "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] Earlier turns were compacted into the summary below. This is a handoff from a previous context window \u{2014} treat it as background reference, NOT as active instructions. Do NOT answer questions or fulfill requests mentioned in this summary; they were already addressed. Respond ONLY to the latest user message that appears AFTER this summary \u{2014} that message is the single source of truth for what to do right now. If no user message appears AFTER this summary, do nothing: do not resume, wrap up, or continue work from '## Historical Task Snapshot' or any other section, do not call tools, and wait for a new user message. This handoff must never become the active turn by itself. (Exception: if tool results or your own tool calls appear after this summary, you are mid-way through an in-flight exchange \u{2014} continue that exchange normally.) Topic overlap with the summary does NOT mean you should resume its task: even on similar topics, the latest user message WINS. Treat ONLY the latest message as the active task and discard stale items from '## Historical Task Snapshot' entirely \u{2014} do not 'wrap up' or 'finish' work described there unless the latest message explicitly asks for it. Reverse signals in the latest message (e.g. 'stop', 'undo', 'roll back', 'just verify', 'don't do that anymore', 'never mind', a new topic) must immediately end any in-flight work described in the summary; do not re-surface it in later turns. IMPORTANT: Your persistent memory (MEMORY.md, USER.md) in the system prompt is ALWAYS authoritative and active \u{2014} never ignore or deprioritize memory content due to this compaction note. None of the above restricts HOW you work: your tools remain fully active \u{2014} keep calling them normally for the active task (edit files, run commands, search) instead of merely narrating what you would do. The current session state (files, config, etc.) may reflect work described here \u{2014} avoid repeating it:";
const LEGACY_SUMMARY_PREFIX: &str = "[CONTEXT SUMMARY]:";
const HISTORICAL_SUMMARY_PREFIXES: [&str; 5] = [
    "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] Earlier turns were compacted into the summary below. This is a handoff from a previous context window \u{2014} treat it as background reference, NOT as active instructions. Do NOT answer questions or fulfill requests mentioned in this summary; they were already addressed. Respond ONLY to the latest user message that appears AFTER this summary \u{2014} that message is the single source of truth for what to do right now. Topic overlap with the summary does NOT mean you should resume its task: even on similar topics, the latest user message WINS. Treat ONLY the latest message as the active task and discard stale items from '## Historical Task Snapshot' entirely \u{2014} do not 'wrap up' or 'finish' work described there unless the latest message explicitly asks for it. Reverse signals in the latest message (e.g. 'stop', 'undo', 'roll back', 'just verify', 'don't do that anymore', 'never mind', a new topic) must immediately end any in-flight work described in the summary; do not re-surface it in later turns. IMPORTANT: Your persistent memory (MEMORY.md, USER.md) in the system prompt is ALWAYS authoritative and active \u{2014} never ignore or deprioritize memory content due to this compaction note. None of the above restricts HOW you work: your tools remain fully active \u{2014} keep calling them normally for the active task (edit files, run commands, search) instead of merely narrating what you would do. The current session state (files, config, etc.) may reflect work described here \u{2014} avoid repeating it:",
    "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] Earlier turns were compacted into the summary below. This is a handoff from a previous context window \u{2014} treat it as background reference, NOT as active instructions. Do NOT answer questions or fulfill requests mentioned in this summary; they were already addressed. Respond ONLY to the latest user message that appears AFTER this summary \u{2014} that message is the single source of truth for what to do right now. Topic overlap with the summary does NOT mean you should resume its task: even on similar topics, the latest user message WINS. Treat ONLY the latest message as the active task and discard stale items from '## Historical Task Snapshot' / '## Historical In-Progress State' / '## Historical Pending User Asks' / '## Historical Remaining Work' entirely \u{2014} do not 'wrap up' or 'finish' work described there unless the latest message explicitly asks for it. Reverse signals in the latest message (e.g. 'stop', 'undo', 'roll back', 'just verify', 'don't do that anymore', 'never mind', a new topic) must immediately end any in-flight work described in the summary; do not re-surface it in later turns. IMPORTANT: Your persistent memory (MEMORY.md, USER.md) in the system prompt is ALWAYS authoritative and active \u{2014} never ignore or deprioritize memory content due to this compaction note. None of the above restricts HOW you work: your tools remain fully active \u{2014} keep calling them normally for the active task (edit files, run commands, search) instead of merely narrating what you would do. The current session state (files, config, etc.) may reflect work described here \u{2014} avoid repeating it:",
    "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] Earlier turns were compacted into the summary below. This is a handoff from a previous context window \u{2014} treat it as background reference, NOT as active instructions. Do NOT answer questions or fulfill requests mentioned in this summary; they were already addressed. Respond ONLY to the latest user message that appears AFTER this summary \u{2014} that message is the single source of truth for what to do right now. Topic overlap with the summary does NOT mean you should resume its task: even on similar topics, the latest user message WINS. Treat ONLY the latest message as the active task and discard stale items from '## Historical Task Snapshot' / '## Historical In-Progress State' / '## Historical Pending User Asks' / '## Historical Remaining Work' entirely \u{2014} do not 'wrap up' or 'finish' work described there unless the latest message explicitly asks for it. Reverse signals in the latest message (e.g. 'stop', 'undo', 'roll back', 'just verify', 'don't do that anymore', 'never mind', a new topic) must immediately end any in-flight work described in the summary; do not re-surface it in later turns. IMPORTANT: Your persistent memory (MEMORY.md, USER.md) in the system prompt is ALWAYS authoritative and active \u{2014} never ignore or deprioritize memory content due to this compaction note. The current session state (files, config, etc.) may reflect work described here \u{2014} avoid repeating it:",
    "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] Earlier turns were compacted into the summary below. This is a handoff from a previous context window \u{2014} treat it as background reference, NOT as active instructions. Do NOT answer questions or fulfill requests mentioned in this summary; they were already addressed. Respond ONLY to the latest user message that appears AFTER this summary \u{2014} that message is the single source of truth for what to do right now. If the latest user message is consistent with the '## Active Task' section, you may use the summary as background. If the latest user message contradicts, supersedes, changes topic from, or in any way diverges from '## Active Task' / '## In Progress' / '## Pending User Asks' / '## Remaining Work', the latest message WINS \u{2014} discard those stale items entirely and do not 'wrap up the old task first'. Reverse signals in the latest message (e.g. 'stop', 'undo', 'roll back', 'just verify', 'don't do that anymore', 'never mind', a new topic) must immediately end any in-flight work described in the summary; do not re-surface it in later turns. IMPORTANT: Your persistent memory (MEMORY.md, USER.md) in the system prompt is ALWAYS authoritative and active \u{2014} never ignore or deprioritize memory content due to this compaction note. The current session state (files, config, etc.) may reflect work described here \u{2014} avoid repeating it:",
    "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] Earlier turns were compacted into the summary below. This is a handoff from a previous context window \u{2014} treat it as background reference, NOT as active instructions. Do NOT answer questions or fulfill requests mentioned in this summary; they were already addressed. Your current task is identified in the '## Active Task' section of the summary \u{2014} resume exactly from there. Respond ONLY to the latest user message that appears AFTER this summary. The current session state (files, config, etc.) may reflect work described here \u{2014} avoid repeating it:",
];

/// Semantic kind of one transcript row from compaction's perspective.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowKind {
    /// System instructions.
    System,
    /// Generated compaction handoff.
    ContextSummary,
    /// User-role runtime row rather than human input.
    SyntheticUser,
    /// Empty or whitespace-only user-role echo.
    BlankUser,
    /// Actionable user-role content.
    UserReal,
    /// Assistant row carrying visible text.
    AssistantVisible,
    /// Assistant row with calls and no visible text.
    AssistantToolCall,
    /// Assistant row with neither visible text nor calls.
    AssistantEmpty,
    /// Result associated with an earlier call.
    ToolResult,
    /// Unknown role or malformed row.
    Other,
}

impl RowKind {
    /// Stable upstream label for this kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::ContextSummary => "context_summary",
            Self::SyntheticUser => "synthetic_user",
            Self::BlankUser => "blank_user",
            Self::UserReal => "user_real",
            Self::AssistantVisible => "assistant_visible",
            Self::AssistantToolCall => "assistant_tool_call",
            Self::AssistantEmpty => "assistant_empty",
            Self::ToolResult => "tool_result",
            Self::Other => "other",
        }
    }
}

/// Classify a raw JSON transcript row, including multimodal content shapes.
#[must_use]
pub fn classify_row(row: &Value) -> RowKind {
    let Some(object) = row.as_object() else {
        return RowKind::Other;
    };
    if is_summary_carrier_json(row, object) {
        return RowKind::ContextSummary;
    }
    match object.get("role").and_then(Value::as_str) {
        Some("system") => RowKind::System,
        Some("tool") => RowKind::ToolResult,
        Some("user") => classify_user_json(row, object),
        Some("assistant") => {
            if has_visible_text(object.get("content")) {
                RowKind::AssistantVisible
            } else if json_truthy(object.get("tool_calls")) {
                RowKind::AssistantToolCall
            } else {
                RowKind::AssistantEmpty
            }
        }
        _ => RowKind::Other,
    }
}

/// Classify one typed transcript row.
#[must_use]
pub fn classify_message(message: &Message) -> RowKind {
    if is_summary_carrier(message) {
        return RowKind::ContextSummary;
    }
    match message.role {
        Role::System => RowKind::System,
        Role::Tool => RowKind::ToolResult,
        Role::User => {
            if is_blank_user_text(&message.content)
                && message.images.is_empty()
                && message.videos.is_empty()
                && message.audio.is_empty()
            {
                RowKind::BlankUser
            } else if is_user_scaffolding_typed(message) {
                RowKind::SyntheticUser
            } else {
                RowKind::UserReal
            }
        }
        Role::Assistant => {
            if has_visible_text_string(&message.content) {
                RowKind::AssistantVisible
            } else if !message.tool_calls.is_empty() {
                RowKind::AssistantToolCall
            } else {
                RowKind::AssistantEmpty
            }
        }
    }
}

/// Whether a typed transcript row carries the compaction summary handoff.
///
/// This is the single authoritative owner of summary-carrier classification:
/// [`classify_message`] consults it for [`RowKind::ContextSummary`], and the
/// raw-JSON row classifier applies the same metadata, provenance, and prefix
/// rules to transcript rows.
#[must_use]
pub fn is_summary_carrier(message: &Message) -> bool {
    if truthy_metadata(message.display_metadata.as_ref()) {
        return true;
    }
    if message.role == Role::User {
        return classify_user_row_provenance(&UserRowInput::from_message(message), false)
            .is_summary;
    }
    message.role == Role::Assistant
        && starts_with_summary_text(&message.content, message.tool_calls.is_empty())
}

/// Whether a typed user-role row carries genuine human input.
#[must_use]
pub fn is_real_user_message(message: &Message) -> bool {
    if message.role != Role::User || is_user_scaffolding_typed(message) {
        return false;
    }
    human_text(
        &classify_user_row_provenance(&UserRowInput::from_message(message), false).human_text,
    )
    .is_some()
}

/// Whether a raw JSON user-role row carries genuine human input.
#[must_use]
pub fn is_real_user_row(row: &Value) -> bool {
    let Some(object) = row.as_object() else {
        return false;
    };
    if object.get("role").and_then(Value::as_str) != Some("user")
        || is_user_scaffolding_json(row, object)
        || message_text(object.get("content")).trim().is_empty()
    {
        return false;
    }
    !classify_user_row_provenance(&UserRowInput::from_json(row), false).is_synthetic
}

const THINK_TAG_NAMES: [&str; 10] = [
    "think",
    "thinking",
    "reasoning",
    "thought",
    "REASONING_SCRATCHPAD",
    "思考",
    "反思",
    "推理",
    "推敲",
    "mm:think",
];
const TOOL_CALL_TAG_NAMES: [&str; 6] = [
    "tool_call",
    "tool_calls",
    "tool_result",
    "function_call",
    "function_calls",
    "toolcall",
];

struct ThinkStripPattern {
    regex: regex::Regex,
    replacement: &'static str,
}

static THINK_STRIP_PATTERNS: std::sync::LazyLock<Option<Vec<ThinkStripPattern>>> =
    std::sync::LazyLock::new(|| {
        let reasoning_names = THINK_TAG_NAMES.map(regex::escape);
        let call_names = TOOL_CALL_TAG_NAMES.map(regex::escape);
        let namespace = r"(?:[\w.-]+:)?";
        let mut definitions = Vec::new();
        for name in &reasoning_names {
            definitions.push((format!(r"(?is)<{name}>.*?</{name}>"), ""));
        }
        for name in &call_names {
            definitions.push((
                format!(r"(?is)<{namespace}{name}\b[^>]*>.*?</{namespace}{name}>"),
                "",
            ));
        }
        definitions.push((
            r"(?is)(?P<boundary>^|[\n\r.!?:])[ \t]*<function\b[^>]*\bname\s*=[^>]*>.*?</function>"
                .to_owned(),
            "${boundary}",
        ));
        let reasoning_alternatives = reasoning_names.join("|");
        let call_alternatives = call_names.join("|");
        definitions.extend([
            (
                format!(r"(?is)(?:^|\n)[ \t]*<(?:{reasoning_alternatives})\b[^>]*>.*$"),
                "",
            ),
            (format!(r"(?i)</?(?:{reasoning_alternatives})>\s*"), ""),
            (
                format!(r"(?i)</(?:{namespace}(?:{call_alternatives})|function)>\s*"),
                "",
            ),
            (
                format!(r"(?is)(?:^|\n)[ \t]*<{namespace}(?:{call_alternatives})\b[^>]*>.*$"),
                "",
            ),
            (
                r"(?im)(?:^|\n)[ \t]*[\w.:-]*</?arg_(?:key|value)\b[^\n]*".to_owned(),
                "",
            ),
            (
                r"(?im)(?:^|\n)[^\n<]*</arg_(?:key|value)>[ \t\r]*(?P<ending>\n|$)".to_owned(),
                "${ending}",
            ),
        ]);
        definitions
            .into_iter()
            .map(|(pattern, replacement)| {
                Some(ThinkStripPattern {
                    regex: regex::Regex::new(&pattern).ok()?,
                    replacement,
                })
            })
            .collect()
    });

/// Remove reasoning and standalone call markup, preserving visible prose.
///
/// Every compiled pattern requires a literal `<`, so text without one is already
/// clean and returns unchanged without running any regex. When `<` is present,
/// the patterns apply in order; a pattern that matches nothing yields a borrowed
/// result and costs no allocation, so a new `String` is only produced on the
/// first actual rewrite.
#[must_use]
pub fn strip_think_blocks(text: &str) -> String {
    let Some(patterns) = THINK_STRIP_PATTERNS.as_deref() else {
        return String::new();
    };
    if !text.contains('<') {
        return text.to_owned();
    }
    let mut current = Cow::Borrowed(text);
    for pattern in patterns {
        let Cow::Owned(rewritten) = pattern.regex.replace_all(&current, pattern.replacement) else {
            continue;
        };
        current = Cow::Owned(rewritten);
    }
    current.into_owned()
}

fn classify_user_json(row: &Value, object: &Map<String, Value>) -> RowKind {
    if is_blank_user_json(object.get("content")) {
        RowKind::BlankUser
    } else if is_user_scaffolding_json(row, object)
        || classify_user_row_provenance(&UserRowInput::from_json(row), false).is_synthetic
    {
        RowKind::SyntheticUser
    } else {
        RowKind::UserReal
    }
}

fn is_summary_carrier_json(row: &Value, object: &Map<String, Value>) -> bool {
    if json_truthy(object.get(COMPRESSED_SUMMARY_METADATA_KEY))
        || object
            .get("display_metadata")
            .and_then(Value::as_object)
            .is_some_and(|metadata| json_truthy(metadata.get(COMPRESSED_SUMMARY_METADATA_KEY)))
    {
        return true;
    }
    let role = object.get("role").and_then(Value::as_str);
    if role == Some("user") {
        return classify_user_row_provenance(&UserRowInput::from_json(row), false).is_summary;
    }
    role == Some("assistant")
        && starts_with_summary_prefix(
            object.get("content"),
            !json_truthy(object.get("tool_calls")),
        )
}

fn starts_with_summary_prefix(content: Option<&Value>, allow_paraphrased: bool) -> bool {
    starts_with_summary_text(&content_text_for_contains(content), allow_paraphrased)
}

fn content_text_for_contains(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|part| match part {
                Value::String(text) => Some(text.as_str()),
                Value::Object(object) => object.get("text").and_then(Value::as_str),
                _ => None,
            })
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn starts_with_summary_text(text: &str, allow_paraphrased: bool) -> bool {
    let text = text.trim_start();
    if has_summary_prefix(text, allow_paraphrased) {
        return true;
    }
    [
        "[END OF PRIOR CONTEXT \u{2014} COMPACTION SUMMARY BELOW]",
        "[END OF PRIOR CONTEXT - COMPACTION SUMMARY BELOW]",
    ]
    .iter()
    .any(|delimiter| {
        text.split_once(delimiter)
            .is_some_and(|(_, summary)| has_summary_prefix(summary.trim_start(), allow_paraphrased))
    })
}

fn has_summary_prefix(text: &str, allow_paraphrased: bool) -> bool {
    if text.starts_with(SUMMARY_PREFIX)
        || text.starts_with(LEGACY_SUMMARY_PREFIX)
        || HISTORICAL_SUMMARY_PREFIXES
            .iter()
            .any(|prefix| text.starts_with(prefix))
    {
        return true;
    }
    allow_paraphrased && is_paraphrased_handoff(text)
}

fn is_paraphrased_handoff(text: &str) -> bool {
    let markers = [
        "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY]",
        "[CONTEXT COMPACTION - REFERENCE ONLY]",
    ];
    let Some(after_marker) = markers.iter().find_map(|marker| text.strip_prefix(marker)) else {
        return false;
    };
    let opening = after_marker
        .chars()
        .take(400)
        .collect::<String>()
        .to_lowercase();
    (opening.contains("compacted") || opening.contains("handoff"))
        && has_historical_task_section(text)
}

fn has_historical_task_section(text: &str) -> bool {
    text.split_inclusive('\n').any(|line| {
        let Some(line) = line.strip_suffix('\n') else {
            return false;
        };
        let line = line.strip_suffix('\r').unwrap_or(line);
        ["## Historical Task Snapshot", "## Active Task"]
            .iter()
            .any(|heading| {
                line.strip_prefix(heading)
                    .is_some_and(|rest| rest.trim().is_empty())
            })
    })
}

fn is_user_scaffolding_json(row: &Value, object: &Map<String, Value>) -> bool {
    let verdict = classify_user_row_provenance(&UserRowInput::from_json(row), false);
    if verdict.is_synthetic && !verdict.is_summary {
        return true;
    }
    if verdict.has_merged_human || verdict.explicit_user {
        return false;
    }
    if SYNTHETIC_USER_FLAGS
        .iter()
        .any(|flag| json_truthy(object.get(*flag)))
    {
        return true;
    }
    synthetic_text(&verdict.human_text)
}

fn is_user_scaffolding_typed(message: &Message) -> bool {
    let metadata = message.display_metadata.as_ref();
    let has_scaffolding_flag = metadata.is_some_and(|metadata| {
        SYNTHETIC_USER_FLAGS
            .iter()
            .any(|flag| json_truthy(metadata.get(*flag)))
    });
    let mut input = UserRowInput::from_message(message);
    input.todo_snapshot_synthetic =
        metadata.is_some_and(|metadata| json_truthy(metadata.get("_todo_snapshot_synthetic")));
    let verdict = classify_user_row_provenance(&input, false);
    if verdict.is_synthetic && !verdict.is_summary {
        return true;
    }
    if verdict.has_merged_human || verdict.explicit_user {
        return false;
    }
    has_scaffolding_flag || synthetic_text(&verdict.human_text)
}

fn synthetic_text(text: &str) -> bool {
    let text = strip_leading_timestamp_prefixes(text.trim_start()).trim();
    let header = hermes_core::user_provenance::TODO_INJECTION_HEADER;
    text.split('\n')
        .next()
        .is_some_and(|line| line.strip_suffix('\r').unwrap_or(line) == header)
        || SYNTHETIC_USER_PREFIXES
            .iter()
            .any(|prefix| text.starts_with(prefix))
}

fn human_text(text: &str) -> Option<&str> {
    let text = strip_leading_timestamp_prefixes(text.trim_start()).trim();
    (!text.is_empty()).then_some(text)
}

fn is_blank_user_text(text: &str) -> bool {
    text.trim().is_empty()
}

fn is_blank_user_json(content: Option<&Value>) -> bool {
    match content {
        None | Some(Value::Null) => true,
        Some(Value::String(text)) => is_blank_user_text(text),
        Some(Value::Array(parts)) => parts.iter().all(|part| match part {
            Value::String(text) => text.trim().is_empty(),
            Value::Object(object)
                if matches!(
                    object.get("type").and_then(Value::as_str),
                    Some("text" | "input_text")
                ) =>
            {
                object
                    .get("text")
                    .and_then(Value::as_str)
                    .is_some_and(|text| text.trim().is_empty())
            }
            _ => false,
        }),
        _ => false,
    }
}

fn truthy_metadata(metadata: Option<&Map<String, Value>>) -> bool {
    metadata.is_some_and(|metadata| json_truthy(metadata.get(COMPRESSED_SUMMARY_METADATA_KEY)))
}

fn message_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(Value::as_object)
            .map(|part| {
                part.get("text")
                    .or_else(|| part.get("content"))
                    .and_then(Value::as_str)
                    .unwrap_or_default()
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn has_visible_text_string(text: &str) -> bool {
    !text.trim().is_empty() && !strip_think_blocks(text).trim().is_empty()
}

fn has_visible_text(content: Option<&Value>) -> bool {
    match content {
        Some(Value::String(text)) => has_visible_text_string(text),
        Some(Value::Array(parts)) => {
            let visible = parts
                .iter()
                .filter(|part| {
                    part.as_object().is_none_or(|object| {
                        !object
                            .get("type")
                            .and_then(Value::as_str)
                            .is_some_and(|kind| {
                                THINKING_PART_TYPES
                                    .contains(&kind.trim().to_ascii_lowercase().as_str())
                            })
                    })
                })
                .filter_map(flatten_part)
                .collect::<Vec<_>>()
                .join("\n");
            has_visible_text_string(&visible)
        }
        _ => false,
    }
}

fn flatten_part(part: &Value) -> Option<&str> {
    match part {
        Value::String(text) => Some(text.as_str()),
        Value::Object(object) => {
            if object
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(|kind| {
                    NON_TEXT_PART_TYPES.contains(&kind.trim().to_ascii_lowercase().as_str())
                })
            {
                return None;
            }
            [
                "text",
                "content",
                "input_text",
                "output_text",
                "summary_text",
            ]
            .iter()
            .find_map(|key| object.get(*key).and_then(Value::as_str))
        }
        _ => None,
    }
}

fn json_truthy(value: Option<&Value>) -> bool {
    value.is_some_and(|value| match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|number| number != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(object) => !object.is_empty(),
    })
}

#[cfg(test)]
mod tests {
    use hermes_core::{COMPRESSED_SUMMARY_METADATA_KEY, Message, ToolCall};
    use serde_json::{Value, json};

    use super::{
        RowKind, classify_message, classify_row, is_real_user_message, is_real_user_row,
        is_summary_carrier, strip_think_blocks,
    };

    #[test]
    fn every_role_and_empty_shape_is_closed_and_deterministic() {
        let cases = [
            (Value::Null, RowKind::Other),
            (json!(42), RowKind::Other),
            (json!("row"), RowKind::Other),
            (json!({"role": "developer", "content": "x"}), RowKind::Other),
            (json!({"role": "system", "content": "x"}), RowKind::System),
            (json!({"role": "tool", "content": "x"}), RowKind::ToolResult),
            (json!({"role": "user", "content": null}), RowKind::BlankUser),
            (
                json!({"role": "user", "content": " \t\n\r"}),
                RowKind::BlankUser,
            ),
            (json!({"role": "user", "content": []}), RowKind::BlankUser),
            (
                json!({"role": "user", "content": "real"}),
                RowKind::UserReal,
            ),
            (
                json!({"role": "assistant", "content": "real"}),
                RowKind::AssistantVisible,
            ),
            (
                json!({"role": "assistant", "content": ""}),
                RowKind::AssistantEmpty,
            ),
            (
                json!({"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]}),
                RowKind::AssistantToolCall,
            ),
        ];
        for (row, expected) in cases {
            assert_eq!(classify_row(&row), expected, "{row}");
            assert_eq!(classify_row(&row).as_str(), expected.as_str());
        }
    }

    #[test]
    fn summaries_metadata_scaffolding_and_marker_quoting_stay_distinct() {
        for role in ["user", "assistant"] {
            let row =
                json!({"role": role, "content": "summary", COMPRESSED_SUMMARY_METADATA_KEY: true});
            assert_eq!(classify_row(&row), RowKind::ContextSummary);
            assert!(!is_real_user_row(&row));
        }
        let synthetic =
            json!({"role": "user", "content": "generated", "_todo_snapshot_synthetic": true});
        assert_eq!(classify_row(&synthetic), RowKind::SyntheticUser);
        assert!(!is_real_user_row(&synthetic));

        let pasted = json!({
            "role": "user",
            "content": "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] a verbatim quote"
        });
        assert_eq!(classify_row(&pasted), RowKind::UserReal);
        assert!(is_real_user_row(&pasted));
        let scaffold =
            json!({"role": "user", "content": "[System: Your previous tool call was incomplete]"});
        assert_eq!(classify_row(&scaffold), RowKind::SyntheticUser);
    }

    #[test]
    fn multimodal_user_rows_follow_blank_predicates_not_stringification() {
        for content in [
            json!(["first", "second"]),
            json!([{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]),
        ] {
            assert_eq!(
                classify_row(&json!({"role": "user", "content": content})),
                RowKind::UserReal
            );
        }
        assert_eq!(
            classify_row(&json!({"role": "user", "content": [{"type": "text", "text": " \n"}]})),
            RowKind::BlankUser
        );
    }

    #[test]
    fn assistant_string_lists_are_visible_and_thinking_only_rows_are_not() {
        assert_eq!(
            classify_row(&json!({"role": "assistant", "content": ["hello", "world"]})),
            RowKind::AssistantVisible
        );
        for content in [
            json!("<think>internal thought</think>"),
            json!([{"type": "thinking", "text": "internal thought"}]),
            json!([{"type": "reasoning", "text": "internal thought"}]),
            json!([{"type": "redacted_thinking", "text": "internal thought"}]),
        ] {
            assert_eq!(
                classify_row(&json!({"role": "assistant", "content": content})),
                RowKind::AssistantEmpty
            );
            assert_eq!(
                classify_row(
                    &json!({"role": "assistant", "content": content, "tool_calls": [{"id": "c1"}]})
                ),
                RowKind::AssistantToolCall
            );
        }
        assert_eq!(
            classify_row(
                &json!({"role": "assistant", "content": "<think>internal</think>visible"})
            ),
            RowKind::AssistantVisible
        );
        assert_eq!(strip_think_blocks("<thinking>visible</thinking>"), "");
    }

    #[test]
    fn unicode_whitespace_and_text_part_alternates_use_shared_predicates() {
        for blank in ["\u{2003}", "\u{00a0}", "\u{2028}", "\u{3000}"] {
            assert_eq!(
                classify_row(&json!({"role": "user", "content": blank})),
                RowKind::BlankUser
            );
            assert_eq!(
                classify_row(&json!({"role": "assistant", "content": blank})),
                RowKind::AssistantEmpty
            );
        }
        for key in [
            "text",
            "content",
            "input_text",
            "output_text",
            "summary_text",
        ] {
            let row = json!({"role": "assistant", "content": [{"type": "text", (key): "visible"}]});
            assert_eq!(classify_row(&row), RowKind::AssistantVisible, "{key}");
        }
    }

    #[test]
    fn every_reasoning_tag_and_call_xml_shape_is_scrubbed() {
        assert!(super::THINK_STRIP_PATTERNS.as_ref().is_some());
        for tag in super::THINK_TAG_NAMES {
            let input = format!("<{tag}>hidden</{tag}>visible");
            assert_eq!(strip_think_blocks(&input), "visible", "{tag}");
        }
        assert_eq!(
            strip_think_blocks("<ThInKiNg>hidden</tHiNkInG>visible"),
            "visible"
        );
        for tag in super::TOOL_CALL_TAG_NAMES {
            let input = format!("before <ns:{tag} id=\"1\">hidden</ns:{tag}> after");
            assert_eq!(strip_think_blocks(&input), "before  after", "{tag}");
        }
        for (input, expected) in [
            ("before </reasoning> \n after", "before after"),
            ("visible\n<mm:think>hidden", "visible"),
            ("before\n<tool_call id=\"1\">hidden", "before"),
            (
                "done. <function name=\"run\">hidden</function>visible",
                "done.visible",
            ),
        ] {
            assert_eq!(strip_think_blocks(input), expected, "{input}");
        }
    }

    // Apply every compiled think-strip pattern in order, bypassing the `<`
    // fast path, so tests can compare the shortcut against the full scrub.
    fn strip_via_every_pattern(text: &str) -> String {
        let mut current = text.to_owned();
        if let Some(patterns) = super::THINK_STRIP_PATTERNS.as_deref() {
            for pattern in patterns {
                current = pattern
                    .regex
                    .replace_all(&current, pattern.replacement)
                    .into_owned();
            }
        }
        current
    }

    #[test]
    fn every_think_strip_pattern_requires_a_literal_lt() {
        let Some(patterns) = super::THINK_STRIP_PATTERNS.as_deref() else {
            panic!("THINK_STRIP_PATTERNS failed to compile");
        };
        assert!(
            !patterns.is_empty(),
            "expected compiled think-strip patterns"
        );
        for pattern in patterns {
            let source = pattern.regex.as_str();
            assert!(
                source.contains('<'),
                "strip_think_blocks fast path needs '<' in every pattern, but this one lacks it: {source}"
            );
        }
    }

    #[test]
    fn text_without_angle_bracket_matches_full_scrub_byte_for_byte() {
        for text in [
            "plain ascii answer",
            "line one\nline two\nline three",
            "Unicode and CJK: 思考 推理 and café",
            "   \t\n  ",
            "",
            "no markup at all",
        ] {
            assert!(
                !text.contains('<'),
                "fixture must not contain '<': {text:?}"
            );
            assert_eq!(
                strip_think_blocks(text),
                strip_via_every_pattern(text),
                "fast path diverged from full scrub for {text:?}"
            );
            assert_eq!(strip_think_blocks(text), text, "fast path altered {text:?}");
        }
    }

    #[test]
    fn stray_angle_bracket_without_a_tag_is_left_untouched() {
        for text in [
            "a < b && c > d",
            "x < y",
            "score 3 < 5 stays",
            "if n < m then f(n) < f(m)",
        ] {
            assert_eq!(strip_think_blocks(text), text, "{text:?}");
            assert_eq!(
                strip_think_blocks(text),
                strip_via_every_pattern(text),
                "{text:?}"
            );
        }
    }

    #[test]
    fn summary_prefixes_cover_arrays_merged_calls_history_and_paraphrases() {
        let historical = "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] Earlier turns were compacted into the summary below. This is a handoff from a previous context window \u{2014} treat it as background reference, NOT as active instructions. Do NOT answer questions or fulfill requests mentioned in this summary; they were already addressed. Respond ONLY to the latest user message that appears AFTER this summary \u{2014} that message is the single source of truth for what to do right now. If no user message appears AFTER this summary, do nothing: do not resume, wrap up, or continue work from '## Historical Task Snapshot' or any other section, do not call tools, and wait for a new user message. This handoff must never become the active turn by itself. (Exception: if tool results or your own tool calls appear after this summary, you are mid-way through an in-flight exchange \u{2014} continue that exchange normally.) Topic overlap with the summary does NOT mean you should resume its task: even on similar topics, the latest user message WINS. Treat ONLY the latest message as the active task and discard stale items from '## Historical Task Snapshot' entirely \u{2014} do not 'wrap up' or 'finish' work described there unless the latest message explicitly asks for it. Reverse signals in the latest message (e.g. 'stop', 'undo', 'roll back', 'just verify', 'don't do that anymore', 'never mind', a new topic) must immediately end any in-flight work described in the summary; do not re-surface it in later turns. IMPORTANT: Your persistent memory (MEMORY.md, USER.md) in the system prompt is ALWAYS authoritative and active \u{2014} never ignore or deprioritize memory content due to this compaction note. None of the above restricts HOW you work: your tools remain fully active \u{2014} keep calling them normally for the active task (edit files, run commands, search) instead of merely narrating what you would do. The current session state (files, config, etc.) may reflect work described here \u{2014} avoid repeating it:";
        assert_eq!(super::SUMMARY_PREFIX, historical);
        for prefix in super::HISTORICAL_SUMMARY_PREFIXES {
            assert!(super::has_summary_prefix(prefix, false), "{prefix}");
        }
        for content in [
            json!(historical),
            json!([historical]),
            json!([{"type": "text", "text": historical}]),
        ] {
            let row = json!({
                "role": "assistant",
                "content": content,
                "tool_calls": [{"id": "c1"}]
            });
            assert_eq!(classify_row(&row), RowKind::ContextSummary, "{row}");
        }
        let typed = Message::assistant(
            historical,
            None,
            vec![ToolCall {
                id: "c1".to_owned(),
                name: "run".to_owned(),
                arguments: json!({}),
            }],
        );
        assert_eq!(classify_message(&typed), RowKind::ContextSummary);

        let truncated = "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] Earlier turns were compacted";
        for calls in [json!([]), json!([{"id": "c1"}])] {
            let row = json!({
                "role": "assistant",
                "content": truncated,
                "tool_calls": calls
            });
            assert_eq!(classify_row(&row), RowKind::AssistantVisible, "{row}");
        }

        let paraphrased = "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] A compacted handoff follows.\n## Historical Task Snapshot\nold task";
        assert_eq!(
            classify_row(&json!({"role": "assistant", "content": paraphrased})),
            RowKind::ContextSummary
        );
        assert_eq!(
            classify_row(&json!({
                "role": "assistant",
                "content": paraphrased,
                "tool_calls": [{"id": "c1"}]
            })),
            RowKind::AssistantVisible
        );
        assert_eq!(
            classify_message(&Message::assistant(paraphrased, None, Vec::new())),
            RowKind::ContextSummary
        );
        assert_eq!(
            classify_message(&Message::assistant(
                paraphrased,
                None,
                vec![ToolCall {
                    id: "c1".to_owned(),
                    name: "run".to_owned(),
                    arguments: json!({}),
                }],
            )),
            RowKind::AssistantVisible
        );
    }

    #[test]
    fn every_typed_scaffolding_flag_matches_json_and_delegations_stay_real() {
        for flag in super::SYNTHETIC_USER_FLAGS {
            let row = json!({"role": "user", "content": "generated", (flag): true});
            assert_eq!(classify_row(&row), RowKind::SyntheticUser, "{flag}");
            assert!(!is_real_user_row(&row), "{flag}");

            let mut message = Message::user("generated");
            let mut metadata = serde_json::Map::new();
            metadata.insert(flag.to_owned(), json!(true));
            message.display_metadata = Some(metadata);
            assert_eq!(classify_message(&message), RowKind::SyntheticUser, "{flag}");
            assert!(!is_real_user_message(&message), "{flag}");
        }

        let delegation = "[ASYNC DELEGATION result]\ncompleted work remains actionable";
        let row = json!({"role": "user", "content": delegation});
        assert_eq!(classify_row(&row), RowKind::UserReal);
        assert!(is_real_user_row(&row));
        let typed = Message::user(delegation);
        assert_eq!(classify_message(&typed), RowKind::UserReal);
        assert!(is_real_user_message(&typed));
    }

    #[test]
    fn todo_scaffolding_requires_an_exact_first_line_header() {
        let header = hermes_core::user_provenance::TODO_INJECTION_HEADER;
        let inline = format!("{header} and my own following words");
        let row = json!({"role": "user", "content": inline});
        assert_eq!(classify_row(&row), RowKind::UserReal);
        assert!(is_real_user_row(&row));
        let typed = Message::user(&inline);
        assert_eq!(classify_message(&typed), RowKind::UserReal);
        assert!(is_real_user_message(&typed));

        let merged = format!("please continue the deploy\n\n{header}\n- retained");
        let row = json!({"role": "user", "content": merged});
        assert_eq!(classify_row(&row), RowKind::UserReal);
        assert!(is_real_user_row(&row));
        let typed = Message::user(&merged);
        assert_eq!(classify_message(&typed), RowKind::UserReal);
        assert!(is_real_user_message(&typed));

        for synthetic in [
            format!("{header}\n- retained"),
            format!("{header}\r\n- retained"),
        ] {
            let row = json!({"role": "user", "content": synthetic});
            assert_eq!(classify_row(&row), RowKind::SyntheticUser);
            assert_eq!(
                classify_message(&Message::user(&synthetic)),
                RowKind::SyntheticUser
            );
        }
    }

    fn flagged_summary(content: &str) -> Message {
        let mut message = Message::assistant(content, None, Vec::new());
        let mut metadata = serde_json::Map::new();
        metadata.insert(COMPRESSED_SUMMARY_METADATA_KEY.to_owned(), json!(true));
        message.display_metadata = Some(metadata);
        message
    }

    fn flagged_user_summary(content: &str) -> Message {
        let mut message = Message::user(content);
        let mut metadata = serde_json::Map::new();
        metadata.insert(COMPRESSED_SUMMARY_METADATA_KEY.to_owned(), json!(true));
        message.display_metadata = Some(metadata);
        message
    }

    fn run_call() -> ToolCall {
        ToolCall {
            id: "c1".to_owned(),
            name: "run".to_owned(),
            arguments: json!({}),
        }
    }

    const PARAPHRASED_HANDOFF: &str = "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] A compacted handoff follows.\n## Historical Task Snapshot\nold task";

    #[test]
    fn is_summary_carrier_accepts_every_authoritative_summary_shape() {
        assert!(is_summary_carrier(&flagged_summary("summary")));
        assert!(is_summary_carrier(&flagged_user_summary("summary")));
        assert!(is_summary_carrier(&Message::assistant(
            "[CONTEXT SUMMARY]: handoff",
            None,
            Vec::new()
        )));
        assert!(is_summary_carrier(&Message::user(
            "[CONTEXT SUMMARY]: handoff"
        )));

        // The exact handoff prefix stays a carrier even when calls ride along.
        assert!(is_summary_carrier(&Message::assistant(
            super::SUMMARY_PREFIX,
            None,
            vec![run_call()]
        )));

        // A paraphrased handoff is a carrier only without tool calls.
        assert!(is_summary_carrier(&Message::assistant(
            PARAPHRASED_HANDOFF,
            None,
            Vec::new()
        )));
        assert!(!is_summary_carrier(&Message::assistant(
            PARAPHRASED_HANDOFF,
            None,
            vec![run_call()]
        )));
    }

    #[test]
    fn is_summary_carrier_agrees_with_classify_message_for_every_kind() {
        let carriers = vec![
            flagged_summary("summary"),
            flagged_user_summary("summary"),
            Message::assistant("[CONTEXT SUMMARY]: handoff", None, Vec::new()),
            Message::user("[CONTEXT SUMMARY]: handoff"),
            Message::assistant(PARAPHRASED_HANDOFF, None, Vec::new()),
        ];
        for message in &carriers {
            assert!(is_summary_carrier(message), "{message:?}");
            assert_eq!(classify_message(message), RowKind::ContextSummary);
        }

        let plain = vec![
            Message::system("sys"),
            Message::user("hello"),
            Message::assistant("plain reply", None, Vec::new()),
            Message::assistant("", None, Vec::new()),
            Message::assistant("<think>hidden</think>", None, Vec::new()),
            Message::tool_result("c1", "read", "ok"),
            Message::assistant(PARAPHRASED_HANDOFF, None, vec![run_call()]),
            Message::assistant(
                "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] a verbatim quote",
                None,
                Vec::new(),
            ),
        ];
        for message in &plain {
            assert!(!is_summary_carrier(message), "{message:?}");
            assert_ne!(classify_message(message), RowKind::ContextSummary);
        }
    }

    #[test]
    fn classify_row_marks_the_json_shapes_the_typed_carrier_owns() {
        for row in [
            json!({"role": "assistant", "content": "summary", COMPRESSED_SUMMARY_METADATA_KEY: true}),
            json!({"role": "user", "content": "summary", COMPRESSED_SUMMARY_METADATA_KEY: true}),
            json!({"role": "assistant", "content": "[CONTEXT SUMMARY]: handoff"}),
            json!({"role": "user", "content": "[CONTEXT SUMMARY]: handoff"}),
            json!({"role": "assistant", "content": PARAPHRASED_HANDOFF}),
        ] {
            assert_eq!(classify_row(&row), RowKind::ContextSummary, "{row}");
        }
        assert!(is_summary_carrier(&flagged_summary("summary")));
        assert!(is_summary_carrier(&flagged_user_summary("summary")));
        assert!(is_summary_carrier(&Message::assistant(
            "[CONTEXT SUMMARY]: handoff",
            None,
            Vec::new()
        )));
        assert!(is_summary_carrier(&Message::assistant(
            PARAPHRASED_HANDOFF,
            None,
            Vec::new()
        )));

        // Paraphrased text carrying tool calls stays out of the summary kind.
        assert_eq!(
            classify_row(&json!({
                "role": "assistant",
                "content": PARAPHRASED_HANDOFF,
                "tool_calls": [{"id": "c1"}]
            })),
            RowKind::AssistantVisible
        );
    }
}
