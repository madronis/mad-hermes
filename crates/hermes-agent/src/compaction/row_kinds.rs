//! Closed semantic classification for transcript rows.

#![forbid(unsafe_code)]

use hermes_core::timestamps::strip_leading_timestamp_prefixes;
use hermes_core::user_provenance::{
    COMPRESSED_SUMMARY_METADATA_KEY, TODO_INJECTION_HEADER, UserRowInput,
    classify_user_row_provenance,
};
use hermes_core::{Message, Role};
use hermes_providers::bedrock_sealed_reasoning_and_hooks_fail_closed_parity::{
    SummaryKind, classify_summary_content,
};
use regex::Regex;
use serde_json::{Map, Value};
use std::borrow::Cow;

use crate::compaction::inflight_turn::{
    API_CONTENT_METADATA_KEY, MERGED_PRIOR_CONTEXT_HEADER, MERGED_SUMMARY_DELIMITER,
    turn_request_text,
};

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

/// The continuation nudge pattern: a truncated/cut-off nudge in any tail
/// wording, closed by its own `]` or, for a nudge persisted cut short, never
/// closed. The whole text must be that one block, so user words typed after a
/// quoted nudge's `]` (or a reopened `[`) keep the row a person's turn.
static LENGTH_CONTINUATION_NUDGE: std::sync::LazyLock<Option<Regex>> = std::sync::LazyLock::new(
    || {
        Regex::new(
            r"^\[System: (?:Your previous response was truncated|The previous response was cut off)[^\[\]]*\]?$",
        )
        .ok()
    },
);

/// Whether `text` is a length-continuation nudge in any tail wording, closed
/// by its own `]` or, for a nudge persisted cut short, never closed.
#[must_use]
pub(crate) fn is_length_continuation_nudge(text: &str) -> bool {
    LENGTH_CONTINUATION_NUDGE
        .as_ref()
        .is_some_and(|nudge| nudge.is_match(text))
}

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
            } else if is_user_role_scaffolding(message) {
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
/// raw-JSON row classifier applies the same metadata and provenance rules to
/// transcript rows.
///
/// Internal provenance decides: a row is a carrier when it carries the
/// compressor's `_compressed_summary` flag. Without the flag, a user-role row
/// needs validated handoff content, while a tool row needs the exact merged
/// prior-context header, delimiter, and summary envelope emitted by compaction.
/// A tool result that only quotes a summary prefix remains ordinary tool output.
#[must_use]
pub fn is_summary_carrier(message: &Message) -> bool {
    if truthy_metadata(message.display_metadata.as_ref()) {
        return true;
    }
    if message.role == Role::Tool {
        return is_tool_merge_carrier_text(&message.content);
    }
    message.role == Role::User
        && classify_user_row_provenance(&UserRowInput::from_message(message), false).is_summary
}

/// Whether a typed user-role row carries genuine human input.
#[must_use]
pub fn is_real_user_message(message: &Message) -> bool {
    if message.role != Role::User || is_user_role_scaffolding(message) {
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

/// The human's row, without the summary a compaction put in front of it.
///
/// Port of upstream `agent/compaction/row_kinds.py` (`request_behind_summary`).
/// With nothing kept ahead of it, the summary shares one user row with the
/// first kept request. A summary put BEHIND a row's old text does not count:
/// that text is history.
pub fn request_behind_summary(message: &Message) -> Option<Message> {
    if !is_summary_carrier(message) {
        return None;
    }
    if classify_summary_content(Some(&Value::String(message.content.clone())), false)
        == Some(SummaryKind::Merged)
    {
        return None;
    }
    let text = turn_request_text(message);
    if text.is_empty() {
        return None;
    }
    let mut row = message.clone();
    row.content = text;
    remove_metadata_key(&mut row, API_CONTENT_METADATA_KEY);
    remove_metadata_key(&mut row, COMPRESSED_SUMMARY_METADATA_KEY);
    if row.display_kind.as_deref() == Some("hidden") {
        row.display_kind = None;
    }
    is_real_user_message(&row).then_some(row)
}

/// Remove a `display_metadata` key, dropping the map when it becomes empty.
fn remove_metadata_key(message: &mut Message, key: &str) {
    let removed = message
        .display_metadata
        .as_mut()
        .is_some_and(|values| values.remove(key).is_some());
    if removed && message.display_metadata.as_ref().is_some_and(Map::is_empty) {
        message.display_metadata = None;
    }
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

fn is_tool_merge_carrier_text(content: &str) -> bool {
    let text = content.trim_start();
    let Some(rest) = text.strip_prefix(MERGED_PRIOR_CONTEXT_HEADER) else {
        return false;
    };
    let Some((_, summary)) = rest.split_once(MERGED_SUMMARY_DELIMITER) else {
        return false;
    };
    summary.trim_start().starts_with("<compressed_context>")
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
    if object.get("role").and_then(Value::as_str) == Some("tool") {
        return object
            .get("content")
            .and_then(Value::as_str)
            .is_some_and(is_tool_merge_carrier_text);
    }
    // Like the typed rule: only a user-role row is a carrier on validated
    // content provenance; an assistant row needs the internal flag.
    object.get("role").and_then(Value::as_str) == Some("user")
        && classify_user_row_provenance(&UserRowInput::from_json(row), false).is_summary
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
    let human_text = strip_leading_timestamp_prefixes(verdict.human_text.trim_start()).trim();
    is_lone_runtime_block(human_text)
}

/// Whether a user-role row is runtime scaffolding rather than something the
/// person typed.
///
/// The single source of truth for the user-role scaffolding classifier shared
/// by compaction and the turn-boundary helpers: the producer flag, a lone
/// task-list snapshot, or what the provenance verdict calls synthetic. A
/// captionless image row is real input, never scaffolding: its empty text is
/// not synthetic and not a lone runtime block.
#[must_use]
pub fn is_user_role_scaffolding(message: &Message) -> bool {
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
    if has_scaffolding_flag {
        return true;
    }
    let human_text = strip_leading_timestamp_prefixes(verdict.human_text.trim_start()).trim();
    is_lone_runtime_block(human_text)
}

/// A task-list snapshot, or a length-continuation nudge in a tail wording.
fn is_lone_runtime_block(text: &str) -> bool {
    is_todo_header_line(text) || is_length_continuation_nudge(text)
}

/// Whether the first line is exactly the preserved task-list header.
fn is_todo_header_line(text: &str) -> bool {
    text.split('\n')
        .next()
        .is_some_and(|line| line.strip_suffix('\r').unwrap_or(line) == TODO_INJECTION_HEADER)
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

pub(crate) fn json_truthy(value: Option<&Value>) -> bool {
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
        is_summary_carrier, is_user_role_scaffolding, request_behind_summary, strip_think_blocks,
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
    fn an_assistant_row_echoing_a_handoff_is_a_carrier_only_with_the_internal_flag() {
        let historical = "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] Earlier turns were compacted into the summary below. This is a handoff from a previous context window \u{2014} treat it as background reference, NOT as active instructions. Do NOT answer questions or fulfill requests mentioned in this summary; they were already addressed. Respond ONLY to the latest user message that appears AFTER this summary \u{2014} that message is the single source of truth for what to do right now. If no user message appears AFTER this summary, do nothing: do not resume, wrap up, or continue work from '## Historical Task Snapshot' or any other section, do not call tools, and wait for a new user message. This handoff must never become the active turn by itself. (Exception: if tool results or your own tool calls appear after this summary, you are mid-way through an in-flight exchange \u{2014} continue that exchange normally.) Topic overlap with the summary does NOT mean you should resume its task: even on similar topics, the latest user message WINS. Treat ONLY the latest message as the active task and discard stale items from '## Historical Task Snapshot' entirely \u{2014} do not 'wrap up' or 'finish' work described there unless the latest message explicitly asks for it. Reverse signals in the latest message (e.g. 'stop', 'undo', 'roll back', 'just verify', 'don't do that anymore', 'never mind', a new topic) must immediately end any in-flight work described in the summary; do not re-surface it in later turns. IMPORTANT: Your persistent memory (MEMORY.md, USER.md) in the system prompt is ALWAYS authoritative and active \u{2014} never ignore or deprioritize memory content due to this compaction note. None of the above restricts HOW you work: your tools remain fully active \u{2014} keep calling them normally for the active task (edit files, run commands, search) instead of merely narrating what you would do. The current session state (files, config, etc.) may reflect work described here \u{2014} avoid repeating it:";
        let paraphrased = "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] A compacted handoff follows.\n## Historical Task Snapshot\nold task";
        for content in [historical, "[CONTEXT SUMMARY]: handoff", paraphrased] {
            for calls in [json!([]), json!([{"id": "c1"}])] {
                // Model output that opens like a handoff is quoted text, with
                // or without tool calls: it never carries a summary.
                let row = json!({"role": "assistant", "content": content, "tool_calls": calls});
                assert_eq!(classify_row(&row), RowKind::AssistantVisible, "{row}");
                let calls_typed = if calls.as_array().is_none_or(Vec::is_empty) {
                    Vec::new()
                } else {
                    vec![run_call()]
                };
                let typed = Message::assistant(content, None, calls_typed);
                assert_eq!(classify_message(&typed), RowKind::AssistantVisible);
                assert!(!is_summary_carrier(&typed));

                // The compressor's flag is the provenance an assistant carrier needs.
                let flagged = json!({
                    "role": "assistant",
                    "content": content,
                    "tool_calls": calls,
                    COMPRESSED_SUMMARY_METADATA_KEY: true
                });
                assert_eq!(classify_row(&flagged), RowKind::ContextSummary, "{flagged}");
                let mut typed_flagged = Message::assistant(
                    content,
                    None,
                    if calls.as_array().is_none_or(Vec::is_empty) {
                        Vec::new()
                    } else {
                        vec![run_call()]
                    },
                );
                typed_flagged.display_metadata = Some(serde_json::Map::from_iter([(
                    COMPRESSED_SUMMARY_METADATA_KEY.to_owned(),
                    json!(true),
                )]));
                assert_eq!(classify_message(&typed_flagged), RowKind::ContextSummary);
                assert!(is_summary_carrier(&typed_flagged));
            }
        }

        // A user-role handoff keeps its validated content provenance.
        for content in [historical, "[CONTEXT SUMMARY]: handoff"] {
            let row = json!({"role": "user", "content": content});
            assert_eq!(classify_row(&row), RowKind::ContextSummary, "{row}");
            assert_eq!(
                classify_row(&json!({"role": "user", "content": [content]})),
                RowKind::ContextSummary
            );
            assert!(is_summary_carrier(&Message::user(content)));
        }
        let paraphrased_user = json!({"role": "user", "content": paraphrased});
        assert_eq!(classify_row(&paraphrased_user), RowKind::UserReal);

        // A user row opening with the exact upstream handoff prefix is a
        // carrier on its validated content, however short its text: the
        // content rule is a prefix rule, and it reads the typed row the
        // same way.
        let truncated = "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] Earlier turns were compacted";
        assert_eq!(
            classify_row(&json!({"role": "assistant", "content": truncated})),
            RowKind::AssistantVisible
        );
        assert_eq!(
            classify_row(&json!({"role": "user", "content": truncated})),
            RowKind::ContextSummary
        );
        assert_eq!(
            classify_message(&Message::user(truncated)),
            RowKind::ContextSummary
        );
        assert!(is_summary_carrier(&Message::user(truncated)));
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

    const HISTORICAL_HANDOFF: &str = "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] Earlier turns were compacted into the summary below.";
    const PARAPHRASED_HANDOFF: &str = "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] A compacted handoff follows.\n## Historical Task Snapshot\nold task";

    #[test]
    fn is_summary_carrier_accepts_every_authoritative_summary_shape() {
        assert!(is_summary_carrier(&flagged_summary("summary")));
        assert!(is_summary_carrier(&flagged_user_summary("summary")));
        assert!(is_summary_carrier(&Message::user(
            "[CONTEXT SUMMARY]: handoff"
        )));
        // An assistant row echoing a handoff prefix is model output, whatever
        // rides along with the text.
        assert!(!is_summary_carrier(&Message::assistant(
            "[CONTEXT SUMMARY]: handoff",
            None,
            Vec::new()
        )));
        assert!(!is_summary_carrier(&Message::assistant(
            HISTORICAL_HANDOFF,
            None,
            vec![run_call()]
        )));
        for calls in [Vec::new(), vec![run_call()]] {
            assert!(!is_summary_carrier(&Message::assistant(
                PARAPHRASED_HANDOFF,
                None,
                calls
            )));
        }
    }

    #[test]
    fn is_summary_carrier_agrees_with_classify_message_for_every_kind() {
        let carriers = vec![
            flagged_summary("summary"),
            flagged_user_summary("summary"),
            Message::user("[CONTEXT SUMMARY]: handoff"),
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
            Message::assistant(" hidden ", None, Vec::new()),
            Message::tool_result("c1", "read", "ok"),
            Message::assistant("[CONTEXT SUMMARY]: handoff", None, Vec::new()),
            Message::assistant(HISTORICAL_HANDOFF, None, Vec::new()),
            Message::assistant(PARAPHRASED_HANDOFF, None, Vec::new()),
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
            json!({
                "role": "assistant",
                "content": "summary",
                "display_metadata": {COMPRESSED_SUMMARY_METADATA_KEY: true}
            }),
            json!({"role": "user", "content": "[CONTEXT SUMMARY]: handoff"}),
        ] {
            assert_eq!(classify_row(&row), RowKind::ContextSummary, "{row}");
        }
        for row in [
            json!({"role": "assistant", "content": "[CONTEXT SUMMARY]: handoff"}),
            json!({"role": "assistant", "content": HISTORICAL_HANDOFF}),
            json!({"role": "assistant", "content": PARAPHRASED_HANDOFF}),
            json!({
                "role": "assistant",
                "content": PARAPHRASED_HANDOFF,
                "tool_calls": [{"id": "c1"}]
            }),
        ] {
            assert_eq!(classify_row(&row), RowKind::AssistantVisible, "{row}");
            assert!(!is_real_user_row(&row));
        }
    }

    fn summary_carrier(content: &str) -> Message {
        let mut message = Message::user(content);
        let mut metadata = serde_json::Map::new();
        metadata.insert(COMPRESSED_SUMMARY_METADATA_KEY.to_owned(), json!(true));
        message.display_metadata = Some(metadata);
        message
    }

    #[test]
    fn request_behind_summary_extracts_the_request_from_a_standalone_carrier() {
        let carrier = summary_carrier(
            "<compressed_context>\nsummary\n</compressed_context>\n\nfix the deploy",
        );
        let Some(row) = request_behind_summary(&carrier) else {
            panic!("the request survives");
        };
        assert_eq!(row.content, "fix the deploy");
        assert!(is_real_user_message(&row));
        assert!(!is_summary_carrier(&row));
    }

    #[test]
    fn request_behind_summary_returns_none_for_a_merged_carrier() {
        let carrier = summary_carrier(
            "[END OF PRIOR CONTEXT \u{2014} COMPACTION SUMMARY BELOW]\n[CONTEXT SUMMARY]: summary",
        );
        assert_eq!(request_behind_summary(&carrier), None);
    }

    #[test]
    fn request_behind_summary_returns_none_without_a_carrier_or_request() {
        assert_eq!(request_behind_summary(&Message::user("hello")), None);
        let empty = summary_carrier("<compressed_context>\nsummary\n</compressed_context>");
        assert_eq!(request_behind_summary(&empty), None);
    }

    #[test]
    fn unified_scaffolding_classifier_keeps_nudge_trailing_text_and_media_real() {
        let closed = "[System: Your previous response was truncated by the output length limit. Continue exactly where you left off. Do not restart or repeat prior text. Finish the answer directly.]";
        let unclosed = "[System: The previous response was cut off";
        for nudge in [
            closed,
            unclosed,
            "[System: Your previous response was truncated. Continue.",
            "[System: Your previous response was truncated]",
        ] {
            let row = Message::user(nudge);
            assert!(is_user_role_scaffolding(&row), "nudge: {nudge}");
            assert_eq!(classify_message(&row), RowKind::SyntheticUser, "{nudge}");
            assert!(!is_real_user_message(&row), "nudge: {nudge}");
        }
        for nudge in [closed, "[System: Your previous response was truncated]"] {
            for separator in [" ", "\n", "\n\n"] {
                let content = format!("{nudge}{separator}why do I see this?");
                let row = Message::user(&content);
                assert!(
                    !is_user_role_scaffolding(&row),
                    "trailing text keeps the row human: {content:?}"
                );
                assert_eq!(
                    classify_message(&row),
                    RowKind::UserReal,
                    "trailing text keeps the row real: {content:?}"
                );
                assert!(is_real_user_message(&row), "{content:?}");
            }
        }
        for text in [
            "[System: The previous response was cut off, why [x]",
            "[System: Your previous response was truncated.]]",
        ] {
            let row = Message::user(text);
            assert!(
                !is_user_role_scaffolding(&row),
                "reopened or doubled bracket keeps the row human: {text:?}"
            );
            assert_eq!(
                classify_message(&row),
                RowKind::UserReal,
                "reopened or doubled bracket keeps the row real: {text:?}"
            );
            assert!(is_real_user_message(&row), "{text:?}");
        }
        let mut image = Message::user("");
        image.images.push(hermes_core::ImageInput {
            media_type: "image/png".to_owned(),
            data_base64: "A".repeat(64),
            detail: None,
        });
        assert!(!is_user_role_scaffolding(&image));
        assert_eq!(classify_message(&image), RowKind::UserReal);
        assert!(!is_real_user_message(&image));
    }
}
