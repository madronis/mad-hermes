//! Normalization of typed reasoning blocks carried in chat-completion content.
//!
//! Providers disagree about where a reasoning block lives. Anthropic returns
//! signed `thinking` / `redacted_thinking` blocks, while OpenAI-compatible
//! backends may return typed `thinking` / `reasoning` blocks or mark a whole
//! message as a Google thought. None of those blocks is a visible answer, and a
//! readable copy must never be made by dropping a signature.
//!
//! The helpers here keep that distinction until intake: visible text is
//! decoded from non-reasoning blocks only, readable unsigned reasoning is kept
//! separately, and signed or Google-marked replies retain a promotion veto.

use std::collections::HashSet;

use hermes_core::{Message, ToolCall};
use serde_json::Value;

/// Typed blocks that are never part of the visible answer.
const NON_VISIBLE_PART_TYPES: [&str; 5] = [
    "thinking",
    "reasoning",
    "redacted_thinking",
    "summary_text",
    "reasoning_summary",
];

const MAX_FLATTEN_DEPTH: usize = 8;

/// Return whether `model` belongs to the GPT-6 reasoning family.
///
/// The family is recognized by the bare slug, the last `/`-separated segment
/// in lowercase. `gpt-6` alone, with a version or deployment suffix that starts
/// with a character other than an ASCII letter or digit, matches, as in
/// `gpt-6.1`, `gpt-6.2-astra`, `gpt-6_prod`, and `openai/gpt-6`. A name that
/// continues straight on (`gpt-6o`, `gpt-60`, `gpt-6clone`) is another model.
#[must_use]
pub fn is_gpt6_family(model: &str) -> bool {
    let slug = model.trim().rsplit('/').next().unwrap_or_default();
    let slug = slug.trim().to_ascii_lowercase();
    let Some(rest) = slug.strip_prefix("gpt-6") else {
        return false;
    };
    rest.chars()
        .next()
        .is_none_or(|next| !next.is_ascii_alphanumeric())
}

/// Which non-visible block kinds a raw content payload carried.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ContentBlockFlags {
    /// At least one typed thinking/reasoning block appeared.
    pub typed_reasoning: bool,
    /// At least one thinking/reasoning block carried a signature or opaque data.
    pub signed_thinking: bool,
}

/// A completed reply split into the text and reasoning a replay may emit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayParts {
    /// Visible assistant text.
    pub text: String,
    /// Readable reasoning that remains safe to replay.
    pub reasoning: Option<String>,
    /// Whether a structured refusal replaced the raw content.
    pub refused: bool,
}

impl ReplayParts {
    /// Whether a replay has no text, reasoning, tool call, or refusal to stamp.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.text.is_empty() && self.reasoning.as_deref().is_none_or(str::is_empty) && !self.refused
    }
}

/// Return whether a block is a typed reasoning/summary block.
#[must_use]
pub fn is_non_visible_part(part: &Value) -> bool {
    let Some(kind) = part.get("type").and_then(Value::as_str) else {
        return false;
    };
    let kind = kind.trim().to_ascii_lowercase();
    NON_VISIBLE_PART_TYPES.contains(&kind.as_str()) || kind.starts_with("reasoning.")
}

/// Return whether a block is signed thinking that must never be promoted.
///
/// Anthropic signs `thinking` blocks with `signature` and redacts them as
/// `redacted_thinking` with opaque `data`. OpenAI-compatible reasoning blocks
/// can carry either marker. A block without either field is readable reasoning
/// on routes that explicitly permit reasoning-only answers.
#[must_use]
pub fn is_signed_thinking_block(block: &Value) -> bool {
    let Some(kind) = block.get("type").and_then(Value::as_str) else {
        return false;
    };
    if !matches!(
        kind.trim().to_ascii_lowercase().as_str(),
        "thinking" | "reasoning" | "redacted_thinking"
    ) {
        return false;
    }
    truthy_marker(block.get("signature")) || truthy_marker(block.get("data"))
}

fn truthy_marker(value: Option<&Value>) -> bool {
    match value {
        Some(Value::String(text)) => !text.trim().is_empty(),
        Some(Value::Bool(present)) => *present,
        Some(Value::Number(number)) => number.as_f64().is_some_and(|value| value != 0.0),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(fields)) => !fields.is_empty(),
        Some(Value::Null) | None => false,
    }
}

/// Readable reasoning from typed thinking/reasoning blocks.
///
/// `include_signed` exists for history extraction, where retaining the readable
/// text of a signed block is useful after its promotion veto has been recorded.
/// Replay and answer normalization MUST use `false`: a plain field would drop
/// the signature that makes the block non-promotable. Duplicate trimmed
/// fragments are emitted once, in first-occurrence order.
#[must_use]
pub fn typed_block_reasoning(content: &Value, include_signed: bool) -> String {
    collect_typed_reasoning(content, include_signed, false)
}

/// Readable reasoning from the typed thinking parts of one streamed delta.
///
/// Mistral's native `/v1` stream carries its reasoning as typed `thinking`
/// parts of `delta.content`. A delta is a fragment, not a message: its text is
/// kept exact, unstripped and unjoined, so consecutive fragments concatenate
/// into the reasoning the provider streamed. Signed blocks keep the same
/// promotion veto as [`typed_block_reasoning`].
#[must_use]
pub fn typed_fragment_reasoning(content: &Value) -> String {
    collect_typed_reasoning(content, false, true)
}

fn collect_typed_reasoning(content: &Value, include_signed: bool, fragment: bool) -> String {
    let Some(blocks) = content.as_array() else {
        return String::new();
    };
    if !include_signed && blocks.iter().any(is_signed_thinking_block) {
        return String::new();
    }
    let mut parts = Vec::new();
    let mut seen = HashSet::new();
    for block in blocks {
        collect_block_reasoning(block, fragment, &mut seen, &mut parts);
    }
    if fragment {
        parts.concat()
    } else {
        parts.join("\n\n")
    }
}

fn collect_block_reasoning<'a>(
    block: &'a Value,
    fragment: bool,
    seen: &mut HashSet<&'a str>,
    parts: &mut Vec<&'a str>,
) {
    let Some(kind) = block.get("type").and_then(Value::as_str) else {
        return;
    };
    if !matches!(
        kind.trim().to_ascii_lowercase().as_str(),
        "thinking" | "reasoning"
    ) {
        return;
    }
    let value = block
        .get("thinking")
        .filter(|value| !value.is_null())
        .or_else(|| block.get("text"))
        .filter(|value| !value.is_null());
    let Some(value) = value else {
        return;
    };
    let mut flattened = Vec::new();
    flatten_text(value, 0, &mut flattened);
    for text in flattened {
        if fragment {
            // A streamed fragment keeps its exact bytes: trimming or joining
            // would change the reasoning the provider streamed.
            if !text.is_empty() {
                parts.push(text);
            }
            continue;
        }
        let text = text.trim();
        if !text.is_empty() && seen.insert(text) {
            parts.push(text);
        }
    }
}

fn flatten_text<'a>(value: &'a Value, depth: usize, parts: &mut Vec<&'a str>) {
    if depth > MAX_FLATTEN_DEPTH {
        return;
    }
    match value {
        Value::String(text) => parts.push(text.as_str()),
        Value::Array(items) => {
            for item in items {
                flatten_text(item, depth.saturating_add(1), parts);
            }
        }
        Value::Object(fields) => {
            for key in ["text", "thinking", "content"] {
                if let Some(value) = fields.get(key) {
                    flatten_text(value, depth.saturating_add(1), parts);
                }
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

/// Decode visible text from string or block-array content.
///
/// Typed reasoning/summary blocks are skipped. A `text` block whose value is not
/// a string is also skipped; it must not turn an accompanying structured
/// refusal into an empty or `"null"` answer. Empty string parts are retained so
/// `[A, "", B]` decodes exactly as `A\n\nB`.
#[must_use]
pub fn coerce_content_text(raw: &Value) -> String {
    match raw {
        Value::String(text) => text.clone(),
        Value::Array(parts) => {
            let mut text = Vec::new();
            for part in parts {
                if let Some(value) = part.as_str() {
                    text.push(value.to_owned());
                    continue;
                }
                if is_non_visible_part(part) {
                    continue;
                }
                if let Some(field) = part.get("text")
                    && let Some(value) = field.as_str()
                {
                    text.push(value.to_owned());
                }
            }
            text.join("\n")
        }
        Value::Object(fields) => {
            if is_non_visible_part(raw) {
                return String::new();
            }
            if let Some(text) = fields.get("text").and_then(Value::as_str) {
                return text.to_owned();
            }
            if let Some(text) = fields.get("content").and_then(Value::as_str) {
                return text.to_owned();
            }
            raw.to_string()
        }
        Value::Null => String::new(),
        Value::Bool(_) | Value::Number(_) => raw.to_string(),
    }
}

/// Collect the typed-reasoning and signed-block flags from raw content.
#[must_use]
pub fn content_block_flags(content: &Value) -> ContentBlockFlags {
    let Some(blocks) = content.as_array() else {
        return ContentBlockFlags::default();
    };
    let mut flags = ContentBlockFlags::default();
    for block in blocks {
        let Some(kind) = block.get("type").and_then(Value::as_str) else {
            continue;
        };
        if matches!(
            kind.trim().to_ascii_lowercase().as_str(),
            "thinking" | "reasoning" | "redacted_thinking"
        ) {
            flags.typed_reasoning = true;
        }
        flags.signed_thinking |= is_signed_thinking_block(block);
    }
    flags
}

/// Return whether a tool-call list has at least one call with a usable name.
#[must_use]
pub fn has_kept_tool_call(calls: &[ToolCall]) -> bool {
    calls.iter().any(|call| !call.name.trim().is_empty())
}

/// Append thought-flagged text to a reasoning carrier without a synthetic separator.
///
/// Google streams the boundary inside their own fragments (often a trailing
/// space), so the join must preserve exact provider order. A separate reasoning
/// field always comes first.
pub(crate) fn merge_reasoning_text(reasoning: Option<String>, text: &str) -> Option<String> {
    if text.is_empty() {
        return reasoning;
    }
    let mut merged = reasoning.unwrap_or_default();
    merged.push_str(text);
    Some(merged)
}

/// Collapse runs of whitespace so refusal copies compare independent of the
/// transport's line wrapping.
fn normalize_refusal_text(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Remove any copy of a structured refusal from visible text or reasoning.
///
/// A structured refusal is terminal: it is never an assistant answer and never
/// replayable reasoning. Providers can split a reply across events, so a
/// thought or answer delta may arrive before the refusal that duplicates it.
/// Exact copies are removed left-to-right in one non-overlapping pass. Text
/// joined by a removal is not scanned again for newly formed copies. When the
/// only match survives whitespace normalization, the carrier is cleared because
/// the duplicated refusal cannot be separated safely from surrounding text.
#[must_use]
pub fn strip_refusal_copy(text: &str, refusal: &str) -> String {
    let refusal = refusal.trim();
    if text.trim().is_empty() {
        return String::new();
    }
    if refusal.is_empty() {
        return text.to_owned();
    }
    let trimmed = text.trim();
    if normalize_refusal_text(trimmed) == normalize_refusal_text(refusal) {
        return String::new();
    }
    let stripped = trimmed.replace(refusal, "");
    let stripped = stripped.trim();
    if stripped.is_empty() {
        return String::new();
    }
    if normalize_refusal_text(stripped).contains(&normalize_refusal_text(refusal)) {
        return String::new();
    }
    stripped.to_owned()
}

/// Return whether a nonblank structured refusal is the whole reply.
///
/// A nonblank string containing different visible text keeps its text, while a
/// string that merely repeats the refusal is itself the refusal. List content
/// counts as absent, as it does in the transport, and a kept tool call always
/// prevents the refusal from replacing content. The refusal text itself is
/// returned so a caller can surface it without guessing; normalized response
/// content stays empty because the refusal is a terminal signal, not an
/// assistant answer.
#[must_use]
pub fn recovered_refusal<'a>(
    content: &Value,
    refusal: Option<&'a str>,
    has_tool_calls: bool,
) -> Option<&'a str> {
    let refusal = refusal.filter(|text| !text.trim().is_empty())?;
    if has_tool_calls {
        return None;
    }
    if content
        .as_str()
        .is_some_and(|text| !text.trim().is_empty() && text.trim() != refusal.trim())
    {
        return None;
    }
    Some(refusal)
}

/// Split a completed message into the text and reasoning a replay may emit.
///
/// A transport routes Google thought-flagged content into `reasoning` before it
/// builds a [`Message`], so `content` is genuine visible answer text even when
/// [`crate::types::CompletionMetadata::google_thought`] is set. The flag only
/// records that the reply contained thought blocks; it must never move a mixed
/// reply's visible answer back into reasoning. Content replaced by a structured
/// refusal is never replayed, including typed thinking embedded in that
/// content. A separate reasoning field survives because intake keeps it.
#[must_use]
pub fn replay_parts(message: &Message, metadata: &crate::types::CompletionMetadata) -> ReplayParts {
    let mut text = message.content.clone();
    let mut reasoning = message
        .reasoning
        .clone()
        .filter(|reasoning| !reasoning.is_empty());
    if metadata.refusal_replaces_content() {
        // The refusal is terminal, not reasoning, and must never be replayed.
        text.clear();
        if !metadata.google_thought()
            && metadata.typed_reasoning()
            && !metadata.separate_reasoning()
        {
            // The transport replaced the whole content list with the refusal,
            // so intake never saw its typed thinking. A separate reasoning
            // field (above) still survives.
            reasoning = None;
        }
    }
    if metadata.signed_thinking() && !metadata.separate_reasoning() && !metadata.google_thought() {
        // A plain field cannot carry the signature that keeps this block from
        // promotion. Google thought text is a separate visible-thought carrier
        // and remains replayable even when a signed block sits beside it.
        reasoning = None;
    }
    if reasoning.as_deref().is_some_and(str::is_empty) {
        reasoning = None;
    }
    ReplayParts {
        text,
        reasoning,
        refused: metadata.refusal_replaces_content(),
    }
}

#[cfg(test)]
mod tests {
    use hermes_core::ToolCall;
    use serde_json::json;

    use super::*;
    use crate::types::CompletionMetadata;

    fn assistant(content: &str, reasoning: Option<&str>) -> Message {
        Message::assistant(content, reasoning.map(str::to_owned), Vec::new())
    }

    #[test]
    fn typed_thinking_is_separated_before_visible_decoding() {
        for (content, expected_reasoning) in [
            (
                json!([{"type": "thinking", "text": "private plan"}, {"type": "text", "text": "answer"}]),
                "private plan",
            ),
            (
                json!([{"type": "thinking", "thinking": "private plan"}, {"type": "text", "text": "answer"}]),
                "private plan",
            ),
            (
                json!([{"type": "reasoning", "text": "private plan"}, {"type": "text", "text": "answer"}]),
                "private plan",
            ),
        ] {
            let flags = content_block_flags(&content);
            assert!(flags.typed_reasoning);
            assert!(!flags.signed_thinking);
            assert_eq!(coerce_content_text(&content), "answer");
            assert_eq!(typed_block_reasoning(&content, false), expected_reasoning);
        }
    }

    #[test]
    fn redacted_and_summary_blocks_are_neither_answer_nor_reasoning() {
        for content in [
            json!([{"type": "redacted_thinking", "data": "opaque", "text": "secret"}]),
            json!([{"type": "summary_text", "text": "secret"}]),
            json!([{"type": "reasoning.summary", "summary": "secret", "text": "secret"}]),
        ] {
            assert_eq!(coerce_content_text(&content), "");
            assert_eq!(typed_block_reasoning(&content, false), "");
        }
    }

    #[test]
    fn non_string_text_blocks_do_not_hide_a_recovered_refusal() {
        let content = json!([
            {"type": "text", "text": null},
            {"type": "thinking", "thinking": "private plan"},
            {"type": "output_text", "text": 7}
        ]);
        assert_eq!(coerce_content_text(&content), "");
        assert_eq!(
            recovered_refusal(&content, Some("I can't help with that."), false),
            Some("I can't help with that.")
        );
        assert_eq!(
            recovered_refusal(&content, Some("I can't help with that."), true),
            None
        );
        assert_eq!(
            recovered_refusal(&json!("partial"), Some("I can't help with that."), false),
            None
        );
    }

    #[test]
    fn content_that_repeats_the_refusal_is_not_visible_text() {
        let refusal = "I can't help with that.";
        assert_eq!(
            recovered_refusal(&json!(refusal), Some(refusal), false),
            Some(refusal)
        );
        assert_eq!(
            recovered_refusal(&json!("partial answer"), Some(refusal), false),
            None
        );
        assert_eq!(
            recovered_refusal(&json!(refusal), Some(refusal), true),
            None
        );
    }

    #[test]
    fn blank_text_parts_and_string_blocks_keep_history_spacing() {
        let content = json!([
            {"type": "text", "text": "A"},
            "",
            {"text": "B"},
            {"type": "output_text", "text": "C"}
        ]);
        assert_eq!(coerce_content_text(&content), "A\n\nB\nC");
    }

    #[test]
    fn signed_blocks_with_signature_or_data_are_vetoed_and_plain_reasoning_is_dropped() {
        for (content, expected_text) in [
            (
                json!([{"type": "thinking", "thinking": "signed plan", "signature": "SIG"}, {"type": "text", "text": "answer"}]),
                "answer",
            ),
            (
                json!([{"type": "thinking", "text": "signed plan", "signature": "SIG"}, {"type": "text", "text": "answer"}]),
                "answer",
            ),
            (
                json!([{"type": "reasoning", "text": "signed plan", "signature": "SIG"}, {"type": "text", "text": "answer"}]),
                "answer",
            ),
            (
                json!([{"type": "redacted_thinking", "data": "opaque", "text": "signed plan"}, {"type": "text", "text": "answer"}]),
                "answer",
            ),
            (
                json!([{"type": "thinking", "thinking": "unsigned plan"}, {"type": "thinking", "thinking": "signed plan", "signature": "SIG"}]),
                "",
            ),
        ] {
            let flags = content_block_flags(&content);
            assert!(flags.typed_reasoning, "{content}");
            assert!(flags.signed_thinking, "{content}");
            assert_eq!(coerce_content_text(&content), expected_text, "{content}");
            assert_eq!(typed_block_reasoning(&content, false), "", "{content}");
        }
    }

    #[test]
    fn signed_reasoning_can_still_be_extracted_after_the_veto_is_recorded() {
        let content = json!([
            {"type": "thinking", "thinking": "signed plan", "signature": "SIG"}
        ]);
        assert_eq!(typed_block_reasoning(&content, true), "signed plan");
    }

    #[test]
    fn typed_reasoning_deduplicates_trimmed_fragments_in_first_occurrence_order() {
        let content = json!([
            {"type": "thinking", "text": " second "},
            {"type": "reasoning", "text": ["first", {"content": " second "}]},
            {"type": "thinking", "thinking": [
                {"thinking": " first "},
                "",
                "   ",
                {"text": "third"}
            ]},
            {"type": "thinking", "text": "third"}
        ]);
        assert_eq!(
            typed_block_reasoning(&content, false),
            "second\n\nfirst\n\nthird"
        );
    }

    #[test]
    fn streamed_typed_thinking_fragments_keep_their_exact_text() {
        // Mistral's native `/v1` stream sends its reasoning as typed thinking
        // parts of `delta.content`; fragments must concatenate, not rejoin.
        let first = json!([{"type": "thinking", "thinking": [{"type": "text", "text": "Weigh "}]}]);
        let second = json!([
            {"type": "thinking", "thinking": [{"type": "text", "text": "the units"}]},
            {"type": "thinking", "thinking": [{"type": "text", "text": " again."}]}
        ]);
        assert_eq!(typed_fragment_reasoning(&first), "Weigh ");
        assert_eq!(typed_fragment_reasoning(&second), "the units again.");
        assert_eq!(
            format!(
                "{}{}",
                typed_fragment_reasoning(&first),
                typed_fragment_reasoning(&second)
            ),
            "Weigh the units again."
        );

        // A message decodes the same blocks with trimming, de-duplication and
        // paragraph separators; only the fragment reader is byte exact.
        assert_eq!(typed_block_reasoning(&second, false), "the units\n\nagain.");
        // Nothing else is reasoning: visible text and a string delta stay out.
        assert_eq!(
            typed_fragment_reasoning(&json!([{"type": "text", "text": "answer"}])),
            ""
        );
        assert_eq!(typed_fragment_reasoning(&json!("plain text")), "");
        assert_eq!(
            typed_fragment_reasoning(&json!([
                {"type": "thinking", "thinking": [{"type": "text", "text": "signed plan"}], "signature": "SIG"}
            ])),
            ""
        );
    }

    #[test]
    fn typed_reasoning_handles_two_thousand_distinct_blocks() {
        let content = Value::Array(
            (0..2_000)
                .map(|index| json!({"type": "reasoning", "text": format!("distinct-{index}")}))
                .collect(),
        );
        let expected = (0..2_000)
            .map(|index| format!("distinct-{index}"))
            .collect::<Vec<_>>()
            .join("\n\n");
        assert_eq!(typed_block_reasoning(&content, false), expected);
    }

    #[test]
    fn replay_never_emits_signed_thinking_as_plain_reasoning() {
        let mut metadata = CompletionMetadata::default();
        metadata.record_content_blocks(&json!([
            {"type": "thinking", "thinking": "signed plan", "signature": "SIG"}
        ]));
        let typed = replay_parts(&assistant("answer", Some("signed plan")), &metadata);
        assert_eq!(typed.text, "answer");
        assert_eq!(typed.reasoning, None);

        metadata.record_separate_reasoning(true);
        let separate = replay_parts(&assistant("answer", Some("kept notes")), &metadata);
        assert_eq!(separate.text, "answer");
        assert_eq!(separate.reasoning.as_deref(), Some("kept notes"));
    }

    #[test]
    fn google_marked_thought_is_reasoning_and_a_mixed_visible_answer_survives() {
        let content = json!([
            {"type": "thinking", "thinking": "signed plan", "signature": "SIG"}
        ]);
        let mut metadata = CompletionMetadata::default();
        metadata.record_google_thought();
        metadata.record_content_blocks(&content);

        let thought_only = replay_parts(&assistant("", Some("private thought")), &metadata);
        assert_eq!(thought_only.text, "");
        assert_eq!(thought_only.reasoning.as_deref(), Some("private thought"));
        assert!(metadata.reasoning_promotion_veto());
        assert!(!metadata.reasoning_promotion_allowed(true));

        let mixed = replay_parts(&assistant("answer", Some("private thought")), &metadata);
        assert_eq!(mixed.text, "answer");
        assert_eq!(mixed.reasoning.as_deref(), Some("private thought"));
    }

    #[test]
    fn google_thought_does_not_merge_a_visible_answer_into_reasoning() {
        let mut metadata = CompletionMetadata::default();
        metadata.record_google_thought();
        metadata.record_separate_reasoning(true);

        let parts = replay_parts(&assistant("answer", Some("kept notes")), &metadata);
        assert_eq!(parts.text, "answer");
        assert_eq!(parts.reasoning.as_deref(), Some("kept notes"));
    }

    #[test]
    fn refusal_copies_are_stripped_from_visible_text_and_reasoning() {
        let refusal = "I cannot assist with that.";
        assert_eq!(strip_refusal_copy(refusal, refusal), "");
        assert_eq!(
            strip_refusal_copy("  I  cannot\nassist with that.  ", refusal),
            ""
        );
        assert_eq!(
            strip_refusal_copy("plan\nI cannot assist with that.", refusal),
            "plan"
        );
        assert_eq!(
            strip_refusal_copy(
                "I cannot assist with that.\nI cannot assist with that.",
                refusal
            ),
            ""
        );
        assert_eq!(strip_refusal_copy("plan", refusal), "plan");
        assert_eq!(strip_refusal_copy("answer", ""), "answer");
    }

    #[test]
    fn every_repeated_refusal_fragment_is_removed() {
        assert_eq!(
            strip_refusal_copy("declinedanswerdeclineddeclined", "declined"),
            "answer"
        );
    }

    #[test]
    fn large_repeated_refusal_input_is_removed_in_one_pass() {
        let input = format!("{}visible", "ab".repeat(32 * 1024));
        assert!(input.len() >= 64 * 1024);
        assert_eq!(strip_refusal_copy(&input, "ab"), "visible");
    }

    #[test]
    fn refused_typed_reasoning_and_content_are_not_replayed_but_separate_reasoning_survives() {
        let mut metadata = CompletionMetadata::default();
        metadata.record_content_blocks(&json!([
            {"type": "thinking", "thinking": "private plan"},
            {"type": "text", "text": "partial"}
        ]));
        metadata.record_refusal_replaces_content();

        let typed_only = replay_parts(
            &assistant("I can't help with that.", Some("private plan")),
            &metadata,
        );
        assert_eq!(typed_only.text, "");
        assert_eq!(typed_only.reasoning, None);
        assert!(typed_only.refused);

        let mut separate_metadata = metadata;
        separate_metadata.record_separate_reasoning(true);
        let separate = replay_parts(
            &assistant("I can't help with that.", Some("kept notes")),
            &separate_metadata,
        );
        assert_eq!(separate.text, "");
        assert_eq!(separate.reasoning.as_deref(), Some("kept notes"));
    }

    #[test]
    fn google_thought_before_refusal_keeps_reasoning_first_and_refusal_second() {
        let mut metadata = CompletionMetadata::default();
        metadata.record_typed_reasoning(true);
        metadata.record_google_thought();
        metadata.record_refusal_replaces_content();
        let parts = replay_parts(
            &assistant("I can't help with that.", Some("secret plan")),
            &metadata,
        );
        assert_eq!(parts.text, "");
        assert_eq!(parts.reasoning.as_deref(), Some("secret plan"));
        assert!(parts.refused);
    }

    #[test]
    fn google_thought_promotion_depends_on_route_trust_and_marker_state() {
        let message = assistant("", Some("private thought"));

        let mut google = CompletionMetadata::default();
        google.record_google_thought();
        assert!(google.reasoning_promotion_veto());
        assert_eq!(
            crate::types::promoted_reasoning_answer(&message, &google, "stop", true),
            None
        );

        let untrusted = CompletionMetadata::default();
        assert_eq!(
            crate::types::promoted_reasoning_answer(&message, &untrusted, "stop", false),
            None
        );
        assert_eq!(
            crate::types::promoted_reasoning_answer(&message, &untrusted, "stop", true),
            Some("private thought")
        );
    }

    #[test]
    fn signed_thinking_blocks_never_satisfy_a_trusted_route() {
        let mut metadata = CompletionMetadata::default();
        metadata.record_content_blocks(&json!([
            {"type": "thinking", "thinking": "signed plan", "signature": "SIG"}
        ]));
        let message = assistant("", Some("signed plan"));
        assert!(metadata.reasoning_promotion_veto());
        assert_eq!(
            crate::types::promoted_reasoning_answer(&message, &metadata, "stop", true),
            None
        );
    }

    #[test]
    fn kept_tool_calls_are_only_calls_with_a_name() {
        let named = ToolCall {
            id: "call-1".to_owned(),
            name: "todo".to_owned(),
            arguments: json!({}),
        };
        let unnamed = ToolCall {
            id: "call-2".to_owned(),
            name: " ".to_owned(),
            arguments: json!({}),
        };
        assert!(has_kept_tool_call(&[named]));
        assert!(!has_kept_tool_call(&[unnamed]));
        assert!(!has_kept_tool_call(&[]));
    }

    #[test]
    fn gpt6_family_matches_versions_deployments_and_vendor_prefixes() {
        for model in [
            "gpt-6",
            " GPT-6 ",
            "gpt-6.1",
            "gpt-6.2-astra",
            "gpt-6.2-sol",
            "gpt-6-luna",
            "gpt-6_prod",
            "gpt-6:deployment",
            "openai/gpt-6.1-sol",
            "relay/GPT-6-astra-900k",
        ] {
            assert!(is_gpt6_family(model), "{model}");
        }
    }

    #[test]
    fn gpt6_family_rejects_names_that_continue_straight_on() {
        for model in [
            "",
            "gpt-6o",
            "gpt-60",
            "gpt-6clone",
            "gpt-6a",
            "gpt-5",
            "gpt-5.1",
            "gpt-16",
            "not-gpt-6",
            "gpt-6/gpt-5",
        ] {
            assert!(!is_gpt6_family(model), "{model}");
        }
    }
}
