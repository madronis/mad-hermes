//! Bounded, span-safe, provenance-safe primitives for compaction attempts.
//!
//! The compressor and prepared passes share these helpers so tool pairing,
//! immutable ranges, summary limits, and archive retention have one owner.

#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::ops::Range;

use hermes_core::{Message, Role, ToolCall};

/// Maximum characters in an archive list appended to a committed summary.
pub const ARCHIVE_LIST_MAX_CHARS: usize = 4_096;
/// Heading identifying the generated archive recovery section.
pub const ARCHIVE_LIST_HEADING: &str = "## Archived Tool Results";
/// Smallest hard cap for a model-written summary body.
pub const FALLBACK_SUMMARY_MAX_CHARS: usize = 8_000;
/// Number of four-character token units allowed per requested summary token.
pub const SUMMARY_OUTPUT_TOKEN_MULTIPLE: usize = 8;
const PREVIOUS_SUMMARY_SHARE_PERCENT: usize = 50;

/// Whether the active request can be restated without losing a content part.
///
/// A typed row's text payload is always a string, so the check reduces to the
/// absence of image, video, and audio parts: a captionless image row carries
/// no words to restate and must keep its media.
#[must_use]
pub fn is_text_only_content(message: &Message) -> bool {
    message.images.is_empty() && message.videos.is_empty() && message.audio.is_empty()
}

/// A checked half-open transcript span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompactionSpan {
    start: usize,
    end: usize,
}

impl CompactionSpan {
    /// Construct a nonempty span contained by `transcript_len`.
    #[must_use]
    pub fn new(start: usize, end: usize, transcript_len: usize) -> Option<Self> {
        (start < end && end <= transcript_len).then_some(Self { start, end })
    }

    /// Construct the possibly empty range from a protected system row and head rows.
    #[must_use]
    pub fn protected_head(messages: &[Message], protect_first_n: usize) -> Range<usize> {
        let system_rows = usize::from(
            messages
                .first()
                .is_some_and(|message| message.role == Role::System),
        );
        0..system_rows
            .saturating_add(protect_first_n)
            .min(messages.len())
    }

    /// First included row index.
    #[must_use]
    pub const fn start(self) -> usize {
        self.start
    }

    /// Exclusive ending row index.
    #[must_use]
    pub const fn end(self) -> usize {
        self.end
    }

    /// Convert to an ordinary Rust range.
    #[must_use]
    pub const fn range(self) -> Range<usize> {
        self.start..self.end
    }

    /// Whether `spans` is ordered, nonempty, contiguous, and within the transcript.
    #[must_use]
    pub fn is_contiguous(spans: &[Self], transcript_len: usize) -> bool {
        let Some(first) = spans.first() else {
            return false;
        };
        if first.start != 0 {
            return false;
        }
        let mut expected_end = 0_usize;
        for span in spans {
            if span.start != expected_end || span.start >= span.end || span.end > transcript_len {
                return false;
            }
            expected_end = span.end;
        }
        true
    }
}

/// Result of restoring rows that a compaction pass was not allowed to rewrite.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrozenRows {
    /// Index-aligned transcript with every frozen range restored.
    pub messages: Vec<Message>,
    /// Number of changed rows restored to their originals.
    pub restored: usize,
}

/// Restore every immutable span after an index-aligned pruning transform.
#[must_use]
pub fn restore_frozen_rows(
    original: &[Message],
    rewritten: &[Message],
    frozen: &[Range<usize>],
) -> FrozenRows {
    let mut messages = rewritten.to_vec();
    let mut restored = 0_usize;
    if original.len() != rewritten.len() {
        return FrozenRows { messages, restored };
    }
    for range in frozen {
        for index in range.clone() {
            let (Some(source), Some(target)) = (original.get(index), messages.get_mut(index))
            else {
                continue;
            };
            if source != target {
                restored = restored.saturating_add(1);
                *target = source.clone();
            }
        }
    }
    FrozenRows { messages, restored }
}

/// Find the nearest preceding call for every row, including pipe-delimited aliases.
///
/// Tool-call identifiers are not globally unique. The returned vector is
/// index-aligned and assigns a result only to the nearest preceding call with a
/// matching identifier, never to a later call that reuses that identifier.
#[must_use]
pub fn nearest_tool_calls(messages: &[Message]) -> Vec<Option<ToolCall>> {
    let mut latest = std::collections::HashMap::<String, ToolCall>::new();
    let mut calls = Vec::with_capacity(messages.len());
    for message in messages {
        if message.role == Role::Assistant {
            for call in &message.tool_calls {
                for alias in tool_id_variants(&call.id) {
                    latest.insert(alias, call.clone());
                }
            }
        }
        let matched = if message.role == Role::Tool {
            message
                .tool_call_id
                .as_deref()
                .and_then(|id| tool_id_variants(id).find_map(|alias| latest.get(&alias).cloned()))
        } else {
            None
        };
        calls.push(matched);
    }
    calls
}

/// Signed-reasoning replay range, from the latest user row through its signed reply.
///
/// Signed thinking and encrypted reasoning are represented as display metadata
/// arrays named `reasoning_details` or `codex_reasoning_items`. Empty ranges
/// mean that no signed replay span was found.
#[must_use]
pub fn signed_replay_span(messages: &[Message]) -> Range<usize> {
    let Some(last_user) = messages
        .iter()
        .rposition(|message| message.role == Role::User)
    else {
        return 0..0;
    };
    let Some(last_signed) = messages
        .iter()
        .enumerate()
        .skip(last_user.saturating_add(1))
        .rev()
        .find_map(|(index, message)| carries_signed_reasoning(message).then_some(index))
    else {
        return 0..0;
    };
    let mut end = last_signed.saturating_add(1);
    while messages
        .get(end)
        .is_some_and(|message| message.role == Role::Tool)
    {
        end = end.saturating_add(1);
    }
    last_user..end
}

fn carries_signed_reasoning(message: &Message) -> bool {
    if message.role != Role::Assistant {
        return false;
    }
    let Some(metadata) = message.display_metadata.as_ref() else {
        return false;
    };
    let signed_item = |item: &serde_json::Value| {
        item.as_object().is_some_and(|object| {
            object
                .get("signature")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|signature| !signature.is_empty())
                || object
                    .get("encrypted_content")
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|content| !content.is_empty())
                    && object.get("type").and_then(serde_json::Value::as_str) != Some("compaction")
        })
    };
    ["reasoning_details", "codex_reasoning_items"]
        .iter()
        .filter_map(|key| metadata.get(*key).and_then(serde_json::Value::as_array))
        .any(|items| items.iter().any(signed_item))
}

fn tool_id_variants(raw: &str) -> impl Iterator<Item = String> {
    let trimmed = raw.trim();
    let mut variants = Vec::new();
    if !trimmed.is_empty() {
        variants.push(trimmed.to_owned());
        if trimmed.contains('|') {
            variants.extend(
                trimmed
                    .split('|')
                    .map(str::trim)
                    .filter(|part| !part.is_empty())
                    .filter(|part| *part != trimmed)
                    .map(str::to_owned),
            );
        }
    }
    variants.into_iter()
}

/// Previous-summary and new-turn text sharing one summarizer input budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundedSummaryInput {
    /// Previous summary, capped to at most half the total character budget.
    pub previous: String,
    /// New turns, capped to the budget left by the previous summary.
    pub turns: String,
}

/// Bound iterative summarizer input as one budget rather than two independent caps.
#[must_use]
pub fn bound_summary_input(previous: &str, turns: &str, max_chars: usize) -> BoundedSummaryInput {
    let previous_cap = max_chars.saturating_mul(PREVIOUS_SUMMARY_SHARE_PERCENT) / 100;
    let previous = bound_text(previous, previous_cap);
    let turns_cap = max_chars.saturating_sub(previous.chars().count());
    BoundedSummaryInput {
        previous,
        turns: bound_text(turns, turns_cap),
    }
}

/// Hard character cap for a model-written summary body at its requested token budget.
#[must_use]
pub const fn summary_output_cap(summary_budget_tokens: usize) -> usize {
    if SUMMARY_OUTPUT_TOKEN_MULTIPLE.saturating_mul(summary_budget_tokens)
        > FALLBACK_SUMMARY_MAX_CHARS
    {
        SUMMARY_OUTPUT_TOKEN_MULTIPLE.saturating_mul(summary_budget_tokens)
    } else {
        FALLBACK_SUMMARY_MAX_CHARS
    }
}

/// Cap a model-written summary before deterministic sections are appended.
#[must_use]
pub fn bound_summary_output(summary: &str, summary_budget_tokens: usize) -> String {
    bound_text(summary, summary_output_cap(summary_budget_tokens))
}

fn bound_text(text: &str, max_chars: usize) -> String {
    let total = text.chars().count();
    if total <= max_chars {
        return text.to_owned();
    }
    if max_chars == 0 {
        return String::new();
    }
    let marker = " ... [truncated] ... ";
    if max_chars <= marker.chars().count() {
        return text.chars().take(max_chars).collect();
    }
    let content = max_chars.saturating_sub(marker.chars().count());
    let head = content.div_ceil(2);
    let tail = content / 2;
    let head: String = text.chars().take(head).collect();
    let tail: String = text.chars().skip(total.saturating_sub(tail)).collect();
    format!("{head}{marker}{tail}")
}

/// Deduplicate archive references by their last transcript mention, oldest first.
#[must_use]
pub fn ordered_archive_refs<I>(refs: I) -> Vec<String>
where
    I: IntoIterator<Item = String>,
    I::IntoIter: DoubleEndedIterator,
{
    let mut seen = HashSet::new();
    let mut newest_first = Vec::new();
    for reference in refs.into_iter().rev() {
        if seen.insert(reference.clone()) {
            newest_first.push(reference);
        }
    }
    newest_first.reverse();
    newest_first
}

/// Keep archive references that no retained row still mentions, in transcript age order.
#[must_use]
pub fn missing_archive_refs<I, R>(named: I, retained: R) -> Vec<String>
where
    I: IntoIterator<Item = String>,
    I::IntoIter: DoubleEndedIterator,
    R: IntoIterator<Item = String>,
{
    let retained: HashSet<String> = retained.into_iter().collect();
    ordered_archive_refs(named)
        .into_iter()
        .filter(|reference| !retained.contains(reference))
        .collect()
}

/// Render a bounded archive recovery section, newest paths first.
#[must_use]
pub fn bounded_archive_list(refs: &[String]) -> String {
    if refs.is_empty() {
        return String::new();
    }
    let mut lines = Vec::new();
    let mut used = ARCHIVE_LIST_HEADING.len().saturating_add(1);
    for (offset, reference) in refs.iter().rev().enumerate() {
        let line = format!("- {reference}\n");
        let overflow = format!("- ... {} older archive(s) omitted\n", refs.len() - offset);
        if used
            .saturating_add(line.len())
            .saturating_add(overflow.len())
            > ARCHIVE_LIST_MAX_CHARS
        {
            lines.push(overflow);
            return format!("{ARCHIVE_LIST_HEADING}\n{}", lines.concat());
        }
        used = used.saturating_add(line.len());
        lines.push(line);
    }
    format!("{ARCHIVE_LIST_HEADING}\n{}", lines.concat())
}

/// Return archive references named by a generated archive-list block.
///
/// Only a real [`ARCHIVE_LIST_HEADING`] line outside fenced code starts the
/// block, and only bullet lines inside that block are read. References keep
/// transcript order and duplicates are removed, so repeated compactions can
/// merge them with the references still named by live tool rows.
#[must_use]
pub fn archive_refs_from_summary(summary: &str) -> Vec<String> {
    let Some((_, body_start, body_end)) = archive_list_span(summary) else {
        return Vec::new();
    };
    let body = summary.get(body_start..body_end).unwrap_or_default();
    let mut fence = None;
    let mut references = Vec::new();
    for line in body.split_inclusive('\n') {
        let content = line.trim_end_matches(['\n', '\r']);
        let trimmed = content.trim_start();
        if let Some((marker, length)) = fence {
            if closes_fence(trimmed, marker, length) {
                fence = None;
            }
            continue;
        }
        if let Some(open) = opens_fence(trimmed) {
            fence = Some(open);
            continue;
        }
        let Some(reference) = content.trim().strip_prefix("- ") else {
            continue;
        };
        let reference = reference.trim();
        if !reference.is_empty() && !reference.starts_with("... ") {
            references.push(reference.to_owned());
        }
    }
    ordered_archive_refs(references)
}

/// Remove an old generated archive list from a previous summary before merging.
///
/// The heading must occupy its own Markdown line outside fenced code, at the
/// start of the input or after a newline; prose mentions and fenced examples
/// are left untouched. Everything from the heading through the next real
/// top-level heading is removed.
#[must_use]
pub fn strip_archive_list(summary: &str) -> String {
    let Some((start, heading_end)) = archive_heading_line(summary) else {
        return summary.to_owned();
    };
    let before = summary.get(..start).unwrap_or_default().trim_end();
    let Some(next_heading) = next_top_level_heading(summary, heading_end) else {
        return before.to_owned();
    };
    let rest = summary.get(next_heading..).unwrap_or_default().trim_end();
    if before.is_empty() {
        rest.to_owned()
    } else {
        format!("{before}\n\n{rest}")
    }
}

/// Find the generated heading on its own line and outside fenced code.
fn archive_heading_line(summary: &str) -> Option<(usize, usize)> {
    let mut offset = 0_usize;
    let mut fence = None;
    for line in summary.split_inclusive('\n') {
        let content = line.trim_end_matches(['\n', '\r']);
        let trimmed = content.trim_start();
        if let Some((marker, length)) = fence {
            if closes_fence(trimmed, marker, length) {
                fence = None;
            }
        } else if let Some(open) = opens_fence(trimmed) {
            fence = Some(open);
        } else if content.trim_end() == ARCHIVE_LIST_HEADING {
            return Some((offset, offset.saturating_add(content.len())));
        }
        offset = offset.saturating_add(line.len());
    }
    None
}

/// Return the span of the generated archive list as heading start, body start,
/// and body end.
///
/// The body ends at the next real top-level heading outside fenced code, or at
/// the end of the input when none follows.
fn archive_list_span(summary: &str) -> Option<(usize, usize, usize)> {
    let (start, heading_end) = archive_heading_line(summary)?;
    let body_end = next_top_level_heading(summary, heading_end).unwrap_or(summary.len());
    Some((start, heading_end, body_end))
}

/// Find the next real top-level Markdown heading at or after `from`.
fn next_top_level_heading(summary: &str, from: usize) -> Option<usize> {
    let tail = summary.get(from..)?;
    let mut offset = from;
    let mut fence = None;
    for line in tail.split_inclusive('\n') {
        let content = line.trim_end_matches(['\n', '\r']);
        let trimmed = content.trim_start();
        if let Some((marker, length)) = fence {
            if closes_fence(trimmed, marker, length) {
                fence = None;
            }
        } else if let Some(open) = opens_fence(trimmed) {
            fence = Some(open);
        } else if content.starts_with("## ") {
            return Some(offset);
        }
        offset = offset.saturating_add(line.len());
    }
    None
}

/// Fence marker and run length when `line` opens a fenced code block.
fn opens_fence(line: &str) -> Option<(u8, usize)> {
    let marker = *line.as_bytes().first()?;
    if marker != b'`' && marker != b'~' {
        return None;
    }
    let length = line
        .as_bytes()
        .iter()
        .take_while(|byte| **byte == marker)
        .count();
    (length >= 3).then_some((marker, length))
}

/// Whether `line` closes a fence opened with `marker` and `length`.
fn closes_fence(line: &str, marker: u8, length: usize) -> bool {
    let run = line
        .as_bytes()
        .iter()
        .take_while(|byte| **byte == marker)
        .count();
    run >= length && line.get(run..).is_some_and(|rest| rest.trim().is_empty())
}

#[cfg(test)]
mod tests {
    use hermes_core::{AudioInput, ImageInput, Message, VideoInput};

    use super::is_text_only_content;

    fn image_message() -> Message {
        let mut message = Message::user("");
        message.images.push(ImageInput {
            media_type: "image/png".to_owned(),
            data_base64: "A".repeat(64),
            detail: None,
        });
        message
    }

    #[test]
    fn text_only_content_reduces_to_the_absence_of_media_parts() {
        assert!(is_text_only_content(&Message::user("plain words")));
        assert!(is_text_only_content(&Message::user("")));
        assert!(is_text_only_content(&Message::system("sys")));
        assert!(is_text_only_content(&Message::assistant(
            "reply",
            None,
            Vec::new()
        )));
        assert!(is_text_only_content(&Message::tool_result(
            "c1", "read", "ok"
        )));
        assert!(!is_text_only_content(&image_message()));

        let mut video = Message::user("watch");
        video.videos.push(VideoInput {
            media_type: "video/mp4".to_owned(),
            data_base64: "A".repeat(64),
        });
        assert!(!is_text_only_content(&video));

        let mut audio = Message::user("listen");
        audio.audio.push(AudioInput {
            media_type: "audio/mpeg".to_owned(),
            data_base64: "A".repeat(64),
        });
        assert!(!is_text_only_content(&audio));
    }
}
