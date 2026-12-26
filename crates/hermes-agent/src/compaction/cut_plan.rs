//! Deterministic transcript cut planning with no I/O or ambient state.

#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::ops::Range;

use hermes_core::{Message, Role};

use crate::compaction::row_kinds::{
    RowKind, classify_message, is_real_user_message, is_summary_carrier,
};

/// Half-open compressible middle `[head_end, tail_start)` inside a transcript.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CutWindow {
    /// First candidate index, before clamping.
    pub head_end: isize,
    /// Exclusive candidate end, before clamping.
    pub tail_start: isize,
    /// Total transcript row count.
    pub n_messages: usize,
}

impl CutWindow {
    /// Construct a window with the same bounds as the upstream primitive.
    #[must_use]
    pub const fn new(head_end: isize, tail_start: isize, n_messages: usize) -> Self {
        Self {
            head_end,
            tail_start,
            n_messages,
        }
    }

    /// Clamped half-open range of rows eligible for compaction.
    #[must_use]
    pub fn middle_range(self) -> Range<usize> {
        let limit = isize::try_from(self.n_messages).unwrap_or(isize::MAX);
        let start = self.head_end.clamp(0, limit);
        let end = self.tail_start.clamp(start, limit);
        usize::try_from(start).unwrap_or(0)..usize::try_from(end).unwrap_or(0)
    }

    /// Number of rows in the clamped middle range.
    #[must_use]
    pub fn middle_count(self) -> usize {
        self.middle_range().len()
    }

    /// Whether the clamped middle contains no rows.
    #[must_use]
    pub fn is_empty(self) -> bool {
        self.middle_count() == 0
    }
}

/// Push a compress-start boundary forward past orphan result rows.
#[must_use]
pub fn align_boundary_forward(messages: &[Message], mut index: usize) -> usize {
    while messages
        .get(index)
        .is_some_and(|message| message.role == Role::Tool)
    {
        index = index.saturating_add(1);
    }
    index
}

/// Pull a compress-end boundary back so a call and its following results stay together.
#[must_use]
pub fn align_boundary_backward(messages: &[Message], index: usize) -> usize {
    if index == 0 || index >= messages.len() {
        return index;
    }
    let parent = messages[..index]
        .iter()
        .rposition(|message| message.role != Role::Tool);
    parent.map_or(index, |parent| {
        let message = &messages[parent];
        if message.role == Role::Assistant && !message.tool_calls.is_empty() {
            parent
        } else {
            index
        }
    })
}

/// Accumulate row prices newest-first until `ceiling`, once `min_tail` rows are retained.
///
/// The returned index is the first protected row. With `cut_at_break`, the row
/// that crosses the ceiling is retained; otherwise the amount excludes it.
#[must_use]
pub fn walk_tail_budget<F>(
    messages: &[Message],
    head_end: usize,
    ceiling: usize,
    min_tail: usize,
    cut_at_break: bool,
    price: F,
) -> (usize, usize)
where
    F: Fn(usize) -> usize,
{
    let n = messages.len();
    let mut accumulated = 0_usize;
    let mut cut = n;
    for index in (head_end.min(n)..n).rev() {
        let row_price = price(index);
        if accumulated.saturating_add(row_price) > ceiling && n.saturating_sub(index) >= min_tail {
            return (if cut_at_break { index } else { cut }, accumulated);
        }
        accumulated = accumulated.saturating_add(row_price);
        cut = index;
    }
    (cut, accumulated)
}

/// Whether a user-role row contains genuine, non-scaffolding input.
#[must_use]
pub fn is_real_user_turn(message: &Message) -> bool {
    if message.role != Role::User
        || message
            .display_kind
            .as_deref()
            .is_some_and(|kind| kind != "steer")
        || classify_message(message) == RowKind::ContextSummary
    {
        return false;
    }
    if is_real_user_message(message) {
        return true;
    }
    if !message.content.trim().is_empty()
        || (message.images.is_empty() && message.videos.is_empty() && message.audio.is_empty())
    {
        return false;
    }
    !hermes_core::classify_user_row_provenance(
        &hermes_core::UserRowInput::from_message(message),
        true,
    )
    .is_synthetic
}

/// Newest-first indices of genuine user turns at or after `head_end`.
#[must_use]
pub fn real_user_indices_desc(messages: &[Message], head_end: usize) -> Vec<usize> {
    messages
        .iter()
        .enumerate()
        .skip(head_end.min(messages.len()))
        .rev()
        .filter_map(|(index, message)| is_real_user_turn(message).then_some(index))
        .collect()
}

/// Latest genuine user turn at or after `head_end`.
#[must_use]
pub fn find_last_user_idx(messages: &[Message], head_end: usize) -> Option<usize> {
    messages
        .iter()
        .enumerate()
        .skip(head_end.min(messages.len()))
        .rev()
        .find_map(|(index, message)| is_real_user_turn(message).then_some(index))
}

/// Latest visible non-summary assistant reply, or the latest non-summary reply.
#[must_use]
pub fn find_last_assistant_idx<F>(
    messages: &[Message],
    head_end: usize,
    is_summary: F,
) -> Option<usize>
where
    F: Fn(&Message) -> bool,
{
    let mut last_any = None;
    for (index, message) in messages
        .iter()
        .enumerate()
        .skip(head_end.min(messages.len()))
        .rev()
    {
        if message.role != Role::Assistant || is_summary(message) {
            continue;
        }
        last_any.get_or_insert(index);
        if message_has_visible_text(message) {
            return Some(index);
        }
    }
    last_any
}

fn message_has_visible_text(message: &Message) -> bool {
    !message.content.trim().is_empty()
        && !crate::compaction::row_kinds::strip_think_blocks(&message.content)
            .trim()
            .is_empty()
}

/// Latest visible non-summary assistant reply, or the latest non-summary reply.
///
/// Convenience form of [`find_last_assistant_idx`] that judges summary rows
/// with [`is_summary_carrier`].
#[must_use]
pub fn find_last_assistant(messages: &[Message], head_end: usize) -> Option<usize> {
    find_last_assistant_idx(messages, head_end, is_summary_carrier)
}

/// Placeholder content for assistant rows whose tool calls were all stripped.
const STRIPPED_TOOL_CALL_CONTENT: &str = "(tool call removed)";

/// Drop orphan tool results and answered-less tool calls from a transcript.
///
/// A `Role::Tool` row survives only when any `|`-delimited variant of its
/// trimmed `tool_call_id` matches a variant of an assistant `tool_call` id
/// present in the input; empty or missing ids are orphans. Ids are
/// canonicalized by trimming, so padded call and result ids still pair up.
///
/// The last non-tool row keeps its assistant `tool_calls` verbatim as a
/// presumed in-flight exchange, including any trailing results that follow it.
/// Every other assistant row with calls keeps only the calls whose id shares
/// a variant with a surviving result. An assistant row reduced to no calls
/// and no visible text becomes `"(tool call removed)"` so the API never sees
/// an empty turn.
///
/// The transform is stateless and idempotent.
#[must_use]
pub fn sanitize_tool_pairs(messages: &[Message]) -> Vec<Message> {
    let last_non_tool = messages
        .iter()
        .rposition(|message| message.role != Role::Tool);

    // Id variants issued by any assistant row; pipe-delimited ids pair up.
    let call_id_variants: HashSet<&str> = messages
        .iter()
        .filter(|message| message.role == Role::Assistant)
        .flat_map(|message| &message.tool_calls)
        .flat_map(|call| tool_call_id_variants(&call.id))
        .collect();

    // A tool result row survives the orphan filter when any of its id
    // variants matches a call id variant.
    let result_survives = |message: &Message| {
        result_call_id(message).is_some_and(|id| {
            tool_call_id_variants(id)
                .iter()
                .any(|variant| call_id_variants.contains(variant))
        })
    };

    // Id variants answered by the tool result rows that survive above.
    let result_id_variants: HashSet<&str> = messages
        .iter()
        .filter(|message| message.role == Role::Tool && result_survives(message))
        .filter_map(result_call_id)
        .flat_map(tool_call_id_variants)
        .collect();

    let mut sanitized = Vec::with_capacity(messages.len());
    for (index, message) in messages.iter().enumerate() {
        match message.role {
            Role::Tool => {
                if result_survives(message) {
                    sanitized.push(message.clone());
                }
            }
            Role::Assistant if !message.tool_calls.is_empty() && Some(index) != last_non_tool => {
                let mut replacement = message.clone();
                replacement.tool_calls = message
                    .tool_calls
                    .iter()
                    .filter(|call| {
                        tool_call_id_variants(&call.id)
                            .iter()
                            .any(|variant| result_id_variants.contains(variant))
                    })
                    .cloned()
                    .collect();
                if replacement.tool_calls.is_empty() && replacement.content.trim().is_empty() {
                    STRIPPED_TOOL_CALL_CONTENT.clone_into(&mut replacement.content);
                }
                sanitized.push(replacement);
            }
            _ => sanitized.push(message.clone()),
        }
    }
    sanitized
}

/// Canonical, non-empty trimmed call id of a tool result row, if any.
fn result_call_id(message: &Message) -> Option<&str> {
    message
        .tool_call_id
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty())
}

/// All `|`-delimited id variants of a raw call or result id.
///
/// Returns the full trimmed id, plus every non-empty trimmed pipe-separated
/// segment when the id contains a pipe, deduplicated in first-seen order.
/// Empty or whitespace-only ids yield no variants.
fn tool_call_id_variants(raw: &str) -> Vec<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let mut variants = vec![trimmed];
    if trimmed.contains('|') {
        for segment in trimmed.split('|') {
            let segment = segment.trim();
            if !segment.is_empty() && !variants.contains(&segment) {
                variants.push(segment);
            }
        }
    }
    variants
}

#[cfg(test)]
mod tests {
    use hermes_core::{COMPRESSED_SUMMARY_METADATA_KEY, Message, Role, ToolCall};
    use serde_json::Value;

    use super::{
        CutWindow, align_boundary_backward, align_boundary_forward, find_last_assistant,
        find_last_assistant_idx, find_last_user_idx, is_real_user_turn, real_user_indices_desc,
        sanitize_tool_pairs, tool_call_id_variants, walk_tail_budget,
    };

    fn assistant_call(id: &str) -> Message {
        Message::assistant(
            "",
            None,
            vec![ToolCall {
                id: id.to_owned(),
                name: "read".to_owned(),
                arguments: serde_json::json!({}),
            }],
        )
    }

    fn calls(content: &str, ids: &[&str]) -> Message {
        Message::assistant(
            content,
            None,
            ids.iter()
                .map(|id| ToolCall {
                    id: (*id).to_owned(),
                    name: "read".to_owned(),
                    arguments: serde_json::json!({}),
                })
                .collect(),
        )
    }

    /// Comparable transcript projection: roles, text, call ids, and result ids.
    fn shape(messages: &[Message]) -> Vec<(Role, String, Vec<String>, Option<String>)> {
        messages
            .iter()
            .map(|message| {
                (
                    message.role,
                    message.content.clone(),
                    message
                        .tool_calls
                        .iter()
                        .map(|call| call.id.clone())
                        .collect(),
                    message.tool_call_id.clone(),
                )
            })
            .collect()
    }

    fn summary() -> Message {
        let mut message = Message::assistant("[CONTEXT SUMMARY]", None, Vec::new());
        let mut metadata = serde_json::Map::new();
        metadata.insert(
            COMPRESSED_SUMMARY_METADATA_KEY.to_owned(),
            Value::Bool(true),
        );
        message.display_metadata = Some(metadata);
        message
    }

    fn transcript(seed: u64) -> Vec<Message> {
        let mut state = seed.max(1);
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 32) as usize
        };
        let mut messages = Vec::new();
        if next() % 2 == 0 {
            messages.push(Message::system("sys"));
        }
        for index in 0..next() % 15 {
            match next() % 7 {
                0 => messages.push(Message::user(format!("user turn {index}"))),
                1 => messages.push(Message::user("   ")),
                2 if index % 2 == 0 => messages.push(Message::assistant(
                    format!("reply {index}"),
                    None,
                    Vec::new(),
                )),
                3 => messages.push(summary()),
                4 => {
                    let id = format!("call-{index}");
                    messages.push(assistant_call(&id));
                    for result in 0..=(next() % 3) {
                        messages.push(Message::tool_result(format!("{id}-{result}"), "read", "ok"));
                    }
                }
                5 => messages.push(Message::tool_result("orphan", "read", "orphan")),
                _ => messages.push(Message::assistant("", None, Vec::new())),
            }
        }
        messages
    }

    #[test]
    fn cut_window_exhaustively_clamps_both_bounds() {
        for head_end in -5..=30 {
            for tail_start in -5..=30 {
                for n_messages in 0..=25 {
                    let window = CutWindow::new(head_end, tail_start, n_messages);
                    let range = window.middle_range();
                    assert!(range.start <= range.end);
                    assert!(range.end <= n_messages);
                    assert_eq!(window.middle_count(), range.len());
                    assert_eq!(window.is_empty(), range.is_empty());
                }
            }
        }
    }

    #[test]
    fn boundary_alignment_is_monotonic_idempotent_and_group_safe_for_200_transcripts() {
        for seed in 1..=200 {
            let messages = transcript(seed);
            for index in 0..=messages.len() {
                let forward = align_boundary_forward(&messages, index);
                assert!((index..=messages.len()).contains(&forward));
                assert_eq!(align_boundary_forward(&messages, forward), forward);
                if let Some(message) = messages.get(forward) {
                    assert_ne!(message.role, hermes_core::Role::Tool);
                }

                let backward = align_boundary_backward(&messages, index);
                assert!(backward <= index);
                if index == 0 || index == messages.len() {
                    assert_eq!(backward, index);
                }
                if messages
                    .get(backward)
                    .is_some_and(|message| message.role == hermes_core::Role::Tool)
                {
                    let parent = messages[..backward]
                        .iter()
                        .rposition(|message| message.role != hermes_core::Role::Tool);
                    assert!(!parent.is_some_and(|parent| {
                        messages[parent].role == hermes_core::Role::Assistant
                            && !messages[parent].tool_calls.is_empty()
                    }));
                }
            }
        }
    }

    #[test]
    fn tail_budget_accepts_only_complete_prefixes_and_honors_break_mode_for_200_cases() {
        let mut state = 7_u64;
        for _ in 0..200 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let n = ((state >> 32) as usize % 25) + 1;
            let state_usize = usize::try_from(state).unwrap_or(usize::MAX);
            let prices: Vec<usize> = (0..n)
                .map(|index| (index * 73 + state_usize) % 501)
                .collect();
            let messages: Vec<Message> = (0..n)
                .map(|index| Message::user(index.to_string()))
                .collect();
            let ceiling = state_usize % 3_001;
            let min_tail = (state_usize >> 8) % 11;
            let head_end = (state_usize >> 16) % (n + 1);
            let (keep, accumulated) =
                walk_tail_budget(&messages, head_end, ceiling, min_tail, false, |index| {
                    prices[index]
                });
            let (breaking, breaking_accumulated) =
                walk_tail_budget(&messages, head_end, ceiling, min_tail, true, |index| {
                    prices[index]
                });
            assert!((head_end..=n).contains(&keep));
            assert!((head_end..=n).contains(&breaking));
            assert_eq!(accumulated, breaking_accumulated);
            assert_eq!(accumulated, prices[keep..].iter().sum::<usize>());
            assert!(breaking == keep || breaking + 1 == keep);
        }
    }

    #[test]
    fn anchors_agree_with_full_scans_for_200_transcripts() {
        for seed in 201..=400 {
            let messages = transcript(seed);
            for head_end in 0..=messages.len() {
                let descending = real_user_indices_desc(&messages, head_end);
                let expected: Vec<usize> = messages
                    .iter()
                    .enumerate()
                    .skip(head_end)
                    .rev()
                    .filter_map(|(index, message)| is_real_user_turn(message).then_some(index))
                    .collect();
                assert_eq!(descending, expected);
                assert_eq!(
                    find_last_user_idx(&messages, head_end),
                    descending.first().copied()
                );

                let assistant = find_last_assistant_idx(&messages, head_end, |message| {
                    super::classify_message(message) == super::RowKind::ContextSummary
                });
                let non_summary: Vec<usize> = messages
                    .iter()
                    .enumerate()
                    .skip(head_end)
                    .filter(|(_, message)| {
                        message.role == hermes_core::Role::Assistant
                            && super::classify_message(message) != super::RowKind::ContextSummary
                    })
                    .map(|(index, _)| index)
                    .collect();
                if non_summary.is_empty() {
                    assert_eq!(assistant, None);
                } else {
                    let visible = non_summary.iter().rev().copied().find(|index| {
                        !messages[*index].content.trim().is_empty()
                            && !crate::compaction::row_kinds::strip_think_blocks(
                                &messages[*index].content,
                            )
                            .trim()
                            .is_empty()
                    });
                    assert_eq!(assistant, visible.or_else(|| non_summary.last().copied()));
                }
            }
        }
    }

    #[test]
    fn sanitize_drops_orphan_tool_results_and_keeps_paired_rows() {
        let mut missing_id = Message::tool_result("anything", "read", "no id");
        missing_id.tool_call_id = None;
        let messages = vec![
            Message::user("go"),
            calls("", &["a"]),
            Message::tool_result("a", "read", "ok"),
            Message::tool_result("missing-call", "read", "orphan"),
            missing_id,
            Message::tool_result("   ", "read", "blank id"),
            Message::assistant("done", None, Vec::new()),
        ];
        assert_eq!(
            shape(&sanitize_tool_pairs(&messages)),
            shape(&[
                Message::user("go"),
                calls("", &["a"]),
                Message::tool_result("a", "read", "ok"),
                Message::assistant("done", None, Vec::new()),
            ])
        );
    }

    #[test]
    fn sanitize_strips_unanswered_calls_and_fills_empty_assistant_content() {
        let messages = vec![
            calls("", &["a"]),
            Message::tool_result("a", "read", "ok"),
            calls("", &["b"]),
            Message::user("next"),
        ];
        assert_eq!(
            shape(&sanitize_tool_pairs(&messages)),
            shape(&[
                calls("", &["a"]),
                Message::tool_result("a", "read", "ok"),
                Message::assistant("(tool call removed)", None, Vec::new()),
                Message::user("next"),
            ])
        );
    }

    #[test]
    fn sanitize_keeps_visible_text_when_calls_are_stripped() {
        let messages = vec![calls("working on it", &["b"]), Message::user("next")];
        assert_eq!(
            shape(&sanitize_tool_pairs(&messages)),
            shape(&[
                Message::assistant("working on it", None, Vec::new()),
                Message::user("next"),
            ])
        );
    }

    #[test]
    fn sanitize_keeps_only_answered_calls_from_a_partial_batch() {
        let messages = vec![
            calls("", &["a", "b"]),
            Message::tool_result("a", "read", "ok"),
            Message::user("next"),
        ];
        assert_eq!(
            shape(&sanitize_tool_pairs(&messages)),
            shape(&[
                calls("", &["a"]),
                Message::tool_result("a", "read", "ok"),
                Message::user("next"),
            ])
        );
    }

    #[test]
    fn sanitize_preserves_trailing_in_flight_calls_and_results() {
        let at_the_end = vec![
            Message::user("go"),
            calls("", &["a"]),
            Message::tool_result("a", "read", "ok"),
            calls("", &["b"]),
        ];
        assert_eq!(shape(&sanitize_tool_pairs(&at_the_end)), shape(&at_the_end));

        let multi_call_batch = vec![
            Message::user("go"),
            calls("", &["a", "b"]),
            Message::tool_result("a", "read", "ok"),
            Message::tool_result("b", "read", "ok"),
        ];
        assert_eq!(
            shape(&sanitize_tool_pairs(&multi_call_batch)),
            shape(&multi_call_batch)
        );
    }

    #[test]
    fn sanitize_keeps_partial_batch_and_trailing_result_verbatim() {
        let messages = vec![
            Message::user("go"),
            calls("", &["a", "b"]),
            Message::tool_result("a", "read", "ok"),
        ];
        assert_eq!(shape(&sanitize_tool_pairs(&messages)), shape(&messages));
    }

    #[test]
    fn tool_call_id_variants_splits_pipe_delimited_ids() {
        assert_eq!(tool_call_id_variants("fc_7"), ["fc_7"]);
        assert_eq!(
            tool_call_id_variants("  call_7|fc_7  "),
            ["call_7|fc_7", "call_7", "fc_7"]
        );
        assert_eq!(tool_call_id_variants("a|a"), ["a|a", "a"]);
        assert_eq!(tool_call_id_variants("a||b|"), ["a||b|", "a", "b"]);
        assert_eq!(tool_call_id_variants("|"), ["|"]);
        assert_eq!(tool_call_id_variants(""), [] as [&str; 0]);
        assert_eq!(tool_call_id_variants("   "), [] as [&str; 0]);
    }

    #[test]
    fn sanitize_pairs_pipe_delimited_call_and_result_ids_in_both_directions() {
        let call_is_plain = vec![
            Message::user("go"),
            calls("", &["fc_7"]),
            Message::tool_result("call_7|fc_7", "read", "ok"),
            Message::user("next"),
        ];
        assert_eq!(
            shape(&sanitize_tool_pairs(&call_is_plain)),
            shape(&call_is_plain)
        );

        let result_is_plain = vec![
            Message::user("go"),
            calls("", &["call_7|fc_7"]),
            Message::tool_result("fc_7", "read", "ok"),
            Message::user("next"),
        ];
        assert_eq!(
            shape(&sanitize_tool_pairs(&result_is_plain)),
            shape(&result_is_plain)
        );
    }

    #[test]
    fn sanitize_strips_results_and_calls_that_share_no_pipe_variant() {
        let orphan_result = vec![
            Message::user("go"),
            calls("", &["call_7|fc_7"]),
            Message::tool_result("other", "read", "nope"),
            Message::user("next"),
        ];
        assert_eq!(
            shape(&sanitize_tool_pairs(&orphan_result)),
            shape(&[
                Message::user("go"),
                Message::assistant("(tool call removed)", None, Vec::new()),
                Message::user("next"),
            ])
        );

        let orphan_call = vec![
            Message::user("go"),
            calls("", &["other"]),
            Message::tool_result("call_7|fc_7", "read", "nope"),
            Message::user("next"),
        ];
        assert_eq!(
            shape(&sanitize_tool_pairs(&orphan_call)),
            shape(&[
                Message::user("go"),
                Message::assistant("(tool call removed)", None, Vec::new()),
                Message::user("next"),
            ])
        );
    }

    #[test]
    fn sanitize_tool_pairs_is_idempotent() {
        let fixtures: Vec<Vec<Message>> = vec![
            Vec::new(),
            vec![Message::user("go")],
            vec![
                calls("", &["a"]),
                Message::tool_result("a", "read", "ok"),
                calls("", &["b"]),
                Message::user("next"),
                calls("", &["c"]),
                Message::tool_result("c", "read", "ok"),
                Message::tool_result("orphan", "read", "gone"),
            ],
            vec![
                Message::user("go"),
                calls("", &["a", "b"]),
                Message::tool_result("a", "read", "ok"),
            ],
            vec![
                Message::user("go"),
                calls("", &["fc_7"]),
                Message::tool_result("call_7|fc_7", "read", "ok"),
                Message::user("next"),
            ],
            vec![
                Message::user("go"),
                calls("", &["fc_7", "other"]),
                Message::tool_result("call_7|fc_7", "read", "ok"),
            ],
            vec![
                Message::user("go"),
                calls("", &["call_7|fc_7", "unmatched"]),
                Message::tool_result("fc_7", "read", "ok"),
                calls("", &["unmatched"]),
                Message::tool_result("other", "read", "gone"),
                Message::user("next"),
            ],
            vec![calls("", &["x"])],
            vec![
                calls("note", &["x"]),
                Message::tool_result("orphan", "read", "gone"),
                Message::assistant("tail", None, Vec::new()),
            ],
        ];
        for fixture in fixtures {
            let once = sanitize_tool_pairs(&fixture);
            let twice = sanitize_tool_pairs(&once);
            assert_eq!(shape(&twice), shape(&once));
        }
    }

    #[test]
    fn find_last_assistant_matches_the_predicate_form() {
        for seed in 1..=50 {
            let messages = transcript(seed);
            for head_end in 0..=messages.len() {
                assert_eq!(
                    find_last_assistant(&messages, head_end),
                    find_last_assistant_idx(&messages, head_end, |message| {
                        super::classify_message(message) == super::RowKind::ContextSummary
                    })
                );
            }
        }
    }
}
