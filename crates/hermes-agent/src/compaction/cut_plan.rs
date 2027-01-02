//! Deterministic transcript cut planning with no I/O or ambient state.

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use hermes_core::{
    DANGLING_NOTICES, INTERRUPTED_NOTICES, Message, Role, is_interrupted_tool_result,
    orphan_recovery_notice, tool_may_have_side_effect,
};

pub use crate::compaction::row_kinds::is_user_role_scaffolding;
use crate::compaction::row_kinds::{
    RowKind, SYNTHETIC_USER_FLAGS, classify_message, is_real_user_message, is_summary_carrier,
    json_truthy,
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

/// Whether restoring a reply preserves the required post-persistence shrink.
///
/// The persisted marker is part of the restored anchor on disk, so its token
/// overhead must be included before comparing the restored size with the input.
#[must_use]
pub const fn restored_reply_preserves_shrink(
    rough_in_tokens: usize,
    rough_out_tokens: usize,
    anchor_tokens_without_persisted_marker: usize,
    persisted_marker_overhead_tokens: usize,
) -> bool {
    let stamped_anchor_tokens =
        anchor_tokens_without_persisted_marker.saturating_add(persisted_marker_overhead_tokens);
    !(rough_out_tokens < rough_in_tokens
        && rough_in_tokens < rough_out_tokens.saturating_add(stamped_anchor_tokens))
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
///
/// Actionable user turn that is neither runtime text nor a producer-flagged
/// scaffolding row: compaction's one test for "a person typed this" (cut
/// points, anchors, the summary's user turns).
#[must_use]
pub fn is_real_user_turn(message: &Message) -> bool {
    if message.role != Role::User
        || message
            .display_kind
            .as_deref()
            .is_some_and(|kind| kind != "steer")
        || classify_message(message) == RowKind::ContextSummary
        || is_user_role_scaffolding(message)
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

/// A runtime user-role row stamped by its producer (nudges, task-list snapshots).
#[must_use]
pub fn has_scaffolding_flag(message: &Message) -> bool {
    message.display_metadata.as_ref().is_some_and(|metadata| {
        SYNTHETIC_USER_FLAGS
            .iter()
            .any(|flag| json_truthy(metadata.get(*flag)))
    })
}

/// Visible text-bearing assistant rows in the same logical reply turn as
/// `end_pos`, earliest first.
///
/// When more than one real user turn follows `end_pos`, the reply turn is
/// already closed by newer input, so only `end_pos` itself is a candidate.
#[must_use]
pub fn reply_turn_start_candidates<S>(
    messages: &[Message],
    end_pos: usize,
    is_summary: S,
    lower_bound: usize,
    is_real_user: Option<&dyn Fn(&Message) -> bool>,
) -> Vec<usize>
where
    S: Fn(&Message) -> bool,
{
    if end_pos >= messages.len() {
        return Vec::new();
    }
    if is_real_user.is_some_and(|predicate| {
        messages[end_pos.saturating_add(1)..]
            .iter()
            .filter(|message| predicate(message))
            .count()
            > 1
    }) {
        return vec![end_pos];
    }
    let mut starts = vec![end_pos];
    let mut index = end_pos;
    while index > lower_bound {
        index = index.saturating_sub(1);
        let message = &messages[index];
        if !matches!(message.role, Role::Assistant | Role::Tool) || is_summary(message) {
            break;
        }
        if message.role == Role::Assistant {
            if messages[index.saturating_add(1)].role == Role::Assistant {
                break;
            }
            if !message.content.trim().is_empty() {
                starts.insert(0, index);
            }
        }
    }
    starts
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

/// Persist an orphan-recovery effect disposition on a rewritten tool result.
fn stamp_orphan_effect_disposition(message: &mut Message, disposition: &str) {
    message
        .display_metadata
        .get_or_insert_with(serde_json::Map::new)
        .insert(
            "effect_disposition".to_owned(),
            serde_json::Value::String(disposition.to_owned()),
        );
}

fn is_orphan_interrupted_tool(message: &Message) -> bool {
    message.role == Role::Tool && is_interrupted_tool_result(&message.content)
}

fn should_recover_interrupted_block(message: &Message) -> bool {
    is_summary_carrier(message)
        || message
            .tool_calls
            .iter()
            .any(|call| tool_may_have_side_effect(&call.name))
}

fn emit_recovered_interrupted_block(
    cleaned: &mut Vec<Message>,
    message: &Message,
    tool_results: &[Message],
) {
    let call_names: HashMap<&str, &str> = message
        .tool_calls
        .iter()
        .map(|call| (call.id.as_str(), call.name.as_str()))
        .collect();
    cleaned.push(message.clone());
    for tool_result in tool_results {
        if is_interrupted_tool_result(&tool_result.content) {
            let name = tool_result
                .tool_call_id
                .as_deref()
                .and_then(|call_id| call_names.get(call_id).copied())
                .unwrap_or_default();
            let (disposition, notice) = orphan_recovery_notice(name, INTERRUPTED_NOTICES);
            let mut rewritten = tool_result.clone();
            notice.clone_into(&mut rewritten.content);
            stamp_orphan_effect_disposition(&mut rewritten, disposition);
            cleaned.push(rewritten);
        } else {
            cleaned.push(tool_result.clone());
        }
    }
}

/// Strip interrupted assistant-to-tool blocks anywhere in replay history.
///
/// Read-only blocks are dropped. A block with a side-effecting call is kept
/// with each interrupted result rewritten as an orphan-recovery notice, since
/// the effect may have happened. A read-only block whose assistant call turn
/// carries a compaction summary is kept the same way so the handoff survives
/// resume. A standalone interrupted tool result outside a call block is
/// dropped.
#[must_use]
pub fn strip_interrupted_tool_tails(messages: &[Message]) -> Vec<Message> {
    let mut cleaned = Vec::with_capacity(messages.len());
    let mut index = 0usize;
    while index < messages.len() {
        let message = &messages[index];
        if message.role == Role::Assistant && !message.tool_calls.is_empty() {
            let mut end = index.saturating_add(1);
            while end < messages.len() && messages[end].role == Role::Tool {
                end = end.saturating_add(1);
            }
            let tool_results = &messages[index.saturating_add(1)..end];
            if tool_results
                .iter()
                .any(|result| is_interrupted_tool_result(&result.content))
            {
                if should_recover_interrupted_block(message) {
                    emit_recovered_interrupted_block(&mut cleaned, message, tool_results);
                }
                index = end;
                continue;
            }
        }
        if !is_orphan_interrupted_tool(message) {
            cleaned.push(message.clone());
        }
        index = index.saturating_add(1);
    }
    cleaned
}

/// Strip or recover a trailing unanswered `assistant(tool_calls)` block.
///
/// A read-only tail is dropped. A side-effecting tail is kept with an
/// orphan-recovery result for every unanswered call, since the effect may have
/// happened. A read-only tail whose assistant call turn carries a compaction
/// summary is kept the same way so the handoff survives resume.
#[must_use]
pub fn strip_dangling_tool_call_tail(messages: &[Message]) -> Vec<Message> {
    let Some(last) = messages.last() else {
        return Vec::new();
    };
    if last.role != Role::Assistant || last.tool_calls.is_empty() {
        return messages.to_vec();
    }
    let side_effecting = last
        .tool_calls
        .iter()
        .any(|call| tool_may_have_side_effect(&call.name));
    if !side_effecting && !is_summary_carrier(last) {
        let mut stripped = messages.to_vec();
        stripped.truncate(messages.len().saturating_sub(1));
        return stripped;
    }
    let mut recovered = messages.to_vec();
    for call in &last.tool_calls {
        let name = if call.name.is_empty() {
            "unknown"
        } else {
            call.name.as_str()
        };
        let (disposition, notice) = orphan_recovery_notice(name, DANGLING_NOTICES);
        let mut result = Message::tool_result(call.id.clone(), name, notice);
        stamp_orphan_effect_disposition(&mut result, disposition);
        recovered.push(result);
    }
    recovered
}

/// Apply the destructive replay-cleanup transforms in canonical order.
///
/// Interrupted assistant-to-tool blocks are cleaned first, then a trailing
/// dangling unanswered assistant tool-call tail is stripped or recovered.
#[must_use]
pub fn sanitize_replay_history(messages: &[Message]) -> Vec<Message> {
    let cleaned = strip_interrupted_tool_tails(messages);
    strip_dangling_tool_call_tail(&cleaned)
}

#[cfg(test)]
mod tests {
    use hermes_core::{
        COMPRESSED_SUMMARY_METADATA_KEY, DANGLING_NOTICES, INTERRUPTED_NOTICES, Message, Role,
        ToolCall, message_effect_disposition,
    };
    use serde_json::Value;

    use super::{
        CutWindow, align_boundary_backward, align_boundary_forward, find_last_assistant,
        find_last_assistant_idx, find_last_user_idx, has_scaffolding_flag, is_real_user_turn,
        is_user_role_scaffolding, real_user_indices_desc, reply_turn_start_candidates,
        restored_reply_preserves_shrink, sanitize_replay_history, sanitize_tool_pairs,
        strip_dangling_tool_call_tail, strip_interrupted_tool_tails, tool_call_id_variants,
        walk_tail_budget,
    };
    use hermes_core::user_provenance::TODO_INJECTION_HEADER;

    #[test]
    fn restored_reply_shrink_guard_includes_the_persisted_marker() {
        assert!(restored_reply_preserves_shrink(100, 80, 20, 0));
        assert!(!restored_reply_preserves_shrink(100, 80, 20, 1));
        assert!(restored_reply_preserves_shrink(80, 100, usize::MAX, 1));
        assert!(restored_reply_preserves_shrink(100, 100, usize::MAX, 1));
    }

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

    fn named_call(id: &str, name: &str) -> Message {
        Message::assistant(
            "",
            None,
            vec![ToolCall {
                id: id.to_owned(),
                name: name.to_owned(),
                arguments: serde_json::json!({}),
            }],
        )
    }

    fn summary_call(id: &str, name: &str) -> Message {
        let mut message = named_call(id, name);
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
    fn protected_head_covering_the_transcript_yields_an_empty_window() {
        for n_messages in 0..=12 {
            for head_end in n_messages..=n_messages + 3 {
                let bound = isize::try_from(head_end).unwrap_or(isize::MAX);
                let window = CutWindow::new(bound, bound, n_messages);
                assert!(window.is_empty());
                assert_eq!(window.middle_range(), n_messages..n_messages);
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
    fn interrupted_read_only_round_with_summary_keeps_the_handoff_and_orphan_notice() {
        let interrupted = "partial output\n[Command interrupted]";
        let messages = vec![
            Message::system("sys"),
            Message::user("ask one"),
            named_call("call_2", "read_file"),
            Message::tool_result("call_2", "read_file", "ok"),
            summary_call("call_4", "read_file"),
            Message::tool_result("call_4", "read_file", interrupted),
            Message::assistant("reply five", None, Vec::new()),
        ];

        let cleaned = sanitize_replay_history(&messages);
        assert_eq!(cleaned.len(), messages.len());
        assert!(super::is_summary_carrier(&cleaned[4]));
        assert_eq!(cleaned[5].role, Role::Tool);
        assert_eq!(cleaned[5].tool_call_id.as_deref(), Some("call_4"));
        assert_eq!(cleaned[5].content, INTERRUPTED_NOTICES[1]);
        assert_eq!(
            message_effect_disposition(&cleaned[5]).as_deref(),
            Some("none")
        );
        assert!(
            !cleaned
                .iter()
                .any(|message| message.content.contains(interrupted))
        );
        assert_eq!(shape(&sanitize_replay_history(&cleaned)), shape(&cleaned));
    }

    #[test]
    fn dangling_unanswered_read_only_tail_with_summary_gets_orphan_recovery_result() {
        let messages = vec![
            Message::system("sys"),
            Message::user("ask"),
            summary_call("call_9", "read_file"),
        ];

        let cleaned = sanitize_replay_history(&messages);
        assert_eq!(cleaned.len(), messages.len() + 1);
        assert_eq!(cleaned[2].role, Role::Assistant);
        assert!(super::is_summary_carrier(&cleaned[2]));
        assert_eq!(cleaned[3].role, Role::Tool);
        assert_eq!(cleaned[3].tool_call_id.as_deref(), Some("call_9"));
        assert_eq!(cleaned[3].name.as_deref(), Some("read_file"));
        assert_eq!(cleaned[3].content, DANGLING_NOTICES[1]);
        assert_eq!(
            message_effect_disposition(&cleaned[3]).as_deref(),
            Some("none")
        );
        assert_eq!(
            shape(&strip_dangling_tool_call_tail(&cleaned)),
            shape(&cleaned)
        );
    }

    #[test]
    fn replay_cleanup_drops_plain_read_only_tails_and_recovers_side_effecting_ones() {
        let plain_read_only = vec![
            Message::user("go"),
            named_call("read-1", "read_file"),
            Message::tool_result("read-1", "read_file", "[Command interrupted]"),
            Message::user("next"),
        ];
        assert_eq!(
            shape(&strip_interrupted_tool_tails(&plain_read_only)),
            shape(&[Message::user("go"), Message::user("next")])
        );

        let side_effecting_block = vec![
            Message::user("go"),
            named_call("term-1", "terminal"),
            Message::tool_result("term-1", "terminal", "[Command interrupted]"),
        ];
        let cleaned = strip_interrupted_tool_tails(&side_effecting_block);
        assert_eq!(cleaned.len(), 3);
        assert_eq!(cleaned[2].content, INTERRUPTED_NOTICES[0]);
        assert_eq!(
            message_effect_disposition(&cleaned[2]).as_deref(),
            Some("unknown")
        );

        let dangling_read_only = vec![Message::user("go"), named_call("read-2", "read_file")];
        assert_eq!(
            shape(&strip_dangling_tool_call_tail(&dangling_read_only)),
            shape(&[Message::user("go")])
        );

        let dangling_side_effecting = vec![Message::user("go"), named_call("term-2", "terminal")];
        let recovered = strip_dangling_tool_call_tail(&dangling_side_effecting);
        assert_eq!(recovered.len(), 3);
        assert_eq!(recovered[2].role, Role::Tool);
        assert_eq!(recovered[2].content, DANGLING_NOTICES[0]);
        assert_eq!(
            message_effect_disposition(&recovered[2]).as_deref(),
            Some("unknown")
        );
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

    const CLOSED_OUTPUT_LIMIT_NUDGE: &str = "[System: Your previous response was truncated by the output length limit. Continue exactly where you left off. Do not restart or repeat prior text. Finish the answer directly.]";
    const CLOSED_LEGACY_NETWORK_NUDGE: &str = "[System: The previous response was cut off by a network error mid-stream. Continue exactly where you left off. Do not restart or repeat prior text. Finish the answer directly.]";
    const UNCHANGED_TAIL_NUDGE: &str =
        "[System: Your previous response was truncated. Please continue.]";

    fn image_only_user_message() -> Message {
        let mut message = Message::user("");
        message.images.push(hermes_core::ImageInput {
            media_type: "image/png".to_owned(),
            data_base64: "A".repeat(64),
            detail: None,
        });
        message
    }

    #[test]
    fn every_closed_and_unclosed_continuation_nudge_is_scaffolding() {
        for nudge in [
            CLOSED_OUTPUT_LIMIT_NUDGE,
            CLOSED_LEGACY_NETWORK_NUDGE,
            UNCHANGED_TAIL_NUDGE,
            "[System: Your previous response was truncated. Continue.",
            "[System: The previous response was cut off",
            "[System: Your previous response was truncated]",
        ] {
            let row = Message::user(nudge);
            assert!(
                is_user_role_scaffolding(&row),
                "nudge must be scaffolding: {nudge}"
            );
            assert!(!is_real_user_turn(&row), "nudge must not anchor: {nudge}");
            assert!(!super::is_real_user_message(&row), "nudge: {nudge}");
        }
    }

    #[test]
    fn trailing_user_text_keeps_a_quoted_nudge_a_person_turn() {
        for nudge in [
            CLOSED_OUTPUT_LIMIT_NUDGE,
            CLOSED_LEGACY_NETWORK_NUDGE,
            UNCHANGED_TAIL_NUDGE,
        ] {
            for separator in [" ", "\n", "\n\n"] {
                let content = format!("{nudge}{separator}why do I see this?");
                let row = Message::user(&content);
                assert!(
                    !is_user_role_scaffolding(&row),
                    "trailing text keeps the row human: {content:?}"
                );
                assert!(
                    is_real_user_turn(&row),
                    "trailing text keeps the row anchoring: {content:?}"
                );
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
            assert!(
                is_real_user_turn(&row),
                "reopened or doubled bracket keeps the row anchoring: {text:?}"
            );
        }
    }

    #[test]
    fn a_reopened_or_doubled_bracket_is_not_a_nudge() {
        for text in [
            "[System: The previous response was cut off, why [x]",
            "[System: Your previous response was truncated.] why?",
            "[System: Your previous response was truncated.]]",
        ] {
            let row = Message::user(text);
            assert!(
                !is_user_role_scaffolding(&row),
                "reopened bracket keeps the row human: {text}"
            );
        }
    }

    #[test]
    fn a_captionless_image_row_is_real_input_never_scaffolding() {
        let row = image_only_user_message();
        assert!(!is_user_role_scaffolding(&row));
        assert!(is_real_user_turn(&row));
        // It carries no words to stand in for a restated request.
        assert!(!super::is_real_user_message(&row));
    }

    #[test]
    fn a_producer_flagged_row_is_always_scaffolding() {
        for flag in super::SYNTHETIC_USER_FLAGS {
            let mut message = Message::user("Verify the change before finishing.");
            let mut metadata = serde_json::Map::new();
            metadata.insert(flag.to_owned(), serde_json::Value::Bool(true));
            message.display_metadata = Some(metadata);
            assert!(has_scaffolding_flag(&message), "{flag}");
            assert!(is_user_role_scaffolding(&message), "{flag}");
            assert!(!is_real_user_turn(&message), "{flag}");
        }
        let mut plain = Message::user("Verify the change before finishing.");
        plain.display_metadata = Some(serde_json::Map::new());
        assert!(!has_scaffolding_flag(&plain));
        assert!(!is_user_role_scaffolding(&plain));
    }

    #[test]
    fn a_lone_task_list_snapshot_is_scaffolding_but_inline_mentions_are_not() {
        let header = TODO_INJECTION_HEADER;
        let snapshot = format!("{header}\n- [ ] retained task");
        let row = Message::user(&snapshot);
        assert!(is_user_role_scaffolding(&row));
        assert!(!is_real_user_turn(&row));

        let inline = format!("{header} and my own following words");
        let row = Message::user(&inline);
        assert!(!is_user_role_scaffolding(&row));
        assert!(is_real_user_turn(&row));

        let merged = format!("please continue the deploy\n\n{header}\n- retained");
        let row = Message::user(&merged);
        assert!(!is_user_role_scaffolding(&row));
        assert!(is_real_user_turn(&row));
    }

    #[test]
    fn a_merged_human_constituent_quoting_a_nudge_keeps_its_question() {
        let first = CLOSED_OUTPUT_LIMIT_NUDGE;
        let second = format!("{CLOSED_OUTPUT_LIMIT_NUDGE} why do I see this?");
        let content = format!("{first}\n\n{second}");
        let mut message = Message::user(&content);
        let mut metadata = serde_json::Map::new();
        metadata.insert(
            hermes_core::MERGED_TURN_PREFIX.to_owned(),
            serde_json::Value::String(first.to_owned()),
        );
        message.display_metadata = Some(metadata);
        assert!(!is_user_role_scaffolding(&message));
        assert!(is_real_user_turn(&message));
    }

    #[test]
    fn scaffolding_parity_holds_between_the_classifier_and_the_turn_predicates() {
        let mut flagged = Message::user("generated");
        let mut metadata = serde_json::Map::new();
        metadata.insert(
            "_todo_snapshot_synthetic".to_owned(),
            serde_json::Value::Bool(true),
        );
        flagged.display_metadata = Some(metadata);
        let mut summary = Message::user("[CONTEXT SUMMARY]: handoff");
        let mut metadata = serde_json::Map::new();
        metadata.insert(
            COMPRESSED_SUMMARY_METADATA_KEY.to_owned(),
            serde_json::Value::Bool(true),
        );
        summary.display_metadata = Some(metadata);

        // Every scaffolding row is rejected by both turn predicates.
        let scaffolding_rows = vec![
            Message::user(CLOSED_OUTPUT_LIMIT_NUDGE),
            Message::user("[System: The previous response was cut off"),
            flagged,
            Message::user(format!("{TODO_INJECTION_HEADER}\n- retained")),
        ];
        for row in scaffolding_rows {
            assert!(is_user_role_scaffolding(&row), "{row:?}");
            assert!(!is_real_user_turn(&row), "{row:?}");
            assert!(!super::is_real_user_message(&row), "{row:?}");
        }

        // Real input is never scaffolding, and a summary carrier is neither.
        let real_rows = vec![
            Message::user("plain words"),
            image_only_user_message(),
            Message::user(format!("{CLOSED_OUTPUT_LIMIT_NUDGE} why?")),
        ];
        for row in real_rows {
            assert!(!is_user_role_scaffolding(&row), "{row:?}");
            assert!(is_real_user_turn(&row), "{row:?}");
        }
        assert!(!is_user_role_scaffolding(&summary));
        assert!(!is_real_user_turn(&summary));
    }

    #[test]
    fn reply_turn_start_candidates_walk_the_visible_reply_turn() {
        let messages = vec![
            Message::user("ask"),
            Message::assistant(
                "working",
                None,
                vec![ToolCall {
                    id: "c1".to_owned(),
                    name: "read".to_owned(),
                    arguments: serde_json::json!({}),
                }],
            ),
            Message::tool_result("c1", "read", "ok"),
            Message::assistant("final visible", None, Vec::new()),
            Message::user("next"),
            Message::assistant("reply", None, Vec::new()),
            Message::user("another"),
        ];
        let is_summary =
            |message: &Message| super::classify_message(message) == super::RowKind::ContextSummary;
        // One real user turn follows: the whole visible reply turn is a candidate.
        let candidates = reply_turn_start_candidates(&messages, 3, is_summary, 0, None);
        assert_eq!(candidates, vec![1, 3]);
        // Two real user turns follow: the reply turn is closed, only the end remains.
        let candidates =
            reply_turn_start_candidates(&messages, 3, is_summary, 0, Some(&is_real_user_turn));
        assert_eq!(candidates, vec![3]);
        // The lower bound stops the walk before the opening user turn.
        let candidates = reply_turn_start_candidates(&messages, 3, is_summary, 2, None);
        assert_eq!(candidates, vec![3]);
        // An out-of-range end position yields no candidates rather than panicking.
        assert_eq!(
            reply_turn_start_candidates(&messages, messages.len(), is_summary, 0, None),
            Vec::<usize>::new()
        );
    }
}
