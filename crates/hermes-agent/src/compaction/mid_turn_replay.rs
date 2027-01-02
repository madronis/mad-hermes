//! Bounded replay for mid-turn and idle transcript compaction.
//!
//! A prior completed tool round must not be restored wholesale merely because
//! one token was saved. Replay of those rounds spends at most half the actual
//! savings and half the room below the compressor's own threshold after request
//! overhead. The closing answer is charged separately. Idle compaction instead
//! anchors its user request before replayed tool rounds and the final answer.

#![forbid(unsafe_code)]

use hermes_core::user_provenance::COMPRESSED_SUMMARY_METADATA_KEY;
use hermes_core::{Message, Role};
use serde_json::Map;

use crate::compaction::inflight_turn::{
    INFLIGHT_TASK_REPLAY_HEADER, STEER_MARKER_CLOSE, STEER_MARKER_LEAD,
};
use crate::compaction::row_kinds::{
    is_real_user_message, is_summary_carrier, request_behind_summary,
};

/// What ensuring a compressed transcript opens with a user turn did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UserTurnAnchorOutcome {
    /// The anchor was already present.
    AlreadyPresent,
    /// A fresh anchor was inserted.
    Inserted,
    /// The transcript opens with a continuation marker.
    Continuation,
}

/// Ensure a compressed transcript opens with a user turn, deduplicating
/// against the request a summary carrier holds.
///
/// Port of upstream `agent/compaction/transcript_anchors.py`
/// (`_ensure_compressed_has_user_turn`). A request behind the new summary is
/// the live intent only while nothing newer was said: a newer user turn or
/// tool-row steer the engine dropped is still restored. The same turn is
/// recognized by `message_uid` when both rows carry one, since the same words
/// said again later are a new turn; else by trimmed text (a tool-row steer, or
/// a row a third-party engine wrote afresh, has no uid).
#[must_use]
pub fn ensure_compressed_has_user_turn(
    original: &[Message],
    compressed: &mut Vec<Message>,
) -> UserTurnAnchorOutcome {
    // The in-flight request was restated onto the summary carrier; an anchor
    // would duplicate it.
    if compressed.iter().any(is_merged_inflight_replay) {
        return UserTurnAnchorOutcome::AlreadyPresent;
    }
    let behind: Vec<(String, Option<String>)> = compressed
        .iter()
        .filter_map(request_behind_summary)
        .map(|row| (row.content, row.uid))
        .collect();
    let carried = |text: &str, uid: Option<&str>| {
        behind
            .iter()
            .any(|(row_text, row_uid)| match (uid, row_uid.as_deref()) {
                (Some(uid), Some(row_uid)) => uid == row_uid,
                _ => text.trim() == row_text.as_str(),
            })
    };
    // One reversed positional scan: the anchor is whichever intent-bearing row
    // is LAST in the original transcript. Scanning steer then user would let an
    // older consumed steer outrank a newer real user request and replay it.
    for message in original.iter().rev() {
        if is_real_user_message(message) {
            if carried(&message.content, message.uid.as_deref()) {
                return UserTurnAnchorOutcome::AlreadyPresent;
            }
            insert_real_user_anchor(compressed, fresh_compaction_message_copy(message));
            return UserTurnAnchorOutcome::Inserted;
        }
        if !behind.is_empty() && request_behind_summary(message).is_some() {
            // The newest intent is an older summary's request; the new one
            // carries it on.
            return UserTurnAnchorOutcome::AlreadyPresent;
        }
        if message.role == Role::Tool
            && let Some(steer_text) = extract_steer_text(message)
        {
            if carried(&steer_text, None) {
                return UserTurnAnchorOutcome::AlreadyPresent;
            }
            insert_real_user_anchor(compressed, Message::user(steer_text));
            return UserTurnAnchorOutcome::Inserted;
        }
    }
    if !behind.is_empty() {
        return UserTurnAnchorOutcome::AlreadyPresent;
    }
    UserTurnAnchorOutcome::Continuation
}

/// Insert a missing reply slice at `index`, splitting a summary+request
/// combined row so the reply lands between the two.
///
/// Port of upstream `agent/compaction/transcript_anchors.py`
/// (`_insert_missing_reply_slice`). Summary and request share the row that
/// opens the transcript. A reply in front of it would lead with an assistant
/// row, which strict providers reject: the reply goes between the two instead.
pub fn insert_missing_reply_slice(
    compressed: &mut Vec<Message>,
    index: usize,
    anchors: &[Message],
) {
    let mut index = index;
    if index < compressed.len()
        && request_behind_summary(&compressed[index]).is_some()
        && let Some((summary, request)) = split_user_originated_turn(&compressed[index])
    {
        compressed.splice(index..=index, [summary, request]);
        index = index.saturating_add(1);
    }
    compressed.splice(index..index, anchors.iter().cloned());
}

/// Keep the latest delivered closing answer across compaction.
///
/// The re-anchor prices the candidate and the missing answer before insertion,
/// just like the shrink check at the commit boundary. A sizing failure is
/// returned to the caller so it can refuse the whole candidate rather than
/// committing an unmeasurable transcript. `rough_in` is the measured original
/// transcript size and `measure` prices any candidate slice the same way.
///
/// # Errors
///
/// Returns the estimator's error when either the candidate or the answer
/// cannot be measured.
pub fn ensure_compressed_keeps_last_assistant_reply<F>(
    original: &[Message],
    compressed: &mut Vec<Message>,
    rough_in: usize,
    measure: F,
) -> Result<Option<Vec<Message>>, String>
where
    F: Fn(&[Message]) -> Result<usize, String>,
{
    let Some((reply_index, reply)) = original.iter().enumerate().rev().find(|(_, message)| {
        message.role == Role::Assistant
            && message.tool_calls.is_empty()
            && !is_summary_carrier(message)
            && !message.content.trim().is_empty()
    }) else {
        return Ok(None);
    };
    if reply_index.saturating_add(1) != original.len()
        || compressed
            .iter()
            .any(|message| reply_rows_match(message, reply))
    {
        return Ok(None);
    }

    let anchors = [fresh_compaction_message_copy(reply)];
    let index = compressed
        .iter()
        .rposition(is_summary_carrier)
        .unwrap_or(compressed.len());
    if !slot_allows_reply(compressed, index) {
        return Ok(None);
    }
    let rough_out = measure(compressed)?;
    let answer_tokens = measure(&anchors)?;
    if rough_out < rough_in
        && !crate::compaction::cut_plan::restored_reply_preserves_shrink(
            rough_in,
            rough_out,
            answer_tokens,
            0,
        )
    {
        return Ok(None);
    }
    insert_missing_reply_slice(compressed, index, &anchors);
    Ok(Some(anchors.to_vec()))
}

/// Whether two rows represent the same delivered reply.
fn reply_rows_match(candidate: &Message, original: &Message) -> bool {
    match (candidate.uid.as_deref(), original.uid.as_deref()) {
        (Some(candidate), Some(original)) => candidate == original,
        _ => {
            candidate.role == original.role
                && candidate.content.trim() == original.content.trim()
                && candidate.tool_call_id == original.tool_call_id
                && candidate.name == original.name
                && candidate.tool_calls.len() == original.tool_calls.len()
                && candidate.tool_calls.iter().zip(&original.tool_calls).all(
                    |(candidate, original)| {
                        candidate.id == original.id && candidate.name == original.name
                    },
                )
        }
    }
}

/// Whether one closing assistant answer can occupy `index` without breaking
/// role alternation or splitting a tool round.
fn slot_allows_reply(compressed: &[Message], index: usize) -> bool {
    let left_is_assistant = index > 0 && compressed[index - 1].role == Role::Assistant;
    let right_blocks_insertion = compressed
        .get(index)
        .is_some_and(|message| matches!(message.role, Role::Assistant | Role::Tool));
    !left_is_assistant && !right_blocks_insertion
}

/// Whether `message` is a summary carrier that restates the in-flight request.
fn is_merged_inflight_replay(message: &Message) -> bool {
    is_summary_carrier(message) && message.content.contains(INFLIGHT_TASK_REPLAY_HEADER)
}

/// Insert `anchor` right after the last summary carrier, or at the front past
/// a leading system row when no carrier stands.
fn insert_real_user_anchor(compressed: &mut Vec<Message>, anchor: Message) {
    let insert_at = compressed.iter().rposition(is_summary_carrier).map_or_else(
        || {
            usize::from(
                compressed
                    .first()
                    .is_some_and(|message| message.role == Role::System),
            )
        },
        |index| index.saturating_add(1),
    );
    compressed.insert(insert_at, anchor);
}

/// A copy of `message` with the compaction summary flag removed.
fn fresh_compaction_message_copy(message: &Message) -> Message {
    let mut copy = message.clone();
    drop_metadata_key(&mut copy, COMPRESSED_SUMMARY_METADATA_KEY);
    copy
}

/// Remove a `display_metadata` key, dropping the map when it becomes empty.
fn drop_metadata_key(message: &mut Message, key: &str) {
    let removed = message
        .display_metadata
        .as_mut()
        .is_some_and(|values| values.remove(key).is_some());
    if removed && message.display_metadata.as_ref().is_some_and(Map::is_empty) {
        message.display_metadata = None;
    }
}

/// The steer text a tool row carries, when its content is a steer marker.
fn extract_steer_text(message: &Message) -> Option<String> {
    if message.role != Role::Tool {
        return None;
    }
    let text = message.content.trim();
    let start = text.find(STEER_MARKER_LEAD)?;
    let after_lead = start + STEER_MARKER_LEAD.len();
    let close = text[after_lead..].find(STEER_MARKER_CLOSE)?;
    let body = text[after_lead..after_lead + close].trim();
    (!body.is_empty()).then(|| body.to_owned())
}

/// Split a summary+request combined row into its summary and request rows.
fn split_user_originated_turn(row: &Message) -> Option<(Message, Message)> {
    let request = request_behind_summary(row)?;
    let content = &row.content;
    let at = content.rfind(request.content.as_str())?;
    let summary_text = content[..at].trim_end();
    if summary_text.is_empty() {
        return None;
    }
    let mut summary = row.clone();
    summary_text.clone_into(&mut summary.content);
    drop_metadata_key(&mut summary, COMPRESSED_SUMMARY_METADATA_KEY);
    Some((summary, request))
}

/// Semantic row kinds needed by compaction replay planning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayRowKind {
    /// A compaction summary or handoff carrier.
    Summary,
    /// Genuine user input, rather than synthetic scaffolding.
    UserRequest,
    /// A completed assistant answer.
    AssistantAnswer,
    /// One atomic assistant tool-call and tool-result round.
    ToolRound,
}

/// Minimal stable identity and pricing information for one replay row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayRow {
    /// Stable transcript identity used to avoid duplicate restoration.
    pub id: u64,
    /// Semantic role of the row.
    pub kind: ReplayRowKind,
    /// Approximate request-token price used by the compressor.
    pub token_cost: usize,
}

impl ReplayRow {
    /// Construct one row with its stable identity and measured token price.
    #[must_use]
    pub const fn new(id: u64, kind: ReplayRowKind, token_cost: usize) -> Self {
        Self {
            id,
            kind,
            token_cost,
        }
    }
}

/// Compute the token budget available to restore prior tool rounds.
///
/// `threshold_tokens` is the compressor threshold value directly, not a setting
/// looked up through a fallback chain. A missing or zero threshold leaves the
/// original-token ceiling in force. Request overhead includes the system prompt
/// and current tool schemas. Saturating arithmetic keeps malformed budgets from
/// turning into an unbounded replay.
#[must_use]
pub fn tool_round_replay_budget(
    original_tokens: usize,
    compressed_tokens: usize,
    threshold_tokens: Option<usize>,
    request_overhead_tokens: usize,
) -> usize {
    let mut ceiling = original_tokens;
    if let Some(threshold) = threshold_tokens.filter(|threshold| *threshold > 0) {
        ceiling = ceiling.min(threshold.saturating_sub(request_overhead_tokens));
    }
    ceiling.saturating_sub(compressed_tokens) / 2
}

/// Select the oldest prior tool round that fits the bounded replay suffix.
///
/// Rounds are considered newest first and remain atomic. The returned index is
/// into `rounds`; `rounds.len()` means no prior round should be restored. Only
/// [`ReplayRowKind::ToolRound`] entries consume this budget. The final answer
/// must not be included here because its retention has a separate guarantee.
#[must_use]
pub fn oldest_tool_round_to_replay(rounds: &[ReplayRow], budget_tokens: usize) -> usize {
    let mut spent = 0_usize;
    let mut first = rounds.len();
    for (index, round) in rounds.iter().enumerate().rev() {
        if round.kind != ReplayRowKind::ToolRound {
            continue;
        }
        let Some(next_spent) = spent.checked_add(round.token_cost) else {
            break;
        };
        if next_spent > budget_tokens {
            break;
        }
        spent = next_spent;
        first = index;
    }
    first
}

/// Restore an idle compaction's request before its answer and replayed rounds.
///
/// The operation runs only when the original transcript ends in a completed
/// assistant answer and the compressed transcript carries a summary. Any
/// existing user request suppresses insertion, preventing adjacent duplicate
/// user rows. If the target request follows a replayed tool round, it is moved
/// before replay without adding a row. The closing answer is retained if it was
/// missing. Other transcript shapes are returned unchanged.
pub fn restore_idle_compaction_request(original: &[ReplayRow], compressed: &mut Vec<ReplayRow>) {
    let Some(answer) = original.last() else {
        return;
    };
    if answer.kind != ReplayRowKind::AssistantAnswer {
        return;
    }
    let Some(summary_index) = compressed
        .iter()
        .rposition(|row| row.kind == ReplayRowKind::Summary)
    else {
        return;
    };
    let Some(request) = original[..original.len() - 1]
        .iter()
        .rev()
        .find(|row| row.kind == ReplayRowKind::UserRequest)
    else {
        return;
    };
    if compressed
        .iter()
        .any(|row| row.kind == ReplayRowKind::UserRequest)
    {
        if let Some(first_tool) = compressed
            .iter()
            .position(|row| row.kind == ReplayRowKind::ToolRound)
            && let Some(target) = compressed
                .iter()
                .position(|row| row.id == request.id && row.kind == ReplayRowKind::UserRequest)
            && target > first_tool
        {
            if let Some(anchor) = compressed[..first_tool]
                .iter()
                .position(|row| row.kind == ReplayRowKind::UserRequest)
            {
                let request = compressed.remove(target);
                compressed.insert(anchor, request);
            } else {
                let request = compressed.remove(target);
                let summary_anchor = compressed
                    .iter()
                    .rposition(|row| row.kind == ReplayRowKind::Summary)
                    .map_or(0, |index| index.saturating_add(1));
                let insertion = compressed
                    .iter()
                    .position(|row| row.kind == ReplayRowKind::ToolRound)
                    .map_or(summary_anchor, |tool| summary_anchor.min(tool));
                compressed.insert(insertion, request);
            }
        }
    } else {
        let summary_anchor = summary_index.saturating_add(1);
        let insertion = compressed
            .iter()
            .position(|row| row.kind == ReplayRowKind::ToolRound)
            .map_or(summary_anchor, |tool| summary_anchor.min(tool));
        compressed.insert(insertion, request.clone());
    }
    if !compressed.iter().any(|row| row.id == answer.id) {
        compressed.push(answer.clone());
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use hermes_core::user_provenance::COMPRESSED_SUMMARY_METADATA_KEY;

    use super::*;

    fn row(id: u64, kind: ReplayRowKind, token_cost: usize) -> ReplayRow {
        ReplayRow::new(id, kind, token_cost)
    }

    fn ids(rows: &[ReplayRow]) -> Vec<u64> {
        rows.iter().map(|row| row.id).collect()
    }

    #[test]
    fn prior_tool_rounds_cannot_undo_mid_turn_compaction() {
        let rounds = vec![
            row(10, ReplayRowKind::ToolRound, 180),
            row(11, ReplayRowKind::ToolRound, 180),
        ];
        let budget = tool_round_replay_budget(1_000, 400, None, 100);
        assert_eq!(budget, 300);
        assert_eq!(oldest_tool_round_to_replay(&rounds, budget), 1);
        assert_eq!(
            ids(&rounds[oldest_tool_round_to_replay(&rounds, budget)..]),
            vec![11]
        );

        let oversized = vec![row(12, ReplayRowKind::ToolRound, 301)];
        assert_eq!(oldest_tool_round_to_replay(&oversized, budget), 1);
        assert_eq!(
            oldest_tool_round_to_replay(&oversized, budget),
            oversized.len()
        );
    }

    #[test]
    fn replay_uses_the_compressor_threshold_directly_after_request_overhead() {
        let budget = tool_round_replay_budget(2_000, 500, Some(900), 100);
        assert_eq!(budget, 150);
        let rounds = vec![
            row(20, ReplayRowKind::ToolRound, 100),
            row(21, ReplayRowKind::ToolRound, 100),
        ];
        assert_eq!(oldest_tool_round_to_replay(&rounds, budget), 1);

        assert_eq!(tool_round_replay_budget(2_000, 500, Some(0), 100), 750);
        assert_eq!(tool_round_replay_budget(500, 600, Some(900), 100), 0);
        assert_eq!(tool_round_replay_budget(1_000, 100, Some(900), 900), 0);
    }

    #[test]
    fn closing_answer_does_not_consume_the_tool_round_budget() {
        let rounds_and_answer = vec![
            row(30, ReplayRowKind::ToolRound, 25),
            row(31, ReplayRowKind::AssistantAnswer, 10_000),
        ];
        assert_eq!(
            oldest_tool_round_to_replay(&rounds_and_answer, 25),
            0,
            "the answer's independent retention rule must not evict an affordable tool round"
        );
    }

    #[test]
    fn idle_compaction_restores_request_before_its_answer() {
        let original = vec![
            row(40, ReplayRowKind::UserRequest, 20),
            row(41, ReplayRowKind::AssistantAnswer, 30),
        ];
        let mut compressed = vec![row(42, ReplayRowKind::Summary, 100)];
        restore_idle_compaction_request(&original, &mut compressed);
        assert_eq!(ids(&compressed), vec![42, 40, 41]);

        restore_idle_compaction_request(&original, &mut compressed);
        assert_eq!(ids(&compressed), vec![42, 40, 41], "replay is idempotent");
    }

    #[test]
    fn idle_request_never_lands_between_a_replayed_round_and_its_answer() {
        let original = vec![
            row(50, ReplayRowKind::UserRequest, 20),
            row(51, ReplayRowKind::ToolRound, 40),
            row(52, ReplayRowKind::AssistantAnswer, 30),
        ];
        let mut compressed = vec![
            row(53, ReplayRowKind::Summary, 100),
            row(51, ReplayRowKind::ToolRound, 40),
            row(52, ReplayRowKind::AssistantAnswer, 30),
        ];
        restore_idle_compaction_request(&original, &mut compressed);
        assert_eq!(ids(&compressed), vec![53, 50, 51, 52]);
    }

    #[test]
    fn idle_compaction_reuses_any_existing_user_request() {
        let original = vec![
            row(63, ReplayRowKind::UserRequest, 20),
            row(64, ReplayRowKind::AssistantAnswer, 30),
        ];
        let mut compressed = vec![
            row(65, ReplayRowKind::Summary, 100),
            row(66, ReplayRowKind::UserRequest, 20),
            row(64, ReplayRowKind::AssistantAnswer, 30),
        ];
        restore_idle_compaction_request(&original, &mut compressed);
        assert_eq!(ids(&compressed), vec![65, 66, 64]);
    }

    #[test]
    fn existing_target_request_moves_before_replayed_tool_rounds() {
        let original = vec![
            row(70, ReplayRowKind::UserRequest, 20),
            row(71, ReplayRowKind::ToolRound, 40),
            row(72, ReplayRowKind::AssistantAnswer, 30),
        ];
        let mut compressed = vec![
            row(73, ReplayRowKind::Summary, 100),
            row(71, ReplayRowKind::ToolRound, 40),
            row(70, ReplayRowKind::UserRequest, 20),
            row(72, ReplayRowKind::AssistantAnswer, 30),
        ];
        restore_idle_compaction_request(&original, &mut compressed);
        assert_eq!(ids(&compressed), vec![73, 70, 71, 72]);
    }

    #[test]
    fn moving_a_request_preserves_the_existing_user_request_position() {
        let original = vec![
            row(70, ReplayRowKind::UserRequest, 20),
            row(74, ReplayRowKind::UserRequest, 20),
            row(71, ReplayRowKind::ToolRound, 40),
            row(72, ReplayRowKind::AssistantAnswer, 30),
        ];
        let mut compressed = vec![
            row(73, ReplayRowKind::Summary, 100),
            row(70, ReplayRowKind::UserRequest, 20),
            row(71, ReplayRowKind::ToolRound, 40),
            row(74, ReplayRowKind::UserRequest, 20),
            row(72, ReplayRowKind::AssistantAnswer, 30),
        ];
        restore_idle_compaction_request(&original, &mut compressed);
        assert_eq!(ids(&compressed), vec![73, 74, 70, 71, 72]);
    }

    #[test]
    fn mid_turn_original_or_summary_free_compression_is_not_rewritten() {
        let mid_turn = vec![
            row(60, ReplayRowKind::UserRequest, 20),
            row(61, ReplayRowKind::ToolRound, 40),
        ];
        let mut compressed = vec![row(62, ReplayRowKind::Summary, 100)];
        restore_idle_compaction_request(&mid_turn, &mut compressed);
        assert_eq!(ids(&compressed), vec![62]);

        let mut no_summary = vec![row(61, ReplayRowKind::ToolRound, 40)];
        restore_idle_compaction_request(&mid_turn, &mut no_summary);
        assert_eq!(ids(&no_summary), vec![61]);
        restore_idle_compaction_request(&[], &mut no_summary);
        assert_eq!(ids(&no_summary), vec![61]);
    }

    fn carrier_with_request(request: &str, uid: Option<&str>) -> Message {
        let mut message = Message::user(format!(
            "<compressed_context>\nsummary\n</compressed_context>\n\n{request}"
        ));
        let mut metadata = serde_json::Map::new();
        metadata.insert(
            COMPRESSED_SUMMARY_METADATA_KEY.to_owned(),
            serde_json::json!(true),
        );
        message.display_metadata = Some(metadata);
        message.uid = uid.map(str::to_owned);
        message
    }

    #[test]
    fn user_turn_anchor_deduplicates_by_uid_when_both_rows_carry_one() {
        let original = vec![{
            let mut message = Message::user("fix the deploy");
            message.uid = Some("u1".to_owned());
            message
        }];
        let mut compressed = vec![carrier_with_request("fix the deploy", Some("u1"))];
        assert_eq!(
            ensure_compressed_has_user_turn(&original, &mut compressed),
            UserTurnAnchorOutcome::AlreadyPresent
        );
        assert_eq!(compressed.len(), 1);
    }

    #[test]
    fn user_turn_anchor_treats_the_same_words_later_as_a_new_turn() {
        let original = vec![{
            let mut message = Message::user("fix the deploy");
            message.uid = Some("u2".to_owned());
            message
        }];
        let mut compressed = vec![carrier_with_request("fix the deploy", Some("u1"))];
        assert_eq!(
            ensure_compressed_has_user_turn(&original, &mut compressed),
            UserTurnAnchorOutcome::Inserted
        );
        assert_eq!(compressed.len(), 2);
        assert_eq!(compressed[1].content, "fix the deploy");
    }

    #[test]
    fn user_turn_anchor_deduplicates_by_text_without_uids() {
        let original = vec![Message::user("fix the deploy")];
        let mut compressed = vec![carrier_with_request("fix the deploy", None)];
        assert_eq!(
            ensure_compressed_has_user_turn(&original, &mut compressed),
            UserTurnAnchorOutcome::AlreadyPresent
        );
        assert_eq!(compressed.len(), 1);
    }

    #[test]
    fn user_turn_anchor_inserts_after_the_summary_carrier() {
        let original = vec![Message::user("fix the deploy")];
        let mut compressed = vec![carrier_with_request("", None)];
        assert_eq!(
            ensure_compressed_has_user_turn(&original, &mut compressed),
            UserTurnAnchorOutcome::Inserted
        );
        assert_eq!(compressed.len(), 2);
        assert!(is_summary_carrier(&compressed[0]));
        assert_eq!(compressed[1].content, "fix the deploy");
    }

    #[test]
    fn user_turn_anchor_restores_an_older_summary_request() {
        let original = vec![carrier_with_request("fix the deploy", None)];
        let mut compressed = vec![carrier_with_request("fix the deploy", None)];
        assert_eq!(
            ensure_compressed_has_user_turn(&original, &mut compressed),
            UserTurnAnchorOutcome::AlreadyPresent
        );
        assert_eq!(compressed.len(), 1);
    }

    #[test]
    fn user_turn_anchor_continues_when_nothing_was_said() {
        let original: Vec<Message> = Vec::new();
        let mut compressed = vec![carrier_with_request("", None)];
        assert_eq!(
            ensure_compressed_has_user_turn(&original, &mut compressed),
            UserTurnAnchorOutcome::Continuation
        );
        assert_eq!(compressed.len(), 1);
    }

    #[test]
    fn folded_reply_is_reinserted_when_it_exactly_fits_the_original_budget() {
        let original = vec![
            Message::user("1234567"),
            Message::assistant("done", None, Vec::new()),
        ];
        let reply = original[1].clone();
        let mut compressed = vec![Message::user("compact")];
        let measure =
            |rows: &[Message]| Ok::<usize, String>(rows.iter().map(|row| row.content.len()).sum());
        let rough_in = measure(&original).unwrap();

        let restored = ensure_compressed_keeps_last_assistant_reply(
            &original,
            &mut compressed,
            rough_in,
            measure,
        );
        assert_eq!(restored, Ok(Some(vec![reply.clone()])));
        assert_eq!(compressed.len(), 2);
        assert_eq!(compressed[1], reply);
        assert_eq!(measure(&compressed).unwrap(), rough_in);
    }

    #[test]
    fn folded_reply_reinsertion_is_skipped_when_it_would_exceed_the_original_budget() {
        let original = vec![
            Message::user("12345"),
            Message::assistant("123456", None, Vec::new()),
        ];
        let mut compressed = vec![Message::user("123456789")];
        let unchanged = compressed.clone();
        let measure =
            |rows: &[Message]| Ok::<usize, String>(rows.iter().map(|row| row.content.len()).sum());
        let rough_in = measure(&original).unwrap();
        let rough_out = measure(&compressed).unwrap();
        assert!(rough_out < rough_in);
        assert!(rough_out + measure(&original[1..]).unwrap() > rough_in);

        let restored = ensure_compressed_keeps_last_assistant_reply(
            &original,
            &mut compressed,
            rough_in,
            measure,
        );
        assert_eq!(restored, Ok(None));
        assert_eq!(compressed, unchanged);
    }

    #[test]
    fn reply_matching_ignores_whitespace_and_metadata_when_a_uid_is_missing() {
        let mut original = Message::assistant("done", None, Vec::new());
        original.uid = Some("reply-1".to_owned());
        original.display_kind = Some("original".to_owned());
        let mut candidate = original.clone();
        candidate.uid = None;
        candidate.content = "  done\n".to_owned();
        candidate.display_kind = Some("rewritten".to_owned());

        assert!(reply_rows_match(&candidate, &original));
        assert!(reply_rows_match(&original, &candidate));
        candidate.content = "different".to_owned();
        assert!(!reply_rows_match(&candidate, &original));
    }

    #[test]
    fn missing_reply_slice_lands_between_a_combined_summary_and_request() {
        let mut compressed = vec![carrier_with_request("fix the deploy", None)];
        let reply = Message::assistant("done", None, Vec::new());
        insert_missing_reply_slice(&mut compressed, 0, std::slice::from_ref(&reply));
        assert_eq!(compressed.len(), 3);
        assert!(is_summary_carrier(&compressed[0]));
        assert_eq!(compressed[1], reply);
        assert_eq!(compressed[2].content, "fix the deploy");
    }

    #[test]
    fn missing_reply_slice_inserts_before_a_plain_row() {
        let mut compressed = vec![Message::user("hello")];
        let reply = Message::assistant("done", None, Vec::new());
        insert_missing_reply_slice(&mut compressed, 0, std::slice::from_ref(&reply));
        assert_eq!(compressed.len(), 2);
        assert_eq!(compressed[0], reply);
        assert_eq!(compressed[1].content, "hello");
    }
}
