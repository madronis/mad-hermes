//! Compaction boundaries preserve unread results and model-facing sidecars.
//!
//! Delegation results that arrived after the last assistant reply have never
//! been read by the model. The tail cut therefore walks back over them, newest
//! first, while keeping the complete tail within the normal hard budget. An
//! oversized backlog still compacts its oldest rows so compaction makes
//! progress. Summary-carrier rewrites remove reasoning that no longer belongs
//! to the visible text, except while a tool loop is open.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

use hermes_core::user_provenance::{MERGED_TURN_SPANS, TODO_INJECTION_HEADER, is_delegation_text};
use serde_json::{Map, Value};

use super::inflight_turn::{INFLIGHT_TASK_REPLAY_HEADER, SUMMARY_END_MARKER};

/// Percentage of the compaction trigger that the protected tail may occupy.
pub const TAIL_MAX_THRESHOLD_PERCENT: u64 = 50;

/// Display kind assigned to one asynchronous subagent completion.
pub const ASYNC_DELEGATION_COMPLETE_DISPLAY_KIND: &str = "async_delegation_complete";

/// Header fragment used by the gateway when it joins separately finishing
/// results into one otherwise untyped user row.
pub const JOINED_DELEGATION_HEADER_FRAGMENT: &str =
    " background subagent delegations completed for this session";

const TODO_INJECTION_FOOTER: &str = "[End of preserved task list]";
const TEXT_JOIN: &str = "\n\n";
const REASONING_REPLAY_KEYS: [&str; 4] = [
    "reasoning",
    "reasoning_content",
    "reasoning_details",
    "codex_reasoning_items",
];
const ANTHROPIC_BLOCKS_KEY: &str = "anthropic_content_blocks";
const BEDROCK_BLOCKS_KEY: &str = "bedrock_content_blocks";
const HOST_OWNED_COMPACTION_SESSION: &str = "compaction_session";
const HOST_OWNED_COMPACTION_RESET: &str = "reset_compaction_session";

/// A boundary or token accounting input that cannot be used safely.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TailCutError {
    /// The protected head extends beyond the transcript.
    HeadOutOfBounds,
    /// The proposed tail cut is outside the transcript or inside the head.
    CutOutOfBounds,
    /// Token accounting overflowed instead of producing a trustworthy budget.
    TokenOverflow,
}

impl fmt::Display for TailCutError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::HeadOutOfBounds => "compaction head boundary is outside the transcript",
            Self::CutOutOfBounds => "compaction tail cut is outside its valid range",
            Self::TokenOverflow => "compaction tail token accounting overflowed",
        };
        formatter.write_str(text)
    }
}

impl Error for TailCutError {}

/// A summary-carrier rewrite was requested for a malformed row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplayRewriteError;

impl fmt::Display for ReplayRewriteError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a replay rewrite requires a JSON object message")
    }
}

impl Error for ReplayRewriteError {}

/// Whether a row is a user-role asynchronous subagent result.
///
/// Both the current display kind and legacy text forms are recognized. The
/// gateway header is inspected only near the beginning so user prose quoting
/// the phrase later in a long message is not promoted to a system result.
#[must_use]
pub fn is_unread_subagent_result(message: &Value) -> bool {
    let Some(object) = message.as_object() else {
        return false;
    };
    if object.get("role").and_then(Value::as_str) != Some("user") {
        return false;
    }
    if object.get("display_kind").and_then(Value::as_str)
        == Some(ASYNC_DELEGATION_COMPLETE_DISPLAY_KIND)
    {
        return true;
    }
    let Some(content) = object.get("content").and_then(Value::as_str) else {
        return false;
    };
    let content = strip_legacy_timestamp_prefixes(content.trim_start());
    is_delegation_text(content)
        || content
            .chars()
            .take(160)
            .collect::<String>()
            .contains(JOINED_DELEGATION_HEADER_FRAGMENT)
}

fn strip_legacy_timestamp_prefixes(mut text: &str) -> &str {
    while let Some(rest) = strip_legacy_timestamp_prefix(text) {
        text = rest.trim_start();
    }
    text
}

fn strip_legacy_timestamp_prefix(text: &str) -> Option<&str> {
    let prefix = text.get(..21)?;
    let timestamp = prefix.get(1..20)?;
    if prefix.as_bytes().first() != Some(&b'[')
        || prefix.as_bytes().get(20) != Some(&b']')
        || !timestamp
            .bytes()
            .enumerate()
            .all(|(index, byte)| match index {
                4 | 7 => byte == b'-',
                10 => byte == b' ',
                13 | 16 => byte == b':',
                _ => byte.is_ascii_digit(),
            })
    {
        return None;
    }
    text.get(21..)
}

/// Pull a proposed tail cut back over every unread subagent result that fits.
///
/// `head_end` is exclusive and `proposed_cut` is the first row in the proposed
/// tail. `row_tokens` prices the complete row, including non-result rows pulled
/// into the tail between results. Only rows at or after `head_end` and after the
/// last assistant reply qualify as unread. If the existing tail already exceeds
/// the budget, it is returned unchanged. Invalid boundaries and overflow are
/// refused rather than silently truncating evidence.
pub fn unread_subagent_result_cut<F>(
    messages: &[Value],
    head_end: usize,
    proposed_cut: usize,
    trigger_tokens: u64,
    row_tokens: F,
) -> Result<usize, TailCutError>
where
    F: Fn(&Value) -> u64,
{
    if head_end > messages.len() {
        return Err(TailCutError::HeadOutOfBounds);
    }
    if proposed_cut > messages.len() || proposed_cut < head_end {
        return Err(TailCutError::CutOutOfBounds);
    }

    let mut prefix = Vec::with_capacity(messages.len().saturating_add(1));
    prefix.push(0_u64);
    for message in messages {
        let next = prefix
            .last()
            .copied()
            .unwrap_or(0)
            .checked_add(row_tokens(message))
            .ok_or(TailCutError::TokenOverflow)?;
        prefix.push(next);
    }
    let tail_tokens = range_tokens(&prefix, proposed_cut, messages.len())?;
    let budget_u128 = u128::from(trigger_tokens) * u128::from(TAIL_MAX_THRESHOLD_PERCENT) / 100;
    let budget = u64::try_from(budget_u128).map_err(|_| TailCutError::TokenOverflow)?;

    let last_assistant = messages
        .iter()
        .rposition(|message| message.get("role").and_then(Value::as_str) == Some("assistant"));
    let start = last_assistant.map_or(head_end, |index| index.saturating_add(1).max(head_end));
    if start >= proposed_cut {
        return Ok(proposed_cut);
    }

    let unread: BTreeSet<usize> = (start..proposed_cut)
        .filter(|index| messages.get(*index).is_some_and(is_unread_subagent_result))
        .collect();
    let mut keep = proposed_cut;
    let mut priced_tail = tail_tokens;
    for index in unread.iter().rev().copied() {
        let next = priced_tail
            .checked_add(range_tokens(&prefix, index, keep)?)
            .ok_or(TailCutError::TokenOverflow)?;
        if next > budget {
            break;
        }
        keep = index;
        priced_tail = next;
    }
    Ok(keep)
}

fn range_tokens(prefix: &[u64], start: usize, end: usize) -> Result<u64, TailCutError> {
    if start > end {
        return Err(TailCutError::CutOutOfBounds);
    }
    let high = prefix.get(end).ok_or(TailCutError::CutOutOfBounds)?;
    let low = prefix.get(start).ok_or(TailCutError::CutOutOfBounds)?;
    high.checked_sub(*low).ok_or(TailCutError::TokenOverflow)
}

/// Rewrite one row during a todo fold without losing an in-flight restatement.
///
/// Ordinary `api_content` is stale after a content rewrite and is removed. An
/// in-flight restatement is different: it carries the active ask and earlier
/// steers, so it receives the same stale-todo removal and live-snapshot fold.
/// A merged constituent layout survives only an edit confined to one span.
/// Validation happens before mutation.
pub fn rewrite_todo_row(
    message: &mut Value,
    rewritten_content: Value,
    live_snapshot: &str,
) -> Result<(), ReplayRewriteError> {
    let object = message.as_object().ok_or(ReplayRewriteError)?;
    let old_content = object.get("content").cloned();
    let restated = object
        .get("api_content")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let replacement = restated.as_deref().and_then(|text| {
        text.contains(INFLIGHT_TASK_REPLAY_HEADER)
            .then(|| join_restatement(&strip_stale_todo_snapshot(text), live_snapshot))
    });

    let object = message.as_object_mut().ok_or(ReplayRewriteError)?;
    rewrite_merged_turn_spans(object, old_content.as_ref(), &rewritten_content);
    object.insert("content".to_owned(), rewritten_content);
    object.remove("api_content");
    if let Some(restatement) = replacement {
        object.insert("api_content".to_owned(), Value::String(restatement));
    }
    Ok(())
}

fn rewrite_merged_turn_spans(object: &mut Map<String, Value>, old: Option<&Value>, new: &Value) {
    let lengths = old
        .and_then(Value::as_str)
        .zip(new.as_str())
        .zip(object.get(MERGED_TURN_SPANS))
        .and_then(|((old, new), spans)| {
            merged_span_lengths(old, spans).map(|lengths| (old, new, lengths))
        });
    let Some((old, new, lengths)) = lengths else {
        object.remove(MERGED_TURN_SPANS);
        return;
    };

    let old_len = old.chars().count();
    let new_len = new.chars().count();
    let limit = old_len.min(new_len);
    let lo = old
        .chars()
        .zip(new.chars())
        .take_while(|(left, right)| left == right)
        .count();
    let tail = old
        .chars()
        .rev()
        .zip(new.chars().rev())
        .take(limit.saturating_sub(lo))
        .take_while(|(left, right)| left == right)
        .count();
    let hi = old_len.saturating_sub(tail);
    let mut start = 0_usize;
    for (index, length) in lengths.iter().copied().enumerate() {
        if start <= lo && hi <= start.saturating_add(length) {
            let updated = if new_len >= old_len {
                length.checked_add(new_len - old_len)
            } else {
                length.checked_sub(old_len - new_len)
            };
            let Some(updated) = updated.and_then(|value| u64::try_from(value).ok()) else {
                object.remove(MERGED_TURN_SPANS);
                return;
            };
            if let Some(span) = object
                .get_mut(MERGED_TURN_SPANS)
                .and_then(Value::as_array_mut)
                .and_then(|spans| spans.get_mut(index))
                .and_then(Value::as_array_mut)
                .and_then(|span| span.get_mut(1))
            {
                *span = Value::from(updated);
            }
            return;
        }
        start = start.saturating_add(length).saturating_add(2);
    }
    object.remove(MERGED_TURN_SPANS);
}

fn merged_span_lengths(content: &str, spans: &Value) -> Option<Vec<usize>> {
    let spans = spans.as_array()?;
    if spans.is_empty() {
        return None;
    }
    let mut rest = content;
    let mut lengths = Vec::with_capacity(spans.len());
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
            rest = rest.strip_prefix(TEXT_JOIN)?;
        }
        let (_, tail) = split_at_char_count(rest, length)?;
        lengths.push(length);
        rest = tail;
    }
    rest.is_empty().then_some(lengths)
}

fn split_at_char_count(text: &str, count: usize) -> Option<(&str, &str)> {
    if count == 0 {
        return Some(("", text));
    }
    let mut boundary = 0_usize;
    let mut characters = text.char_indices();
    for _ in 0..count {
        let (index, character) = characters.next()?;
        boundary = index.saturating_add(character.len_utf8());
    }
    Some((text.get(..boundary)?, text.get(boundary..)?))
}

fn join_restatement(restated: &str, live_snapshot: &str) -> String {
    match (restated.is_empty(), live_snapshot.is_empty()) {
        (false, false) => format!("{restated}\n\n{live_snapshot}"),
        (false, true) => restated.to_owned(),
        (true, _) => live_snapshot.to_owned(),
    }
}

/// Remove the first line-anchored todo block, retaining surrounding human text.
#[must_use]
pub fn strip_stale_todo_snapshot(text: &str) -> String {
    let Some((start, _)) = anchored_line(text, TODO_INJECTION_HEADER, 0) else {
        return text.to_owned();
    };
    let Some((_, end)) = anchored_line(text, TODO_INJECTION_FOOTER, start) else {
        return text.get(..start).unwrap_or_default().trim_end().to_owned();
    };
    let before = text.get(..start).unwrap_or_default();
    let after = text.get(end..).unwrap_or_default();
    join_kept_text(before, after)
}

fn anchored_line(text: &str, marker: &str, from: usize) -> Option<(usize, usize)> {
    let mut start = from;
    while start <= text.len() {
        let rest = text.get(start..)?;
        let line_break = rest.find('\n').map(|offset| start.saturating_add(offset));
        let raw_end = line_break.unwrap_or(text.len());
        let end = raw_end
            .checked_sub(1)
            .filter(|index| text.as_bytes().get(*index) == Some(&b'\r'))
            .unwrap_or(raw_end);
        if text.get(start..end) == Some(marker) {
            return Some((start, raw_end));
        }
        start = line_break?.saturating_add(1);
    }
    None
}

fn join_kept_text(before: &str, after: &str) -> String {
    let before = before.strip_suffix(TEXT_JOIN).unwrap_or(before);
    let after = after.strip_prefix(TEXT_JOIN).unwrap_or(after);
    match (before.is_empty(), after.is_empty()) {
        (false, false) => format!("{before}{TEXT_JOIN}{after}"),
        (false, true) => before.to_owned(),
        (true, _) => after.to_owned(),
    }
}

/// Provider replay families that must suppress closed summary reasoning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClaudeReplayPath {
    /// Anthropic Messages with signed thinking blocks.
    AnthropicSigned,
    /// Bedrock Converse with Claude signed reasoning.
    BedrockClaude,
    /// OpenAI-compatible chat completions carrying Claude reasoning details.
    ChatCompletionsClaude,
    /// A non-Claude path whose existing replay policy remains authoritative.
    NonClaude,
}

/// Return provider copies with reasoning removed from every closed summary
/// carrier on a Claude path.
///
/// The in-flight tool loop remains untouched because signed thinking is
/// required there. Stored messages are never modified. A summary carrier before
/// that loop loses reasoning even when its assistant row also has tool calls.
#[must_use]
pub fn for_claude_replay_path(messages: &[Value], path: ClaudeReplayPath) -> Vec<Value> {
    if path == ClaudeReplayPath::NonClaude {
        return messages.to_vec();
    }
    without_closed_summary_reasoning(messages)
}

/// Copy messages, removing reasoning from summary carriers before the open
/// tool loop. Call this only for Claude paths with signed or explicit reasoning.
#[must_use]
pub fn without_closed_summary_reasoning(messages: &[Value]) -> Vec<Value> {
    let loop_start = in_flight_tool_loop_start(messages);
    let mut output = messages.to_vec();
    for (index, message) in messages.iter().enumerate().take(loop_start) {
        if message.get("role").and_then(Value::as_str) == Some("assistant")
            && content_carries_summary(message.get("content"))
            && let Some(copy) = output.get_mut(index).and_then(Value::as_object_mut)
        {
            drop_reasoning(copy);
        }
    }
    output
}

fn in_flight_tool_loop_start(messages: &[Value]) -> usize {
    for index in (0..messages.len()).rev() {
        if messages
            .get(index)
            .and_then(Value::as_object)
            .and_then(|row| row.get("role"))
            .and_then(Value::as_str)
            != Some("user")
        {
            continue;
        }
        let prior_non_user = messages[..index].iter().rev().find_map(|message| {
            let role = message.get("role").and_then(Value::as_str)?;
            (role != "user").then_some(role)
        });
        if prior_non_user != Some("tool") {
            return index.saturating_add(1);
        }
    }
    0
}

fn content_carries_summary(content: Option<&Value>) -> bool {
    match content {
        Some(Value::String(text)) => text.contains(SUMMARY_END_MARKER),
        Some(Value::Array(blocks)) => blocks.iter().any(|block| {
            block
                .get("text")
                .and_then(Value::as_str)
                .is_some_and(|text| text.contains(SUMMARY_END_MARKER))
        }),
        _ => false,
    }
}

/// Finish a summary merge by dropping stale replay state from an assistant
/// reply. Rows with an open tool-call list retain their required reasoning.
pub fn drop_stale_summary_carrier_reasoning(message: &mut Value) -> Result<(), ReplayRewriteError> {
    let object = message.as_object_mut().ok_or(ReplayRewriteError)?;
    object.remove("api_content");
    if object.get("role").and_then(Value::as_str) == Some("assistant") && !has_tool_calls(object) {
        drop_reasoning(object);
    }
    Ok(())
}

fn has_tool_calls(object: &Map<String, Value>) -> bool {
    object
        .get("tool_calls")
        .and_then(Value::as_array)
        .is_some_and(|calls| !calls.is_empty())
}

fn json_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(value) => value.as_f64().is_some_and(|value| value != 0.0),
        Value::String(value) => !value.is_empty(),
        Value::Array(value) => !value.is_empty(),
        Value::Object(value) => !value.is_empty(),
    }
}

fn drop_reasoning(object: &mut Map<String, Value>) {
    let encrypted_reasoning = object
        .get("codex_reasoning_items")
        .and_then(Value::as_array)
        .is_some_and(|items| {
            items
                .iter()
                .any(|item| item.get("encrypted_content").is_some_and(json_truthy))
        });
    if encrypted_reasoning
        && let Some(items) = object
            .get_mut("codex_message_items")
            .and_then(Value::as_array_mut)
    {
        for item in items {
            if let Some(item) = item.as_object_mut() {
                item.remove("id");
            }
        }
    }
    for key in REASONING_REPLAY_KEYS {
        object.remove(key);
    }
    if let Some(blocks) = object
        .get_mut(ANTHROPIC_BLOCKS_KEY)
        .and_then(Value::as_array_mut)
    {
        blocks.retain(|block| {
            !matches!(
                block.get("type").and_then(Value::as_str),
                Some("thinking" | "redacted_thinking")
            )
        });
    }
    if let Some(blocks) = object
        .get_mut(BEDROCK_BLOCKS_KEY)
        .and_then(Value::as_array_mut)
    {
        blocks.retain(|block| block.get("reasoningContent").is_none());
    }
}

/// Whether a member belongs to the host rather than a remote plugin proxy.
#[must_use]
pub fn is_host_owned_context_engine_member(name: &str) -> bool {
    matches!(
        name,
        HOST_OWNED_COMPACTION_SESSION | HOST_OWNED_COMPACTION_RESET
    )
}

/// Retain only proxy members that are safe to resolve on the plugin host.
#[must_use]
pub fn plugin_proxy_members<'a>(names: impl IntoIterator<Item = &'a str>) -> Vec<&'a str> {
    names
        .into_iter()
        .filter(|name| !is_host_owned_context_engine_member(name))
        .collect()
}

/// Resolve the shared post-compaction floor used by idle and cache-edge gates.
///
/// A plugin need not expose the built-in compressor's ratio. Missing,
/// non-finite, negative, and overflowing products mean no theoretical floor.
#[must_use]
pub fn summary_floor_tokens(threshold_tokens: Option<f64>, ratio: Option<f64>) -> u64 {
    let (Some(threshold), Some(ratio)) = (threshold_tokens, ratio) else {
        return 0;
    };
    if !threshold.is_finite() || !ratio.is_finite() {
        return 0;
    }
    let product = threshold * ratio;
    if !product.is_finite() || product <= 0.0 {
        return 0;
    }
    product.floor().to_string().parse::<u64>().unwrap_or(0)
}

/// Current engine and runtime values consulted by a live plugin config edit.
#[derive(Debug, Clone, PartialEq)]
pub struct PluginEngineSnapshot {
    /// Runtime-scoped pin held by the agent, never by private engine state.
    pub agent_context_length_pin: Option<u64>,
    /// Window currently known through the engine contract.
    pub engine_context_length: u64,
    /// Current model threshold overrides exposed by the contract.
    pub model_thresholds: BTreeMap<String, f64>,
}

/// Live values that construction would supply to a plugin context engine.
#[derive(Debug, Clone, PartialEq)]
pub struct PluginLiveConfig {
    /// Model resolved for the current runtime, including any active fallback.
    pub model: String,
    /// Pin for that current runtime, or `None` to use provider metadata.
    pub context_length_pin: Option<u64>,
    /// Provider metadata window used when the pin is absent.
    pub metadata_context_length: u64,
    /// New model threshold map. Removal is represented by an empty map.
    pub model_thresholds: BTreeMap<String, f64>,
}

/// A requested `update_model` call through the plugin contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginModelUpdate {
    /// Model whose window and threshold must be re-resolved.
    pub model: String,
    /// Positively resolved context window.
    pub context_length: u64,
}

/// Side effects a host must apply in order for a plugin live config edit.
#[derive(Debug, Clone, PartialEq)]
pub struct PluginLiveConfigPlan {
    /// Agent-owned current-runtime pin after the edit.
    pub agent_context_length_pin: Option<u64>,
    /// Thresholds to assign before any model update, if they changed.
    pub model_thresholds_to_assign: Option<BTreeMap<String, f64>>,
    /// Contract update required by a pin or threshold change.
    pub model_update: Option<PluginModelUpdate>,
}

/// Why a live plugin config edit is rejected before changing engine state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PluginLiveConfigError {
    /// A threshold key carried NaN, infinity, or a negative value.
    InvalidModelThreshold(String),
}

impl fmt::Display for PluginLiveConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidModelThreshold(name) => {
                write!(
                    formatter,
                    "model threshold {name:?} is not finite and non-negative"
                )
            }
        }
    }
}

impl Error for PluginLiveConfigError {}

/// Plan a plugin hot reload using only construction's public inputs.
///
/// Compression-only edits leave `update_model` uncalled. A threshold removal is
/// still an update. Pin removal resolves the supplied metadata window. An
/// unresolved zero window suppresses the update while preserving the threshold
/// assignment and agent pin. No compressor-only knob or private engine pin is
/// represented by this plan.
pub fn plan_plugin_live_config(
    snapshot: &PluginEngineSnapshot,
    config: &PluginLiveConfig,
) -> Result<PluginLiveConfigPlan, PluginLiveConfigError> {
    for (name, value) in &config.model_thresholds {
        if !value.is_finite() || *value < 0.0 {
            return Err(PluginLiveConfigError::InvalidModelThreshold(name.clone()));
        }
    }
    let pin_changed = snapshot.agent_context_length_pin != config.context_length_pin;
    let thresholds_changed = snapshot.model_thresholds != config.model_thresholds;
    let context_length = if pin_changed {
        config
            .context_length_pin
            .unwrap_or(config.metadata_context_length)
    } else {
        snapshot.engine_context_length
    };
    let model_update =
        ((pin_changed || thresholds_changed) && context_length > 0).then(|| PluginModelUpdate {
            model: config.model.clone(),
            context_length,
        });
    Ok(PluginLiveConfigPlan {
        agent_context_length_pin: config.context_length_pin,
        model_thresholds_to_assign: thresholds_changed.then(|| config.model_thresholds.clone()),
        model_update,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use serde_json::json;

    use super::*;

    fn result(display_kind: bool) -> Value {
        let mut row = json!({"role": "user", "content": "report"});
        if display_kind {
            row["display_kind"] = json!(ASYNC_DELEGATION_COMPLETE_DISPLAY_KIND);
        }
        row
    }

    fn closed_todo_snapshot(task: &str) -> String {
        format!("{TODO_INJECTION_HEADER}\n- [ ] {task}\n{TODO_INJECTION_FOOTER}")
    }

    #[test]
    fn unread_result_at_the_exclusive_head_boundary_is_inspected() {
        let messages = vec![
            json!({"role": "user", "content": "protected"}),
            json!({"role": "assistant", "content": "dispatched"}),
            result(true),
            json!({"role": "user", "content": "next"}),
        ];

        let cut = unread_subagent_result_cut(&messages, 2, 3, 100, |_| 1).unwrap();

        assert_eq!(cut, 2);
    }

    #[test]
    fn multiline_todo_tasks_with_blank_lines_strip_through_the_footer() {
        let text = format!(
            "before\n\n{TODO_INJECTION_HEADER}\n- [ ] first line\n\n  continuation\n\n- [ ] second\n{TODO_INJECTION_FOOTER}\n\nafter"
        );

        assert_eq!(strip_stale_todo_snapshot(&text), "before\n\nafter");
    }

    #[test]
    fn inline_human_todo_header_mentions_are_not_truncated() {
        let text =
            format!("Please retain {TODO_INJECTION_HEADER} inline.\n\nThe rest is human text too.");

        assert_eq!(strip_stale_todo_snapshot(&text), text);
    }

    #[test]
    fn second_todo_fold_leaves_exactly_one_preserved_task_block() {
        let old = closed_todo_snapshot("old task");
        let first = closed_todo_snapshot("first task");
        let second = closed_todo_snapshot("second task");
        let restated = format!("{INFLIGHT_TASK_REPLAY_HEADER}\nKeep the ask.\n\n{old}");
        let mut row = json!({
            "role": "user",
            "content": old.clone(),
            "api_content": restated,
        });

        let first_visible = join_restatement(&strip_stale_todo_snapshot(&old), &first);
        rewrite_todo_row(&mut row, json!(first_visible), &first).unwrap();
        let current = row["content"].as_str().unwrap().to_owned();
        let second_visible = join_restatement(&strip_stale_todo_snapshot(&current), &second);
        rewrite_todo_row(&mut row, json!(second_visible), &second).unwrap();

        for text in [
            row["content"].as_str().unwrap(),
            row["api_content"].as_str().unwrap(),
        ] {
            assert_eq!(text.matches(TODO_INJECTION_HEADER).count(), 1);
            assert_eq!(text.matches(TODO_INJECTION_FOOTER).count(), 1);
            assert!(text.contains("second task"));
            assert!(!text.contains("first task"));
            assert!(!text.contains("old task"));
        }
        assert!(
            row["api_content"]
                .as_str()
                .unwrap()
                .contains("Keep the ask.")
        );
    }

    #[test]
    fn todo_rewrite_updates_unicode_merged_turn_span_lengths() {
        let notice = "notice";
        let old_human = "请部署";
        let new_human = "现在请部署";
        let old_content = format!("{notice}\n\n{old_human}");
        let new_content = format!("{notice}\n\n{new_human}");
        let mut row = json!({
            "role": "user",
            "content": old_content,
            MERGED_TURN_SPANS: [
                [null, notice.chars().count()],
                ["uid-user", old_human.chars().count()],
            ],
        });

        rewrite_todo_row(&mut row, json!(new_content), "").unwrap();

        assert_eq!(
            row[MERGED_TURN_SPANS],
            json!([
                [null, notice.chars().count()],
                ["uid-user", new_human.chars().count()]
            ])
        );
        let constituents =
            hermes_core::merged_text_constituents(&hermes_core::UserRowInput::from_json(&row))
                .unwrap();
        assert_eq!(constituents, vec![notice.to_owned(), new_human.to_owned()]);
    }

    #[test]
    fn typeless_text_blocks_are_summary_carriers_on_claude_paths() {
        let mut row = carrier(json!([]));
        row["content"] = json!([{"text": format!("summary\n{SUMMARY_END_MARKER}")}]);

        let wire = for_claude_replay_path(
            &[row, json!({"role": "user", "content": "next"})],
            ClaudeReplayPath::AnthropicSigned,
        );

        let replayed = wire[0].as_object().unwrap();
        for key in REASONING_REPLAY_KEYS {
            assert!(!replayed.contains_key(key), "{key} survived");
        }
        assert_eq!(replayed[ANTHROPIC_BLOCKS_KEY].as_array().unwrap().len(), 1);
        assert_eq!(replayed[BEDROCK_BLOCKS_KEY].as_array().unwrap().len(), 1);
    }

    #[test]
    fn summary_floor_overflow_means_no_theoretical_floor() {
        assert_eq!(summary_floor_tokens(Some(f64::MAX), Some(2.0)), 0);
        assert_eq!(summary_floor_tokens(Some(f64::MAX), Some(1.0)), 0);
    }

    #[test]
    fn every_unread_result_stays_verbatim_when_the_tail_fits() {
        let messages = vec![
            json!({"role": "user", "content": "old"}),
            json!({"role": "assistant", "content": "dispatched"}),
            result(true),
            result(true),
            result(true),
            json!({"role": "user", "content": "what did they find?"}),
        ];

        let cut = unread_subagent_result_cut(&messages, 1, 4, 100, |_| 10).unwrap();

        assert_eq!(cut, 2);
    }

    #[test]
    fn newest_results_win_when_pinning_every_result_would_prevent_progress() {
        let messages = vec![
            json!({"role": "assistant", "content": "dispatched"}),
            result(true),
            result(true),
            result(true),
            result(true),
        ];

        let cut = unread_subagent_result_cut(&messages, 0, 3, 100, |_| 20).unwrap();

        assert_eq!(cut, 3);
        assert_eq!(range_tokens(&[0, 20, 40, 60, 80, 100], cut, 5).unwrap(), 40);
    }

    #[test]
    fn separately_finished_gateway_results_are_one_protected_batch() {
        let joined = format!(
            "[IMPORTANT: 3{JOINED_DELEGATION_HEADER_FRAGMENT} Treat them as one batch.]\n\nfull reports"
        );
        let messages = vec![
            json!({"role": "assistant", "content": "dispatched"}),
            json!({"role": "user", "content": joined}),
            json!({"role": "user", "content": "next"}),
        ];

        assert!(is_unread_subagent_result(&messages[1]));
        assert_eq!(
            unread_subagent_result_cut(&messages, 0, 2, 100, |_| 1).unwrap(),
            1
        );
    }

    #[test]
    fn legacy_delegation_text_and_timestamps_are_recognized() {
        let row = json!({"role": "user", "content": " [2026-12-28 10:00:00] [ASYNC DELEGATION COMPLETED]\nverbatim"});

        assert!(is_unread_subagent_result(&row));
    }

    #[test]
    fn read_results_and_non_results_do_not_move_the_boundary() {
        let messages = vec![
            result(true),
            json!({"role": "assistant", "content": "read them"}),
            result(true),
            json!({"role": "user", "content": "ordinary question"}),
        ];

        assert_eq!(
            unread_subagent_result_cut(&messages, 1, 3, 100, |_| 1).unwrap(),
            2
        );
        assert_eq!(
            unread_subagent_result_cut(&messages, 2, 3, 100, |_| 1).unwrap(),
            2
        );
        assert!(!is_unread_subagent_result(
            &json!({"role": "assistant", "content": "[ASYNC DELEGATION COMPLETED]"})
        ));
        assert!(!is_unread_subagent_result(
            &json!({"role": "user", "content": "please quote the batch header"})
        ));
    }

    #[test]
    fn malformed_boundaries_and_token_overflow_fail_closed() {
        let messages = vec![result(true)];

        assert_eq!(
            unread_subagent_result_cut(&messages, 2, 0, 10, |_| 0),
            Err(TailCutError::HeadOutOfBounds)
        );
        assert_eq!(
            unread_subagent_result_cut(&messages, 0, 2, 10, |_| 0),
            Err(TailCutError::CutOutOfBounds)
        );
        assert_eq!(
            unread_subagent_result_cut(&messages, 0, 0, 10, |_| u64::MAX),
            Ok(0)
        );
        assert_eq!(
            unread_subagent_result_cut(&messages, 0, 0, 10, |row| if row == &messages[0] {
                u64::MAX
            } else {
                1
            }),
            Ok(0)
        );
        let two = vec![result(true), result(true)];
        assert_eq!(
            unread_subagent_result_cut(&two, 0, 1, 10, |_| u64::MAX),
            Err(TailCutError::TokenOverflow)
        );
    }

    #[test]
    fn todo_fold_preserves_ask_steer_and_live_snapshot_in_api_content() {
        let restated = format!(
            "{INFLIGHT_TASK_REPLAY_HEADER}\nDo not push.\n\nContinue the audit.\n\n{TODO_INJECTION_HEADER}\n- [ ] stale"
        );
        let live = format!("{TODO_INJECTION_HEADER}\n- [ ] current");
        let mut row = json!({
            "role": "user",
            "content": "old visible text",
            "api_content": restated
        });

        rewrite_todo_row(&mut row, json!("new visible text"), &live).unwrap();

        assert_eq!(row["content"], "new visible text");
        let replay = row["api_content"].as_str().unwrap();
        assert!(replay.contains("Do not push."));
        assert!(replay.contains("Continue the audit."));
        assert!(replay.contains("current"));
        assert!(!replay.contains("stale"));
    }

    #[test]
    fn todo_fold_drops_other_stale_api_content_and_rejects_non_objects() {
        let mut row =
            json!({"role": "user", "content": "before", "api_content": "stale plain text"});
        rewrite_todo_row(&mut row, json!("after"), "snapshot").unwrap();
        assert_eq!(row.get("api_content"), None);

        let mut malformed = json!([]);
        assert_eq!(
            rewrite_todo_row(&mut malformed, json!("x"), ""),
            Err(ReplayRewriteError)
        );
    }

    #[allow(clippy::needless_pass_by_value)]
    fn carrier(tool_calls: Value) -> Value {
        json!({
            "role": "assistant",
            "content": format!("summary\n{SUMMARY_END_MARKER}"),
            "tool_calls": tool_calls,
            "reasoning": "old thought",
            "reasoning_content": "old thought",
            "reasoning_details": [{"text": "old thought"}],
            "anthropic_content_blocks": [
                {"type": "thinking", "signature": "signed"},
                {"type": "text", "text": "summary"},
                {"type": "redacted_thinking", "data": "opaque"}
            ],
            "bedrock_content_blocks": [
                {"reasoningContent": {"text": "old"}},
                {"text": "summary"}
            ]
        })
    }

    #[test]
    fn closed_summary_carriers_send_no_thinking_on_every_claude_path() {
        let messages = vec![
            carrier(json!([])),
            json!({"role": "user", "content": "next"}),
        ];

        for path in [
            ClaudeReplayPath::AnthropicSigned,
            ClaudeReplayPath::BedrockClaude,
            ClaudeReplayPath::ChatCompletionsClaude,
        ] {
            let wire = for_claude_replay_path(&messages, path);
            let row = wire[0].as_object().unwrap();
            for key in REASONING_REPLAY_KEYS {
                assert!(!row.contains_key(key), "{key} survived on {path:?}");
            }
            assert_eq!(row[ANTHROPIC_BLOCKS_KEY].as_array().unwrap().len(), 1);
            assert_eq!(row[BEDROCK_BLOCKS_KEY].as_array().unwrap().len(), 1);
        }
        assert!(
            messages[0].get("reasoning").is_some(),
            "stored history was modified"
        );
    }

    #[test]
    fn open_tool_loop_and_non_claude_paths_keep_required_reasoning() {
        let messages = vec![
            carrier(json!([{"id": "call-1"}])),
            json!({"role": "tool", "content": "done"}),
        ];

        let open = for_claude_replay_path(&messages, ClaudeReplayPath::AnthropicSigned);
        assert_eq!(open, messages);
        let other = for_claude_replay_path(&messages, ClaudeReplayPath::NonClaude);
        assert_eq!(other, messages);
    }

    #[test]
    fn a_user_steer_after_tool_output_continues_the_open_loop() {
        let messages = vec![
            json!({"role": "user", "content": "start"}),
            carrier(json!([{"id": "call-1"}])),
            json!({"role": "tool", "content": "done"}),
            json!({"role": "user", "content": "steer"}),
        ];

        assert_eq!(without_closed_summary_reasoning(&messages), messages);
    }

    #[test]
    fn dropping_encrypted_codex_reasoning_also_drops_bound_message_ids() {
        let mut row = carrier(json!([]));
        row["codex_reasoning_items"] = json!([{"encrypted_content": "opaque"}]);
        row["codex_message_items"] = json!([
            {"id": "item-1", "type": "message"},
            {"id": "item-2", "type": "message"}
        ]);

        let closed =
            without_closed_summary_reasoning(&[row, json!({"role": "user", "content": "next"})]);

        assert!(
            closed[0]["codex_message_items"]
                .as_array()
                .unwrap()
                .iter()
                .all(|item| item.get("id").is_none())
        );
        assert!(closed[0].get("codex_reasoning_items").is_none());
    }

    #[test]
    fn direct_summary_merge_drops_reply_reasoning_but_preserves_open_loop_order() {
        let mut reply = carrier(json!([]));
        reply["api_content"] = json!("stale");
        drop_stale_summary_carrier_reasoning(&mut reply).unwrap();
        assert!(reply.get("reasoning").is_none());
        assert!(reply.get("api_content").is_none());

        let mut open = carrier(json!([{"id": "call-1"}]));
        let before = open[ANTHROPIC_BLOCKS_KEY].clone();
        drop_stale_summary_carrier_reasoning(&mut open).unwrap();
        assert_eq!(open[ANTHROPIC_BLOCKS_KEY], before);
        assert!(open.get("reasoning").is_some());
    }

    #[test]
    fn plugin_proxies_never_receive_host_owned_compaction_handles() {
        assert!(is_host_owned_context_engine_member("compaction_session"));
        assert!(is_host_owned_context_engine_member(
            "reset_compaction_session"
        ));
        assert_eq!(
            plugin_proxy_members([
                "compaction_session",
                "compact",
                "reset_compaction_session",
                "update_model"
            ]),
            vec!["compact", "update_model"]
        );
    }

    #[test]
    fn summary_floor_is_shared_and_optional_for_plugin_engines() {
        assert_eq!(summary_floor_tokens(Some(1_000.0), Some(0.2)), 200);
        assert_eq!(summary_floor_tokens(None, Some(0.2)), 0);
        assert_eq!(summary_floor_tokens(Some(1_000.0), None), 0);
        assert_eq!(summary_floor_tokens(Some(f64::NAN), Some(0.2)), 0);
        assert_eq!(summary_floor_tokens(Some(1_000.0), Some(f64::INFINITY)), 0);
        assert_eq!(summary_floor_tokens(Some(1_000.0), Some(-1.0)), 0);
        assert_eq!(summary_floor_tokens(Some(2.9), Some(0.5)), 1);
    }

    fn thresholds(entries: &[(&str, f64)]) -> BTreeMap<String, f64> {
        entries
            .iter()
            .map(|(name, value)| ((*name).to_owned(), *value))
            .collect()
    }

    #[test]
    fn plugin_live_config_updates_model_after_threshold_assignment() {
        let snapshot = PluginEngineSnapshot {
            agent_context_length_pin: None,
            engine_context_length: 100_000,
            model_thresholds: BTreeMap::new(),
        };
        let config = PluginLiveConfig {
            model: "current-model".to_owned(),
            context_length_pin: None,
            metadata_context_length: 100_000,
            model_thresholds: thresholds(&[("current-model", 0.7)]),
        };

        let plan = plan_plugin_live_config(&snapshot, &config).unwrap();

        assert_eq!(
            plan.model_thresholds_to_assign,
            Some(config.model_thresholds)
        );
        assert_eq!(
            plan.model_update,
            Some(PluginModelUpdate {
                model: "current-model".to_owned(),
                context_length: 100_000
            })
        );
    }

    #[test]
    fn plugin_pin_edit_uses_current_runtime_and_removal_uses_metadata() {
        let snapshot = PluginEngineSnapshot {
            agent_context_length_pin: Some(120_000),
            engine_context_length: 120_000,
            model_thresholds: BTreeMap::new(),
        };
        let removed = PluginLiveConfig {
            model: "backup-model".to_owned(),
            context_length_pin: None,
            metadata_context_length: 64_000,
            model_thresholds: BTreeMap::new(),
        };

        let plan = plan_plugin_live_config(&snapshot, &removed).unwrap();

        assert_eq!(plan.agent_context_length_pin, None);
        assert_eq!(plan.model_update.as_ref().unwrap().context_length, 64_000);
        assert_eq!(
            plan.model_update,
            Some(PluginModelUpdate {
                model: "backup-model".to_owned(),
                context_length: 64_000
            })
        );
    }

    #[test]
    fn compression_only_edit_and_unchanged_config_do_not_touch_plugin_model() {
        let snapshot = PluginEngineSnapshot {
            agent_context_length_pin: Some(50_000),
            engine_context_length: 50_000,
            model_thresholds: thresholds(&[("m", 0.5)]),
        };
        let config = PluginLiveConfig {
            model: "m".to_owned(),
            context_length_pin: Some(50_000),
            metadata_context_length: 90_000,
            model_thresholds: snapshot.model_thresholds.clone(),
        };

        let plan = plan_plugin_live_config(&snapshot, &config).unwrap();

        assert_eq!(plan.model_update, None);
        assert_eq!(plan.model_thresholds_to_assign, None);
        assert_eq!(plan.agent_context_length_pin, Some(50_000));
    }

    #[test]
    fn unresolved_window_and_invalid_thresholds_fail_without_partial_plan() {
        let snapshot = PluginEngineSnapshot {
            agent_context_length_pin: None,
            engine_context_length: 0,
            model_thresholds: BTreeMap::new(),
        };
        let mut config = PluginLiveConfig {
            model: "m".to_owned(),
            context_length_pin: None,
            metadata_context_length: 0,
            model_thresholds: thresholds(&[("m", 0.5)]),
        };
        let unresolved = plan_plugin_live_config(&snapshot, &config).unwrap();
        assert_eq!(unresolved.model_update, None);
        assert!(unresolved.model_thresholds_to_assign.is_some());

        config.model_thresholds.insert("bad".to_owned(), f64::NAN);
        assert_eq!(
            plan_plugin_live_config(&snapshot, &config),
            Err(PluginLiveConfigError::InvalidModelThreshold(
                "bad".to_owned()
            ))
        );
        config
            .model_thresholds
            .insert("bad".to_owned(), f64::INFINITY);
        assert!(plan_plugin_live_config(&snapshot, &config).is_err());
        config.model_thresholds.insert("bad".to_owned(), -0.1);
        assert!(plan_plugin_live_config(&snapshot, &config).is_err());
    }
}
