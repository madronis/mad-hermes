//! Background server checkpoints prepared ahead of the trigger and the Codex tool-step delta.
//!
//! Two behaviours are ported here.
//!
//! The first is the request framing of a ChatGPT Codex tool step. The server keeps the model's own
//! tool-call argument text from the previous step, so re-sorting or re-escaping valid JSON before
//! sending it back makes the server miss its cache and resend the whole chat. Valid argument text
//! therefore goes back exactly as the model wrote it on that route, while malformed text is still
//! repaired and every other route keeps the canonical bytes.
//!
//! The second is the encrypted server checkpoint that Hermes asks for ahead of its own compaction
//! trigger on the Codex subscription. The background request is the chat's last request exactly as
//! sent, plus a terminal `compaction_trigger` item, so the server can read its prompt cache. It
//! covers every row before the newest assistant row; at the trigger the checkpoint is attached to
//! that row, so the row, its tool calls and their results, and every later row stay verbatim.
//! State, matching, waiting, cancelling and saving follow the prepared-summary rules: one pass per
//! approach to the trigger, a compaction waits for a running pass, a mismatch asks again inline,
//! and the user's Stop closes the running request.
//!
//! The module is pure Rust and deterministic. Time-based cooldowns are driven by `Instant`, the
//! transport is an injected trait, and the session store is in memory, so no filesystem, network,
//! or process state is touched.

#![forbid(unsafe_code)]
#![allow(
    clippy::items_after_statements,
    clippy::manual_repeat_n,
    clippy::map_unwrap_or,
    clippy::mutex_atomic,
    clippy::needless_continue,
    clippy::option_if_let_else,
    clippy::significant_drop_tightening,
    clippy::similar_names,
    clippy::single_match_else
)]

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use hermes_providers::bedrock_sealed_reasoning_and_hooks_fail_closed_parity::is_compaction_summary_message;
use hermes_providers::stream_recovery::repair_would_run_a_cut_call;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use url::Url;

/// Official Codex Responses endpoint used by the subscription route.
pub const CODEX_AUX_BASE_URL: &str = "https://chatgpt.com/backend-api/codex";

/// API mode of the Codex Responses subscription route.
pub const CODEX_RESPONSES_API_MODE: &str = "codex_responses";

/// API mode whose thread owns compaction inside the Codex app server.
pub const CODEX_APP_SERVER_API_MODE: &str = "codex_app_server";

/// Sidecar key carrying opaque checkpoint items on an assistant row.
pub const CHECKPOINT_SIDECAR_KEY: &str = "codex_reasoning_items";

/// Fraction of the trigger below which a prepared pass stays idle, as a percentage.
pub const PREPARE_BAND_PERCENT: usize = 88;

/// Distance the server's own native threshold stays below the local trigger.
pub const LOCAL_TRIGGER_SAFETY_MARGIN: i64 = 8_192;

/// Fallback native threshold when no local trigger exists.
pub const DEFAULT_COMPACT_THRESHOLD: i64 = 200_000;

/// Background passes allowed across the whole process.
pub const MAX_PREPARED_PASSES: usize = 2;

/// Pause after a failed background pass.
pub const FAILED_PASS_BACKOFF: Duration = Duration::from_secs(60);

/// Poll interval of a compaction waiting on a running pass.
pub const PREPARED_WAIT_POLL: Duration = Duration::from_millis(500);

/// Longest a foreground compaction waits for a running prepared pass.
pub const PREPARED_WAIT_TIMEOUT: Duration = Duration::from_secs(90);

/// Poll interval while draining one checkpoint stream.
pub const CHECKPOINT_STREAM_POLL: Duration = Duration::from_millis(10);

/// Interrupt reason the hard-stop path records.
pub const REASON_HARD_STOP: &str = "explicit stop requested";

/// Interrupt reason a new user message records.
pub const REASON_NEW_MESSAGE: &str = "user sent a new message";

/// Interrupt reason a bare user stop records.
pub const REASON_USER_INTERRUPT: &str = "user interrupt";

/// Placeholder row added when a checkpoint has no assistant carrier.
pub const NATIVE_COMPACTION_CHECKPOINT_NOTICE: &str = "[Context compacted natively by the Responses API \u{2014} encrypted compaction checkpoint attached.]";

/// Process-wide count of background prepared passes.
static ACTIVE_PREPARED_PASSES: AtomicUsize = AtomicUsize::new(0);

/// Return whether `base_url` names the official Codex Responses endpoint.
///
/// Custom proxies that merely contain a similar path are rejected, as are plain HTTP and a
/// non-default port.
#[must_use]
pub fn is_official_codex_base_url(base_url: &str) -> bool {
    let Ok(parsed) = Url::parse(base_url) else {
        return false;
    };
    let path = parsed.path().trim_end_matches('/');
    parsed.scheme() == "https"
        && parsed.host_str() == Some("chatgpt.com")
        && matches!(parsed.port(), None | Some(443))
        && (path == "/backend-api/codex" || path.starts_with("/backend-api/codex/"))
}

/// Return whether tool-call arguments go back to this route byte for byte.
///
/// Only the official Codex Responses route replays the model's own argument text: the server
/// already holds it, and one reordered key makes the step resend the whole chat.
#[must_use]
pub fn replays_arguments_as_written(api_mode: &str, base_url: &str) -> bool {
    api_mode == CODEX_RESPONSES_API_MODE && is_official_codex_base_url(base_url)
}

/// Malformed tool-call argument JSON that cannot be canonicalized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MalformedToolCallArguments;

impl fmt::Display for MalformedToolCallArguments {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("malformed tool-call argument JSON")
    }
}

impl std::error::Error for MalformedToolCallArguments {}

/// Canonical wire form of one tool-call argument string.
///
/// Object keys are sorted, separators are compact, and non-ASCII text stays literal. A lone
/// surrogate escape is replaced with U+FFFD before parsing so it can never reach the wire.
pub fn canonicalize_tool_call_arguments(raw: &str) -> Result<String, MalformedToolCallArguments> {
    let safe = replace_lone_surrogate_escapes(raw);
    let parsed: Value = serde_json::from_str(&safe).map_err(|_| MalformedToolCallArguments)?;
    let sorted = sort_json_keys(&parsed);
    serde_json::to_string(&sorted).map_err(|_| MalformedToolCallArguments)
}

/// Repair malformed tool-call argument JSON, returning `{}` when nothing can be salvaged.
///
/// The passes mirror the Python owner: re-serialize a lenient parse, strip trailing commas,
/// rebalance open structures, trim excess closers, then escape literal control characters.
/// A cut after a complete value on a tool that can change something is refused instead of
/// closed, because closing it would run a call that lacks everything after the cut.
#[must_use]
pub fn repair_tool_call_arguments(raw: &str, tool_name: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "None" {
        return String::from("{}");
    }
    if repair_would_run_a_cut_call(trimmed, tool_name) {
        tracing::warn!(
            tool = tool_name,
            "refusing to close a cut tool-call argument object"
        );
        return String::from("{}");
    }
    let lenient = escape_control_chars_in_strings(trimmed);
    if let Ok(value) = serde_json::from_str::<Value>(&lenient)
        && let Ok(compact) = serde_json::to_string(&value)
    {
        return compact;
    }
    let mut fixed = strip_trailing_commas(trimmed);
    if let Some(balanced) = rebalance_json_closers(&fixed) {
        fixed = balanced;
    }
    for _ in 0..50 {
        if serde_json::from_str::<Value>(&fixed).is_ok()
            || !((fixed.ends_with('}') && count_char(&fixed, '}') > count_char(&fixed, '{'))
                || (fixed.ends_with(']') && count_char(&fixed, ']') > count_char(&fixed, '[')))
        {
            break;
        }
        fixed.pop();
    }
    if serde_json::from_str::<Value>(&fixed).is_ok() {
        tracing::debug!(tool = tool_name, "repaired malformed tool-call arguments");
        return fixed;
    }
    let escaped = escape_control_chars_in_strings(&fixed);
    if escaped != fixed && serde_json::from_str::<Value>(&escaped).is_ok() {
        tracing::debug!(
            tool = tool_name,
            "repaired control characters in tool-call arguments"
        );
        return escaped;
    }
    tracing::warn!(
        tool = tool_name,
        "unrepairable tool-call arguments replaced"
    );
    String::from("{}")
}

/// Canonicalize every tool-call argument string on the send-path copy of `api_messages`.
///
/// The write is copy-on-write for the dicts it touches, so a shallow copy never rewrites the
/// stored turn. When `as_written` is true, valid JSON stays exactly as the model wrote it unless
/// it contains a possible lone surrogate escape.
pub fn canonicalize_api_tool_calls(api_messages: &mut [Value], as_written: bool) {
    for message in api_messages.iter_mut() {
        let calls = match message.get("tool_calls") {
            Some(Value::Array(calls)) if !calls.is_empty() => calls.clone(),
            _ => continue,
        };
        let mut new_calls: Vec<Value> = Vec::with_capacity(calls.len());
        for call in calls {
            let Value::Object(mut tool_call) = call else {
                new_calls.push(call);
                continue;
            };
            let function = match tool_call.get("function") {
                Some(Value::Object(function)) => function.clone(),
                _ => {
                    new_calls.push(Value::Object(tool_call));
                    continue;
                }
            };
            let raw = function
                .get("arguments")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let tool_name = function
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("?")
                .to_owned();
            let arguments = match canonicalize_tool_call_arguments(&raw) {
                Ok(canonical) => {
                    if as_written && !raw.to_lowercase().contains("\\ud") {
                        raw
                    } else {
                        canonical
                    }
                }
                Err(_) => {
                    let repaired = repair_tool_call_arguments(&raw, &tool_name);
                    match canonicalize_tool_call_arguments(&repaired) {
                        Ok(canonical) => canonical,
                        Err(_) => String::from("{}"),
                    }
                }
            };
            let mut new_function = function;
            new_function.insert("arguments".to_owned(), Value::String(arguments));
            tool_call.insert("function".to_owned(), Value::Object(new_function));
            new_calls.push(Value::Object(tool_call));
        }
        if let Value::Object(message) = message {
            message.insert("tool_calls".to_owned(), Value::Array(new_calls));
        }
    }
}

/// Canonicalize tool-call arguments for one live route.
///
/// Both the main request assembly and the iteration-summary send path take their `as_written`
/// decision from this route check, so the official Codex subscription keeps the model's bytes
/// and every other route gets the canonical form.
pub fn canonicalize_api_tool_calls_for_route(
    api_messages: &mut [Value],
    api_mode: &str,
    base_url: &str,
) {
    canonicalize_api_tool_calls(
        api_messages,
        replays_arguments_as_written(api_mode, base_url),
    );
}

/// Whether `item` is an opaque compaction checkpoint item.
#[must_use]
pub fn is_compaction_item(item: &Value) -> bool {
    item.get("type").and_then(Value::as_str) == Some("compaction")
}

/// Whether `item` is a compaction item with a non-empty encrypted payload.
#[must_use]
pub fn is_usable_checkpoint(item: &Value) -> bool {
    if !is_compaction_item(item) {
        return false;
    }
    item.get("encrypted_content")
        .and_then(Value::as_str)
        .is_some_and(|payload| !payload.trim().is_empty())
}

/// Whether a sidecar holds at least one usable checkpoint.
#[must_use]
pub fn has_compaction_checkpoint(items: Option<&Value>) -> bool {
    items
        .and_then(Value::as_array)
        .is_some_and(|items| items.iter().any(is_usable_checkpoint))
}

/// Index of the newest assistant row that carries a usable checkpoint.
#[must_use]
pub fn newest_checkpoint_carrier(messages: &[Value], key: &str) -> Option<usize> {
    messages.iter().rposition(|message| {
        message.get("role").and_then(Value::as_str) == Some("assistant")
            && has_compaction_checkpoint(message.get(key))
    })
}

/// Index of the newest assistant row, when the transcript has one.
#[must_use]
pub fn last_assistant_index(messages: &[Value]) -> Option<usize> {
    messages
        .iter()
        .rposition(|message| message.get("role").and_then(Value::as_str) == Some("assistant"))
}

/// Whether the newest assistant row that calls tools still waits for a result.
#[must_use]
pub fn open_tool_call(messages: &[Value]) -> bool {
    let mut answered: HashSet<String> = HashSet::new();
    for message in messages.iter().rev() {
        match message.get("role").and_then(Value::as_str) {
            Some("tool") => {
                if let Some(call_id) = message.get("tool_call_id") {
                    answered.insert(value_as_text(call_id));
                }
            }
            Some("assistant") => {
                if let Some(Value::Array(calls)) = message.get("tool_calls")
                    && !calls.is_empty()
                {
                    return calls.iter().any(|call| {
                        let id = call.get("id").map(value_as_text).unwrap_or_default();
                        !answered.contains(&id)
                    });
                }
            }
            _ => {}
        }
    }
    false
}

/// Attach checkpoint items to the newest assistant row, or to `carrier` when the checkpoint
/// covers the rows before that row.
///
/// Plaintext history is preserved. A checkpoint found on another assistant row is dropped once a
/// newer carrier exists, so only the newest checkpoint stays live.
#[must_use]
pub fn build_compacted_messages(
    messages: &[Value],
    compaction_items: &[Value],
    carrier: Option<usize>,
) -> Vec<Value> {
    let mut compacted: Vec<Value> = messages
        .iter()
        .map(|message| match message {
            Value::Object(object) => {
                let mut fresh = object.clone();
                fresh.remove("_db_persisted");
                Value::Object(fresh)
            }
            other => other.clone(),
        })
        .collect();
    let carrier_index = carrier.or_else(|| last_assistant_index(&compacted));
    match carrier_index {
        Some(index) if index < compacted.len() => {
            if let Value::Object(object) = &mut compacted[index] {
                let kept_non_checkpoint: Vec<Value> = object
                    .get(CHECKPOINT_SIDECAR_KEY)
                    .and_then(Value::as_array)
                    .map(|items| {
                        items
                            .iter()
                            .filter(|item| !is_compaction_item(item))
                            .cloned()
                            .collect()
                    })
                    .unwrap_or_default();
                let mut sidecar: Vec<Value> = compaction_items.to_vec();
                sidecar.extend(kept_non_checkpoint);
                object.insert(CHECKPOINT_SIDECAR_KEY.to_owned(), Value::Array(sidecar));
            }
        }
        _ => compacted.push(json!({
            "role": "assistant",
            "content": NATIVE_COMPACTION_CHECKPOINT_NOTICE,
            "codex_reasoning_items": compaction_items,
        })),
    }
    drop_shadowed_checkpoints(&mut compacted);
    compacted
}

/// Drop checkpoint items from every assistant row older than the newest carrier.
pub fn drop_shadowed_checkpoints(messages: &mut [Value]) {
    let stop = newest_checkpoint_carrier(messages, CHECKPOINT_SIDECAR_KEY).unwrap_or(0);
    for message in messages.iter_mut().take(stop) {
        let Some(object) = message.as_object_mut() else {
            continue;
        };
        if object.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let items = match object.get(CHECKPOINT_SIDECAR_KEY) {
            Some(Value::Array(items)) => items.clone(),
            _ => continue,
        };
        if !items.iter().any(is_compaction_item) {
            continue;
        }
        let kept: Vec<Value> = items
            .into_iter()
            .filter(|item| !is_compaction_item(item))
            .collect();
        if kept.is_empty() {
            object.remove(CHECKPOINT_SIDECAR_KEY);
        } else {
            object.insert(CHECKPOINT_SIDECAR_KEY.to_owned(), Value::Array(kept));
        }
    }
}

/// Build the Responses input items a checkpointed transcript sends.
///
/// The opaque checkpoint items come first, then the user rows word for word, then the function
/// calls and their outputs. Assistant prose already covered by the checkpoint is not resent.
#[must_use]
pub fn codex_wire_items(messages: &[Value]) -> Vec<Value> {
    let mut checkpoints: Vec<Value> = Vec::new();
    let mut users: Vec<Value> = Vec::new();
    let mut calls: Vec<Value> = Vec::new();
    for message in messages {
        let Some(object) = message.as_object() else {
            continue;
        };
        let role = object
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if role == "assistant"
            && let Some(items) = object.get(CHECKPOINT_SIDECAR_KEY).and_then(Value::as_array)
        {
            for item in items {
                if is_usable_checkpoint(item) {
                    checkpoints.push(item.clone());
                }
            }
        }
        match role {
            "user" => users.push(json!({
                "role": "user",
                "content": object.get("content").cloned().unwrap_or(Value::Null),
            })),
            "assistant" => {
                if let Some(calls_array) = object.get("tool_calls").and_then(Value::as_array) {
                    for call in calls_array {
                        let call_id = call.get("id").cloned().unwrap_or(Value::Null);
                        let name = call
                            .get("function")
                            .and_then(|function| function.get("name"))
                            .cloned()
                            .unwrap_or(Value::Null);
                        let arguments = call
                            .get("function")
                            .and_then(|function| function.get("arguments"))
                            .cloned()
                            .unwrap_or(Value::Null);
                        calls.push(json!({
                            "type": "function_call",
                            "call_id": call_id,
                            "name": name,
                            "arguments": arguments,
                        }));
                    }
                }
            }
            "tool" => calls.push(json!({
                "type": "function_call_output",
                "call_id": object.get("tool_call_id").cloned().unwrap_or(Value::Null),
                "output": object.get("content").cloned().unwrap_or(Value::Null),
            })),
            _ => {}
        }
    }
    let mut wire = checkpoints;
    wire.extend(users);
    wire.extend(calls);
    wire
}

/// Rough token estimate of one text: dense CJK characters cost one token each, everything else
/// costs one token per four UTF-8 bytes, rounded up.
#[must_use]
pub fn estimate_tokens_rough(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    if text.is_ascii() {
        return text.len().div_ceil(4);
    }
    let mut dense = 0_usize;
    let mut bytes = 0_usize;
    for character in text.chars() {
        if is_cjk_dense(character) {
            dense = dense.saturating_add(1);
        } else {
            bytes = bytes.saturating_add(character.len_utf8());
        }
    }
    dense.saturating_add(bytes.div_ceil(4))
}

/// Rough token estimate of a message list.
#[must_use]
pub fn estimate_messages_tokens_rough(messages: &[Value]) -> usize {
    messages
        .iter()
        .map(|message| estimate_tokens_rough(&message.to_string()))
        .fold(0_usize, usize::saturating_add)
}

/// Rough token estimate of a full request: system prompt, messages, and tool schemas.
#[must_use]
pub fn estimate_request_tokens_rough(
    messages: &[Value],
    system_prompt: &str,
    tools: Option<&[Value]>,
) -> usize {
    let mut total = estimate_tokens_rough(system_prompt);
    total = total.saturating_add(estimate_messages_tokens_rough(messages));
    if let Some(tools) = tools {
        for tool in tools {
            total = total.saturating_add(estimate_tokens_rough(&tool.to_string()));
        }
    }
    total
}

/// Default plaintext user-message retention budget across a native compaction checkpoint.
pub const RETAINED_USER_MESSAGE_TOKEN_BUDGET: usize = 64_000;

/// Default local-summary retention budget across a native compaction checkpoint.
pub const RETAINED_SUMMARY_TOKEN_BUDGET: usize = 32_000;

/// Measurable text from one Responses input item.
fn pre_checkpoint_item_text(item: &Value) -> Option<String> {
    if let Some(text) = item.get("content").and_then(Value::as_str) {
        return (!text.trim().is_empty()).then(|| text.to_owned());
    }
    if let Some(text) = item.get("output_text").and_then(Value::as_str) {
        return (!text.trim().is_empty()).then(|| text.to_owned());
    }
    let parts = item.get("content")?.as_array()?;
    let mut texts = Vec::new();
    for part in parts {
        if part.is_string() {
            if let Some(text) = part.as_str()
                && !text.trim().is_empty()
            {
                texts.push(text.trim().to_owned());
            }
            continue;
        }
        let Some(object) = part.as_object() else {
            continue;
        };
        for key in ["text", "input_text", "output_text"] {
            if let Some(text) = object.get(key).and_then(Value::as_str)
                && !text.trim().is_empty()
            {
                texts.push(text.trim().to_owned());
                break;
            }
        }
    }
    (!texts.is_empty()).then(|| texts.join(" "))
}

/// Whether a user item carries an adapter-owned input image that may be retained whole.
fn pre_checkpoint_has_image(item: &Value) -> bool {
    item.get("content")
        .and_then(Value::as_array)
        .is_some_and(|parts| {
            parts.iter().any(|part| {
                part.get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|kind| kind.trim().eq_ignore_ascii_case("input_image"))
                    && part
                        .get("image_url")
                        .and_then(Value::as_str)
                        .is_some_and(|url| !url.trim().is_empty())
            })
        })
}

/// Retention cost of one item text. Empty retained text still costs one token.
fn retention_tokens(text: &str) -> usize {
    estimate_tokens_rough(text).max(1)
}

/// Longest character prefix of `text` fitting a retention token budget.
fn bounded_text_prefix(text: &str, budget: usize) -> String {
    if budget == 0 {
        return String::new();
    }
    if text.is_ascii() {
        return text
            .chars()
            .take(budget.saturating_mul(4))
            .collect::<String>();
    }
    let mut boundaries: Vec<usize> = text.char_indices().map(|(index, _)| index).collect();
    boundaries.push(text.len());
    let max_chars = budget
        .saturating_mul(4)
        .min(boundaries.len().saturating_sub(1));
    let mut low = 0_usize;
    let mut high = max_chars;
    while low < high {
        let middle = low + (high - low).div_ceil(2);
        let end = boundaries[middle];
        if retention_tokens(text.get(..end).unwrap_or_default()) <= budget {
            low = middle;
        } else {
            high = middle.saturating_sub(1);
        }
    }
    let end = boundaries[low];
    text.get(..end).unwrap_or_default().to_owned()
}

/// Truncate an adapter-owned text-only parts list to the remaining user budget.
fn truncate_text_only_parts(content: &Value, budget: usize) -> Option<Value> {
    let parts = content.as_array()?;
    if parts.is_empty()
        || !parts.iter().all(|part| {
            part.get("type").and_then(Value::as_str) == Some("input_text")
                && part.get("text").and_then(Value::as_str).is_some()
        })
    {
        return None;
    }
    let mut remaining = budget;
    let mut retained = Vec::new();
    for part in parts {
        let text = part.get("text").and_then(Value::as_str).unwrap_or_default();
        let cost = retention_tokens(text);
        if cost <= remaining {
            retained.push(part.clone());
            remaining = remaining.saturating_sub(cost);
            continue;
        }
        let head = bounded_text_prefix(text, remaining);
        if !head.trim().is_empty()
            && let Some(object) = part.as_object()
        {
            let mut bounded = object.clone();
            bounded.insert("text".to_owned(), Value::String(head));
            retained.push(Value::Object(bounded));
        }
        break;
    }
    (!retained.is_empty()).then_some(Value::Array(retained))
}

/// The user row a partial budget can retain, or `None` when its content cannot be truncated safely.
fn truncated_user_row(item: &Value, budget: usize) -> Option<Value> {
    let object = item.as_object()?;
    let bounded = match object.get("content")? {
        Value::String(text) => {
            let head = bounded_text_prefix(text, budget);
            if head.trim().is_empty() {
                return None;
            }
            Value::String(head)
        }
        content @ Value::Array(_) => truncate_text_only_parts(content, budget)?,
        _ => return None,
    };
    let mut row = object.clone();
    row.insert("content".to_owned(), bounded);
    Some(Value::Object(row))
}

/// Rebuild Responses input around the newest compaction checkpoint.
///
/// The checkpoint run comes first. Before it, user messages are retained newest-first within
/// `retained_user_token_budget`; summaries use their own `retained_summary_token_budget` and are
/// never charged to, or sliced by, the user budget. Rows after the checkpoint are preserved.
#[must_use]
pub fn prune_pre_checkpoint_items(
    items: &[Value],
    retained_user_token_budget: usize,
    retained_summary_token_budget: usize,
) -> Vec<Value> {
    let Some(last_checkpoint) = items.iter().rposition(is_usable_checkpoint) else {
        return items.to_vec();
    };
    let mut first_checkpoint = last_checkpoint;
    while first_checkpoint > 0 && is_usable_checkpoint(&items[first_checkpoint - 1]) {
        first_checkpoint -= 1;
    }

    let mut user_remaining = retained_user_token_budget;
    let mut summary_remaining = retained_summary_token_budget;
    let mut seen_summary_texts = HashSet::new();
    let mut retained_reversed = Vec::new();
    for item in items[..first_checkpoint].iter().rev() {
        if !item.is_object() {
            continue;
        }
        let is_summary = is_compaction_summary_message(item);
        let is_user = item.get("role").and_then(Value::as_str) == Some("user");
        if !is_user && !is_summary {
            continue;
        }
        let text = pre_checkpoint_item_text(item);
        if is_summary {
            let Some(text) = text else {
                continue;
            };
            if summary_remaining == 0 || seen_summary_texts.contains(&text) {
                continue;
            }
            let cost = retention_tokens(&text);
            if cost <= summary_remaining {
                seen_summary_texts.insert(text);
                retained_reversed.push(item.clone());
                summary_remaining = summary_remaining.saturating_sub(cost);
            }
            continue;
        }
        if user_remaining == 0 {
            continue;
        }
        let Some(text) = text else {
            if pre_checkpoint_has_image(item) {
                retained_reversed.push(item.clone());
                user_remaining = user_remaining.saturating_sub(1);
            }
            continue;
        };
        let cost = retention_tokens(&text);
        if cost <= user_remaining {
            retained_reversed.push(item.clone());
            user_remaining = user_remaining.saturating_sub(cost);
            continue;
        }
        if let Some(row) = truncated_user_row(item, user_remaining) {
            retained_reversed.push(row);
        }
        // An oversized boundary must not let an older completed ask replace it.
        user_remaining = 0;
    }

    let mut result = Vec::with_capacity(items.len());
    result.extend_from_slice(&items[first_checkpoint..=last_checkpoint]);
    result.extend(retained_reversed.into_iter().rev());
    result.extend_from_slice(&items[last_checkpoint + 1..]);
    result
}

/// Configured native-compaction mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum NativeCompactionMode {
    /// Ask only on the official Codex subscription route.
    #[default]
    Auto,
    /// Ask everywhere a native request was configured.
    Enabled,
    /// Never ask.
    Disabled,
}

/// One native response compaction strategy for a route.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointStrategy {
    /// Hermes summarizes locally.
    Local,
    /// The Codex app server compacts its own thread.
    NativeCodex,
    /// The Responses API compacts server-side with a local safety net.
    NativeApi,
    /// Compaction is disabled.
    Disabled,
}

impl CheckpointStrategy {
    /// Stable strategy label used by display and telemetry surfaces.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::NativeCodex => "native_codex",
            Self::NativeApi => "native_api",
            Self::Disabled => "disabled",
        }
    }
}

/// Policy inputs of one route compaction plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointRoutePolicy {
    /// Whether the compressor itself is enabled.
    pub enabled: bool,
    /// Full provider context window, or zero when unknown.
    pub context_length: usize,
    /// Local compaction trigger, or zero when the engine sets none.
    pub threshold: usize,
    /// Whether a failed summary aborts the attempt.
    pub abort_on_failure: bool,
}

impl Default for CheckpointRoutePolicy {
    fn default() -> Self {
        Self {
            enabled: true,
            context_length: 0,
            threshold: 0,
            abort_on_failure: false,
        }
    }
}

/// Route facts that are not part of the numeric compaction policy.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointRouteFacts {
    /// Master switch supplied by the host configuration.
    pub compression_enabled: bool,
    /// Live provider wire dialect.
    pub api_mode: String,
    /// Codex app-server ownership preference.
    pub codex_app_server_auto: String,
    /// Whether native Responses compaction was requested for this route.
    pub native_requested: bool,
    /// Whether checkpoint-aware local compaction must remain authoritative.
    pub checkpoint_required: bool,
    /// Whether Hermes asks for the checkpoint itself on this server-side route.
    pub checkpoint_on_request: bool,
}

impl Default for CheckpointRouteFacts {
    fn default() -> Self {
        Self {
            compression_enabled: true,
            api_mode: String::new(),
            codex_app_server_auto: String::from("native"),
            native_requested: false,
            checkpoint_required: false,
            checkpoint_on_request: false,
        }
    }
}

/// Frozen resolution of strategy, trigger, and prepared-pass eligibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointRoutePlan {
    /// Strategy every consumer must use for this route.
    pub strategy: CheckpointStrategy,
    /// Full provider context window.
    pub context_window: usize,
    /// Trigger capped to the route window, or zero when unset.
    pub threshold_tokens: usize,
    /// Whether a background prepared pass may run on this route.
    pub prepared_enabled: bool,
    /// Whether deterministic fallback may replace a failed summary.
    pub fallback_allowed: bool,
    /// Whether native compaction was requested, even when suppressed.
    pub native_requested: bool,
}

/// Resolve the compaction plan of one route.
///
/// A prepared pass runs only where Hermes decides when to compact: never on a Codex app-server
/// route, and never where the server compacts by its own threshold. `checkpoint_on_request` names
/// the one server-side route where Hermes asks for the checkpoint itself, so there the pass
/// prepares that checkpoint.
#[must_use]
pub fn resolve_checkpoint_route_plan(
    policy: &CheckpointRoutePolicy,
    facts: &CheckpointRouteFacts,
) -> CheckpointRoutePlan {
    let window = policy.context_length;
    let threshold = if window > 0 {
        policy.threshold.min(window)
    } else {
        policy.threshold
    };
    let enabled = facts.compression_enabled && policy.enabled;
    let native = facts.native_requested;
    let strategy = if !enabled {
        CheckpointStrategy::Disabled
    } else if facts.api_mode == CODEX_APP_SERVER_API_MODE
        && normalized_codex_app_server_mode(&facts.codex_app_server_auto) != "hermes"
    {
        CheckpointStrategy::NativeCodex
    } else if native && !facts.checkpoint_required {
        CheckpointStrategy::NativeApi
    } else {
        CheckpointStrategy::Local
    };
    CheckpointRoutePlan {
        strategy,
        context_window: window,
        threshold_tokens: threshold,
        prepared_enabled: enabled
            && facts.api_mode != CODEX_APP_SERVER_API_MODE
            && (!native
                || (facts.checkpoint_on_request
                    && strategy == CheckpointStrategy::NativeApi
                    && threshold > 0
                    && threshold < window)),
        fallback_allowed: matches!(
            strategy,
            CheckpointStrategy::Local | CheckpointStrategy::NativeApi
        ) && !policy.abort_on_failure,
        native_requested: native,
    }
}

/// Normalize the Codex app-server ownership preference, treating unknown values as native.
#[must_use]
pub fn normalized_codex_app_server_mode(value: &str) -> &'static str {
    match value.trim().to_ascii_lowercase().as_str() {
        "hermes" => "hermes",
        "off" => "off",
        _ => "native",
    }
}

/// Resolve whether native compaction is requested for a live destination.
#[must_use]
pub const fn native_api_requested(
    mode: NativeCompactionMode,
    rejected: bool,
    codex_route: bool,
) -> bool {
    if rejected {
        return false;
    }
    match mode {
        NativeCompactionMode::Enabled => true,
        NativeCompactionMode::Auto => codex_route,
        NativeCompactionMode::Disabled => false,
    }
}

/// Read a positive integer-like setting, rejecting booleans and fractional numbers.
#[must_use]
pub fn positive_int(value: Option<&Value>) -> Option<i64> {
    let value = value?;
    let parsed = match value {
        Value::Number(number) => number.as_i64()?,
        Value::String(text) => text.trim().parse::<i64>().ok()?,
        _ => return None,
    };
    (parsed > 0).then_some(parsed)
}

/// A valid `compression.codex_responses_compact_threshold`: the server then compacts by it.
#[must_use]
pub fn explicit_compact_threshold(value: Option<&Value>) -> Option<i64> {
    positive_int(value)
}

/// Resolve the native compact threshold from an explicit setting and the local trigger.
#[must_use]
pub fn resolve_compact_threshold(configured: Option<i64>, local_trigger: Option<i64>) -> i64 {
    let local = local_trigger.filter(|value| *value > 0);
    let upper = local.map(|value| {
        if value > LOCAL_TRIGGER_SAFETY_MARGIN {
            (value - LOCAL_TRIGGER_SAFETY_MARGIN).max(1_024)
        } else {
            (value.saturating_mul(4) / 5).max(1_024)
        }
    });
    let configured = configured.filter(|value| *value > 0);
    match (configured, upper) {
        (None, Some(upper)) => upper,
        (None, None) => DEFAULT_COMPACT_THRESHOLD,
        (Some(configured), None) => configured,
        (Some(configured), Some(upper)) => configured.clamp(1_024, upper.max(1_024)),
    }
}

/// One resolved native manual checkpoint route.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeManualRoute {
    /// Whether the destination is the official Codex backend.
    pub is_codex_backend: bool,
    /// Whether the destination is the xAI Responses dialect.
    pub is_xai_responses: bool,
    /// `context_management` payload the native request carries.
    pub context_management: Value,
}

/// Compressor counters read by prepared-pass gating and updated by a native success.
#[derive(Debug, Clone, Default)]
pub struct CompressorState {
    /// Provider-reported prompt size of the newest request.
    pub last_prompt_tokens: usize,
    /// Whether the next real usage report is still owed after a compaction.
    pub awaiting_real_usage_after_compression: bool,
    /// Consecutive compactions that failed to make progress.
    pub ineffective_compression_count: usize,
    /// Consecutive fallback summaries.
    pub fallback_compression_streak: usize,
    /// Whether the rapid-refill pause is active.
    pub refill_watch_tripped: bool,
    /// Monotonic deadline of the summarizer's own failure cooldown.
    pub summary_failure_cooldown_until: Option<Instant>,
}

/// Everything a background checkpoint pass reads from the live agent.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone)]
pub struct CheckpointHost {
    /// Live provider wire dialect.
    pub api_mode: String,
    /// Canonical provider identifier.
    pub provider: String,
    /// Bound endpoint.
    pub base_url: String,
    /// Model the next request sends.
    pub model: String,
    /// Effective system prompt.
    pub instructions: String,
    /// Tools the next request carries.
    pub tools: Vec<Value>,
    /// Durable session id.
    pub session_id: String,
    /// Whether compression is enabled.
    pub compression_enabled: bool,
    /// Whether background preparation is enabled.
    pub prepare_ahead: bool,
    /// Whether checkpoint-aware local compaction must stay authoritative.
    pub checkpoint_required: bool,
    /// Configured native compaction mode.
    pub native_compaction_mode: NativeCompactionMode,
    /// Whether the provider rejected native compaction.
    pub native_compaction_rejected: bool,
    /// Configured explicit server threshold.
    pub codex_responses_compact_threshold: Option<Value>,
    /// Full provider context window.
    pub context_window: usize,
    /// Local compaction trigger.
    pub threshold_tokens: usize,
    /// Codex app-server ownership preference.
    pub codex_app_server_auto: String,
    /// Whether encrypted reasoning replay is enabled.
    pub codex_reasoning_replay_enabled: bool,
    /// Whether a Responses client is available.
    pub transport_available: bool,
    /// Whether the runtime advertises native compaction.
    pub runtime_capabilities_native_compaction: bool,
    /// Whether this is the xAI Responses dialect.
    pub xai_responses: bool,
    /// Whether the endpoint permits native compaction.
    pub endpoint_allows_native_compaction: bool,
    /// Whether the model supports native compaction.
    pub model_supports_native_compaction: bool,
    /// Whether a trusted proxy advertises native compaction.
    pub trusted_proxy_native_compaction: bool,
    /// Live platform, used by the turn-end guard.
    pub platform: String,
    /// Whether durable persistence is disabled for this fork.
    pub persist_disabled: bool,
    /// Delegation depth, used by the turn-end guard.
    pub delegate_depth: usize,
    /// Whether this is a one-shot agent.
    pub oneshot: bool,
    /// Resolved API call timeout in seconds.
    pub api_call_timeout_secs: Option<f64>,
    /// Attempt id recorded when a checkpoint is attached.
    pub attempt_id: String,
    /// Text a synchronous summary pass would return, when one is available.
    pub text_summary: Option<String>,
    /// Rows a synchronous summary keeps verbatim.
    pub summary_tail_rows: usize,
    /// Leading rows a synchronous summary protects.
    pub protect_first_n: usize,
    /// Live compressor counters.
    pub compressor: Arc<Mutex<CompressorState>>,
}

impl Default for CheckpointHost {
    fn default() -> Self {
        Self {
            api_mode: String::from(CODEX_RESPONSES_API_MODE),
            provider: String::from("openai-codex"),
            base_url: String::from(CODEX_AUX_BASE_URL),
            model: String::from("fixture-model"),
            instructions: String::from("stable instructions"),
            tools: Vec::new(),
            session_id: String::from("session-1"),
            compression_enabled: true,
            prepare_ahead: true,
            checkpoint_required: false,
            native_compaction_mode: NativeCompactionMode::Auto,
            native_compaction_rejected: false,
            codex_responses_compact_threshold: None,
            context_window: 100_000,
            threshold_tokens: 20_000,
            codex_app_server_auto: String::from("native"),
            codex_reasoning_replay_enabled: true,
            transport_available: true,
            runtime_capabilities_native_compaction: true,
            xai_responses: false,
            endpoint_allows_native_compaction: true,
            model_supports_native_compaction: true,
            trusted_proxy_native_compaction: false,
            platform: String::new(),
            persist_disabled: false,
            delegate_depth: 0,
            oneshot: false,
            api_call_timeout_secs: Some(120.0),
            attempt_id: String::from("attempt-1"),
            text_summary: None,
            summary_tail_rows: 4,
            protect_first_n: 1,
            compressor: Arc::new(Mutex::new(CompressorState::default())),
        }
    }
}

impl CheckpointHost {
    /// Whether the destination is the official Codex Responses backend.
    #[must_use]
    pub fn is_codex_backend(&self) -> bool {
        is_official_codex_base_url(&self.base_url)
    }

    /// Whether the route participates in automatic Codex compaction opt-in.
    #[must_use]
    pub fn is_codex_compaction_route(&self) -> bool {
        self.api_mode == CODEX_RESPONSES_API_MODE
            && self.provider.trim().eq_ignore_ascii_case("openai-codex")
            && is_official_codex_base_url(&self.base_url)
    }

    /// A valid explicit server threshold, if one is configured.
    #[must_use]
    pub fn explicit_threshold(&self) -> Option<i64> {
        explicit_compact_threshold(self.codex_responses_compact_threshold.as_ref())
    }

    /// Whether config asks for server-side compaction on this live destination.
    #[must_use]
    pub fn native_compaction_enabled(&self) -> bool {
        native_api_requested(
            self.native_compaction_mode,
            self.native_compaction_rejected,
            self.is_codex_compaction_route(),
        )
    }

    /// Whether Hermes asks for the checkpoint itself at its own trigger.
    #[must_use]
    pub fn asks_for_checkpoint(&self) -> bool {
        self.api_mode == CODEX_RESPONSES_API_MODE
            && self.is_codex_compaction_route()
            && self.explicit_threshold().is_none()
    }

    /// The compaction plan of this host's live route.
    #[must_use]
    pub fn route_plan(&self) -> CheckpointRoutePlan {
        resolve_checkpoint_route_plan(
            &CheckpointRoutePolicy {
                enabled: true,
                context_length: self.context_window,
                threshold: self.threshold_tokens,
                abort_on_failure: false,
            },
            &CheckpointRouteFacts {
                compression_enabled: self.compression_enabled,
                api_mode: self.api_mode.clone(),
                codex_app_server_auto: self.codex_app_server_auto.clone(),
                native_requested: self.native_compaction_enabled(),
                checkpoint_required: self.checkpoint_required,
                checkpoint_on_request: self.asks_for_checkpoint(),
            },
        )
    }

    /// Digest of what a checkpoint is asked with beside the messages: route, model, instructions,
    /// and tools.
    #[must_use]
    pub fn checkpoint_route(&self) -> String {
        let facts = json!([
            self.provider.clone(),
            self.base_url.clone(),
            self.model.clone(),
            self.instructions.clone(),
            self.tools.clone(),
        ]);
        let mut hasher = Sha256::new();
        hasher.update(facts.to_string().as_bytes());
        let digest = hasher.finalize();
        let mut out = String::with_capacity(32);
        for byte in digest.iter().take(16) {
            let _ = write!(out, "{byte:02x}");
        }
        out
    }

    /// Whether the endpoint is a direct OpenAI destination.
    #[must_use]
    pub fn is_direct_openai_route(&self) -> bool {
        if self.is_codex_backend() {
            return true;
        }
        let Ok(parsed) = Url::parse(&self.base_url) else {
            return false;
        };
        parsed
            .host_str()
            .is_some_and(|host| host.eq_ignore_ascii_case("api.openai.com"))
    }

    /// Return `context_management` for this request, or `None` when the route must not send it.
    #[must_use]
    pub fn native_compaction_context_management(&self) -> Option<Value> {
        if !self.runtime_capabilities_native_compaction {
            return None;
        }
        let plan = self.route_plan();
        if plan.strategy != CheckpointStrategy::NativeApi {
            return None;
        }
        if self.xai_responses
            || !self.endpoint_allows_native_compaction
            || !self.model_supports_native_compaction
        {
            return None;
        }
        if !self.trusted_proxy_native_compaction && !self.is_direct_openai_route() {
            return None;
        }
        let configured = self.explicit_threshold();
        let threshold = if self.is_codex_backend()
            && configured.is_none()
            && plan.threshold_tokens > 0
            && plan.threshold_tokens < plan.context_window
        {
            let midpoint = plan.threshold_tokens.saturating_add(plan.context_window) / 2;
            i64::try_from(midpoint).unwrap_or(i64::MAX)
        } else {
            let trigger = i64::try_from(plan.threshold_tokens).ok();
            resolve_compact_threshold(configured, trigger)
        };
        Some(json!([{"type": "compaction", "compact_threshold": threshold}]))
    }

    /// Resolve the native manual `compaction_trigger` route, or `None` when this compaction should
    /// fall back to the local summarizer.
    #[must_use]
    pub fn resolve_native_manual_route(&self, force: bool) -> Option<NativeManualRoute> {
        if self.api_mode != CODEX_RESPONSES_API_MODE
            || !self.codex_reasoning_replay_enabled
            || !self.transport_available
        {
            return None;
        }
        let is_codex_backend = self.is_codex_backend();
        if !force && !is_codex_backend {
            return None;
        }
        let context_management = self.native_compaction_context_management()?;
        Some(NativeManualRoute {
            is_codex_backend,
            is_xai_responses: self.xai_responses,
            context_management,
        })
    }
}

/// The chat's last request, asking for a checkpoint instead of a reply.
#[derive(Debug, Clone, PartialEq)]
pub struct CheckpointRequest {
    /// Request body exactly as the chat built it, before the trigger item.
    pub kwargs: Value,
    /// Issuer kind recorded on the checkpoint items.
    pub issuer_kind: String,
    /// Wire model identity recorded on the checkpoint items.
    pub issuer_model: Option<String>,
    /// Resolved API call timeout.
    pub timeout: Option<f64>,
    /// How many of the chat's rows, from the first, the request carries.
    pub covered: usize,
}

/// Why a checkpoint request did not produce items.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckpointFailure {
    /// The attempt was explicitly cancelled.
    Cancelled,
    /// The transport refused the request.
    Transport(String),
}

impl fmt::Display for CheckpointFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => formatter.write_str("checkpoint request cancelled"),
            Self::Transport(message) => write!(formatter, "checkpoint transport failed: {message}"),
        }
    }
}

impl std::error::Error for CheckpointFailure {}

/// One event drained from a checkpoint response stream.
#[derive(Debug, Clone, PartialEq)]
pub enum CheckpointStreamEvent {
    /// A completed output item.
    Item(Value),
    /// The terminal response object.
    Completed {
        /// Response status.
        status: String,
        /// Final output items.
        output: Vec<Value>,
        /// Provider usage, when reported.
        usage: Option<Value>,
    },
}

/// Result of one non-blocking poll of a checkpoint stream.
#[derive(Debug, Clone, PartialEq)]
pub enum CheckpointStreamPoll {
    /// An event arrived.
    Event(CheckpointStreamEvent),
    /// No event arrived within the poll window.
    Pending,
    /// The stream ended.
    End,
}

/// A server stream of checkpoint events.
pub trait CheckpointStream: Send {
    /// Wait up to `wait` for the next event.
    fn poll(&mut self, wait: Duration) -> CheckpointStreamPoll;
    /// Close the stream. Called exactly once by the owner.
    fn close(&mut self);
}

/// A transport able to answer one checkpoint request over HTTP.
pub trait CheckpointTransport: Send + Sync {
    /// Open the stream for `request`.
    fn open(&self, request: Value) -> Result<Box<dyn CheckpointStream>, String>;
}

/// Cancellation shared by a running pass and its transport.
#[derive(Debug, Default)]
pub struct CheckpointCancel {
    cancelled: AtomicBool,
}

impl CheckpointCancel {
    /// Create an un-cancelled token.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Mark the attempt cancelled.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    /// Whether the attempt was cancelled.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }
}

impl CheckpointRequest {
    /// Send the request and return the stamped checkpoint items.
    ///
    /// Returns `None` when the server returned no usable checkpoint. Cancellation surfaces as
    /// `CheckpointFailure::Cancelled`; the stream is closed before either outcome.
    pub fn send(
        &self,
        transport: &dyn CheckpointTransport,
        cancel: &CheckpointCancel,
    ) -> Result<Option<Vec<Value>>, CheckpointFailure> {
        if cancel.is_cancelled() {
            return Err(CheckpointFailure::Cancelled);
        }
        let mut body = self.kwargs.clone();
        {
            let Some(object) = body.as_object_mut() else {
                return Err(CheckpointFailure::Transport(String::from(
                    "checkpoint request body is not an object",
                )));
            };
            object.insert("stream".to_owned(), Value::Bool(true));
        }
        let mut stream = match transport.open(body) {
            Ok(stream) => stream,
            Err(message) => return Err(CheckpointFailure::Transport(message)),
        };
        let mut observed_items: Vec<Value> = Vec::new();
        let completed = loop {
            if cancel.is_cancelled() {
                stream.close();
                return Err(CheckpointFailure::Cancelled);
            }
            match stream.poll(CHECKPOINT_STREAM_POLL) {
                CheckpointStreamPoll::Event(CheckpointStreamEvent::Item(item)) => {
                    observed_items.push(item);
                }
                CheckpointStreamPoll::Event(CheckpointStreamEvent::Completed {
                    status,
                    output,
                    usage,
                }) => {
                    if let Some(usage) = usage {
                        tracing::debug!(usage = %usage, "checkpoint response completed");
                    }
                    break Some((status, output));
                }
                CheckpointStreamPoll::Pending => {}
                CheckpointStreamPoll::End => break None,
            }
        };
        stream.close();
        if cancel.is_cancelled() {
            return Err(CheckpointFailure::Cancelled);
        }
        let Some((status, output)) = completed else {
            tracing::warn!("checkpoint stream ended before response.completed");
            return Ok(None);
        };
        if !status.trim().eq_ignore_ascii_case("completed") {
            return Ok(None);
        }
        let output = if output.is_empty() {
            observed_items
        } else {
            output
        };
        let items: Vec<Value> = output
            .iter()
            .filter(|item| is_usable_checkpoint(item))
            .cloned()
            .collect();
        if items.is_empty() {
            tracing::warn!("checkpoint request returned no checkpoint item");
            return Ok(None);
        }
        Ok(Some(items))
    }
}

/// The chat's last request, as sent, asking for a checkpoint instead of a reply.
///
/// Returns `None` when `sent` is not the request the newest assistant row answered, when this
/// route takes none, when the request carries a nested input body, or when the newest assistant
/// row still has an open tool call.
#[must_use]
#[allow(clippy::cognitive_complexity)]
pub fn checkpoint_ahead(
    host: &CheckpointHost,
    messages: &[Value],
    sent: Option<&(Value, usize)>,
) -> Option<CheckpointRequest> {
    let route = host.resolve_native_manual_route(false)?;
    let (kwargs, covered) = sent?;
    let items = kwargs.get("input").and_then(Value::as_array)?;
    if kwargs
        .get("extra_body")
        .and_then(Value::as_object)
        .is_some_and(|extra| extra.contains_key("input"))
    {
        return None;
    }
    let effort = kwargs
        .get("reasoning")
        .and_then(Value::as_object)
        .and_then(|reasoning| reasoning.get("effort"))
        .and_then(Value::as_str);
    if effort == Some("disabled") {
        return None;
    }
    let last_assistant = last_assistant_index(messages)?;
    if *covered == 0 || *covered != last_assistant {
        return None;
    }
    let prefix = messages.get(..*covered)?;
    if open_tool_call(prefix) {
        return None;
    }
    let mut request = sanitize_consumer_codex_request(host, kwargs);
    if let Some(object) = request.as_object_mut() {
        object.remove("context_management");
        let mut input: Vec<Value> = items.clone();
        input.push(json!({"type": "compaction_trigger"}));
        object.insert("input".to_owned(), Value::Array(input));
    }
    let issuer_kind = if route.is_xai_responses {
        "xai_responses"
    } else if route.is_codex_backend {
        "codex_responses"
    } else {
        "responses"
    };
    let model = request
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(host.model.as_str());
    let issuer_model = Some(model.to_owned());
    Some(CheckpointRequest {
        kwargs: request,
        issuer_kind: String::from(issuer_kind),
        issuer_model,
        timeout: host.api_call_timeout_secs.filter(|timeout| *timeout > 0.0),
        covered: *covered,
    })
}

/// Attach the checkpoint prepared ahead, or the one still being written once it lands.
///
/// Returns `None` when nothing fits, the server compacted later rows meanwhile, or the rows since
/// the checkpoint would by themselves fill the prompt to the trigger again.
#[must_use]
pub fn attach_ready_checkpoint(
    state: &PreparedCompactionState,
    host: &CheckpointHost,
    messages: &[Value],
) -> Option<Vec<Value>> {
    state.restore(&host.session_id);
    let route = host.checkpoint_route();
    let ready = state.take_checkpoint(messages, &host.session_id, &route)?;
    let carrier = ready.window.compress_end.checked_sub(1)?;
    if newest_checkpoint_carrier(messages, CHECKPOINT_SIDECAR_KEY)
        .is_some_and(|newest| newest > carrier)
    {
        tracing::info!(session = %host.session_id, "prepared checkpoint not attached: a newer carrier exists");
        return None;
    }
    let tail = messages.get(carrier..)?;
    let estimate =
        estimate_request_tokens_rough(tail, &host.instructions, Some(host.tools.as_slice()));
    if estimate >= host.threshold_tokens {
        tracing::info!(session = %host.session_id, "prepared checkpoint not attached: too little covered");
        return None;
    }
    state.checkpoint_attached(&ready, Some(host.attempt_id.clone()));
    Some(build_compacted_messages(
        messages,
        &ready.items,
        Some(carrier),
    ))
}

/// Attempt compaction via a Responses `compaction_trigger`.
///
/// Returns the checkpointed messages, `Ok(None)` to fall back to the local summarizer, or
/// `Err(CheckpointFailure::Cancelled)` when the inline attempt was explicitly cancelled.
pub fn try_native_manual_compaction(
    state: &PreparedCompactionState,
    host: &CheckpointHost,
    messages: &[Value],
    transport: &dyn CheckpointTransport,
    check_stale: Option<&dyn Fn()>,
) -> Result<Option<Vec<Value>>, CheckpointFailure> {
    if messages.is_empty() {
        return Ok(None);
    }
    let Some(route) = host.resolve_native_manual_route(false) else {
        return Ok(None);
    };
    if let Some(compacted) = attach_ready_checkpoint(state, host, messages) {
        return Ok(Some(native_success(
            &host.compressor,
            compacted,
            check_stale,
        )));
    }
    let mut input: Vec<Value> = Vec::new();
    if !host.instructions.trim().is_empty() {
        input.push(json!({"role": "system", "content": host.instructions.clone()}));
    }
    input.extend(messages.iter().cloned());
    input.push(json!({"type": "compaction_trigger"}));
    let request = CheckpointRequest {
        kwargs: json!({
            "model": host.model.clone(),
            "input": input,
            "tools": host.tools.clone(),
            "reasoning": {"enabled": true, "effort": "low"},
            "store": false,
            "timeout": host.api_call_timeout_secs,
        }),
        issuer_kind: if route.is_xai_responses {
            String::from("xai_responses")
        } else {
            String::from("codex_responses")
        },
        issuer_model: Some(host.model.clone()),
        timeout: host.api_call_timeout_secs.filter(|timeout| *timeout > 0.0),
        covered: messages.len(),
    };
    match request.send(transport, &CheckpointCancel::new()) {
        Ok(Some(items)) if !items.is_empty() => {
            let compacted = build_compacted_messages(messages, &items, None);
            Ok(Some(native_success(
                &host.compressor,
                compacted,
                check_stale,
            )))
        }
        Ok(_) => Ok(None),
        Err(CheckpointFailure::Cancelled) => Err(CheckpointFailure::Cancelled),
        Err(CheckpointFailure::Transport(message)) => {
            tracing::warn!(error = %message, "inline checkpoint request failed");
            Ok(None)
        }
    }
}

/// Leave the compressor as a successful compaction does, waiting for the next real token count.
pub fn native_success(
    compressor: &Arc<Mutex<CompressorState>>,
    compacted: Vec<Value>,
    check_stale: Option<&dyn Fn()>,
) -> Vec<Value> {
    if let Some(check_stale) = check_stale {
        check_stale();
    }
    {
        let mut state = lock(compressor.as_ref());
        state.awaiting_real_usage_after_compression = true;
        state.ineffective_compression_count = 0;
        state.fallback_compression_streak = 0;
    }
    tracing::info!(
        messages = compacted.len(),
        "native checkpoint compaction succeeded"
    );
    compacted
}

/// Why a synchronous compaction ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionTrigger {
    /// Automatic trigger or an explicit compress request.
    Automatic,
    /// Provider-overflow recovery, which needs fewer rows and writes a summary.
    Overflow,
}

/// Compress `messages`, using a prepared checkpoint when one fits.
///
/// Overflow recovery always drops a prepared checkpoint and writes a summary: it needs fewer
/// stored rows than a checkpoint leaves behind.
pub fn compress_context(
    state: &PreparedCompactionState,
    host: &CheckpointHost,
    messages: &[Value],
    trigger: CompactionTrigger,
    transport: &dyn CheckpointTransport,
    check_stale: Option<&dyn Fn()>,
) -> Result<Option<Vec<Value>>, CheckpointFailure> {
    if trigger == CompactionTrigger::Overflow {
        state.discard("overflow recovery needs a summary", "fresh_required");
        return Ok(summarize_messages(host, messages));
    }
    if let Some(compacted) =
        try_native_manual_compaction(state, host, messages, transport, check_stale)?
    {
        return Ok(Some(compacted));
    }
    Ok(summarize_messages(host, messages))
}

/// In-memory durable session row store used by the close/handoff flow.
#[derive(Debug, Default)]
pub struct SessionStore {
    rows: Mutex<HashMap<String, Value>>,
}

impl SessionStore {
    /// Create an empty store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Save one row for a session.
    pub fn put(&self, session_id: &str, row: Value) {
        lock(&self.rows).insert(session_id.to_owned(), row);
    }

    /// Remove and return the row saved for a session.
    #[must_use]
    pub fn take(&self, session_id: &str) -> Option<Value> {
        lock(&self.rows).remove(session_id)
    }

    /// Whether the store holds no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        lock(&self.rows).is_empty()
    }
}

/// One message's identity inside a prepared window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MessageIdentity {
    /// Role, tool-call ids, and tool-call names.
    pub structure: String,
    /// Durable message uid, when the row has been persisted.
    pub uid: Option<String>,
    /// Digest of the normalized text.
    pub text_digest: String,
}

/// The rows one prepared candidate covers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedWindow {
    /// Session the window belongs to.
    pub session_id: String,
    /// First row replaced by the candidate.
    pub compress_start: usize,
    /// One past the last row the candidate covers.
    pub compress_end: usize,
    /// Identity of every message in `messages[:compress_end]`.
    pub identities: Vec<MessageIdentity>,
    /// Digest of the model, instructions, and tools a server checkpoint was asked with.
    pub route: Option<String>,
}

/// A prepared text summary.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedSummary {
    /// Rows the summary covers.
    pub window: PreparedWindow,
    /// Prefixed handoff text.
    pub summary: String,
    /// Bare body the next compaction extends iteratively.
    pub body: String,
    /// Seconds the taking compaction waited on the pass.
    pub waited: Option<Duration>,
    /// Whether the summary was loaded from a saved session row.
    pub restored: bool,
}

/// A prepared server checkpoint of the rows before its carrier.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedCheckpoint {
    /// Rows the checkpoint covers, including the carrier row.
    pub window: PreparedWindow,
    /// Opaque checkpoint items.
    pub items: Vec<Value>,
    /// Seconds the taking compaction waited on the pass.
    pub waited: Option<Duration>,
    /// Whether the checkpoint was loaded from a saved session row.
    pub restored: bool,
}

/// Either kind of prepared candidate.
#[derive(Debug, Clone, PartialEq)]
pub enum Prepared {
    /// A text summary.
    Summary(PreparedSummary),
    /// A server checkpoint.
    Checkpoint(PreparedCheckpoint),
}

impl Prepared {
    /// The rows this candidate covers.
    #[must_use]
    pub fn window(&self) -> &PreparedWindow {
        match self {
            Self::Summary(summary) => &summary.window,
            Self::Checkpoint(checkpoint) => &checkpoint.window,
        }
    }

    /// Whether the candidate was restored from a saved session row.
    #[must_use]
    pub fn restored(&self) -> bool {
        match self {
            Self::Summary(summary) => summary.restored,
            Self::Checkpoint(checkpoint) => checkpoint.restored,
        }
    }

    /// Set the seconds the taking compaction waited on the pass.
    #[must_use]
    pub fn with_waited(mut self, waited: Option<Duration>) -> Self {
        match &mut self {
            Self::Summary(summary) => summary.waited = waited,
            Self::Checkpoint(checkpoint) => checkpoint.waited = waited,
        }
        self
    }
}

/// A splice-miss reason: a closed code plus the log text.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Miss {
    code: &'static str,
    detail: String,
}

impl Miss {
    fn new(code: &'static str, detail: impl Into<String>) -> Self {
        Self {
            code,
            detail: detail.into(),
        }
    }

    fn other_session() -> Self {
        Self::new("other_session", "another session")
    }

    fn superseded() -> Self {
        Self::new(
            "superseded",
            "asked for another model, instructions, tools or kind of compaction",
        )
    }

    fn transcript_shorter() -> Self {
        Self::new(
            "transcript_shorter",
            "transcript shorter than the prepared window",
        )
    }

    fn shape_changed() -> Self {
        Self::new(
            "shape_changed",
            "prepared window does not identify every message it covers",
        )
    }

    fn discarded_while_waiting() -> Self {
        Self::new("discarded_while_waiting", "running pass discarded")
    }

    fn wait_timeout() -> Self {
        Self::new("wait_timeout", "running pass did not finish in time")
    }

    fn pass_failed() -> Self {
        Self::new("pass_failed_while_waiting", "running pass failed")
    }

    fn running_not_fit() -> Self {
        Self::new("running_not_fit", "running pass does not fit")
    }

    fn none() -> Self {
        Self::new("none", "no candidate")
    }

    fn would_grow() -> Self {
        Self::new(
            "would_grow",
            "prepared summary is not smaller than the messages it replaces",
        )
    }
}

impl fmt::Display for Miss {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.detail)
    }
}

/// The one running pass allowed to publish.
#[derive(Debug)]
struct PendingPass {
    window: PreparedWindow,
    done: Mutex<bool>,
    done_changed: Condvar,
    cancel: CheckpointCancel,
    cancel_reason: Mutex<&'static str>,
}

impl PendingPass {
    fn new(window: PreparedWindow) -> Self {
        Self {
            window,
            done: Mutex::new(false),
            done_changed: Condvar::new(),
            cancel: CheckpointCancel::new(),
            cancel_reason: Mutex::new("superseded"),
        }
    }

    fn cancel(&self, reason: &'static str) {
        {
            let mut current = lock(&self.cancel_reason);
            if !self.cancel.is_cancelled() {
                *current = reason;
            }
        }
        self.cancel.cancel();
    }

    fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }

    fn is_done(&self) -> bool {
        *lock(&self.done)
    }

    fn mark_done(&self) {
        *lock(&self.done) = true;
        self.done_changed.notify_all();
    }
}

/// The kind of candidate held now, with its checkpoint route when one was asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
enum HeldRoute {
    Absent,
    Summary,
    Checkpoint(String),
}

/// Snapshot of the state flags callers and tests inspect.
#[allow(clippy::struct_excessive_bools, clippy::struct_field_names)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PreparedStateSnapshot {
    /// Whether a completed candidate is held.
    pub has_entry: bool,
    /// Whether a pass is running.
    pub has_pending: bool,
    /// Whether the chat's last request is remembered.
    pub has_sent: bool,
    /// Whether the held candidate is a server checkpoint.
    pub entry_is_checkpoint: bool,
    /// Whether the running pass is a server checkpoint pass.
    pub pending_is_checkpoint: bool,
}

#[derive(Debug, Default)]
struct PreparedInner {
    entry: Option<Prepared>,
    pending: Option<Arc<PendingPass>>,
    retry_after: Option<Instant>,
    needs_provider_context: bool,
    busy_window: Option<(String, usize, usize)>,
    taken: Option<Prepared>,
    spliced_attempt_id: Option<String>,
    boundaries: u64,
    restored_for: Option<String>,
    unchecked: bool,
    sent: Option<(Value, usize)>,
    checkpoint_spent: bool,
}

/// Prepared-summary and prepared-checkpoint state owned by one compressor.
#[derive(Debug)]
pub struct PreparedCompactionState {
    inner: Mutex<PreparedInner>,
    store: Option<Arc<SessionStore>>,
}

impl Default for PreparedCompactionState {
    fn default() -> Self {
        Self::new()
    }
}

impl PreparedCompactionState {
    /// Create state with no durable session store.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(PreparedInner::default()),
            store: None,
        }
    }

    /// Create state that saves and restores candidates through `store`.
    #[must_use]
    pub fn with_session_store(store: Arc<SessionStore>) -> Self {
        Self {
            inner: Mutex::new(PreparedInner::default()),
            store: Some(store),
        }
    }

    /// Inspect the state flags without mutating anything.
    #[must_use]
    pub fn snapshot(&self) -> PreparedStateSnapshot {
        let inner = lock(&self.inner);
        PreparedStateSnapshot {
            has_entry: inner.entry.is_some(),
            has_pending: inner.pending.is_some(),
            has_sent: inner.sent.is_some(),
            entry_is_checkpoint: inner
                .entry
                .as_ref()
                .is_some_and(|entry| matches!(entry, Prepared::Checkpoint(_))),
            pending_is_checkpoint: inner
                .pending
                .as_ref()
                .is_some_and(|pending| pending.window.route.is_some()),
        }
    }

    /// Whether an active pass is running and no completed candidate is ready.
    #[must_use]
    pub fn has_running_pass(&self) -> bool {
        let inner = lock(&self.inner);
        if inner.needs_provider_context {
            return false;
        }
        inner.entry.is_none()
            && inner
                .pending
                .as_ref()
                .is_some_and(|pending| !pending.is_done() && !pending.is_cancelled())
    }

    /// Remember the chat's outgoing request until the next pass hook.
    fn note_main_request(&self, api_mode: &str, request: Value, rows: usize) {
        if api_mode == CODEX_RESPONSES_API_MODE {
            lock(&self.inner).sent = Some((request, rows));
        }
    }

    /// The user pressed Stop: close a running checkpoint request.
    pub fn stop_checkpoint_pass(&self) {
        let mut inner = lock(&self.inner);
        inner.sent = None;
        if let Some(pending) = &inner.pending
            && pending.window.route.is_some()
        {
            pending.cancel("host_cancelled");
        }
    }

    /// Drop the candidate and cancel a running pass.
    pub fn discard(&self, reason: &str, code: &'static str) {
        self.count_unspliced();
        let (entry, pending) = {
            let mut inner = lock(&self.inner);
            inner.sent = None;
            let entry = inner.entry.take();
            let pending = inner.pending.take();
            if entry.is_some() || pending.is_some() {
                inner.boundaries = inner.boundaries.saturating_add(1);
            }
            (entry, pending)
        };
        if let Some(pending) = &pending {
            pending.cancel(code);
        }
        if entry.is_some() || pending.is_some() {
            tracing::debug!(reason, code, "prepared compaction candidate dropped");
        }
    }

    /// Clear the failed-pass backoff. Used when a test drives the next approach deterministically.
    pub fn clear_retry_after(&self) {
        lock(&self.inner).retry_after = None;
    }

    /// A memory provider supplied summary context: stop preparing candidates that would be discarded.
    pub fn stop_for_provider_context(&self) {
        let mut inner = lock(&self.inner);
        if !inner.needs_provider_context {
            inner.needs_provider_context = true;
            tracing::info!("prepared compaction off: provider supplies compaction context");
        }
    }

    /// The text summary `compress()` splices; a held checkpoint is dropped.
    pub fn take_summary(
        &self,
        messages: &[Value],
        session_id: &str,
        start: usize,
        eligible: bool,
    ) -> Option<PreparedSummary> {
        match self.take_entry(messages, session_id, start, eligible, None) {
            Some(Prepared::Summary(summary)) => Some(summary),
            _ => None,
        }
    }

    /// `take` for a compaction by server checkpoint. A held text summary is left alone.
    pub fn take_checkpoint(
        &self,
        messages: &[Value],
        session_id: &str,
        route: &str,
    ) -> Option<PreparedCheckpoint> {
        let held_is_checkpoint = {
            let inner = lock(&self.inner);
            if let Some(entry) = &inner.entry {
                entry.window().route.is_some()
            } else {
                inner
                    .pending
                    .as_ref()
                    .is_some_and(|pending| pending.window.route.is_some())
            }
        };
        if !held_is_checkpoint {
            return None;
        }
        match self.take_entry(messages, session_id, 0, true, Some(route)) {
            Some(Prepared::Checkpoint(checkpoint)) => Some(checkpoint),
            _ => None,
        }
    }

    /// The compaction `attempt_id` attached `taken`: it is counted as used.
    pub fn checkpoint_attached(&self, taken: &PreparedCheckpoint, attempt_id: Option<String>) {
        tracing::debug!(
            compress_end = taken.window.compress_end,
            "prepared checkpoint attached"
        );
        let mut inner = lock(&self.inner);
        inner.taken = None;
        inner.spliced_attempt_id = attempt_id;
    }

    /// The attempt id that spliced the last prepared candidate.
    #[must_use]
    pub fn spliced_attempt_id(&self) -> Option<String> {
        lock(&self.inner).spliced_attempt_id.clone()
    }

    /// Load the candidate a closed chat saved for the bound session, once per session.
    fn restore(&self, session_id: &str) {
        if session_id.is_empty() {
            return;
        }
        {
            let mut inner = lock(&self.inner);
            if inner.restored_for.as_deref() == Some(session_id) {
                return;
            }
            inner.restored_for = Some(session_id.to_owned());
        }
        let Some(store) = &self.store else {
            return;
        };
        let Some(row) = store.take(session_id) else {
            return;
        };
        let entry = from_saved_row(&row);
        let mut miss = match &entry {
            None => Some(Miss::new("shape_changed", "saved summary unreadable")),
            Some(found) if found.window().session_id != session_id => Some(Miss::other_session()),
            Some(_) => None,
        };
        {
            let mut inner = lock(&self.inner);
            if miss.is_none() && (inner.entry.is_some() || inner.pending.is_some()) {
                miss = Some(Miss::new("superseded", "a newer summary is held"));
            }
            if miss.is_none()
                && let Some(entry) = entry
            {
                inner.entry = Some(entry);
                inner.unchecked = true;
            }
        }
        if let Some(miss) = miss {
            tracing::info!(session = %session_id, reason = %miss, "saved prepared candidate dropped");
        }
    }

    /// The chat closes: save a completed candidate for the session's next agent, then discard.
    fn release(&self, session_id: &str) {
        self.count_unspliced();
        let entry = {
            let mut inner = lock(&self.inner);
            let matches_session = inner
                .entry
                .as_ref()
                .is_some_and(|found| found.window().session_id == session_id);
            if matches_session {
                inner.entry.take()
            } else {
                None
            }
        };
        if let Some(entry) = entry
            && let Some(store) = &self.store
        {
            store.put(session_id, saved_row(&entry));
            let mut inner = lock(&self.inner);
            inner.restored_for = None;
        }
        self.discard("agent released", "agent_released");
    }

    fn count_unspliced(&self) {
        let taken = {
            let mut inner = lock(&self.inner);
            inner.taken.take()
        };
        if taken.is_some() {
            tracing::debug!("prepared compaction: taken candidate was not spliced");
        }
    }

    fn held_route(&self) -> HeldRoute {
        let inner = lock(&self.inner);
        let route = if let Some(entry) = &inner.entry {
            entry.window().route.clone()
        } else if let Some(pending) = &inner.pending {
            pending.window.route.clone()
        } else {
            return HeldRoute::Absent;
        };
        match route {
            Some(route) => HeldRoute::Checkpoint(route),
            None => HeldRoute::Summary,
        }
    }

    fn boundaries(&self) -> u64 {
        lock(&self.inner).boundaries
    }

    fn checkpoint_spent(&self) -> bool {
        lock(&self.inner).checkpoint_spent
    }

    fn set_checkpoint_spent(&self, spent: bool) {
        lock(&self.inner).checkpoint_spent = spent;
    }

    fn retry_after(&self) -> Option<Instant> {
        lock(&self.inner).retry_after
    }

    fn take_sent(&self) -> Option<(Value, usize)> {
        lock(&self.inner).sent.take()
    }

    fn needs_provider_context(&self) -> bool {
        lock(&self.inner).needs_provider_context
    }

    fn check_held(&self, host: &CheckpointHost, messages: &[Value]) {
        let window = {
            let mut inner = lock(&self.inner);
            if !inner.unchecked {
                return;
            }
            inner.unchecked = false;
            match &inner.entry {
                Some(entry) => Some(entry.window().clone()),
                None => inner.pending.as_ref().map(|pending| pending.window.clone()),
            }
        };
        let Some(window) = window else {
            return;
        };
        let miss = mismatch(
            &window,
            messages,
            &host.session_id,
            window.compress_start,
            window.route.as_deref(),
        );
        if let Some(miss) = miss {
            self.discard(&format!("splice miss ({miss})"), miss.code);
        }
    }

    fn claim(&self, window: PreparedWindow, origin: &str) -> Option<Arc<PendingPass>> {
        let key = (
            window.session_id.clone(),
            window.compress_start,
            window.compress_end,
        );
        if !acquire_prepared_slot() {
            let mut inner = lock(&self.inner);
            if inner.busy_window.as_ref() != Some(&key) {
                inner.busy_window = Some(key);
                tracing::debug!(origin, "prepared compaction skipped: every slot is busy");
            }
            return None;
        }
        let pass = Arc::new(PendingPass::new(window));
        {
            let mut inner = lock(&self.inner);
            if inner.pending.is_some() || inner.entry.is_some() {
                drop(inner);
                release_prepared_slot();
                return None;
            }
            inner.pending = Some(Arc::clone(&pass));
        }
        Some(pass)
    }

    fn abandon_pass(&self, token: &Arc<PendingPass>) {
        {
            let mut inner = lock(&self.inner);
            if inner
                .pending
                .as_ref()
                .is_some_and(|pending| Arc::ptr_eq(pending, token))
            {
                inner.pending = None;
            }
        }
        token.mark_done();
        release_prepared_slot();
    }

    fn publish(
        &self,
        token: &Arc<PendingPass>,
        entry: Option<Prepared>,
        retry_after: Option<Instant>,
    ) {
        let cancelled = token.is_cancelled();
        if cancelled {
            let reason = *lock(&token.cancel_reason);
            tracing::debug!(reason, "prepared checkpoint pass ended cancelled");
        }
        {
            let mut inner = lock(&self.inner);
            if inner
                .pending
                .as_ref()
                .is_some_and(|pending| Arc::ptr_eq(pending, token))
            {
                inner.pending = None;
                let publishable = if cancelled { None } else { entry };
                match publishable {
                    Some(entry) => inner.entry = Some(entry),
                    None => {
                        let floor = Instant::now() + FAILED_PASS_BACKOFF;
                        inner.retry_after = Some(match retry_after {
                            Some(value) if value > floor => value,
                            _ => floor,
                        });
                    }
                }
            }
        }
        token.mark_done();
        release_prepared_slot();
    }

    fn run_checkpoint_pass(
        &self,
        request: &CheckpointRequest,
        token: &Arc<PendingPass>,
        transport: &Arc<dyn CheckpointTransport>,
    ) {
        let entry = match request.send(transport.as_ref(), &token.cancel) {
            Ok(Some(items)) if !items.is_empty() => {
                let window = token.window.clone();
                Some(Prepared::Checkpoint(PreparedCheckpoint {
                    window,
                    items,
                    waited: None,
                    restored: false,
                }))
            }
            _ => None,
        };
        self.publish(token, entry, None);
    }

    fn run_summary_pass(&self, summary: Option<String>, token: &Arc<PendingPass>) {
        let entry = summary.map(|summary| {
            let window = token.window.clone();
            let body = summary.clone();
            Prepared::Summary(PreparedSummary {
                window,
                summary,
                body,
                waited: None,
                restored: false,
            })
        });
        self.publish(token, entry, None);
    }

    fn blocked(&self, host: &CheckpointHost, origin: &str) -> bool {
        if !host.prepare_ahead {
            return true;
        }
        let plan = host.route_plan();
        if !plan.prepared_enabled {
            return true;
        }
        if host.persist_disabled {
            return true;
        }
        if self.needs_provider_context() || blocked_for_platform(host, origin) {
            return true;
        }
        let (tokens, awaiting, fallback_streak, refill_tripped, cooldown) = {
            let compressor = lock(host.compressor.as_ref());
            (
                compressor.last_prompt_tokens,
                compressor.awaiting_real_usage_after_compression,
                compressor.fallback_compression_streak,
                compressor.refill_watch_tripped,
                compressor.summary_failure_cooldown_until,
            )
        };
        if awaiting || fallback_streak >= 2 || refill_tripped {
            return true;
        }
        let threshold = plan.threshold_tokens;
        if tokens == 0 || threshold == 0 {
            self.set_checkpoint_spent(false);
            return true;
        }
        let band_floor = threshold.saturating_mul(PREPARE_BAND_PERCENT) / 100;
        if tokens < band_floor {
            self.set_checkpoint_spent(false);
            return true;
        }
        let now = Instant::now();
        if cooldown.is_some_and(|until| now < until) {
            return true;
        }
        self.retry_after().is_some_and(|until| now < until)
    }

    fn summary_window(host: &CheckpointHost, messages: &[Value]) -> Option<PreparedWindow> {
        let start = host.protect_first_n.min(messages.len());
        let end = messages.len().saturating_sub(host.summary_tail_rows);
        if start >= end {
            return None;
        }
        Some(PreparedWindow {
            session_id: host.session_id.clone(),
            compress_start: start,
            compress_end: end,
            identities: prefix_identities(messages, end),
            route: None,
        })
    }

    fn await_pass(&self, pending: &Arc<PendingPass>) -> (Option<Prepared>, Option<Miss>) {
        let deadline = Instant::now() + PREPARED_WAIT_TIMEOUT;
        loop {
            let done = {
                let guard = lock(&pending.done);
                if *guard {
                    true
                } else {
                    let guard = wait_timeout(&pending.done_changed, guard, PREPARED_WAIT_POLL);
                    *guard
                }
            };
            if done {
                break;
            }
            if pending.is_cancelled() {
                return (None, Some(Miss::discarded_while_waiting()));
            }
            if Instant::now() >= deadline {
                return (None, Some(Miss::wait_timeout()));
            }
        }
        let (entry, discarded) = {
            let mut inner = lock(&self.inner);
            (inner.entry.take(), pending.is_cancelled())
        };
        if discarded {
            return (None, Some(Miss::discarded_while_waiting()));
        }
        match entry {
            Some(entry) if entry.window().identities == pending.window.identities => {
                (Some(entry), None)
            }
            _ => (None, Some(Miss::pass_failed())),
        }
    }

    #[allow(clippy::too_many_lines, clippy::cognitive_complexity)]
    fn take_entry(
        &self,
        messages: &[Value],
        session_id: &str,
        start: usize,
        eligible: bool,
        route: Option<&str>,
    ) -> Option<Prepared> {
        self.count_unspliced();
        let provider_context = self.needs_provider_context();
        let (mut entry, pending, boundaries) = {
            let mut inner = lock(&self.inner);
            let entry = inner.entry.take();
            let pending = inner.pending.clone();
            (entry, pending, inner.boundaries)
        };
        let mut reason = if eligible {
            None
        } else if provider_context {
            Some(Miss::new("provider_context", "fresh summary required"))
        } else {
            Some(Miss::new("fresh_required", "fresh summary required"))
        };
        if reason.is_none()
            && let Some(found) = &entry
        {
            reason = mismatch(found.window(), messages, session_id, start, route);
        }
        let mut waited: Option<Duration> = None;
        if eligible && (entry.is_none() || reason.is_some()) {
            let mut matched_pending = false;
            if let Some(pending_pass) = &pending
                && mismatch(&pending_pass.window, messages, session_id, start, route).is_none()
            {
                matched_pending = true;
                let started = Instant::now();
                let (published, miss) = self.await_pass(pending_pass);
                waited = Some(started.elapsed());
                entry = published;
                reason = miss;
                if entry.is_none() && self.boundaries() != boundaries {
                    reason = Some(Miss::discarded_while_waiting());
                }
            }
            if !matched_pending && entry.is_none() {
                reason = Some(if pending.is_some() {
                    Miss::running_not_fit()
                } else {
                    Miss::none()
                });
            }
        }
        if reason.is_none()
            && let Some(Prepared::Summary(summary)) = &entry
        {
            let summary_tokens = estimate_messages_tokens_rough(&[json!({
                "role": "user",
                "content": summary.summary.clone(),
            })]);
            let window_tokens = estimate_messages_tokens_rough(
                messages
                    .get(start..summary.window.compress_end)
                    .unwrap_or_default(),
            );
            if summary_tokens >= window_tokens {
                reason = Some(Miss::would_grow());
            }
        }
        {
            let mut inner = lock(&self.inner);
            if inner.pending.as_ref().is_some_and(|current| {
                pending
                    .as_ref()
                    .is_some_and(|pass| Arc::ptr_eq(current, pass))
            }) {
                inner.pending = None;
            }
            inner.entry = None;
        }
        if let Some(pending_pass) = &pending {
            let cancel_code = match &reason {
                Some(miss) if miss.code == "wait_timeout" || miss.code == "host_cancelled" => {
                    miss.code
                }
                _ => "superseded",
            };
            pending_pass.cancel(cancel_code);
        }
        if reason.is_some() || entry.is_none() {
            if let Some(miss) = &reason {
                tracing::info!(session = %session_id, reason = %miss, "prepared compaction splice miss");
            }
            return None;
        }
        let taken = entry?.with_waited(waited);
        {
            let mut inner = lock(&self.inner);
            inner.taken = Some(taken.clone());
        }
        Some(taken)
    }
}

/// Remember the chat's outgoing request until the next pass hook.
pub fn note_main_request(
    state: &PreparedCompactionState,
    api_mode: &str,
    request: Value,
    rows: usize,
) {
    state.note_main_request(api_mode, request, rows);
}

/// The user pressed Stop on this agent's turn.
pub fn stop_checkpoint_for_agent(state: &PreparedCompactionState) {
    state.stop_checkpoint_pass();
}

/// The agent is being released: save a completed candidate for the session's next agent.
pub fn release_for_agent(state: &PreparedCompactionState, session_id: &str) {
    state.release(session_id);
}

/// Handle one turn interrupt, stopping a background checkpoint only for a hard stop or a bare
/// user interrupt. A new message keeps the pass running.
pub fn handle_interrupt(
    state: &PreparedCompactionState,
    message: Option<&str>,
    hard_cancel: bool,
    tool_reason: Option<&str>,
) {
    let reason = if hard_cancel {
        tool_reason.unwrap_or(REASON_HARD_STOP)
    } else if let Some(reason) = tool_reason {
        reason
    } else if message.is_some() {
        REASON_NEW_MESSAGE
    } else {
        REASON_USER_INTERRUPT
    };
    if hard_cancel || reason == REASON_USER_INTERRUPT {
        state.stop_checkpoint_pass();
    }
}

/// Start the background pass when the next compaction is near and none ran yet.
///
/// Returns the started thread, or `None` when nothing was started. Never blocks.
#[allow(clippy::cognitive_complexity)]
pub fn maybe_prepare(
    state: &Arc<PreparedCompactionState>,
    host: &CheckpointHost,
    transport: Arc<dyn CheckpointTransport>,
    messages: &[Value],
    origin: &str,
) -> Option<JoinHandle<()>> {
    let sent = state.take_sent();
    state.count_unspliced();
    if state.blocked(host, origin) {
        return None;
    }
    state.restore(&host.session_id);
    state.check_held(host, messages);
    let route = if host.native_compaction_enabled() {
        Some(host.checkpoint_route())
    } else {
        None
    };
    let held = state.held_route();
    let same_route = match (&held, route.as_deref()) {
        (HeldRoute::Summary, None) => true,
        (HeldRoute::Checkpoint(held), Some(current)) => held.as_str() == current,
        _ => false,
    };
    if !matches!(held, HeldRoute::Absent) {
        if same_route {
            return None;
        }
        state.discard(
            "the chat moved to another model, instructions or tools",
            "superseded",
        );
    }
    if let Some(route) = route {
        if state.checkpoint_spent() {
            return None;
        }
        let request = checkpoint_ahead(host, messages, sent.as_ref())?;
        let end = request.covered.saturating_add(1);
        let window = PreparedWindow {
            session_id: host.session_id.clone(),
            compress_start: 0,
            compress_end: end,
            identities: prefix_identities(messages, end),
            route: Some(route),
        };
        let token = state.claim(window, origin)?;
        state.set_checkpoint_spent(true);
        let thread_state = Arc::clone(state);
        let thread_token = Arc::clone(&token);
        let spawn = thread::Builder::new()
            .name(String::from("compaction-prepare"))
            .spawn(move || thread_state.run_checkpoint_pass(&request, &thread_token, &transport));
        return match spawn {
            Ok(handle) => Some(handle),
            Err(_) => {
                state.abandon_pass(&token);
                None
            }
        };
    }
    let window = PreparedCompactionState::summary_window(host, messages)?;
    let token = state.claim(window, origin)?;
    let summary = host.text_summary.clone();
    let thread_state = Arc::clone(state);
    let thread_token = Arc::clone(&token);
    let spawn = thread::Builder::new()
        .name(String::from("compaction-prepare"))
        .spawn(move || thread_state.run_summary_pass(summary, &thread_token));
    match spawn {
        Ok(handle) => Some(handle),
        Err(_) => {
            state.abandon_pass(&token);
            None
        }
    }
}

fn summarize_messages(host: &CheckpointHost, messages: &[Value]) -> Option<Vec<Value>> {
    let summary = host.text_summary.as_ref()?;
    let mut compacted = Vec::with_capacity(host.summary_tail_rows.saturating_add(1));
    compacted.push(json!({"role": "assistant", "content": summary.clone()}));
    let keep = host.summary_tail_rows.min(messages.len());
    compacted.extend(
        messages[messages.len().saturating_sub(keep)..]
            .iter()
            .cloned(),
    );
    Some(compacted)
}

fn blocked_for_platform(host: &CheckpointHost, origin: &str) -> bool {
    if origin != "turn-end" {
        return false;
    }
    host.platform == "cron"
        || host.platform == "subagent"
        || host.delegate_depth > 0
        || host.oneshot
}

fn sanitize_consumer_codex_request(host: &CheckpointHost, request: &Value) -> Value {
    let mut sanitized = request.clone();
    if !host.is_codex_backend() || !sanitized.is_object() {
        return sanitized;
    }
    if let Some(object) = sanitized.as_object_mut() {
        object.remove("prompt_cache_retention");
        let extra = object.get("extra_body").and_then(Value::as_object).cloned();
        if let Some(extra) = extra {
            let mut cleaned = extra;
            cleaned.remove("prompt_cache_retention");
            if cleaned.is_empty() {
                object.remove("extra_body");
            } else {
                object.insert("extra_body".to_owned(), Value::Object(cleaned));
            }
        }
    }
    sanitized
}

fn mismatch(
    window: &PreparedWindow,
    messages: &[Value],
    session_id: &str,
    start: usize,
    route: Option<&str>,
) -> Option<Miss> {
    if window.session_id != session_id {
        return Some(Miss::other_session());
    }
    if window.route.as_deref() != route {
        return Some(Miss::superseded());
    }
    if window.compress_start != start {
        let planned = window.compress_start;
        return Some(Miss::new(
            "head_moved",
            format!("head moved ({planned} -> {start})"),
        ));
    }
    if window.compress_end > messages.len() {
        return Some(Miss::transcript_shorter());
    }
    if window.identities.len() != window.compress_end {
        return Some(Miss::shape_changed());
    }
    for (index, (identity, message)) in window.identities.iter().zip(messages.iter()).enumerate() {
        let now = message_identity(message);
        if now.structure != identity.structure {
            return Some(Miss::new(
                "shape_changed",
                format!("message {index} changed shape"),
            ));
        }
        if identity.uid.is_some() && now.uid.is_some() && identity.uid != now.uid {
            return Some(Miss::new(
                "rewound",
                format!("message {index} is a different message"),
            ));
        }
        if now.text_digest != identity.text_digest {
            return Some(Miss::new(
                "text_changed",
                format!("message {index} text changed since the summary was written"),
            ));
        }
    }
    None
}

fn prefix_identities(messages: &[Value], end: usize) -> Vec<MessageIdentity> {
    messages.iter().take(end).map(message_identity).collect()
}

fn message_identity(message: &Value) -> MessageIdentity {
    let Some(object) = message.as_object() else {
        return MessageIdentity {
            structure: String::from("?"),
            uid: None,
            text_digest: String::new(),
        };
    };
    let role = object
        .get("role")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let uid = object
        .get("message_uid")
        .and_then(Value::as_str)
        .map(str::to_owned);
    if role == "tool" {
        let call_id = object
            .get("tool_call_id")
            .map(value_as_text)
            .unwrap_or_default();
        return MessageIdentity {
            structure: format!("tool\u{1f}{call_id}"),
            uid,
            text_digest: String::new(),
        };
    }
    let text = flatten_message_text(object.get("content"))
        .trim()
        .to_owned();
    let text_digest = digest_text(&text);
    let mut parts = vec![role.to_owned()];
    if let Some(Value::Array(calls)) = object.get("tool_calls") {
        for call in calls {
            if let Some(call) = call.as_object() {
                let call_id = call.get("id").and_then(Value::as_str).unwrap_or_default();
                let name = call
                    .get("function")
                    .and_then(Value::as_object)
                    .and_then(|function| function.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                parts.push(format!("{call_id}:{name}"));
            } else {
                parts.push(String::from(":"));
            }
        }
    }
    MessageIdentity {
        structure: parts.join("\u{1f}"),
        uid,
        text_digest,
    }
}

fn flatten_message_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => {
            let mut texts: Vec<String> = Vec::new();
            for part in parts {
                if let Some(text) = part.as_str() {
                    texts.push(text.to_owned());
                    continue;
                }
                if let Some(object) = part.as_object() {
                    for key in ["text", "input_text", "output_text"] {
                        if let Some(text) = object.get(key).and_then(Value::as_str) {
                            texts.push(text.to_owned());
                            break;
                        }
                    }
                }
            }
            texts.join("\n")
        }
        _ => String::new(),
    }
}

fn digest_text(text: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(16);
    for byte in digest.iter().take(8) {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn value_as_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn saved_row(entry: &Prepared) -> Value {
    let window = entry.window();
    let identities: Vec<Value> = window
        .identities
        .iter()
        .map(|identity| {
            json!([
                identity.structure.clone(),
                identity.uid.clone(),
                identity.text_digest.clone(),
            ])
        })
        .collect();
    let mut row = Map::new();
    row.insert("version".to_owned(), json!(1));
    row.insert("session_id".to_owned(), json!(window.session_id.clone()));
    row.insert("compress_start".to_owned(), json!(window.compress_start));
    row.insert("compress_end".to_owned(), json!(window.compress_end));
    row.insert("identities".to_owned(), Value::Array(identities));
    match entry {
        Prepared::Checkpoint(checkpoint) => {
            row.insert("route".to_owned(), json!(checkpoint.window.route.clone()));
            row.insert(
                "checkpoint".to_owned(),
                Value::Array(checkpoint.items.clone()),
            );
        }
        Prepared::Summary(summary) => {
            row.insert("summary".to_owned(), json!(summary.summary.clone()));
            row.insert("body".to_owned(), json!(summary.body.clone()));
            row.insert("telemetry".to_owned(), Value::Object(Map::new()));
        }
    }
    Value::Object(row)
}

fn from_saved_row(row: &Value) -> Option<Prepared> {
    let object = row.as_object()?;
    if object.get("version").and_then(Value::as_i64)? != 1 {
        return None;
    }
    let raw_identities = object.get("identities")?.as_array()?;
    let mut identities = Vec::with_capacity(raw_identities.len());
    for identity in raw_identities {
        let values = identity.as_array()?;
        if values.len() != 3 {
            return None;
        }
        let structure = values[0].as_str()?.to_owned();
        let uid = match &values[1] {
            Value::Null => None,
            Value::String(uid) => Some(uid.clone()),
            _ => return None,
        };
        let text_digest = values[2].as_str()?.to_owned();
        identities.push(MessageIdentity {
            structure,
            uid,
            text_digest,
        });
    }
    let start = value_as_usize(object.get("compress_start")?)?;
    let end = value_as_usize(object.get("compress_end")?)?;
    if start >= end || identities.len() != end {
        return None;
    }
    let session_id = object.get("session_id")?.as_str()?.to_owned();
    if object.contains_key("checkpoint") {
        let route = object.get("route")?.as_str()?.to_owned();
        let raw_items = object.get("checkpoint")?.as_array()?;
        let mut items = Vec::with_capacity(raw_items.len());
        for item in raw_items {
            if !item.is_object() {
                return None;
            }
            items.push(item.clone());
        }
        return Some(Prepared::Checkpoint(PreparedCheckpoint {
            window: PreparedWindow {
                session_id,
                compress_start: start,
                compress_end: end,
                identities,
                route: Some(route),
            },
            items,
            waited: None,
            restored: true,
        }));
    }
    let summary = object.get("summary")?.as_str()?.to_owned();
    let body = object.get("body")?.as_str()?.to_owned();
    Some(Prepared::Summary(PreparedSummary {
        window: PreparedWindow {
            session_id,
            compress_start: start,
            compress_end: end,
            identities,
            route: None,
        },
        summary,
        body,
        waited: None,
        restored: true,
    }))
}

fn value_as_usize(value: &Value) -> Option<usize> {
    usize::try_from(value.as_u64()?).ok()
}

fn acquire_prepared_slot() -> bool {
    let mut current = ACTIVE_PREPARED_PASSES.load(Ordering::SeqCst);
    loop {
        if current >= MAX_PREPARED_PASSES {
            return false;
        }
        match ACTIVE_PREPARED_PASSES.compare_exchange(
            current,
            current.saturating_add(1),
            Ordering::SeqCst,
            Ordering::SeqCst,
        ) {
            Ok(_) => return true,
            Err(seen) => current = seen,
        }
    }
}

fn release_prepared_slot() {
    let _ = ACTIVE_PREPARED_PASSES.try_update(Ordering::SeqCst, Ordering::SeqCst, |count| {
        Some(count.saturating_sub(1))
    });
}

fn sort_json_keys(value: &Value) -> Value {
    match value {
        Value::Object(object) => {
            let mut sorted: BTreeMap<String, Value> = BTreeMap::new();
            for (key, value) in object {
                sorted.insert(key.clone(), sort_json_keys(value));
            }
            let mut rebuilt = Map::new();
            for (key, value) in sorted {
                rebuilt.insert(key, value);
            }
            Value::Object(rebuilt)
        }
        Value::Array(items) => Value::Array(items.iter().map(sort_json_keys).collect()),
        other => other.clone(),
    }
}

fn replace_lone_surrogate_escapes(raw: &str) -> String {
    let chars: Vec<char> = raw.chars().collect();
    let mut out = String::with_capacity(raw.len());
    let mut index = 0_usize;
    while index < chars.len() {
        if chars[index] != '\\' {
            out.push(chars[index]);
            index += 1;
            continue;
        }
        let mut run = 1_usize;
        while index + run < chars.len() && chars[index + run] == '\\' {
            run += 1;
        }
        if run.is_multiple_of(2) {
            for _ in 0..run {
                out.push('\\');
            }
            index += run;
            continue;
        }
        for _ in 0..run.saturating_sub(1) {
            out.push('\\');
        }
        let escape = index + run - 1;
        let mut handled = false;
        if escape + 5 < chars.len() && chars[escape + 1] == 'u' {
            let hex: String = chars[escape + 2..escape + 6].iter().copied().collect();
            if let Ok(code) = u16::from_str_radix(&hex, 16) {
                if (0xd800..=0xdbff).contains(&code) {
                    let paired = escape + 11 < chars.len()
                        && chars[escape + 6] == '\\'
                        && chars[escape + 7] == 'u'
                        && u16::from_str_radix(
                            &chars[escape + 8..escape + 12]
                                .iter()
                                .copied()
                                .collect::<String>(),
                            16,
                        )
                        .is_ok_and(|low| (0xdc00..=0xdfff).contains(&low));
                    if paired {
                        for character in &chars[escape..escape + 12] {
                            out.push(*character);
                        }
                        index = escape + 12;
                    } else {
                        out.push_str("\\ufffd");
                        index = escape + 6;
                    }
                    handled = true;
                } else if (0xdc00..=0xdfff).contains(&code) {
                    out.push_str("\\ufffd");
                    index = escape + 6;
                    handled = true;
                }
            }
        }
        if !handled {
            out.push('\\');
            index = escape + 1;
        }
    }
    out
}

fn escape_control_chars_in_strings(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let chars: Vec<char> = raw.chars().collect();
    let mut in_string = false;
    let mut index = 0_usize;
    while index < chars.len() {
        let character = chars[index];
        if in_string && character == '\\' && index + 1 < chars.len() {
            out.push(character);
            out.push(chars[index + 1]);
            index += 2;
            continue;
        }
        if character == '"' {
            in_string = !in_string;
        }
        let code_point = u32::from(character);
        if in_string && code_point < 0x20 {
            let _ = write!(out, "\\u{code_point:04x}");
        } else {
            out.push(character);
        }
        index += 1;
    }
    out
}

fn strip_trailing_commas(raw: &str) -> String {
    let chars: Vec<char> = raw.chars().collect();
    let mut out = String::with_capacity(raw.len());
    let mut in_string = false;
    let mut index = 0_usize;
    while index < chars.len() {
        let character = chars[index];
        if in_string {
            out.push(character);
            if character == '\\' && index + 1 < chars.len() {
                out.push(chars[index + 1]);
                index += 2;
                continue;
            }
            if character == '"' {
                in_string = false;
            }
            index += 1;
            continue;
        }
        if character == '"' {
            in_string = true;
            out.push(character);
            index += 1;
            continue;
        }
        if character == ',' {
            let mut next = index + 1;
            while next < chars.len() && chars[next].is_whitespace() {
                next += 1;
            }
            if next < chars.len() && (chars[next] == '}' || chars[next] == ']') {
                index += 1;
                continue;
            }
        }
        out.push(character);
        index += 1;
    }
    out
}

fn rebalance_json_closers(raw: &str) -> Option<String> {
    let chars: Vec<char> = raw.chars().collect();
    let mut out = String::with_capacity(raw.len());
    let mut stack: Vec<char> = Vec::new();
    let mut in_string = false;
    let mut index = 0_usize;
    while index < chars.len() {
        let character = chars[index];
        if in_string {
            out.push(character);
            if character == '\\' && index + 1 < chars.len() {
                out.push(chars[index + 1]);
                index += 2;
                continue;
            }
            if character == '"' {
                in_string = false;
            }
            index += 1;
            continue;
        }
        if character == '"' {
            in_string = true;
        } else if character == '{' || character == '[' {
            stack.push(character);
        } else if (character == '}' || character == ']')
            && stack.iter().any(|opener| json_closer(*opener) == character)
        {
            while let Some(&top) = stack.last() {
                if json_closer(top) == character {
                    break;
                }
                out.push(json_closer(top));
                stack.pop();
            }
            stack.pop();
        }
        out.push(character);
        index += 1;
    }
    if in_string {
        return None;
    }
    while let Some(opener) = stack.pop() {
        out.push(json_closer(opener));
    }
    Some(out)
}

fn json_closer(opener: char) -> char {
    if opener == '{' { '}' } else { ']' }
}

fn count_char(raw: &str, needle: char) -> usize {
    raw.chars().filter(|character| *character == needle).count()
}

fn is_cjk_dense(character: char) -> bool {
    matches!(
        u32::from(character),
        0x1100..=0x11ff
            | 0x2e80..=0x9fff
            | 0xa960..=0xa97f
            | 0xac00..=0xd7af
            | 0xf900..=0xfaff
            | 0xff00..=0xffef
    )
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn wait_timeout<'a, T>(
    condvar: &Condvar,
    guard: MutexGuard<'a, T>,
    timeout: Duration,
) -> MutexGuard<'a, T> {
    match condvar.wait_timeout(guard, timeout) {
        Ok((guard, _)) => guard,
        Err(poisoned) => poisoned.into_inner().0,
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::cognitive_complexity,
        clippy::expect_used,
        clippy::field_reassign_with_default,
        clippy::items_after_statements,
        clippy::new_without_default,
        clippy::panic,
        clippy::similar_names,
        clippy::too_many_lines,
        clippy::unwrap_used,
        clippy::useless_vec
    )]

    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, MutexGuard};
    use std::thread::{self, JoinHandle};
    use std::time::{Duration, Instant};

    use serde_json::{Map, Value, json};

    use super::*;

    /// Serializes scenario tests that start background passes: the process-wide prepared-pass
    /// cap is two, so parallel scenarios would otherwise refuse each other's slots.
    static SCENARIO_LOCK: Mutex<()> = Mutex::new(());

    fn scenario_guard() -> MutexGuard<'static, ()> {
        lock(&SCENARIO_LOCK)
    }

    struct Gate {
        open: Mutex<bool>,
        changed: Condvar,
    }

    impl Gate {
        fn new(open: bool) -> Self {
            Self {
                open: Mutex::new(open),
                changed: Condvar::new(),
            }
        }

        fn set(&self) {
            *lock(&self.open) = true;
            self.changed.notify_all();
        }

        fn clear(&self) {
            *lock(&self.open) = false;
        }

        fn wait(&self, timeout: Duration) -> bool {
            let guard = lock(&self.open);
            if *guard {
                return true;
            }
            let guard = wait_timeout(&self.changed, guard, timeout);
            *guard
        }
    }

    struct FakeServer {
        asked: Mutex<Vec<Value>>,
        closed: Arc<AtomicUsize>,
        fail: AtomicBool,
        gate: Arc<Gate>,
    }

    impl FakeServer {
        fn new() -> Self {
            Self {
                asked: Mutex::new(Vec::new()),
                closed: Arc::new(AtomicUsize::new(0)),
                fail: AtomicBool::new(false),
                gate: Arc::new(Gate::new(true)),
            }
        }

        fn gate_handle(&self) -> Arc<Gate> {
            Arc::clone(&self.gate)
        }

        fn asked(&self) -> Vec<Value> {
            lock(&self.asked).clone()
        }

        fn asked_len(&self) -> usize {
            lock(&self.asked).len()
        }

        fn closed_count(&self) -> usize {
            self.closed.load(Ordering::SeqCst)
        }

        fn set_fail(&self, fail: bool) {
            self.fail.store(fail, Ordering::SeqCst);
        }
    }

    struct FakeStream {
        gate: Arc<Gate>,
        closed: Arc<AtomicUsize>,
        item: Value,
        step: usize,
        stopped: bool,
    }

    impl CheckpointStream for FakeStream {
        fn poll(&mut self, wait: Duration) -> CheckpointStreamPoll {
            if !self.gate.wait(wait) {
                return CheckpointStreamPoll::Pending;
            }
            match self.step {
                0 => {
                    self.step = 1;
                    CheckpointStreamPoll::Event(CheckpointStreamEvent::Item(self.item.clone()))
                }
                1 => {
                    self.step = 2;
                    CheckpointStreamPoll::Event(CheckpointStreamEvent::Completed {
                        status: String::from("completed"),
                        output: vec![self.item.clone()],
                        usage: Some(json!({
                            "input_tokens": 18_000,
                            "output_tokens": 900,
                            "total_tokens": 18_900,
                        })),
                    })
                }
                _ => CheckpointStreamPoll::End,
            }
        }

        fn close(&mut self) {
            if !self.stopped {
                self.stopped = true;
                self.closed.fetch_add(1, Ordering::SeqCst);
            }
        }
    }

    impl CheckpointTransport for FakeServer {
        fn open(&self, request: Value) -> Result<Box<dyn CheckpointStream>, String> {
            let number = {
                let mut asked = lock(&self.asked);
                asked.push(request);
                asked.len()
            };
            if self.fail.load(Ordering::SeqCst) {
                return Err(String::from("503 from the server"));
            }
            Ok(Box::new(FakeStream {
                gate: Arc::clone(&self.gate),
                closed: Arc::clone(&self.closed),
                item: compaction_item(number),
                step: 0,
                stopped: false,
            }))
        }
    }

    fn compaction_item(number: usize) -> Value {
        json!({
            "type": "compaction",
            "id": format!("cmp_{number}"),
            "encrypted_content": format!("sealed-{number}"),
        })
    }

    fn conversation_rows(pairs: usize) -> Vec<Value> {
        let mut conversation = Vec::with_capacity(pairs.saturating_mul(2));
        for index in 0..pairs {
            conversation.push(json!({
                "role": "user",
                "content": format!("ask {index}"),
            }));
            conversation.push(json!({
                "role": "assistant",
                "content": format!("reply {index}"),
            }));
        }
        conversation
    }

    fn assistant_calls(ids: &[&str]) -> Value {
        let calls: Vec<Value> = ids
            .iter()
            .map(|id| {
                let id = *id;
                json!({
                    "id": id,
                    "type": "function",
                    "function": {"name": "fixture_tool", "arguments": "{}"},
                })
            })
            .collect();
        json!({"role": "assistant", "content": "", "tool_calls": calls})
    }

    fn push_tool_results(conversation: &mut Vec<Value>, ids: &[&str]) {
        for id in ids {
            let id = *id;
            conversation.push(json!({
                "role": "tool",
                "tool_call_id": id,
                "content": format!("result of {id}"),
            }));
        }
    }

    fn main_request(host: &CheckpointHost, conversation: &[Value]) -> Value {
        let mut request = Map::new();
        request.insert(String::from("model"), json!(host.model.clone()));
        request.insert(String::from("input"), Value::Array(conversation.to_vec()));
        request.insert(String::from("reasoning"), json!({"effort": "low"}));
        request.insert(String::from("store"), Value::Bool(false));
        request.insert(String::from("timeout"), json!(120.0));
        if let Some(context) = host.native_compaction_context_management() {
            request.insert(String::from("context_management"), context);
        }
        Value::Object(request)
    }

    fn set_tokens(host: &CheckpointHost, tokens: usize) {
        lock(host.compressor.as_ref()).last_prompt_tokens = tokens;
    }

    fn transport(server: &Arc<FakeServer>) -> Arc<dyn CheckpointTransport> {
        server.clone()
    }

    fn near_trigger(
        host: &CheckpointHost,
        state: &Arc<PreparedCompactionState>,
        server: &Arc<FakeServer>,
        conversation: &[Value],
        tokens: usize,
    ) -> Option<JoinHandle<()>> {
        set_tokens(host, tokens);
        let covered = conversation.len().saturating_sub(1);
        let request = json!({
            "model": host.model.clone(),
            "input": Value::Array(conversation[..covered].to_vec()),
            "store": false,
        });
        note_main_request(state.as_ref(), &host.api_mode, request, covered);
        maybe_prepare(state, host, transport(server), conversation, "tool-batch")
    }

    fn checkpoint_carriers(conversation: &[Value]) -> BTreeMap<usize, String> {
        let mut found = BTreeMap::new();
        for (index, row) in conversation.iter().enumerate() {
            let Some(items) = row.get(CHECKPOINT_SIDECAR_KEY).and_then(Value::as_array) else {
                continue;
            };
            for item in items {
                if is_compaction_item(item)
                    && let Some(sealed) = item.get("encrypted_content").and_then(Value::as_str)
                {
                    found.insert(index, sealed.to_owned());
                }
            }
        }
        found
    }

    fn expected_carrier(index: usize, sealed: &str) -> BTreeMap<usize, String> {
        let mut expected = BTreeMap::new();
        expected.insert(index, sealed.to_owned());
        expected
    }

    fn contents(conversation: &[Value]) -> Vec<Value> {
        conversation
            .iter()
            .map(|row| row.get("content").cloned().unwrap_or(Value::Null))
            .collect()
    }

    fn wait_until(mut predicate: impl FnMut() -> bool) -> bool {
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if predicate() {
                return true;
            }
            thread::sleep(Duration::from_millis(5));
        }
        predicate()
    }

    #[test]
    fn codex_gets_its_arguments_back_as_it_wrote_them() {
        let raw = "{\"path\": \"b.txt\", \"limit\": 3}";
        let broken = "{\"path\": \"cut";
        for (base_url, as_written) in [
            (CODEX_AUX_BASE_URL, true),
            ("https://api.openai.com/v1", false),
        ] {
            let mut messages = vec![json!({
                "role": "assistant",
                "tool_calls": [
                    {"function": {"name": "fixture_tool", "arguments": raw}},
                    {"function": {"name": "fixture_tool", "arguments": broken}},
                ],
            })];
            let replays = replays_arguments_as_written(CODEX_RESPONSES_API_MODE, base_url);
            assert_eq!(replays, as_written);
            canonicalize_api_tool_calls_for_route(
                &mut messages,
                CODEX_RESPONSES_API_MODE,
                base_url,
            );
            let calls = messages[0]
                .get("tool_calls")
                .and_then(Value::as_array)
                .expect("tool calls");
            let sent: Vec<&str> = calls
                .iter()
                .filter_map(|call| {
                    call.get("function")
                        .and_then(|function| function.get("arguments"))
                        .and_then(Value::as_str)
                })
                .collect();
            assert_eq!(sent.len(), 2);
            let expected = if as_written {
                raw
            } else {
                "{\"limit\":3,\"path\":\"b.txt\"}"
            };
            assert_eq!(sent[0], expected);
            serde_json::from_str::<Value>(sent[1]).expect("malformed arguments are repaired");
        }
    }

    #[test]
    fn a_cut_mutating_tool_call_is_refused_by_the_repair_entry_point() {
        let cut = r#"{"path": "a", "content": "one""#;
        assert_eq!(repair_tool_call_arguments(cut, "terminal"), "{}");
        assert_eq!(repair_tool_call_arguments(cut, "write_file"), "{}");

        let repaired = repair_tool_call_arguments(cut, "read_file");
        let parsed: Value = serde_json::from_str(&repaired).expect("read-only repair");
        assert_eq!(parsed["content"], json!("one"));

        let closed = repair_tool_call_arguments(r#"{"a": 1,}"#, "terminal");
        let parsed: Value = serde_json::from_str(&closed).expect("closed repair");
        assert_eq!(parsed["a"], json!(1));

        let mut messages = vec![json!({
            "role": "assistant",
            "tool_calls": [{"function": {"name": "terminal", "arguments": cut}}],
        })];
        canonicalize_api_tool_calls(&mut messages, false);
        assert_eq!(
            messages[0]["tool_calls"][0]["function"]["arguments"],
            json!("{}")
        );
    }

    #[test]
    fn escaped_lone_surrogate_never_reaches_the_wire() {
        let raw = "{\"text\": \"hi \\ud800 there\"}";
        let mut messages = vec![json!({
            "role": "assistant",
            "tool_calls": [{"function": {"name": "fixture_tool", "arguments": raw}}],
        })];
        canonicalize_api_tool_calls(&mut messages, true);
        let sent = messages[0]["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .expect("arguments");
        assert!(!sent.contains("\\ud"));
        let decoded: Value = serde_json::from_str(sent).expect("valid JSON");
        assert_eq!(decoded["text"], json!("hi \u{fffd} there"));
    }

    #[test]
    fn canonicalization_writes_copy_on_write_tool_call_dicts() {
        let function = json!({
            "name": "fixture_tool",
            "arguments": "{\"b\": 1, \"a\": 2}",
        });
        let call = json!({"function": function.clone()});
        let mut messages = vec![json!({
            "role": "assistant",
            "tool_calls": [call],
        })];
        canonicalize_api_tool_calls(&mut messages, false);
        assert_eq!(function["arguments"], "{\"b\": 1, \"a\": 2}");
        assert_eq!(
            messages[0]["tool_calls"][0]["function"]["arguments"],
            "{\"a\":2,\"b\":1}"
        );
    }

    #[test]
    fn official_codex_base_urls_only() {
        assert!(is_official_codex_base_url(CODEX_AUX_BASE_URL));
        assert!(is_official_codex_base_url(
            "https://chatgpt.com/backend-api/codex/"
        ));
        assert!(is_official_codex_base_url(
            "https://chatgpt.com/backend-api/codex/models"
        ));
        assert!(is_official_codex_base_url(
            "https://chatgpt.com:443/backend-api/codex"
        ));
        assert!(!is_official_codex_base_url(
            "http://chatgpt.com/backend-api/codex"
        ));
        assert!(!is_official_codex_base_url(
            "https://proxy.example/backend-api/codex"
        ));
        assert!(!is_official_codex_base_url(
            "https://chatgpt.com/other/codex"
        ));
        assert!(!is_official_codex_base_url("not a url"));
        assert!(replays_arguments_as_written(
            CODEX_RESPONSES_API_MODE,
            CODEX_AUX_BASE_URL
        ));
        assert!(!replays_arguments_as_written(
            "responses",
            CODEX_AUX_BASE_URL
        ));
        assert!(!replays_arguments_as_written(
            CODEX_RESPONSES_API_MODE,
            "https://api.openai.com/v1"
        ));
    }

    fn route_policy() -> CheckpointRoutePolicy {
        CheckpointRoutePolicy {
            enabled: true,
            context_length: 100_000,
            threshold: 20_000,
            abort_on_failure: false,
        }
    }

    fn route_facts() -> CheckpointRouteFacts {
        CheckpointRouteFacts {
            compression_enabled: true,
            api_mode: String::from(CODEX_RESPONSES_API_MODE),
            codex_app_server_auto: String::from("native"),
            native_requested: true,
            checkpoint_required: false,
            checkpoint_on_request: true,
        }
    }

    #[test]
    fn route_plan_prepares_only_where_hermes_asks_for_the_checkpoint() {
        let policy = route_policy();
        let facts = route_facts();

        let plan = resolve_checkpoint_route_plan(&policy, &facts);
        assert_eq!(plan.strategy, CheckpointStrategy::NativeApi);
        assert!(plan.prepared_enabled);

        let mut without_request = facts.clone();
        without_request.checkpoint_on_request = false;
        let plan = resolve_checkpoint_route_plan(&policy, &without_request);
        assert_eq!(plan.strategy, CheckpointStrategy::NativeApi);
        assert!(!plan.prepared_enabled);

        let mut required = facts.clone();
        required.checkpoint_required = true;
        let plan = resolve_checkpoint_route_plan(&policy, &required);
        assert_eq!(plan.strategy, CheckpointStrategy::Local);
        assert!(!plan.prepared_enabled);

        let mut local = facts.clone();
        local.native_requested = false;
        let plan = resolve_checkpoint_route_plan(&policy, &local);
        assert_eq!(plan.strategy, CheckpointStrategy::Local);
        assert!(plan.prepared_enabled);

        let mut disabled = facts.clone();
        disabled.compression_enabled = false;
        let plan = resolve_checkpoint_route_plan(&policy, &disabled);
        assert_eq!(plan.strategy, CheckpointStrategy::Disabled);
        assert!(!plan.prepared_enabled);

        let mut app_server = facts.clone();
        app_server.api_mode = String::from(CODEX_APP_SERVER_API_MODE);
        app_server.native_requested = false;
        app_server.codex_app_server_auto = String::from("hermes");
        let plan = resolve_checkpoint_route_plan(&policy, &app_server);
        assert_eq!(plan.strategy, CheckpointStrategy::Local);
        assert!(!plan.prepared_enabled);

        app_server.codex_app_server_auto = String::from("native");
        let plan = resolve_checkpoint_route_plan(&policy, &app_server);
        assert_eq!(plan.strategy, CheckpointStrategy::NativeCodex);
        assert!(!plan.prepared_enabled);

        let mut zero_threshold = route_policy();
        zero_threshold.threshold = 0;
        let plan = resolve_checkpoint_route_plan(&zero_threshold, &facts);
        assert_eq!(plan.strategy, CheckpointStrategy::NativeApi);
        assert!(!plan.prepared_enabled);

        let mut window_threshold = route_policy();
        window_threshold.threshold = 120_000;
        let plan = resolve_checkpoint_route_plan(&window_threshold, &facts);
        assert_eq!(plan.threshold_tokens, 100_000);
        assert!(!plan.prepared_enabled);
    }

    #[test]
    fn native_context_management_uses_the_midpoint_and_server_rule() {
        let host = CheckpointHost::default();
        let context = host
            .native_compaction_context_management()
            .expect("codex subscription asks for a server net");
        assert_eq!(context[0]["type"], "compaction");
        assert_eq!(context[0]["compact_threshold"], 60_000);

        let mut explicit = CheckpointHost::default();
        explicit.codex_responses_compact_threshold = Some(json!(50_000));
        let context = explicit
            .native_compaction_context_management()
            .expect("explicit threshold still sends the net");
        assert_eq!(context[0]["compact_threshold"], 11_808);

        let mut small = CheckpointHost::default();
        small.threshold_tokens = 5_000;
        small.codex_responses_compact_threshold = Some(json!(3_000));
        let context = small
            .native_compaction_context_management()
            .expect("small trigger keeps the explicit threshold");
        assert_eq!(context[0]["compact_threshold"], 3_000);

        let mut floor = CheckpointHost::default();
        floor.threshold_tokens = 1_000;
        floor.codex_responses_compact_threshold = Some(json!(500));
        let context = floor
            .native_compaction_context_management()
            .expect("floor applies");
        assert_eq!(context[0]["compact_threshold"], 1_024);

        let mut off = CheckpointHost::default();
        off.native_compaction_mode = NativeCompactionMode::Disabled;
        assert!(off.native_compaction_context_management().is_none());

        let mut required = CheckpointHost::default();
        required.checkpoint_required = true;
        assert!(required.native_compaction_context_management().is_none());

        let mut xai = CheckpointHost::default();
        xai.xai_responses = true;
        assert!(xai.native_compaction_context_management().is_none());

        let mut endpoint = CheckpointHost::default();
        endpoint.endpoint_allows_native_compaction = false;
        assert!(endpoint.native_compaction_context_management().is_none());

        let mut capability = CheckpointHost::default();
        capability.runtime_capabilities_native_compaction = false;
        assert!(capability.native_compaction_context_management().is_none());

        let mut proxy = CheckpointHost::default();
        proxy.base_url = String::from("https://proxy.example/v1");
        proxy.native_compaction_mode = NativeCompactionMode::Enabled;
        assert!(proxy.native_compaction_context_management().is_none());
    }

    #[test]
    fn compact_threshold_resolution_matches_the_server_rule() {
        assert_eq!(resolve_compact_threshold(None, None), 200_000);
        assert_eq!(resolve_compact_threshold(None, Some(20_000)), 11_808);
        assert_eq!(
            resolve_compact_threshold(Some(50_000), Some(20_000)),
            11_808
        );
        assert_eq!(resolve_compact_threshold(Some(3_000), Some(5_000)), 3_000);
        assert_eq!(resolve_compact_threshold(Some(500), Some(1_000)), 1_024);
        assert_eq!(resolve_compact_threshold(Some(3_000), None), 3_000);
    }

    #[test]
    fn checkpoint_ahead_refuses_requests_it_cannot_replay() {
        let host = CheckpointHost::default();
        let messages = vec![
            json!({"role": "user", "content": "ask"}),
            json!({"role": "assistant", "content": "reply"}),
        ];
        let sent = json!({
            "model": host.model.clone(),
            "input": [{"role": "user", "content": "ask"}],
        });
        let request = checkpoint_ahead(&host, &messages, Some(&(sent.clone(), 1)))
            .expect("the last request is replayable");
        assert_eq!(request.covered, 1);
        assert_eq!(request.kwargs["input"].as_array().map(Vec::len), Some(2));
        assert_eq!(
            request.kwargs["input"][1],
            json!({"type": "compaction_trigger"})
        );

        let mut nested = sent.clone();
        nested["extra_body"] = json!({"input": []});
        assert!(checkpoint_ahead(&host, &messages, Some(&(nested, 1))).is_none());

        let mut no_reasoning = sent.clone();
        no_reasoning["reasoning"] = json!({"effort": "disabled"});
        assert!(checkpoint_ahead(&host, &messages, Some(&(no_reasoning, 1))).is_none());

        assert!(checkpoint_ahead(&host, &messages, Some(&(sent.clone(), 0))).is_none());
        assert!(checkpoint_ahead(&host, &messages, Some(&(sent.clone(), 2))).is_none());
        assert!(checkpoint_ahead(&host, &messages, None).is_none());

        let open = vec![
            json!({"role": "user", "content": "ask"}),
            assistant_calls(&["x"]),
            json!({"role": "user", "content": "more"}),
            json!({"role": "assistant", "content": "final"}),
        ];
        assert!(checkpoint_ahead(&host, &open, Some(&(sent, 3))).is_none());
    }

    #[test]
    fn checkpoint_request_drops_unsupported_retention_at_the_codex_boundary() {
        let host = CheckpointHost::default();
        let messages = vec![
            json!({"role": "user", "content": "ask"}),
            json!({"role": "assistant", "content": "reply"}),
        ];
        let sent = json!({
            "model": host.model.clone(),
            "input": [{"role": "user", "content": "ask"}],
            "prompt_cache_retention": "24h",
            "extra_body": {"prompt_cache_retention": "24h", "other": true},
        });
        let request =
            checkpoint_ahead(&host, &messages, Some(&(sent, 1))).expect("request is replayable");
        assert!(request.kwargs.get("prompt_cache_retention").is_none());
        assert!(
            request.kwargs["extra_body"]
                .get("prompt_cache_retention")
                .is_none()
        );
        assert_eq!(request.kwargs["extra_body"]["other"], json!(true));
    }

    #[test]
    fn a_checkpoint_without_a_carrier_appends_a_notice_row() {
        let messages = vec![json!({"role": "user", "content": "ask"})];
        let compacted = build_compacted_messages(&messages, &[compaction_item(1)], None);
        assert_eq!(compacted.len(), 2);
        assert_eq!(compacted[1]["role"], "assistant");
        assert_eq!(
            compacted[1][CHECKPOINT_SIDECAR_KEY][0]["encrypted_content"],
            "sealed-1"
        );
    }

    #[test]
    fn the_chat_works_on_while_its_checkpoint_is_written_and_only_the_covered_rows_go() {
        let _scenario = scenario_guard();
        let server = Arc::new(FakeServer::new());
        server.gate_handle().clear();
        let host = CheckpointHost::default();
        let state = Arc::new(PreparedCompactionState::new());

        let mut conversation = conversation_rows(2);
        conversation.push(json!({"role": "user", "content": "start"}));
        let first = main_request(&host, &conversation);
        note_main_request(
            state.as_ref(),
            &host.api_mode,
            first.clone(),
            conversation.len(),
        );
        set_tokens(&host, 18_000);
        conversation.push(assistant_calls(&["a1", "a2"]));
        push_tool_results(&mut conversation, &["a1", "a2"]);
        let handle = maybe_prepare(
            &state,
            &host,
            transport(&server),
            &conversation,
            "tool-batch",
        )
        .expect("background checkpoint started");

        assert!(wait_until(|| server.asked_len() == 1));
        let asked = server.asked();
        let mut asked_body = asked[0].clone();
        {
            let asked_object = asked_body.as_object_mut().expect("request object");
            assert_eq!(asked_object.remove("stream"), Some(Value::Bool(true)));
            let asked_input = asked_object.remove("input").expect("input");
            let mut first_body = first.clone();
            let first_object = first_body.as_object_mut().expect("request object");
            assert!(first_object.remove("context_management").is_some());
            let mut expected_input = first_object
                .get("input")
                .and_then(Value::as_array)
                .cloned()
                .expect("input array");
            expected_input.push(json!({"type": "compaction_trigger"}));
            assert_eq!(asked_input, Value::Array(expected_input));
            first_object.remove("input");
            asked_object.remove("timeout");
            first_object.remove("timeout");
            assert_eq!(asked_body, first_body);
        }

        set_tokens(&host, 20_500);
        let second = main_request(&host, &conversation);
        note_main_request(state.as_ref(), &host.api_mode, second, conversation.len());
        conversation.push(assistant_calls(&["b1"]));
        push_tool_results(&mut conversation, &["b1"]);
        assert!(
            maybe_prepare(
                &state,
                &host,
                transport(&server),
                &conversation,
                "tool-batch"
            )
            .is_none(),
            "one checkpoint per approach"
        );

        set_tokens(&host, 20_900);
        let third = main_request(&host, &conversation);
        note_main_request(
            state.as_ref(),
            &host.api_mode,
            third.clone(),
            conversation.len(),
        );
        conversation.push(assistant_calls(&["c1"]));
        push_tool_results(&mut conversation, &["c1"]);
        let third_input = third
            .get("input")
            .and_then(Value::as_array)
            .expect("input array");
        assert!(
            !third_input
                .iter()
                .any(|item| { item.get("type").and_then(Value::as_str) == Some("compaction") })
        );

        server.gate_handle().set();
        handle.join().expect("checkpoint pass");

        let compacted = compress_context(
            state.as_ref(),
            &host,
            &conversation,
            CompactionTrigger::Automatic,
            server.as_ref(),
            None,
        )
        .expect("compaction")
        .expect("prepared checkpoint attached");
        assert_eq!(
            checkpoint_carriers(&compacted),
            expected_carrier(5, "sealed-1")
        );
        assert_eq!(contents(&compacted), contents(&conversation));

        let wire = codex_wire_items(&compacted);
        assert_eq!(wire[0]["encrypted_content"], "sealed-1");
        let called: Vec<String> = wire
            .iter()
            .filter(|item| item.get("type").and_then(Value::as_str) == Some("function_call"))
            .filter_map(|item| {
                item.get("call_id")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .collect();
        let answered: Vec<String> = wire
            .iter()
            .filter(|item| item.get("type").and_then(Value::as_str) == Some("function_call_output"))
            .filter_map(|item| {
                item.get("call_id")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .collect();
        assert_eq!(called, answered);
        assert_eq!(called.len(), 4);
        let wire_text = serde_json::to_string(&wire).expect("wire json");
        assert!(!wire_text.contains("reply 0"));
        assert!(wire_text.contains("ask 0"));

        {
            let mut compressor = lock(host.compressor.as_ref());
            compressor.last_prompt_tokens = 6_000;
            compressor.awaiting_real_usage_after_compression = false;
        }
        let compressor = lock(host.compressor.as_ref());
        assert_eq!(compressor.last_prompt_tokens, 6_000);
        assert!(!compressor.awaiting_real_usage_after_compression);
        assert_eq!(compressor.ineffective_compression_count, 0);
    }

    #[test]
    fn compaction_uses_the_ready_checkpoint() {
        let _scenario = scenario_guard();
        let server = Arc::new(FakeServer::new());
        let host = CheckpointHost::default();
        let state = Arc::new(PreparedCompactionState::new());
        let conversation = conversation_rows(6);
        near_trigger(&host, &state, &server, &conversation, 18_000)
            .expect("pass")
            .join()
            .expect("checkpoint pass");

        let mut later = conversation.clone();
        later.push(json!({"role": "user", "content": "newer ask"}));
        later.push(json!({"role": "assistant", "content": "newer reply"}));
        let compacted = compress_context(
            state.as_ref(),
            &host,
            &later,
            CompactionTrigger::Automatic,
            server.as_ref(),
            None,
        )
        .expect("compaction")
        .expect("checkpoint attached");
        assert_eq!(
            checkpoint_carriers(&compacted),
            expected_carrier(11, "sealed-1")
        );
        assert_eq!(server.asked_len(), 1);
        assert_eq!(contents(&compacted), contents(&later));
    }

    #[test]
    fn compaction_waits_for_the_running_checkpoint() {
        let _scenario = scenario_guard();
        let server = Arc::new(FakeServer::new());
        server.gate_handle().clear();
        let host = CheckpointHost::default();
        let state = Arc::new(PreparedCompactionState::new());
        let conversation = conversation_rows(6);
        let handle = near_trigger(&host, &state, &server, &conversation, 18_000).expect("pass");

        let gate = server.gate_handle();
        let opener = thread::spawn(move || {
            thread::sleep(Duration::from_millis(50));
            gate.set();
        });
        let mut later = conversation.clone();
        later.push(json!({"role": "user", "content": "newer ask"}));
        later.push(json!({"role": "assistant", "content": "newer reply"}));
        let compacted = compress_context(
            state.as_ref(),
            &host,
            &later,
            CompactionTrigger::Automatic,
            server.as_ref(),
            None,
        )
        .expect("compaction")
        .expect("checkpoint attached");
        opener.join().expect("gate opener");
        handle.join().expect("checkpoint pass");
        assert_eq!(
            checkpoint_carriers(&compacted),
            expected_carrier(11, "sealed-1")
        );
        assert_eq!(server.asked_len(), 1);
        assert_eq!(contents(&compacted), contents(&later));
    }

    #[derive(Debug, Clone, Copy)]
    enum Change {
        Edit,
        Undo,
        Model,
        Tools,
        Instructions,
    }

    fn apply_change(change: Change, host: &mut CheckpointHost, conversation: &mut Vec<Value>) {
        match change {
            Change::Edit => conversation[1]["content"] = json!("edited"),
            Change::Undo => {
                let keep = conversation.len().saturating_sub(4);
                conversation.truncate(keep);
            }
            Change::Model => host.model = String::from("next-model"),
            Change::Tools => {
                host.tools = vec![json!({"type": "function", "name": "other_tool"})];
            }
            Change::Instructions => host.instructions = String::from("other instructions"),
        }
    }

    #[test]
    fn a_checkpoint_that_no_longer_fits_is_asked_for_again_inline() {
        for change in [
            Change::Edit,
            Change::Undo,
            Change::Model,
            Change::Tools,
            Change::Instructions,
        ] {
            let _scenario = scenario_guard();
            let server = Arc::new(FakeServer::new());
            let mut host = CheckpointHost::default();
            let state = Arc::new(PreparedCompactionState::new());
            let mut conversation = conversation_rows(6);
            near_trigger(&host, &state, &server, &conversation, 18_000)
                .expect("pass")
                .join()
                .expect("checkpoint pass");
            apply_change(change, &mut host, &mut conversation);
            let compacted = compress_context(
                state.as_ref(),
                &host,
                &conversation,
                CompactionTrigger::Automatic,
                server.as_ref(),
                None,
            )
            .expect("compaction")
            .expect("inline checkpoint");
            let carrier = last_assistant_index(&conversation).expect("assistant row");
            assert_eq!(
                checkpoint_carriers(&compacted),
                expected_carrier(carrier, "sealed-2"),
                "{change:?}"
            );
            assert_eq!(server.asked_len(), 2, "{change:?}");
        }
    }

    #[test]
    fn overflow_recovery_drops_the_ready_checkpoint_for_a_summary() {
        let _scenario = scenario_guard();
        let server = Arc::new(FakeServer::new());
        let mut host = CheckpointHost::default();
        let state = Arc::new(PreparedCompactionState::new());
        let conversation = conversation_rows(30);
        near_trigger(&host, &state, &server, &conversation, 18_000)
            .expect("pass")
            .join()
            .expect("checkpoint pass");
        host.text_summary = Some(String::from("short summary"));
        let compacted = compress_context(
            state.as_ref(),
            &host,
            &conversation,
            CompactionTrigger::Overflow,
            server.as_ref(),
            None,
        )
        .expect("compaction")
        .expect("summary");
        assert!(compacted.len() < conversation.len());
        assert!(checkpoint_carriers(&compacted).is_empty());
        assert_eq!(server.asked_len(), 1);
    }

    #[test]
    fn one_request_per_approach_to_the_trigger() {
        let _scenario = scenario_guard();
        let server = Arc::new(FakeServer::new());
        server.set_fail(true);
        let host = CheckpointHost::default();
        let state = Arc::new(PreparedCompactionState::new());
        let conversation = conversation_rows(6);
        near_trigger(&host, &state, &server, &conversation, 18_000)
            .expect("pass")
            .join()
            .expect("failed pass still finishes");
        assert_eq!(server.asked_len(), 1);

        state.clear_retry_after();
        assert!(
            near_trigger(&host, &state, &server, &conversation, 18_000).is_none(),
            "one request per approach, even after a failure"
        );
        assert_eq!(server.asked_len(), 1);

        server.set_fail(false);
        assert!(
            near_trigger(&host, &state, &server, &conversation, 5_000).is_none(),
            "well below the band is not a new approach yet"
        );
        assert_eq!(server.asked_len(), 1);

        near_trigger(&host, &state, &server, &conversation, 18_000)
            .expect("next approach")
            .join()
            .expect("checkpoint pass");
        assert_eq!(server.asked_len(), 2);
    }

    #[test]
    fn a_prefix_with_an_open_tool_call_is_never_condensed() {
        let _scenario = scenario_guard();
        let server = Arc::new(FakeServer::new());
        let host = CheckpointHost::default();
        let state = Arc::new(PreparedCompactionState::new());
        let mut conversation = conversation_rows(6);
        conversation[9] = assistant_calls(&["x", "y"]);
        conversation[10] = json!({
            "role": "tool",
            "tool_call_id": "x",
            "content": "only one of two",
        });
        assert!(near_trigger(&host, &state, &server, &conversation, 18_000).is_none());
        assert_eq!(server.asked_len(), 0);
    }

    #[test]
    fn stop_closes_the_running_request_and_a_new_message_does_not() {
        let _scenario = scenario_guard();
        let server = Arc::new(FakeServer::new());
        server.gate_handle().clear();
        let host = CheckpointHost::default();
        let state = Arc::new(PreparedCompactionState::new());
        let conversation = conversation_rows(6);
        let handle = near_trigger(&host, &state, &server, &conversation, 18_000).expect("pass");
        assert!(wait_until(|| server.asked_len() > 0));

        handle_interrupt(state.as_ref(), Some("one more thing"), false, None);
        assert!(state.has_running_pass());

        handle_interrupt(state.as_ref(), None, true, None);
        handle.join().expect("cancelled pass");
        assert!(server.closed_count() > 0);
        let snapshot = state.snapshot();
        assert!(!snapshot.has_entry);
        assert!(!snapshot.has_pending);
    }

    #[test]
    fn a_bare_user_interrupt_also_stops_the_checkpoint() {
        let _scenario = scenario_guard();
        let server = Arc::new(FakeServer::new());
        server.gate_handle().clear();
        let host = CheckpointHost::default();
        let state = Arc::new(PreparedCompactionState::new());
        let conversation = conversation_rows(6);
        let handle = near_trigger(&host, &state, &server, &conversation, 18_000).expect("pass");
        assert!(wait_until(|| server.asked_len() > 0));
        handle_interrupt(state.as_ref(), None, false, None);
        handle.join().expect("cancelled pass");
        assert!(server.closed_count() > 0);
        let snapshot = state.snapshot();
        assert!(!snapshot.has_entry);
        assert!(!snapshot.has_pending);
    }

    #[test]
    fn a_closed_chat_leaves_its_checkpoint_to_the_next_agent() {
        let _scenario = scenario_guard();
        let server = Arc::new(FakeServer::new());
        let store = Arc::new(SessionStore::new());
        let host = CheckpointHost::default();
        let state = Arc::new(PreparedCompactionState::with_session_store(Arc::clone(
            &store,
        )));
        let conversation = conversation_rows(6);
        near_trigger(&host, &state, &server, &conversation, 18_000)
            .expect("pass")
            .join()
            .expect("checkpoint pass");

        note_main_request(state.as_ref(), &host.api_mode, json!({"input": []}), 1);
        release_for_agent(state.as_ref(), &host.session_id);
        let snapshot = state.snapshot();
        assert!(!snapshot.has_entry);
        assert!(!snapshot.has_pending);
        assert!(!snapshot.has_sent);

        let second = Arc::new(PreparedCompactionState::with_session_store(Arc::clone(
            &store,
        )));
        let compacted = try_native_manual_compaction(
            second.as_ref(),
            &host,
            &conversation,
            server.as_ref(),
            None,
        )
        .expect("compaction")
        .expect("restored checkpoint");
        assert_eq!(
            checkpoint_carriers(&compacted),
            expected_carrier(11, "sealed-1")
        );
        assert_eq!(server.asked_len(), 1);
    }

    #[test]
    fn no_checkpoint_is_prepared_where_the_settings_say_otherwise() {
        for case in [
            "default",
            "server-threshold",
            "checkpoint-required",
            "disabled",
            "native-off",
            "prepare-off",
        ] {
            let _scenario = scenario_guard();
            let server = Arc::new(FakeServer::new());
            let mut host = CheckpointHost::default();
            let expected = match case {
                "server-threshold" => {
                    host.codex_responses_compact_threshold = Some(json!(15_000));
                    false
                }
                "checkpoint-required" => {
                    host.checkpoint_required = true;
                    false
                }
                "disabled" => {
                    host.compression_enabled = false;
                    false
                }
                "native-off" => {
                    host.native_compaction_mode = NativeCompactionMode::Disabled;
                    false
                }
                "prepare-off" => {
                    host.prepare_ahead = false;
                    false
                }
                _ => true,
            };
            let state = Arc::new(PreparedCompactionState::new());
            let conversation = conversation_rows(6);
            if let Some(handle) = near_trigger(&host, &state, &server, &conversation, 18_000) {
                handle.join().expect("pass");
            }
            let expected_count = usize::from(u8::from(expected));
            assert_eq!(server.asked_len(), expected_count, "{case}");
        }
    }

    #[test]
    fn role_agnostic_retention_does_not_touch_user_budget() {
        // Retention walks newest-first: the summary is visited before the ask. A summary charged
        // to the ten-token user budget would eat that budget and drop the older ask.
        let summary_content = format!(
            "[CONTEXT COMPACTION - REFERENCE ONLY] retained summary\n{}",
            "x".repeat(2_000)
        );
        let items = vec![
            json!({"role": "user", "content": "short ask"}),
            json!({
                "role": "assistant",
                "content": summary_content.clone(),
                "_compressed_summary": true,
            }),
            json!({"type": "compaction", "encrypted_content": "blob_cp"}),
        ];

        let pruned = prune_pre_checkpoint_items(&items, 10, 10_000);

        assert_eq!(pruned.len(), 3);
        assert_eq!(pruned[0]["type"], "compaction");
        let contents: Vec<&str> = pruned[1..]
            .iter()
            .filter_map(|item| item.get("content").and_then(Value::as_str))
            .collect();
        assert_eq!(contents, vec!["short ask", summary_content.as_str()]);
    }
}
