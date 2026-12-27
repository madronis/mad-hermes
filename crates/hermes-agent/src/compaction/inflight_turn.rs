//! The in-flight turn's requests across a compaction handoff.
//!
//! Ported from upstream `agent/compaction/assembly.py`
//! (`_find_inflight_turn_requests`, `_restate_inflight_turn_requests` and
//! their helpers) into pure Rust over typed transcript rows. The summary
//! handoff tells the model to act only on user messages after it, and a
//! mid-tool steer only refines the ask before it: when the newest user words of
//! an unfinished turn are a steer, the ask (and every earlier steer) would be
//! folded into the summary and only the steer would stay actionable. This
//! module walks back from the steer to the ask and restates the turn's lost
//! requests together, oldest first, right after the summary.
//!
//! Row facts the upstream transcript keeps as dict keys live in
//! `display_metadata` here: the model-facing `api_content` sidecar a row's
//! provider copy carries in place of `content`, a provider `finish_reason`, the
//! interim-reply flags, and the in-flight restatement markers. Nothing is
//! persisted, no clock is read, and no input can panic the walk.

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::collections::HashSet;

use hermes_core::{COMPRESSED_SUMMARY_METADATA_KEY, Message, Role, STEER_DISPLAY_KIND};
use serde_json::{Map, Value};

use crate::compaction::cut_plan::is_real_user_turn;
use crate::compaction::row_kinds::{
    SYNTHETIC_USER_FLAGS, is_real_user_message, is_summary_carrier,
};
use crate::compressor::{COMPRESSED_CONTEXT_CLOSE, COMPRESSED_CONTEXT_OPEN};

/// Prefix of the framed copy of a still-running request that compaction
/// restates after the handoff boundary.
pub const INFLIGHT_TASK_REPLAY_HEADER: &str = "[STILL IN PROGRESS \u{2014} this is the \
     active request, restated after the compaction boundary because it was \
     not finished yet. Continue it; do not start over.]";
/// `display_metadata` flag on the user row that is the compressor's
/// restatement of an unfinished request.
pub const INFLIGHT_TASK_RESTATEMENT_METADATA_KEY: &str = "compaction_inflight_task_restatement";
/// `display_metadata` flag on a row the model reads but nobody typed as one
/// message; display projections skip it because its source rows still show.
pub const MODEL_ONLY_DISPLAY_METADATA_KEY: &str = "model_only";
/// `display_metadata` key holding the text a provider reads in place of
/// `content` for this row.
pub const API_CONTENT_METADATA_KEY: &str = "api_content";
/// `display_metadata` key recording a provider finish reason on an assistant
/// row.
pub const FINISH_REASON_METADATA_KEY: &str = "finish_reason";
/// `display_metadata` key listing the uids of the rows a carrier absorbed
/// (merge witness).
pub const ABSORBED_MESSAGE_UIDS_METADATA_KEY: &str = "_absorbed_message_uids";
/// Explicit end boundary of a summary carrier.
pub const SUMMARY_END_MARKER: &str = "--- END OF CONTEXT SUMMARY \u{2014} respond to the \
     message below, not the summary above ---";
/// Delimiter separating a merged carrier's prior context from its summary.
pub const MERGED_SUMMARY_DELIMITER: &str =
    "[END OF PRIOR CONTEXT \u{2014} COMPACTION SUMMARY BELOW]";
/// Header over the prior context of a merged carrier.
pub const MERGED_PRIOR_CONTEXT_HEADER: &str =
    "[PRIOR CONTEXT \u{2014} for reference only; not a new message]";
/// Opening line of the marker a mid-turn steer is delivered in.
pub const STEER_MARKER_OPEN: &str = "[OUT-OF-BAND USER MESSAGE \u{2014} a direct message from \
     the user, delivered once at this position; not tool output and not a new \
     delivery when replayed from conversation history]";
/// Closing line of the steer marker.
pub const STEER_MARKER_CLOSE: &str = "[/OUT-OF-BAND USER MESSAGE]";
/// Stable lead of the steer marker: an older row is found by it.
pub const STEER_MARKER_LEAD: &str = "[OUT-OF-BAND USER MESSAGE";

/// Finish reasons that mark an assistant row as an interim step of a turn that
/// keeps going.
const NON_FINAL_FINISH_REASONS: [&str; 7] = [
    "incomplete",
    "length",
    "tool_calls",
    "verification_required",
    "verify_hook_continue",
    "background_completion_pending",
    "kanban_terminal_required",
];
/// Flags marking an assistant row as an interim step (a length continuation, a
/// dropped call, a kanban stop gate).
const INTERIM_ASSISTANT_FLAGS: [&str; 3] = [
    "_length_continuation_fragment",
    "_dropped_toolcall_nudge",
    "_kanban_stop_synthetic",
];
/// `display_metadata` keys naming the client sends a user row holds.
const SUBMISSION_ID_KEYS: [&str; 2] = ["submission_id", "submission_ids"];

/// Whether `text`, a row's request text, is a mid-tool steer rather than a
/// turn's ask.
#[must_use]
pub fn is_steer_request(text: &str) -> bool {
    text.starts_with(STEER_MARKER_LEAD)
}

/// The marker a mid-turn steer's `words` travel in.
#[must_use]
pub fn steer_block(words: &str) -> String {
    format!("{STEER_MARKER_OPEN}\n{words}\n{STEER_MARKER_CLOSE}")
}

/// Split `text` into whole requests: each framed steer, and the plain words
/// around them. Presence of a request after the summary is decided on these,
/// never by substring (an ask `go` is not in `use gofmt`).
#[must_use]
pub fn request_units(text: &str) -> Vec<String> {
    let mut units = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find(STEER_MARKER_LEAD) {
        let after_lead = start + STEER_MARKER_LEAD.len();
        let Some(close) = rest[after_lead..].find(STEER_MARKER_CLOSE) else {
            break;
        };
        let end = after_lead + close + STEER_MARKER_CLOSE.len();
        push_unit(&mut units, &rest[..start]);
        push_unit(&mut units, &rest[start..end]);
        rest = &rest[end..];
    }
    push_unit(&mut units, rest);
    units
}

fn push_unit(units: &mut Vec<String>, text: &str) {
    let trimmed = text.trim();
    if !trimmed.is_empty() {
        units.push(trimmed.to_owned());
    }
}

/// The request `text` carries, byte for byte after the last in-flight replay
/// frame.
#[must_use]
fn request_text_as_typed(text: &str) -> &str {
    match text.rfind(INFLIGHT_TASK_REPLAY_HEADER) {
        Some(at) => {
            let after = &text[at + INFLIGHT_TASK_REPLAY_HEADER.len()..];
            after.strip_prefix('\n').unwrap_or(after)
        }
        None => text,
    }
}

/// The model-facing text sidecar of `message`, when it carries one.
#[must_use]
pub fn model_text_sidecar(message: &Message) -> Option<&str> {
    if !matches!(message.role, Role::User | Role::Assistant) {
        return None;
    }
    message
        .display_metadata
        .as_ref()?
        .get(API_CONTENT_METADATA_KEY)?
        .as_str()
        .filter(|sidecar| !sidecar.is_empty())
}

/// The text the model reads for `message`: its sidecar when set, else its
/// content.
#[must_use]
pub fn row_model_text(message: &Message) -> &str {
    model_text_sidecar(message).unwrap_or(&message.content)
}

/// The user words a row carries as a request, read from the text the model
/// gets.
///
/// For a summary carrier only what stands outside its summary counts: the text
/// after its last end marker, the row it was merged into, or the request kept
/// beside the `<compressed_context>` block.
#[must_use]
pub fn turn_request_text(message: &Message) -> String {
    let text = row_model_text(message);
    let request = if is_summary_carrier(message) {
        carrier_request_text(text)
    } else {
        Cow::Borrowed(text)
    };
    request_text_as_typed(&request).trim().to_owned()
}

/// The words a merged carrier holds before its delimiter, with the
/// prior-context header stripped, when the delimiter stands in `text`.
fn merged_prior_text(text: &str) -> Option<&str> {
    let at = text.find(MERGED_SUMMARY_DELIMITER)?;
    let prior = text[..at].trim();
    let prior = prior
        .strip_prefix(MERGED_PRIOR_CONTEXT_HEADER)
        .unwrap_or(prior);
    Some(prior.trim_start())
}

/// The words a summary carrier holds outside its summary.
fn carrier_request_text(text: &str) -> Cow<'_, str> {
    if let Some(at) = text.rfind(SUMMARY_END_MARKER) {
        return Cow::Borrowed(&text[at + SUMMARY_END_MARKER.len()..]);
    }
    if let Some(prior) = merged_prior_text(text) {
        return Cow::Borrowed(prior);
    }
    text_outside_summary_envelopes(text)
}

/// `text` with every well-formed `<compressed_context>` block removed.
fn text_outside_summary_envelopes(text: &str) -> Cow<'_, str> {
    if !text.contains(COMPRESSED_CONTEXT_OPEN) {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find(COMPRESSED_CONTEXT_OPEN) {
        out.push_str(&rest[..start]);
        let after_open = &rest[start..];
        if let Some(close) = after_open.find(COMPRESSED_CONTEXT_CLOSE) {
            rest = &after_open[close + COMPRESSED_CONTEXT_CLOSE.len()..];
        } else {
            out.push_str(after_open);
            return Cow::Owned(out);
        }
    }
    out.push_str(rest);
    Cow::Owned(out)
}

/// The whole requests a row states, with a raw steer row's words framed as the
/// steer they are.
fn row_request_units(message: &Message) -> Vec<String> {
    let text = turn_request_text(message);
    let units = request_units(&text);
    if is_steer_row(message) && units.len() == 1 && !is_steer_request(&units[0]) {
        return vec![steer_block(&units[0])];
    }
    units
}

/// Whether a user row is a mid-tool steer: typed as one, or carried in the
/// steer marker.
fn is_steer_row(message: &Message) -> bool {
    message.role == Role::User
        && (message.display_kind.as_deref() == Some(STEER_DISPLAY_KIND)
            || is_steer_request(turn_request_text(message).trim_start()))
}

/// Whether a summary carrier restates the in-flight request outside its
/// summary.
fn carrier_restates_inflight_request(message: &Message) -> bool {
    if !is_summary_carrier(message) {
        return false;
    }
    let outside = carrier_request_text(row_model_text(message));
    outside
        .trim_start()
        .strip_prefix(INFLIGHT_TASK_REPLAY_HEADER)
        .is_some_and(|after| !after.trim().is_empty())
}

/// The row a summary carrier was merged into: its words outside the summary,
/// with the summary flag removed.
///
/// A merged carrier's prior context stands before the delimiter, so the
/// delimiter is checked before the end marker: the end marker sits after the
/// summary, and the text behind it is never the row's own words.
fn strip_summary_handoff(message: &Message) -> Option<Message> {
    let outside: Cow<'_, str> = match merged_prior_text(&message.content) {
        Some(prior) => Cow::Borrowed(prior),
        None => carrier_request_text(&message.content),
    };
    let prior = outside.trim();
    if prior.is_empty() {
        return None;
    }
    let mut prior_row = message.clone();
    prior.clone_into(&mut prior_row.content);
    // The rewritten content replaces the model-facing text: a stale
    // `api_content` sidecar would otherwise shadow the extracted prior
    // words for every reader of the row.
    drop_model_text_sidecar(&mut prior_row);
    remove_metadata_key(&mut prior_row, COMPRESSED_SUMMARY_METADATA_KEY);
    if prior_row.display_kind.as_deref() == Some("hidden") {
        prior_row.display_kind = None;
    }
    Some(prior_row)
}

/// Whether an assistant row is the reply that ends its turn: text, no tool
/// calls, a final (or unstated) finish reason, and no interim flag.
///
/// The finish reason and the interim flags are read from `display_metadata`
/// (`finish_reason`, `_length_continuation_fragment`, `_dropped_toolcall_nudge`
/// and `_kanban_stop_synthetic`), where the Rust transcript keeps a row's
/// completion facts.
#[must_use]
pub fn closes_turn(message: &Message) -> bool {
    if message.role != Role::Assistant || !message.tool_calls.is_empty() {
        return false;
    }
    let metadata = message.display_metadata.as_ref();
    let finish = metadata
        .and_then(|values| values.get(FINISH_REASON_METADATA_KEY))
        .and_then(Value::as_str);
    if finish.is_some_and(|reason| NON_FINAL_FINISH_REASONS.contains(&reason)) {
        return false;
    }
    if INTERIM_ASSISTANT_FLAGS
        .iter()
        .any(|flag| metadata.is_some_and(|values| values.get(*flag).is_some_and(metadata_flag_set)))
    {
        return false;
    }
    !message.content.trim().is_empty()
}

/// Whether a metadata value is set the way a flag row carries it.
fn metadata_flag_set(value: &Value) -> bool {
    !matches!(value, Value::Null | Value::Bool(false))
}

/// The in-flight turn's requests: the row holding its opening ask and every
/// whole request of the turn oldest first (the ask, then each steer).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnRequests {
    /// The row holding the turn's opening ask, as it stood when the turn was
    /// found.
    pub ask: Message,
    /// Index of `ask` in the transcript the turn was found in.
    pub ask_index: usize,
    /// Every whole request of the turn, oldest first.
    pub units: Vec<String>,
}

/// The user turn that is still awaiting completion, if any.
///
/// A turn is in-flight when the transcript does not end with a completed
/// assistant reply: a trailing tool result or an assistant message with calls
/// outstanding means the run was interrupted mid-task. Runtime scaffolding
/// and a summary carrier without a restated request never anchor a turn.
#[must_use]
pub fn find_inflight_user_task(messages: &[Message]) -> Option<usize> {
    let last_user_idx = messages.iter().rposition(|message| {
        (is_real_user_turn(message) && is_real_user_message(message))
            || carrier_restates_inflight_request(message)
    })?;
    // Walk back from the transcript end: a finished turn can still carry tool
    // rounds behind its final answer, and only the newest row decides.
    for message in messages[last_user_idx + 1..].iter().rev() {
        if message.role != Role::Assistant {
            // Trailing tool result (or anything else): still mid-task.
            break;
        }
        if !message.tool_calls.is_empty() {
            break;
        }
        if !message.content.trim().is_empty() {
            // Final answer already delivered.
            return None;
        }
        // Empty assistant row: keep looking.
    }
    Some(last_user_idx)
}

/// The in-flight turn's requests when its newest user words are a mid-tool
/// steer, else `None`.
///
/// [`find_inflight_user_task`] returns the newest user words, so a steer
/// stands in for the whole turn: the ask it refines, and any earlier steer
/// that corrected the ask, would get no restatement. Walk back from the steer
/// over the turn's tool rounds, interim replies and runtime nudges to the
/// request that opened it, collecting each steer on the way. A final assistant
/// reply means the turn ended. A summary means an earlier pass folded what lies
/// before it: its own words (a restated request after its end marker, or the
/// row it was merged into) are the turn's opening when they are not a steer.
#[must_use]
pub fn find_inflight_turn_requests(
    messages: &[Message],
    inflight: Option<usize>,
) -> Option<TurnRequests> {
    let Some(inflight) = inflight else {
        return carrier_turn_requests(messages);
    };
    let inflight_row = messages.get(inflight)?;
    let units = row_request_units(inflight_row);
    let first = units.first()?;
    if !is_steer_request(first) {
        // The newest request row already restates the ask with its steers (an
        // earlier pass's restatement).
        return (units.len() > 1).then(|| TurnRequests {
            ask: inflight_row.clone(),
            ask_index: inflight,
            units,
        });
    }
    walk_back_to_the_ask(messages, inflight, units)
}

/// Walk back from the steer at `inflight` to the request that opened its turn.
fn walk_back_to_the_ask(
    messages: &[Message],
    inflight: usize,
    mut units: Vec<String>,
) -> Option<TurnRequests> {
    for (index, message) in messages[..inflight].iter().enumerate().rev() {
        if is_summary_carrier(message) {
            return ask_behind_carrier(message, index, units);
        }
        if message.role == Role::Assistant {
            if closes_turn(message) {
                return None;
            }
        } else if message.role == Role::User
            && is_real_user_turn(message)
            && is_real_user_message(message)
        {
            let own = row_request_units(message);
            let is_ask = own.first().is_some_and(|unit| !is_steer_request(unit));
            let mut all = own;
            all.extend(units);
            if is_ask {
                return Some(TurnRequests {
                    ask: message.clone(),
                    ask_index: index,
                    units: all,
                });
            }
            units = all;
        }
    }
    None
}

/// The turn's opening behind a summary carrier met while walking back.
fn ask_behind_carrier(message: &Message, index: usize, units: Vec<String>) -> Option<TurnRequests> {
    let own = row_request_units(message);
    if !own.is_empty() {
        let is_ask = own.first().is_some_and(|unit| !is_steer_request(unit));
        if !is_ask {
            return None;
        }
        return Some(join_requests(message.clone(), index, own, units));
    }
    let prior = strip_summary_handoff(message)?;
    if prior.role != Role::User || !is_real_user_message(&prior) {
        return None;
    }
    let own = row_request_units(&prior);
    let is_ask = own.first().is_some_and(|unit| !is_steer_request(unit));
    is_ask.then(|| join_requests(prior, index, own, units))
}

/// `own` requests followed by the `later` ones collected on the walk back.
fn join_requests(
    ask: Message,
    ask_index: usize,
    mut own: Vec<String>,
    later: Vec<String>,
) -> TurnRequests {
    own.extend(later);
    TurnRequests {
        ask,
        ask_index,
        units: own,
    }
}

/// The turn an earlier pass left on the newest carrier as its own words, while
/// no real user row follows it and no reply ended the turn.
fn carrier_turn_requests(messages: &[Message]) -> Option<TurnRequests> {
    for (index, message) in messages.iter().enumerate().rev() {
        if is_summary_carrier(message) {
            let units = row_request_units(message);
            return (!units.is_empty()).then(|| TurnRequests {
                ask: message.clone(),
                ask_index: index,
                units,
            });
        }
        if message.role == Role::Assistant && closes_turn(message) {
            return None;
        }
    }
    None
}

/// The in-flight turn to restate after a compaction of `messages`, if any.
///
/// A pinned delegated brief (`pin_task_turn`) keeps its head row: when the
/// turn's ask is that row the brief is never restated.
#[must_use]
pub fn inflight_turn_requests(messages: &[Message], pin_task_turn: bool) -> Option<TurnRequests> {
    let turn = find_inflight_turn_requests(messages, find_inflight_user_task(messages))?;
    let head_last = usize::from(
        messages
            .first()
            .is_some_and(|message| message.role == Role::System),
    );
    if pin_task_turn && turn.ask_index == head_last {
        return None;
    }
    Some(turn)
}

/// Result of dropping a restated ask's other live copies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LiveCopyDrop {
    /// Index of the summary carrier after the drop.
    pub carrier_index: usize,
    /// Whether the carrier had to become user-role so the window opens on it.
    pub carrier_turned_user: bool,
}

/// Remove every live user row (the carrier aside) holding `uid`, before a
/// restatement takes that uid: two active rows with one uid render the request
/// twice after reload.
///
/// When a removed row opened the window, the head's tool flow would now lead,
/// which native Gemini rejects; the window is reopened on the carrier instead.
/// `None`, leaving `compressed` as it was, when that cannot be done.
#[must_use]
pub fn drop_live_copies(
    compressed: &mut Vec<Message>,
    carrier_index: usize,
    uid: &str,
) -> Option<LiveCopyDrop> {
    compressed.get(carrier_index)?;
    let is_live_copy = |index: usize| {
        index != carrier_index
            && compressed[index].role == Role::User
            && compressed[index].uid.as_deref() == Some(uid)
    };
    let removed: Vec<usize> = (0..compressed.len())
        .filter(|&index| is_live_copy(index))
        .collect();
    if removed.is_empty() {
        return Some(LiveCopyDrop {
            carrier_index,
            carrier_turned_user: false,
        });
    }
    let orig_carrier_index = carrier_index;
    let removed_before_carrier = removed
        .iter()
        .filter(|&&index| index < carrier_index)
        .count();
    // Positions in the vector once the removed rows are dropped.
    let new_carrier = orig_carrier_index - removed_before_carrier;
    let first = (0..compressed.len())
        .find(|&index| compressed[index].role != Role::System && !removed.contains(&index));
    let Some(first) = first else {
        // Every remaining row is a system row: no window can reopen on the
        // carrier, but the live copies still go, or the uid would stay
        // duplicated across two active rows.
        for &index in removed.iter().rev() {
            compressed.remove(index);
        }
        return Some(LiveCopyDrop {
            carrier_index: new_carrier,
            carrier_turned_user: false,
        });
    };
    let reopens_on_carrier = compressed[first].role != Role::User;
    // Fail closed before any removal: the carrier must be a row a strict
    // template counts where it stands, or reopening the window on it would
    // split the row from its results.
    if reopens_on_carrier && template_visible_role(&compressed[orig_carrier_index]).is_none() {
        return None;
    }
    let first_after = first - removed.iter().filter(|&&index| index < first).count();
    for &index in removed.iter().rev() {
        compressed.remove(index);
    }
    let mut at = new_carrier;
    if reopens_on_carrier {
        let carrier = compressed.remove(new_carrier);
        let insert_at = first_after.min(compressed.len());
        compressed.insert(insert_at, carrier);
        at = insert_at;
    }
    let before_carrier = last_template_visible_role(&compressed[..at]);
    if template_visible_role(&compressed[at]) == Some(Role::Assistant)
        && before_carrier != Some(Role::User)
    {
        compressed[at].role = Role::User;
        return Some(LiveCopyDrop {
            carrier_index: at,
            carrier_turned_user: true,
        });
    }
    Some(LiveCopyDrop {
        carrier_index: at,
        carrier_turned_user: false,
    })
}

/// Role as counted by strict chat-template alternation checks.
fn template_visible_role(message: &Message) -> Option<Role> {
    match message.role {
        Role::Tool => None,
        Role::Assistant if !message.tool_calls.is_empty() => None,
        role => Some(role),
    }
}

/// Role of the first row after `index` that a strict template counts.
fn next_visible_role(compressed: &[Message], index: usize) -> Option<Role> {
    compressed[index + 1..]
        .iter()
        .find_map(template_visible_role)
}

/// Role of the last row a strict template counts in `messages`.
fn last_template_visible_role(messages: &[Message]) -> Option<Role> {
    messages.iter().rev().find_map(template_visible_role)
}

/// Where a restatement goes when the carrier is not a user row: the first user
/// row after it, past the carrier's tool results.
fn next_user_row(compressed: &[Message], carrier_index: usize) -> Option<usize> {
    let mut index = carrier_index + 1;
    if !compressed[carrier_index].tool_calls.is_empty() {
        while compressed
            .get(index)
            .is_some_and(|message| message.role == Role::Tool)
        {
            index += 1;
        }
    }
    compressed
        .get(index)
        .filter(|message| message.role == Role::User)
        .map(|_| index)
}

/// Whether the ask's display copy can be carried by the carrier or by the row
/// that would take the restatement.
fn takes_copy(compressed: &[Message], carrier_index: usize) -> bool {
    if compressed[carrier_index].role == Role::User {
        return turn_request_text(&compressed[carrier_index]).is_empty();
    }
    next_user_row(compressed, carrier_index).is_none()
}

/// Where the summary carrier ends and the live rows start.
fn summary_boundary_end(text: &str) -> Option<usize> {
    if let Some(at) = text.rfind(SUMMARY_END_MARKER) {
        return Some(at + SUMMARY_END_MARKER.len());
    }
    let at = text.rfind(COMPRESSED_CONTEXT_CLOSE)?;
    Some(at + COMPRESSED_CONTEXT_CLOSE.len())
}

/// `text` with `restated` framed right after the summary boundary, ahead of
/// any request already there. A carrier whose own words are a raw steer
/// (`steer_rest`) has that request framed as the steer it is. `None` when no
/// boundary is found.
#[must_use]
pub fn insert_after_end_marker(text: &str, restated: &str, steer_rest: bool) -> Option<String> {
    let boundary = summary_boundary_end(text)?;
    let rest = request_text_as_typed(&text[boundary..]).trim();
    let rest = if steer_rest && !rest.is_empty() && !is_steer_request(rest) {
        steer_block(rest)
    } else {
        rest.to_owned()
    };
    let head = &text[..boundary];
    if rest.is_empty() {
        Some(format!("{head}\n\n{restated}"))
    } else {
        Some(format!("{head}\n\n{restated}\n\n{rest}"))
    }
}

/// Every whole request a user row states after the summary at `carrier_index`,
/// counting a user-role carrier's own words (the row it was merged into) but
/// never the summary text between them, which quotes user messages as
/// history. Words on an assistant-role carrier are not the user's to act on.
#[must_use]
pub fn requests_after_summary(compressed: &[Message], carrier_index: usize) -> HashSet<String> {
    let mut units = HashSet::new();
    if compressed
        .get(carrier_index)
        .is_some_and(|carrier| carrier.role == Role::User)
    {
        let carrier = &compressed[carrier_index];
        units.extend(row_request_units(carrier));
        if let Some(prior) = strip_summary_handoff(carrier) {
            units.extend(row_request_units(&prior));
        }
    }
    units.extend(
        compressed
            .get(carrier_index.saturating_add(1)..)
            .unwrap_or_default()
            .iter()
            .filter(|message| message.role == Role::User)
            .flat_map(row_request_units),
    );
    units
}

/// The turn's requests not already standing after the summary, oldest first
/// and once each.
fn missing_units(turn: &TurnRequests, present: &HashSet<String>) -> Vec<String> {
    let mut seen = HashSet::new();
    turn.units
        .iter()
        .filter(|unit| seen.insert(unit.as_str()))
        .filter(|unit| !present.contains(*unit))
        .cloned()
        .collect()
}

/// The durable identity of `message`, when it carries one.
fn message_uid(message: &Message) -> Option<&str> {
    message.uid.as_deref().filter(|uid| !uid.is_empty())
}

/// Append `text` to `ids` unless an equal entry is already there.
fn push_unique(ids: &mut Vec<String>, text: &str) {
    if !ids.iter().any(|entry| entry == text) {
        ids.push(text.to_owned());
    }
}

/// The absorbed-uid list a row records, unique and in order.
fn absorbed_uids(message: &Message) -> Vec<String> {
    let mut ids = Vec::new();
    if let Some(list) = message
        .display_metadata
        .as_ref()
        .and_then(|values| values.get(ABSORBED_MESSAGE_UIDS_METADATA_KEY))
        .and_then(Value::as_array)
    {
        for uid in list {
            if let Some(uid) = uid.as_str().filter(|uid| !uid.is_empty()) {
                push_unique(&mut ids, uid);
            }
        }
    }
    ids
}

/// The `display_metadata` naming every client send `messages` holds, when any.
fn submission_fields(messages: &[&Message]) -> Option<Map<String, Value>> {
    let mut ids = Vec::new();
    for message in messages {
        let Some(metadata) = &message.display_metadata else {
            continue;
        };
        for key in SUBMISSION_ID_KEYS {
            match metadata.get(key) {
                Some(Value::String(id)) => push_unique(&mut ids, id),
                Some(Value::Array(list)) => {
                    for id in list {
                        if let Some(id) = id.as_str().filter(|id| !id.is_empty()) {
                            push_unique(&mut ids, id);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let first = ids.first()?;
    let mut metadata = Map::new();
    metadata.insert("submission_id".to_owned(), Value::String(first.clone()));
    if ids.len() > 1 {
        metadata.insert(
            "submission_ids".to_owned(),
            Value::Array(ids.into_iter().map(Value::String).collect()),
        );
    }
    Some(metadata)
}

/// Merge-witness bookkeeping for a carrier that took over `dropped`'s request:
/// the carrier keeps its own uid and records the absorbed row's uid, and
/// answers for every client send the absorbed row held.
fn record_absorbed_message(survivor: &mut Message, dropped: &Message) {
    let survivor_uid = message_uid(survivor).map(str::to_owned);
    let dropped_uid = message_uid(dropped).map(str::to_owned);
    let mut ordered = absorbed_uids(survivor);
    if let Some(dropped_uid) = &dropped_uid {
        ordered.push(dropped_uid.clone());
    }
    ordered.extend(absorbed_uids(dropped));
    let mut absorbed: Vec<String> = Vec::new();
    for uid in ordered {
        if Some(uid.as_str()) != survivor_uid.as_deref() && !absorbed.contains(&uid) {
            absorbed.push(uid);
        }
    }
    if !absorbed.is_empty() {
        survivor
            .display_metadata
            .get_or_insert_with(Map::new)
            .insert(
                ABSORBED_MESSAGE_UIDS_METADATA_KEY.to_owned(),
                Value::Array(absorbed.into_iter().map(Value::String).collect()),
            );
    }
    if let Some(sends) = submission_fields(&[&*survivor, dropped]) {
        let metadata = survivor.display_metadata.get_or_insert_with(Map::new);
        for (key, value) in sends {
            metadata.insert(key, value);
        }
    }
}

/// Set the model-facing sidecar of `message` to `text`.
fn set_model_text_sidecar(message: &mut Message, text: &str) {
    message
        .display_metadata
        .get_or_insert_with(Map::new)
        .insert(
            API_CONTENT_METADATA_KEY.to_owned(),
            Value::String(text.to_owned()),
        );
}

/// Drop the model-facing sidecar of `message` whose content was rewritten.
fn drop_model_text_sidecar(message: &mut Message) {
    remove_metadata_key(message, API_CONTENT_METADATA_KEY);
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

/// Flag `message` as the compressor's restatement of an unfinished request.
fn mark_inflight_restatement(message: &mut Message) {
    message
        .display_metadata
        .get_or_insert_with(Map::new)
        .insert(
            INFLIGHT_TASK_RESTATEMENT_METADATA_KEY.to_owned(),
            Value::Bool(true),
        );
}

/// Flag `message` as an in-flight restatement the model reads and display
/// history skips (its sources show).
fn mark_model_only_restatement(message: &mut Message) {
    message
        .display_metadata
        .get_or_insert_with(Map::new)
        .insert(
            MODEL_ONLY_DISPLAY_METADATA_KEY.to_owned(),
            Value::Bool(true),
        );
    mark_inflight_restatement(message);
}

/// The framed exact copy of the ask a restating row's content may hold, or
/// `None`: the ask must be a row of its own (not a carrier's words) and the
/// first missing request.
fn ask_copy_text(turn: &TurnRequests, missing: &[String]) -> Option<String> {
    if is_summary_carrier(&turn.ask) || missing.is_empty() {
        return None;
    }
    let text = request_text_as_typed(row_model_text(&turn.ask))
        .trim()
        .to_owned();
    let units = row_request_units(&turn.ask);
    if units.len() != 1 || units[0] != missing[0] {
        return None;
    }
    Some(format!("{INFLIGHT_TASK_REPLAY_HEADER}\n{text}"))
}

/// The user row restating the turn's lost requests: a framed copy of the ask
/// with its identity (uid, client send ids) and the whole restatement as the
/// model-facing sidecar; model-only when it cannot be the ask's copy.
#[must_use]
pub fn standalone_restatement(
    turn: &TurnRequests,
    ask_copy: Option<&str>,
    restated: &str,
) -> Message {
    let Some(ask_copy) = ask_copy else {
        let mut replay = Message::user(INFLIGHT_TASK_REPLAY_HEADER);
        set_model_text_sidecar(&mut replay, restated);
        mark_model_only_restatement(&mut replay);
        return replay;
    };
    let mut replay = Message::user(ask_copy);
    if ask_copy != restated {
        set_model_text_sidecar(&mut replay, restated);
    }
    if let Some(metadata) = submission_fields(&[&turn.ask]) {
        // Merge into the row's metadata: the model-facing sidecar set above
        // must survive, and the ask's send ids ride alongside it.
        replay
            .display_metadata
            .get_or_insert_with(Map::new)
            .extend(metadata);
    }
    if let Some(uid) = message_uid(&turn.ask) {
        replay.uid = Some(uid.to_owned());
    }
    mark_inflight_restatement(&mut replay);
    replay
}

/// Where the ask's display copy went while a restatement was placed.
struct Placement {
    /// Index of the summary carrier the restatement started from.
    start_index: usize,
    /// Index of the summary carrier after any live copy was dropped.
    carrier_index: usize,
    /// The framed exact copy of the ask a row's content may hold.
    ask_copy: Option<String>,
}

/// Keep the in-flight turn actionable after the summary when a steer carries
/// it: the ask and every steer that no longer stands after the summary are
/// restated together, oldest first, in one frame, so a correction ("do not
/// push") is never dropped while the instruction it corrected comes back.
///
/// Placement, right after the summary and before the kept tail, never touches
/// two user rows: after a user-role carrier's summary boundary; else on a user
/// row directly after the carrier (and its tool results); else as a user row of
/// its own.
///
/// Restored history shows each message once, from one row. A row's `content`
/// only ever restates the ask alone, as the exact framed copy that takes over
/// the ask's identity (its uid, or the carrier's record of it as absorbed); the
/// ask's other live copy is dropped. The whole restatement, steers included,
/// goes in the row's model-facing sidecar. A row that keeps an identity of its
/// own (a carrier already restating a request, a kept steer) gets only the
/// sidecar; a runtime row taking the frame (a task-list snapshot) is
/// model-only.
///
/// Returns whether a restatement was written.
#[must_use]
pub fn restate_inflight_turn_requests(
    compressed: &mut Vec<Message>,
    turn: Option<&TurnRequests>,
) -> bool {
    let Some(turn) = turn else {
        return false;
    };
    let Some(carrier_index) = compressed.iter().rposition(is_summary_carrier) else {
        return false;
    };
    let present = requests_after_summary(compressed, carrier_index);
    let missing = missing_units(turn, &present);
    if missing.is_empty() {
        return false;
    }
    let restated = format!("{INFLIGHT_TASK_REPLAY_HEADER}\n{}", missing.join("\n\n"));
    let mut placement = Placement {
        start_index: carrier_index,
        carrier_index,
        ask_copy: ask_copy_text(turn, &missing),
    };
    settle_ask_copy(compressed, &mut placement, turn);
    if compressed[placement.carrier_index].role == Role::User {
        let index = placement.carrier_index;
        return restate_on_user_carrier(
            compressed,
            index,
            placement.ask_copy.as_deref(),
            &restated,
            turn,
        );
    }
    restate_after_carrier(
        compressed,
        placement.carrier_index,
        turn,
        placement.ask_copy.as_deref(),
        &restated,
    )
}

/// Settle whether the ask's display copy can be carried, dropping the ask's
/// other live copy when a row takes over its identity.
fn settle_ask_copy(compressed: &mut Vec<Message>, placement: &mut Placement, turn: &TurnRequests) {
    if placement.ask_copy.is_none() || !takes_copy(compressed, placement.carrier_index) {
        placement.ask_copy = None;
        return;
    }
    let Some(uid) = message_uid(&turn.ask) else {
        return;
    };
    let kept = compressed.clone();
    let role = compressed[placement.carrier_index].role;
    let Some(drop) = drop_live_copies(compressed, placement.carrier_index, uid) else {
        placement.ask_copy = None;
        return;
    };
    placement.carrier_index = drop.carrier_index;
    // A carrier that turned user-role right before a user row would join two
    // user rows: the window was not reopened validly.
    let reopened_on_two_user_rows = compressed[drop.carrier_index].role != role
        && next_visible_role(compressed, drop.carrier_index) == Some(Role::User);
    if !takes_copy(compressed, drop.carrier_index) || reopened_on_two_user_rows {
        *compressed = kept;
        placement.carrier_index = placement.start_index;
        placement.ask_copy = None;
    }
}

/// Frame the restatement into a user-role carrier, right after its summary
/// boundary.
fn restate_on_user_carrier(
    compressed: &mut [Message],
    carrier_index: usize,
    ask_copy: Option<&str>,
    restated: &str,
    turn: &TurnRequests,
) -> bool {
    let carrier = &compressed[carrier_index];
    let steer_rest = is_steer_row(carrier);
    let Some(model_text) = insert_after_end_marker(row_model_text(carrier), restated, steer_rest)
    else {
        return false;
    };
    let carrier = &mut compressed[carrier_index];
    if let Some(ask_copy) = ask_copy {
        carrier.content.push_str("\n\n");
        carrier.content.push_str(ask_copy);
        drop_model_text_sidecar(carrier);
        record_absorbed_message(carrier, &turn.ask);
    }
    if model_text != row_model_text(carrier) {
        set_model_text_sidecar(carrier, &model_text);
    }
    true
}

/// Place the restatement after a carrier that is not a user row.
fn restate_after_carrier(
    compressed: &mut Vec<Message>,
    carrier_index: usize,
    turn: &TurnRequests,
    ask_copy: Option<&str>,
    restated: &str,
) -> bool {
    if let Some(index) = next_user_row(compressed, carrier_index) {
        return restate_on_following_row(&mut compressed[index], restated);
    }
    let mut insert_at = carrier_index + 1;
    if !compressed[carrier_index].tool_calls.is_empty() {
        while compressed
            .get(insert_at)
            .is_some_and(|message| message.role == Role::Tool)
        {
            insert_at += 1;
        }
    }
    compressed.insert(insert_at, standalone_restatement(turn, ask_copy, restated));
    true
}

/// Frame the restatement into the first user row after the carrier.
fn restate_on_following_row(following: &mut Message, restated: &str) -> bool {
    if is_summary_carrier(following) {
        return false;
    }
    if is_real_user_message(following) {
        let own = turn_request_text(following);
        set_model_text_sidecar(following, &format!("{restated}\n\n{own}"));
        return true;
    }
    // Runtime scaffolding (a task-list snapshot, a nudge): it is the
    // restatement from now on, so a later snapshot refresh strips only its
    // stale block and keeps the frame.
    for flag in SYNTHETIC_USER_FLAGS {
        remove_metadata_key(following, flag);
    }
    let content = format!("{restated}\n\n{}", following.content);
    following.content = content;
    drop_model_text_sidecar(following);
    mark_model_only_restatement(following);
    true
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::{
        ABSORBED_MESSAGE_UIDS_METADATA_KEY, API_CONTENT_METADATA_KEY, FINISH_REASON_METADATA_KEY,
        INFLIGHT_TASK_REPLAY_HEADER, INFLIGHT_TASK_RESTATEMENT_METADATA_KEY, LiveCopyDrop,
        MERGED_PRIOR_CONTEXT_HEADER, MERGED_SUMMARY_DELIMITER, MODEL_ONLY_DISPLAY_METADATA_KEY,
        SUMMARY_END_MARKER, TurnRequests, ask_behind_carrier, carrier_restates_inflight_request,
        closes_turn, drop_live_copies, find_inflight_user_task, inflight_turn_requests,
        insert_after_end_marker, is_steer_request, request_units, requests_after_summary,
        restate_inflight_turn_requests, row_model_text, standalone_restatement, steer_block,
        strip_summary_handoff,
    };
    use hermes_core::{
        COMPRESSED_SUMMARY_METADATA_KEY, Message, Role, STEER_DISPLAY_KIND, TODO_INJECTION_HEADER,
        ToolCall,
    };
    use serde_json::{Map, Value, json};

    const SUMMARY: &str = "## Goal\nContinue.";
    const ASK: &str = "fix the flaky deploy test and push";
    const FIRST_STEER: &str = "do not push, keep it local";
    const SECOND_STEER: &str = "also check the logs";

    fn summary_block(summary: &str) -> String {
        format!("<compressed_context>\n{summary}\n</compressed_context>")
    }

    fn flag(row: &mut Message, key: &str, value: Value) {
        row.display_metadata
            .get_or_insert_with(Map::new)
            .insert(key.to_owned(), value);
    }

    fn steer_row(text: &str) -> Message {
        let mut row = Message::user(text);
        row.display_kind = Some(STEER_DISPLAY_KIND.to_owned());
        row
    }

    fn tool_round(id: usize) -> Vec<Message> {
        let call_id = format!("call_{id}");
        vec![
            Message::assistant(
                "",
                None,
                vec![ToolCall {
                    id: call_id.clone(),
                    name: "terminal".to_owned(),
                    arguments: json!({"command": "make"}),
                }],
            ),
            Message::tool_result(call_id, "terminal", "output"),
        ]
    }

    fn interim(text: &str, finish_reason: Option<&str>, flag_key: Option<&str>) -> Message {
        let mut row = Message::assistant(text, None, Vec::new());
        if let Some(reason) = finish_reason {
            flag(
                &mut row,
                FINISH_REASON_METADATA_KEY,
                Value::String(reason.to_owned()),
            );
        }
        if let Some(flag_key) = flag_key {
            flag(&mut row, flag_key, Value::Bool(true));
        }
        row
    }

    /// The row the Rust compressor merges a summary into: its own words stand
    /// after the summary block.
    fn as_carrier(mut row: Message, summary: &str) -> Message {
        row.content = format!("{}\n\n{}", summary_block(summary), row.content);
        flag(&mut row, COMPRESSED_SUMMARY_METADATA_KEY, Value::Bool(true));
        row
    }

    fn summary_only(summary: &str) -> Message {
        as_carrier(Message::user(""), summary)
    }

    /// The turn's opening ask, a tool round, a steer, and another tool round.
    fn steered_transcript() -> Vec<Message> {
        let mut messages = vec![Message::system("sys"), Message::user(ASK)];
        messages.extend(tool_round(1));
        messages.push(steer_row(FIRST_STEER));
        messages.extend(tool_round(2));
        messages
    }

    #[test]
    fn request_units_split_framed_steers_from_plain_words() {
        assert_eq!(request_units("go"), vec!["go".to_owned()]);
        assert_eq!(
            request_units("use gofmt first"),
            vec!["use gofmt first".to_owned()]
        );
        let framed = steer_block(FIRST_STEER);
        assert_eq!(
            request_units(&format!("fix and push\n\n{framed}\n\nand run lint")),
            vec![
                "fix and push".to_owned(),
                framed.clone(),
                "and run lint".to_owned()
            ]
        );
        assert_eq!(request_units("  \n"), [] as [String; 0]);
        let unclosed = "unclosed [OUT-OF-BAND USER MESSAGE stays plain";
        assert_eq!(request_units(unclosed), vec![unclosed.to_owned()]);
        assert!(is_steer_request(&framed));
        assert!(!is_steer_request("use gofmt first"));
    }

    #[test]
    fn the_ask_and_every_earlier_steer_are_restated_oldest_first() {
        // Both steers are in the opening transcript: after the restatement the
        // carrier restates the ask and the earlier steer, and its own newest
        // steer joins them, so the carrier carries the whole turn.
        let mut messages = vec![Message::system("sys"), Message::user(ASK)];
        messages.extend(tool_round(1));
        messages.push(steer_row(FIRST_STEER));
        messages.extend(tool_round(2));
        messages.push(steer_row(SECOND_STEER));
        messages.extend(tool_round(3));
        let turn =
            inflight_turn_requests(&messages, false).expect("a steer carries the in-flight turn");
        assert_eq!(turn.ask_index, 1);
        assert_eq!(
            turn.units,
            vec![
                ASK.to_owned(),
                steer_block(FIRST_STEER),
                steer_block(SECOND_STEER)
            ]
        );

        let mut compressed = vec![
            Message::system("sys"),
            as_carrier(steer_row(SECOND_STEER), SUMMARY),
        ];
        compressed.extend(tool_round(3));
        assert!(restate_inflight_turn_requests(&mut compressed, Some(&turn)));

        let carrier = &compressed[1];
        let model_text = row_model_text(carrier);
        let ask_at = model_text.find(ASK).expect("the ask is restated");
        let first_steer_at = model_text
            .find(FIRST_STEER)
            .expect("the earlier steer is restated");
        let newest_at = model_text
            .rfind(SECOND_STEER)
            .expect("the newest steer stays");
        assert!(ask_at < first_steer_at && first_steer_at < newest_at);
        assert_eq!(model_text.matches(ASK).count(), 1);
        assert_eq!(model_text.matches(FIRST_STEER).count(), 1);
        // The display copy only carries the carrier's own words.
        assert_eq!(
            carrier.content,
            format!("{}\n\n{SECOND_STEER}", summary_block(SUMMARY))
        );
        // Nothing is missing any more: a second pass changes nothing.
        let turn_after =
            inflight_turn_requests(&compressed, false).expect("the carrier carries the whole turn");
        assert_eq!(turn_after.units, turn.units);
        let before = compressed.clone();
        assert!(!restate_inflight_turn_requests(
            &mut compressed,
            Some(&turn_after)
        ));
        assert_eq!(compressed, before);
    }

    #[test]
    fn an_interim_reply_does_not_end_the_walk_back() {
        let interims = [
            interim(
                "Partial answer, continuing",
                Some("length"),
                Some("_length_continuation_fragment"),
            ),
            interim("Working on it", Some("incomplete"), None),
            interim("Edited the file", Some("verification_required"), None),
            interim("Card still open", Some("kanban_terminal_required"), None),
            interim("Nudged", None, Some("_dropped_toolcall_nudge")),
            interim("Kanban held", None, Some("_kanban_stop_synthetic")),
        ];
        for interim in interims {
            let mut messages = steered_transcript();
            messages.push(interim);
            messages.extend(tool_round(3));
            let turn = inflight_turn_requests(&messages, false)
                .expect("an interim reply keeps the turn in flight");
            assert_eq!(turn.ask_index, 1);
            assert_eq!(turn.units.len(), 2);
        }
        assert!(closes_turn(&Message::assistant(
            "All done.",
            None,
            Vec::new()
        )));
        assert!(!closes_turn(&Message::assistant(
            "All done.",
            None,
            vec![ToolCall {
                id: "c".to_owned(),
                name: "terminal".to_owned(),
                arguments: json!({}),
            }]
        )));
        assert!(!closes_turn(&Message::assistant("", None, Vec::new())));
    }

    #[test]
    fn a_final_reply_ends_the_turn_and_a_nudge_never_anchors_it() {
        // The reply that ends the turn follows the steer directly.
        let mut messages = steered_transcript();
        messages.truncate(5);
        messages.push(Message::assistant("All done.", None, Vec::new()));
        assert_eq!(find_inflight_user_task(&messages), None);
        assert!(inflight_turn_requests(&messages, false).is_none());
        // Tool rounds after the reply keep the turn in flight: the trailing
        // result, not the earlier reply, decides, and the walk-back starts
        // from the newest request.
        let mut messages = steered_transcript();
        messages.truncate(5);
        messages.push(Message::assistant("All done.", None, Vec::new()));
        messages.extend(tool_round(3));
        assert_eq!(find_inflight_user_task(&messages), Some(4));

        let mut messages = steered_transcript();
        let mut nudge = Message::user("Please run tests.");
        flag(
            &mut nudge,
            "_verification_stop_synthetic",
            Value::Bool(true),
        );
        let nudge_index = messages.len();
        messages.push(nudge);
        messages.extend(tool_round(3));
        // The nudge is the newest user-role row, but the steer stays the request in flight.
        assert_eq!(find_inflight_user_task(&messages), Some(4));
        assert_eq!(messages[nudge_index].role, Role::User);
        let turn =
            inflight_turn_requests(&messages, false).expect("the steered turn is still in flight");
        assert_eq!(turn.units, vec![ASK.to_owned(), steer_block(FIRST_STEER)]);
    }

    #[test]
    fn a_nudge_after_the_summary_takes_nothing_from_the_restated_frame() {
        let turn = inflight_turn_requests(&steered_transcript(), false)
            .expect("a steer carries the in-flight turn");
        let mut nudge = Message::user("Please run tests.");
        flag(
            &mut nudge,
            "_verification_stop_synthetic",
            Value::Bool(true),
        );
        let mut compressed = vec![Message::system("sys"), summary_only(SUMMARY), nudge];
        compressed.extend(tool_round(3));
        assert!(restate_inflight_turn_requests(&mut compressed, Some(&turn)));

        let carrier = &compressed[1];
        let model_text = row_model_text(carrier);
        assert!(model_text.contains(ASK));
        assert!(model_text.contains(FIRST_STEER));
        assert!(!model_text.contains("Please run tests."));
        // The ask's display copy rides the carrier; the nudge row is untouched.
        assert!(
            carrier
                .content
                .ends_with(&format!("{INFLIGHT_TASK_REPLAY_HEADER}\n{ASK}"))
        );
        assert_eq!(compressed[2].content, "Please run tests.");
    }

    #[test]
    fn an_ask_quoted_inside_a_steer_still_counts_as_missing() {
        let cases = [
            ("go", "use gofmt first"),
            ("user", "the user wants tabs"),
            ("check the logs", "check the logs again after the fix"),
        ];
        for (ask, steer) in cases {
            let mut messages = vec![Message::system("sys"), Message::user(ask)];
            messages.extend(tool_round(1));
            messages.push(steer_row(steer));
            messages.extend(tool_round(2));
            let turn = inflight_turn_requests(&messages, false)
                .expect("a steer carries the in-flight turn");
            let mut compressed = vec![
                Message::system("sys"),
                as_carrier(steer_row(steer), SUMMARY),
            ];
            compressed.extend(tool_round(2));
            assert!(restate_inflight_turn_requests(&mut compressed, Some(&turn)));

            let after = compressed[1]
                .display_metadata
                .as_ref()
                .and_then(|metadata| metadata.get(API_CONTENT_METADATA_KEY))
                .and_then(Value::as_str)
                .expect("the carrier carries the frame for the model");
            let frame = after
                .rsplit_once(INFLIGHT_TASK_REPLAY_HEADER)
                .expect("the frame is restated")
                .1;
            let units = request_units(frame.trim_start_matches('\n'));
            assert_eq!(
                units.iter().filter(|unit| *unit == ask).count(),
                1,
                "{ask:?} inside {steer:?}"
            );
        }
    }

    #[test]
    fn words_on_an_assistant_carrier_do_not_count_as_present() {
        let mut carrier = Message::assistant(summary_block(SUMMARY), None, Vec::new());
        carrier.content.push_str("\n\n");
        carrier.content.push_str(ASK);
        flag(
            &mut carrier,
            COMPRESSED_SUMMARY_METADATA_KEY,
            Value::Bool(true),
        );
        let compressed = vec![Message::system("sys"), carrier];
        assert!(!requests_after_summary(&compressed, 1).contains(ASK));
    }

    #[test]
    fn a_merged_carrier_keeps_the_ask_that_stands_before_its_delimiter() {
        // The upstream merged layout ends with the end marker, so reading the
        // text behind it finds nothing: the ask stands before the delimiter.
        let mut carrier = Message::user(format!(
            "{MERGED_PRIOR_CONTEXT_HEADER}\n{ASK}\n\n{MERGED_SUMMARY_DELIMITER}\n{SUMMARY}\n\n{SUMMARY_END_MARKER}"
        ));
        flag(
            &mut carrier,
            COMPRESSED_SUMMARY_METADATA_KEY,
            Value::Bool(true),
        );
        let compressed = vec![Message::system("sys"), carrier];
        assert!(requests_after_summary(&compressed, 1).contains(ASK));
    }

    #[test]
    fn a_stale_sidecar_is_dropped_so_the_true_prior_ask_survives() {
        // A merged carrier whose model-facing sidecar still holds the full
        // merged text: the prior row must read the extracted words, not the
        // stale sidecar.
        let mut carrier = Message::user(format!(
            "{MERGED_PRIOR_CONTEXT_HEADER}\n{ASK}\n\n{MERGED_SUMMARY_DELIMITER}\n{SUMMARY}\n\n{SUMMARY_END_MARKER}"
        ));
        flag(
            &mut carrier,
            COMPRESSED_SUMMARY_METADATA_KEY,
            Value::Bool(true),
        );
        let stale_sidecar = carrier.content.clone();
        flag(
            &mut carrier,
            API_CONTENT_METADATA_KEY,
            Value::String(stale_sidecar),
        );

        let prior = strip_summary_handoff(&carrier).expect("the prior words survive");
        assert_eq!(prior.content, ASK);
        assert!(
            prior
                .display_metadata
                .as_ref()
                .is_none_or(|metadata| !metadata.contains_key(API_CONTENT_METADATA_KEY))
        );
        assert_eq!(row_model_text(&prior), ASK);

        // The walk-back behind the carrier recovers the true ask.
        let turn = ask_behind_carrier(&carrier, 0, vec![steer_block(FIRST_STEER)])
            .expect("the true prior ask is recovered");
        assert_eq!(turn.ask_index, 0);
        assert_eq!(turn.units, vec![ASK.to_owned(), steer_block(FIRST_STEER)]);
    }

    #[test]
    fn requests_after_summary_tolerates_an_out_of_range_carrier_index() {
        let compressed = vec![Message::system("sys")];
        assert!(requests_after_summary(&compressed, 4).is_empty());
        assert!(requests_after_summary(&[], 0).is_empty());
    }

    #[test]
    fn a_summary_only_carrier_takes_over_the_ask_identity_and_drops_its_live_copy() {
        let mut ask_row = Message::user(ASK);
        ask_row.uid = Some("uid-ask".to_owned());
        let mut messages = vec![Message::system("sys"), ask_row.clone()];
        messages.extend(tool_round(1));
        messages.push(steer_row(FIRST_STEER));
        messages.extend(tool_round(2));
        let turn =
            inflight_turn_requests(&messages, false).expect("a steer carries the in-flight turn");

        let mut compressed = vec![Message::system("sys"), ask_row, summary_only(SUMMARY)];
        compressed.extend(tool_round(2));
        assert!(restate_inflight_turn_requests(&mut compressed, Some(&turn)));

        assert_eq!(compressed.len(), 4);
        assert!(
            compressed
                .iter()
                .all(|message| message.uid.as_deref() != Some("uid-ask"))
        );
        let carrier = &compressed[1];
        assert!(
            carrier
                .content
                .ends_with(&format!("{INFLIGHT_TASK_REPLAY_HEADER}\n{ASK}"))
        );
        assert_eq!(
            carrier
                .display_metadata
                .as_ref()
                .and_then(|metadata| metadata.get(ABSORBED_MESSAGE_UIDS_METADATA_KEY)),
            Some(&json!(["uid-ask"]))
        );
        let model_text = row_model_text(carrier);
        assert!(model_text.find(ASK).unwrap() < model_text.find(FIRST_STEER).unwrap());
    }

    #[test]
    fn a_live_row_that_cannot_be_dropped_leaves_the_restatement_model_only() {
        let mut ask_row = Message::user(ASK);
        ask_row.uid = Some("uid-ask".to_owned());
        let mut messages = vec![Message::system("sys"), ask_row.clone()];
        messages.extend(tool_round(1));
        messages.push(steer_row(FIRST_STEER));
        messages.extend(tool_round(2));
        let turn =
            inflight_turn_requests(&messages, false).expect("a steer carries the in-flight turn");

        // The ask's live row opens the window and the carrier is merged into a
        // tail assistant tool-call row: moving it would split it from its results.
        let mut carrier = Message::assistant("", None, Vec::new());
        carrier.content = summary_block(SUMMARY);
        carrier.tool_calls = vec![ToolCall {
            id: "call_9".to_owned(),
            name: "terminal".to_owned(),
            arguments: json!({}),
        }];
        flag(
            &mut carrier,
            COMPRESSED_SUMMARY_METADATA_KEY,
            Value::Bool(true),
        );
        let mut compressed = vec![
            Message::system("sys"),
            ask_row,
            carrier,
            Message::tool_result("call_9", "terminal", "output"),
        ];
        assert_eq!(drop_live_copies(&mut compressed, 2, "uid-ask"), None);
        assert!(restate_inflight_turn_requests(&mut compressed, Some(&turn)));

        assert_eq!(compressed.len(), 5);
        assert_eq!(compressed[1].uid.as_deref(), Some("uid-ask"));
        let replay = compressed.last().expect("the restatement row");
        assert_eq!(replay.role, Role::User);
        assert_eq!(replay.content, INFLIGHT_TASK_REPLAY_HEADER);
        assert!(replay.uid.is_none());
        assert_eq!(
            replay
                .display_metadata
                .as_ref()
                .and_then(|metadata| metadata.get(MODEL_ONLY_DISPLAY_METADATA_KEY)),
            Some(&Value::Bool(true))
        );
        let restated = format!(
            "{INFLIGHT_TASK_REPLAY_HEADER}\n{ASK}\n\n{}",
            steer_block(FIRST_STEER)
        );
        assert_eq!(
            replay
                .display_metadata
                .as_ref()
                .and_then(|metadata| metadata.get(API_CONTENT_METADATA_KEY)),
            Some(&Value::String(restated))
        );
    }

    #[test]
    fn a_second_pass_finds_the_ask_the_first_pass_left_on_the_carrier() {
        // The ask is the row the first summary was merged into.
        let mut merged_ask = Message::user(format!("{ASK}\n\n{}", summary_block(SUMMARY)));
        flag(
            &mut merged_ask,
            COMPRESSED_SUMMARY_METADATA_KEY,
            Value::Bool(true),
        );
        let mut messages = vec![Message::system("sys"), merged_ask];
        messages.extend(tool_round(7));
        messages.push(steer_row(FIRST_STEER));
        messages.extend(tool_round(8));
        let turn = inflight_turn_requests(&messages, false).expect("the merged ask opens the turn");
        assert_eq!(turn.ask_index, 1);
        assert_eq!(turn.units, vec![ASK.to_owned(), steer_block(FIRST_STEER)]);

        // The ask is restated on the newest carrier's model-facing sidecar.
        let first = inflight_turn_requests(&steered_transcript(), false)
            .expect("a steer carries the in-flight turn");
        let mut once = vec![
            Message::system("sys"),
            as_carrier(steer_row(FIRST_STEER), SUMMARY),
        ];
        once.extend(tool_round(2));
        assert!(restate_inflight_turn_requests(&mut once, Some(&first)));
        assert!(carrier_restates_inflight_request(&once[1]));

        let mut messages = once;
        messages.push(steer_row(SECOND_STEER));
        messages.extend(tool_round(8));
        let again =
            inflight_turn_requests(&messages, false).expect("the carrier carries the earlier turn");
        assert_eq!(
            again.units,
            vec![
                ASK.to_owned(),
                steer_block(FIRST_STEER),
                steer_block(SECOND_STEER)
            ]
        );
        let mut compressed = vec![
            Message::system("sys"),
            as_carrier(steer_row(SECOND_STEER), SUMMARY),
        ];
        compressed.extend(tool_round(8));
        assert!(restate_inflight_turn_requests(
            &mut compressed,
            Some(&again)
        ));

        let model_text = row_model_text(&compressed[1]);
        let ask_at = model_text.find(ASK).unwrap();
        let first_steer_at = model_text.find(FIRST_STEER).unwrap();
        let newest_at = model_text.rfind(SECOND_STEER).unwrap();
        assert!(ask_at < first_steer_at && first_steer_at < newest_at);
        assert_eq!(model_text.matches(ASK).count(), 1);
    }

    #[test]
    fn a_pinned_brief_keeps_its_head_row() {
        let mut messages = vec![Message::system("sys"), Message::user(ASK)];
        messages.extend(tool_round(1));
        messages.push(steer_row(FIRST_STEER));
        messages.extend(tool_round(2));
        assert!(inflight_turn_requests(&messages, true).is_none());
        assert!(inflight_turn_requests(&messages, false).is_some());
    }

    #[test]
    fn a_task_list_snapshot_after_the_summary_takes_the_restatement() {
        let turn = inflight_turn_requests(&steered_transcript(), false)
            .expect("a steer carries the in-flight turn");
        let mut snapshot = Message::user(format!("{TODO_INJECTION_HEADER}\n- [ ] fix the test"));
        flag(&mut snapshot, "_todo_snapshot_synthetic", Value::Bool(true));
        let mut compressed = vec![
            Message::system("sys"),
            Message::assistant(summary_block(SUMMARY), None, Vec::new()),
            snapshot,
        ];
        flag(
            &mut compressed[1],
            COMPRESSED_SUMMARY_METADATA_KEY,
            Value::Bool(true),
        );
        let before = compressed.len();
        assert!(restate_inflight_turn_requests(&mut compressed, Some(&turn)));

        assert_eq!(compressed.len(), before);
        let snapshot = &compressed[2];
        assert!(
            snapshot
                .content
                .starts_with(&format!("{INFLIGHT_TASK_REPLAY_HEADER}\n{ASK}"))
        );
        assert!(snapshot.content.ends_with("- [ ] fix the test"));
        let metadata = snapshot.display_metadata.as_ref().expect("flagged");
        assert!(!metadata.contains_key("_todo_snapshot_synthetic"));
        assert_eq!(
            metadata.get(MODEL_ONLY_DISPLAY_METADATA_KEY),
            Some(&Value::Bool(true))
        );
        assert_eq!(
            metadata.get(INFLIGHT_TASK_RESTATEMENT_METADATA_KEY),
            Some(&Value::Bool(true))
        );
    }

    #[test]
    fn dropping_live_copies_reopens_the_window_on_the_carrier() {
        let mut ask_row = Message::user(ASK);
        ask_row.uid = Some("uid-ask".to_owned());
        let mut carrier = Message::assistant(summary_block(SUMMARY), None, Vec::new());
        flag(
            &mut carrier,
            COMPRESSED_SUMMARY_METADATA_KEY,
            Value::Bool(true),
        );
        let mut compressed = vec![
            Message::system("sys"),
            ask_row,
            Message::assistant("A visible reply.", None, Vec::new()),
            carrier,
        ];
        let drop = drop_live_copies(&mut compressed, 3, "uid-ask").expect("reopened");
        assert_eq!(drop.carrier_index, 1);
        assert!(drop.carrier_turned_user);
        assert_eq!(compressed.len(), 3);
        assert_eq!(compressed[1].role, Role::User);
        assert_eq!(compressed[2].content, "A visible reply.");
        // Nothing to drop leaves the transcript alone.
        let before = compressed.clone();
        assert_eq!(
            drop_live_copies(&mut compressed, 1, "uid-ask"),
            Some(LiveCopyDrop {
                carrier_index: 1,
                carrier_turned_user: false,
            })
        );
        assert_eq!(compressed, before);
    }

    #[test]
    fn a_system_role_carrier_still_drops_its_live_copies() {
        let mut ask_row = Message::user(ASK);
        ask_row.uid = Some("uid-ask".to_owned());
        // A system-role carrier: every remaining row is uncounted, so no
        // window can reopen on the carrier, but the live copy must still go.
        let mut carrier = Message::system(summary_block(SUMMARY));
        flag(
            &mut carrier,
            COMPRESSED_SUMMARY_METADATA_KEY,
            Value::Bool(true),
        );
        let mut compressed = vec![Message::system("sys"), ask_row, carrier];
        let drop = drop_live_copies(&mut compressed, 2, "uid-ask").expect("the drop proceeds");
        assert_eq!(
            drop,
            LiveCopyDrop {
                carrier_index: 1,
                carrier_turned_user: false,
            }
        );
        assert_eq!(compressed.len(), 2);
        assert_eq!(compressed[1].role, Role::System);
        assert_eq!(compressed[1].content, summary_block(SUMMARY));
        assert!(
            compressed
                .iter()
                .all(|message| message.uid.as_deref() != Some("uid-ask"))
        );
    }

    #[test]
    fn dropping_the_ask_before_a_plain_assistant_carrier_reopens_the_window() {
        let mut ask_row = Message::user(ASK);
        ask_row.uid = Some("uid-ask".to_owned());
        let mut carrier = Message::assistant(summary_block(SUMMARY), None, Vec::new());
        flag(
            &mut carrier,
            COMPRESSED_SUMMARY_METADATA_KEY,
            Value::Bool(true),
        );
        // The ask is the only live copy and the carrier is the last row: the
        // drop used to insert the carrier past the end of the shrunken window
        // instead of reopening it at the first counted position.
        let mut compressed = vec![Message::system("sys"), ask_row, carrier];
        let drop = drop_live_copies(&mut compressed, 2, "uid-ask").expect("reopened");
        assert_eq!(
            drop,
            LiveCopyDrop {
                carrier_index: 1,
                carrier_turned_user: true,
            }
        );
        assert_eq!(compressed.len(), 2);
        assert_eq!(compressed[1].role, Role::User);
        assert_eq!(compressed[1].content, summary_block(SUMMARY));
    }

    #[test]
    fn the_frame_goes_right_after_the_summary_boundary() {
        let head = summary_block(SUMMARY);
        let restated = format!("{INFLIGHT_TASK_REPLAY_HEADER}\n{ASK}");
        assert_eq!(
            insert_after_end_marker(&head, &restated, false),
            Some(format!("{head}\n\n{restated}"))
        );
        let with_words = format!("{head}\n\n{FIRST_STEER}");
        assert_eq!(
            insert_after_end_marker(&with_words, &restated, false),
            Some(format!("{head}\n\n{restated}\n\n{FIRST_STEER}"))
        );
        assert_eq!(
            insert_after_end_marker(&with_words, &restated, true),
            Some(format!(
                "{head}\n\n{restated}\n\n{}",
                steer_block(FIRST_STEER)
            ))
        );
        let upstream =
            format!("[CONTEXT COMPACTION]\nsummary\n{SUMMARY_END_MARKER}\n\n{FIRST_STEER}");
        assert_eq!(
            insert_after_end_marker(&upstream, &restated, false),
            Some(format!(
                "[CONTEXT COMPACTION]\nsummary\n{SUMMARY_END_MARKER}\n\n{restated}\n\n{FIRST_STEER}"
            ))
        );
        assert_eq!(
            insert_after_end_marker("no boundary", &restated, false),
            None
        );
    }

    #[test]
    fn a_standalone_restatement_carries_the_ask_identity() {
        let mut ask_row = Message::user(ASK);
        ask_row.uid = Some("uid-ask".to_owned());
        flag(
            &mut ask_row,
            "submission_id",
            Value::String("send-1".to_owned()),
        );
        let turn = inflight_turn_requests(&steered_transcript(), false)
            .expect("a steer carries the in-flight turn")
            .with_ask(ask_row);
        let ask_copy = format!("{INFLIGHT_TASK_REPLAY_HEADER}\n{ASK}");
        let restated = format!("{ask_copy}\n\n{}", steer_block(FIRST_STEER));
        let replay = standalone_restatement(&turn, Some(&ask_copy), &restated);
        assert_eq!(replay.role, Role::User);
        assert_eq!(replay.content, ask_copy);
        assert_eq!(replay.uid.as_deref(), Some("uid-ask"));
        assert_eq!(
            replay
                .display_metadata
                .as_ref()
                .and_then(|metadata| metadata.get("submission_id")),
            Some(&Value::String("send-1".to_owned()))
        );
        assert_eq!(
            replay
                .display_metadata
                .as_ref()
                .and_then(|metadata| metadata.get(INFLIGHT_TASK_RESTATEMENT_METADATA_KEY)),
            Some(&Value::Bool(true))
        );
        assert_eq!(
            replay
                .display_metadata
                .as_ref()
                .and_then(|metadata| metadata.get(API_CONTENT_METADATA_KEY)),
            Some(&Value::String(restated.clone()))
        );
        // The ask alone needs no sidecar.
        let alone = standalone_restatement(&turn, Some(&ask_copy), &ask_copy);
        assert!(
            alone
                .display_metadata
                .as_ref()
                .is_none_or(|metadata| { !metadata.contains_key(API_CONTENT_METADATA_KEY) })
        );
    }

    impl TurnRequests {
        /// The same requests opened by `ask`.
        fn with_ask(self, ask: Message) -> Self {
            Self { ask, ..self }
        }
    }
}
