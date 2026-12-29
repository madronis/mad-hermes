//! Receipt rotation and pairing rules parity for carried call transcripts.
//!
//! Three rule groups keep a saved transcript truthful about what a rotation
//! carried:
//!
//! * A result pairs with the nearest preceding assistant call carrying any
//!   alias of its id. Calls of one assistant row can share an id; the result's
//!   occurrence uid, its name and its full id decide which call it answers,
//!   never its position. Replies are stored as they finish and some never
//!   arrive, so what the evidence leaves open stays open.
//! * Same-id sibling occurrences settle by that same evidence. Equal calls are
//!   filled in call order; different calls stay pending until each has a
//!   conclusive result of its own.
//! * A rotation that carries a call also carries its result's word: a
//!   shortened copy never settles the lost reply it was cut from, a restored
//!   copy keeps its word under its own identity through further rotations, and
//!   identity is never guessed from stored times or text.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use hermes_core::effect_fence::MAX_SCANNED_HISTORY_MESSAGES;
use hermes_core::{
    LEGACY_TOOL_ALIASES, MAX_BRIDGE_ARGS_BYTES, RecoveryMessage, RecoveryToolCall, TOOL_CALL_NAME,
    coalesce_tool_call_id, is_projected_orphan, is_unfinished_tool_result,
    normalize_tool_call_entries, tool_call_id_variants, tool_result_id_variants,
};
use serde_json::Value;

use crate::subagent_resume_and_delegation::{
    ArchiveEvidenceError, ArchiveSegmentStore, ArchivedMessage, archive_segments_oldest_first,
};

/// The call a result answers: its name and raw arguments.
///
/// A dict-shaped argument payload is JSON-encoded; everything else is kept as
/// stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallLabel {
    /// Name of the answered call, `unknown` when the row does not say.
    pub tool: String,
    /// Raw arguments of the answered call, empty when only the name is certain.
    pub arguments: String,
}

/// Label each row of `messages` with the call it answers, index-aligned.
///
/// `None` marks a row that is not a result, answers no preceding call, could
/// be owned by calls of different names, or contradicts every call sharing its
/// id. Between calls of one name only the arguments are left empty. The id
/// exactly as stored beats any of its parts; otherwise the newest row naming a
/// part of it owns the result, its parts in a fixed order within one row.
#[allow(clippy::too_many_lines)]
pub fn calls_for_rows(messages: &[RecoveryMessage]) -> Vec<Option<CallLabel>> {
    // Alias -> (row index of its newest assistant row, the calls there carrying it).
    let mut latest: BTreeMap<String, (usize, Vec<usize>)> = BTreeMap::new();
    let mut out = Vec::with_capacity(messages.len());
    for (at, msg) in messages.iter().enumerate() {
        if msg.role == "tool" {
            let raw_id = msg.tool_call_id.as_deref();
            let variants = tool_result_id_variants(raw_id).unwrap_or_default();
            // The id as stored wins; otherwise the newest row naming a part of
            // it. Equal row indices keep sorted-variant order: a set of
            // strings iterates differently per process.
            let owner = raw_id
                .and_then(|id| latest.get(id))
                .map(|(row, siblings)| (*row, siblings.clone()))
                .or_else(|| {
                    let mut best: Option<(usize, Vec<usize>)> = None;
                    for variant in &variants {
                        if let Some((row, siblings)) = latest.get(variant)
                            && best.as_ref().is_none_or(|best| *row > best.0)
                        {
                            best = Some((*row, siblings.clone()));
                        }
                    }
                    best
                });
            let Some((row, siblings)) = owner else {
                out.push(None);
                continue;
            };
            let assistant = &messages[row];
            let label = match siblings.as_slice() {
                [only] => assistant.tool_calls.get(*only).map(call_label),
                _ => shared_label(assistant, msg),
            };
            out.push(label);
            continue;
        }
        out.push(None);
        if msg.role != "assistant" {
            continue;
        }
        let mut named: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (index, call) in msg.tool_calls.iter().enumerate() {
            let variants = tool_call_id_variants(
                call.call_id.as_deref(),
                call.id.as_deref(),
                call.response_item_id.as_deref(),
            )
            .unwrap_or_default();
            for variant in variants {
                named.entry(variant).or_default().push(index);
            }
        }
        for (variant, siblings) in named {
            latest.insert(variant, (at, siblings));
        }
    }
    out
}

/// The one call its uid, name and full id leave, from calls that share a
/// result's id. Several left means the row does not say which; none means it
/// contradicts them all.
fn shared_label(assistant: &RecoveryMessage, result: &RecoveryMessage) -> Option<CallLabel> {
    let calls: Vec<&RecoveryToolCall> = assistant.tool_calls.iter().collect();
    let uids = ordered_tool_call_uids(&assistant.tool_calls, &assistant.tool_call_uids);
    let hits = possible_calls(&calls, &uids, result);
    if hits.is_empty() {
        return None;
    }
    let labels: Vec<CallLabel> = hits
        .iter()
        .filter_map(|&index| calls.get(index).copied().map(call_label))
        .collect();
    let mut names: BTreeSet<&str> = BTreeSet::new();
    for label in &labels {
        names.insert(label.tool.as_str());
    }
    if names.len() > 1 {
        return None;
    }
    let first = labels.first()?;
    let arguments = if labels
        .iter()
        .all(|label| label.arguments == first.arguments)
    {
        first.arguments.clone()
    } else {
        String::new()
    };
    Some(CallLabel {
        tool: first.tool.clone(),
        arguments,
    })
}

/// The stored name and arguments of one call.
fn call_label(call: &RecoveryToolCall) -> CallLabel {
    let tool = call
        .name
        .as_deref()
        .filter(|name| !name.is_empty())
        .unwrap_or("unknown");
    let arguments = match call.arguments.as_ref() {
        Some(Value::String(encoded)) if !encoded.is_empty() => encoded.clone(),
        Some(value) if !falsy_value(value) => serde_json::to_string(value).unwrap_or_default(),
        _ => String::new(),
    };
    CallLabel {
        tool: tool.to_owned(),
        arguments,
    }
}

/// Whether a JSON value counts as absent the way a stored row treats it.
fn falsy_value(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Bool(flag) => !*flag,
        Value::Number(number) => number.as_f64() == Some(0.0),
        Value::String(encoded) => encoded.is_empty(),
        Value::Array(values) => values.is_empty(),
        Value::Object(entries) => entries.is_empty(),
    }
}

/// Which of `calls`, all carrying `result`'s id, it can answer: its uid, name
/// and full alias decide, never its position.
fn possible_calls(
    calls: &[&RecoveryToolCall],
    uids: &[Option<String>],
    result: &RecoveryMessage,
) -> Vec<usize> {
    let variant_sets: Vec<BTreeSet<String>> = calls
        .iter()
        .map(|call| {
            tool_call_id_variants(
                call.call_id.as_deref(),
                call.id.as_deref(),
                call.response_item_id.as_deref(),
            )
            .unwrap_or_default()
        })
        .collect();
    let primary_ids: Vec<String> = calls
        .iter()
        .map(|call| {
            coalesce_tool_call_id(call.call_id.as_deref(), call.id.as_deref()).unwrap_or_default()
        })
        .collect();
    let names: Vec<BTreeSet<String>> = calls.iter().map(|call| call_names(call)).collect();
    matching_call_indices(
        result,
        &variant_sets,
        Some(uids),
        Some(&primary_ids),
        Some(&names),
    )
}

/// Resolve which calls a result row answers, narrowing hits by composite id,
/// shared primary id, occurrence uid and name.
#[allow(clippy::cognitive_complexity, clippy::too_many_lines)]
fn matching_call_indices(
    row: &RecoveryMessage,
    call_variant_sets: &[BTreeSet<String>],
    call_uids: Option<&[Option<String>]>,
    call_primary_ids: Option<&[String]>,
    call_names: Option<&[BTreeSet<String>]>,
) -> Vec<usize> {
    let raw_id = row.tool_call_id.as_deref();
    let variants = tool_result_id_variants(raw_id).unwrap_or_default();
    if variants.is_empty() {
        return Vec::new();
    }
    let mut hits: Vec<usize> = call_variant_sets
        .iter()
        .enumerate()
        .filter(|(_, candidate)| !variants.is_disjoint(candidate))
        .map(|(index, _)| index)
        .collect();
    if hits.is_empty() {
        return hits;
    }

    if let Some(raw_id) = raw_id.filter(|value| value.contains('|')) {
        let parts: Vec<&str> = raw_id.split('|').map(str::trim).collect();
        if parts.len() != 2 || parts[0].is_empty() || parts[1].is_empty() || parts[0] == parts[1] {
            return Vec::new();
        }
        let (left, right) = (parts[0], parts[1]);
        if let Some(primary_ids) = call_primary_ids {
            hits.retain(|&index| {
                primary_ids
                    .get(index)
                    .is_some_and(|primary| primary.as_str() == left)
                    && (call_variant_sets[index].contains(right)
                        || (call_variant_sets[index].len() == 1
                            && !call_variant_sets
                                .iter()
                                .enumerate()
                                .any(|(other, set)| other != index && set.contains(right))))
            });
        } else {
            hits.retain(|&index| {
                call_variant_sets[index].contains(left) && call_variant_sets[index].contains(right)
            });
        }
        if hits.is_empty() {
            return hits;
        }
    }

    if hits.len() > 1
        && !is_projected_orphan(row)
        && let Some(primary_ids) = call_primary_ids
    {
        let mut distinct_ids = BTreeSet::new();
        for &index in &hits {
            if let Some(primary) = primary_ids.get(index) {
                distinct_ids.insert(primary);
            }
        }
        if distinct_ids.len() > 1 {
            return Vec::new();
        }
    }

    let result_uid = row.tool_call_uid.as_deref().filter(|uid| !uid.is_empty());
    if let Some(result_uid) = result_uid
        && let Some(uids) = call_uids
        && hits
            .iter()
            .any(|&index| uids.get(index).is_some_and(Option::is_some))
    {
        hits.retain(|&index| uids.get(index).and_then(|uid| uid.as_deref()) == Some(result_uid));
    } else if is_projected_orphan(row)
        && let Some(uids) = call_uids
    {
        let uidless: Vec<usize> = hits
            .iter()
            .copied()
            .filter(|&index| uids.get(index).is_none_or(Option::is_none))
            .collect();
        if !uidless.is_empty() {
            hits = uidless;
        }
    }

    if let (Some(result_name), Some(names)) = (row_result_name(row), call_names) {
        let canonical = legacy_alias(result_name).unwrap_or(result_name);
        hits.retain(|&index| {
            names.get(index).is_some_and(|candidate_names| {
                candidate_names.is_empty()
                    || candidate_names.contains(result_name)
                    || candidate_names.contains(canonical)
            })
        });
    }

    if hits.len() > 1 && is_projected_orphan(row) {
        let exact: Vec<usize> = hits
            .iter()
            .copied()
            .filter(|&index| call_variant_sets[index] == variants)
            .collect();
        if !exact.is_empty() {
            hits = exact;
        }
    }
    hits
}

/// Every name spelling one call answers to, including batch targets and
/// canonical spellings of legacy aliases.
fn call_names(call: &RecoveryToolCall) -> BTreeSet<String> {
    let Some(name) = call.name.as_deref().filter(|name| !name.is_empty()) else {
        return BTreeSet::new();
    };
    let mut raw_names = vec![name.to_owned()];
    raw_names.extend(batched_target_names(call));
    let mut expanded: BTreeSet<String> = raw_names.iter().cloned().collect();
    for raw_name in &raw_names {
        if let Some(canonical) = legacy_alias(raw_name) {
            expanded.insert(canonical.to_owned());
        }
    }
    expanded
}

/// Names a batch wrapper call carries to its targets. Malformed or oversized
/// batch payloads name nothing.
fn batched_target_names(call: &RecoveryToolCall) -> Vec<String> {
    if call.name.as_deref().filter(|name| !name.is_empty()) != Some(TOOL_CALL_NAME) {
        return Vec::new();
    }
    let Some(raw_arguments) = call.arguments.as_ref() else {
        return Vec::new();
    };
    let arguments = match raw_arguments {
        Value::String(encoded) if !encoded.trim().is_empty() => {
            if encoded.len() > MAX_BRIDGE_ARGS_BYTES {
                return Vec::new();
            }
            match serde_json::from_str::<Value>(encoded) {
                Ok(value) => value,
                Err(_) => return Vec::new(),
            }
        }
        value => value.clone(),
    };
    if !arguments.is_object() {
        return Vec::new();
    }
    normalize_tool_call_entries(&arguments)
        .unwrap_or_default()
        .into_iter()
        .map(|entry| entry.name)
        .collect()
}

fn legacy_alias(name: &str) -> Option<&'static str> {
    LEGACY_TOOL_ALIASES
        .iter()
        .find_map(|(alias, canonical)| (*alias == name).then_some(*canonical))
}

/// The name a result row says for itself, strongest spelling first.
fn row_result_name(row: &RecoveryMessage) -> Option<&str> {
    row.tool_name
        .as_deref()
        .filter(|name| !name.is_empty())
        .or_else(|| row.name.as_deref().filter(|name| !name.is_empty()))
}

/// Occurrence uids of one row's calls, in call order.
///
/// The store keeps one uid per provider call id, so a scalar entry names every
/// occurrence carrying that id, and so do their replies. A list spells the uids
/// out per occurrence instead, in call order.
fn ordered_tool_call_uids(
    calls: &[RecoveryToolCall],
    uids: &BTreeMap<String, Value>,
) -> Vec<Option<String>> {
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut ordered = Vec::with_capacity(calls.len());
    for call in calls {
        let call_id =
            coalesce_tool_call_id(call.call_id.as_deref(), call.id.as_deref()).unwrap_or_default();
        let selected = match uids.get(&call_id) {
            Some(Value::String(uid)) => Some(uid.clone()),
            Some(Value::Array(values)) => {
                let next = seen.entry(call_id).or_insert(0);
                let selected = values.get(*next).and_then(Value::as_str).map(str::to_owned);
                *next += 1;
                selected
            }
            _ => None,
        };
        ordered.push(selected.filter(|uid| !uid.is_empty()));
    }
    ordered
}

/// One pending call left by a saved transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingCall<'a> {
    /// Assistant call that has no conclusive result of its own.
    pub call: &'a RecoveryToolCall,
    /// Stable occurrence identity within this history.
    pub occurrence: String,
}

/// Every unanswered call occurrence in `history`, paired by durable uid first
/// and legacy id order second.
///
/// Several calls left by either rule are settled by the result's uid, name and
/// full id, never its position. Equal calls are filled in call order;
/// different calls stay pending until each has a conclusive result. A result
/// that does not prove its call finished fills its slot but leaves the
/// occurrence pending, so a later conclusive result can still resolve it.
pub fn pending_calls(history: &[RecoveryMessage]) -> Vec<PendingCall<'_>> {
    let occurrences = collect_occurrences(history);
    let mut reserved_by_message: BTreeMap<usize, BTreeSet<String>> = BTreeMap::new();
    for occurrence in &occurrences {
        if let Some(uid) = occurrence.uid.as_ref() {
            reserved_by_message
                .entry(occurrence.msg_index)
                .or_default()
                .insert(uid.clone());
        }
    }
    let empty: BTreeSet<String> = BTreeSet::new();
    let mut used: BTreeSet<String> = BTreeSet::new();
    let mut repeats: BTreeMap<String, usize> = BTreeMap::new();
    let mut pending = Vec::new();
    for occurrence in &occurrences {
        let reserved = reserved_by_message
            .get(&occurrence.msg_index)
            .unwrap_or(&empty);
        let mut ordinal = repeats
            .get(&occurrence.base)
            .copied()
            .unwrap_or(0)
            .saturating_add(1);
        let mut candidate = suffixed(&occurrence.base, ordinal);
        loop {
            let reserved_conflict = reserved.contains(&candidate)
                && occurrence.uid.as_deref() != Some(candidate.as_str());
            if !used.contains(&candidate) && !reserved_conflict {
                break;
            }
            ordinal = ordinal.saturating_add(1);
            candidate = suffixed(&occurrence.base, ordinal);
        }
        repeats.insert(occurrence.base.clone(), ordinal);
        used.insert(candidate.clone());
        if occurrence.state != OccurrenceState::Done {
            pending.push(PendingCall {
                call: occurrence.call,
                occurrence: candidate,
            });
        }
    }
    pending
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OccurrenceState {
    Open,
    Unknown,
    Done,
}

struct Occurrence<'a> {
    call: &'a RecoveryToolCall,
    uid: Option<String>,
    base: String,
    variants: BTreeSet<String>,
    state: OccurrenceState,
    msg_index: usize,
}

/// Results that different same-id siblings could own, waiting for one
/// conclusive reply each.
struct SharedSettlement {
    candidates: Vec<usize>,
    conclusive: Vec<bool>,
}

#[allow(clippy::too_many_lines)]
fn collect_occurrences(history: &[RecoveryMessage]) -> Vec<Occurrence<'_>> {
    let mut ordered: Vec<Occurrence> = Vec::new();
    let mut by_uid: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut since_user: Vec<Vec<usize>> = Vec::new();
    let mut shared: Vec<(Vec<usize>, SharedSettlement)> = Vec::new();
    for (msg_index, message) in history.iter().enumerate() {
        match message.role.as_str() {
            "user" => since_user.clear(),
            "assistant" => {
                let calls = &message.tool_calls;
                let uids = occurrence_uids(message, calls);
                let message_uid = message.message_uid.as_deref().filter(|uid| !uid.is_empty());
                let anchor = message_uid.map_or_else(|| format!("@{msg_index}"), str::to_owned);
                let mut row = Vec::new();
                for (call_index, (call, uid)) in calls.iter().zip(uids).enumerate() {
                    let call_id =
                        coalesce_tool_call_id(call.call_id.as_deref(), call.id.as_deref())
                            .unwrap_or_default();
                    let base = uid
                        .clone()
                        .or_else(|| {
                            message_uid
                                .filter(|_| !call_id.is_empty())
                                .map(|uid| format!("{uid}:{call_id}"))
                        })
                        .or_else(|| (!call_id.is_empty()).then_some(call_id.clone()))
                        .unwrap_or_else(|| format!("anon:{anchor}:{call_index}"));
                    let variants = tool_call_id_variants(
                        call.call_id.as_deref(),
                        call.id.as_deref(),
                        call.response_item_id.as_deref(),
                    )
                    .unwrap_or_default();
                    let index = ordered.len();
                    ordered.push(Occurrence {
                        call,
                        uid: uid.clone(),
                        base,
                        variants,
                        state: OccurrenceState::Open,
                        msg_index,
                    });
                    row.push(index);
                    if let Some(uid) = uid {
                        by_uid.entry(uid).or_default().push(index);
                    }
                }
                if !row.is_empty() {
                    since_user.push(row);
                }
            }
            "tool" => {
                let uid = message
                    .tool_call_uid
                    .as_deref()
                    .filter(|uid| !uid.is_empty());
                let candidates = match uid {
                    Some(uid) => by_uid.get(uid).cloned().unwrap_or_default(),
                    None => legacy_owner(&since_user, message.tool_call_id.as_deref(), &ordered),
                };
                settle(&mut ordered, candidates, message, &mut shared);
            }
            _ => {}
        }
    }
    for (
        _,
        SharedSettlement {
            candidates,
            conclusive,
        },
    ) in &shared
    {
        settle_shared(&mut ordered, candidates, conclusive);
    }
    ordered
}

/// Pair `row` with the one candidate it can answer. Equal calls are
/// interchangeable; a row that different calls could own waits in `shared`,
/// since reply order says nothing about which of them it answers.
fn settle(
    ordered: &mut [Occurrence<'_>],
    candidates: Vec<usize>,
    row: &RecoveryMessage,
    shared: &mut Vec<(Vec<usize>, SharedSettlement)>,
) {
    let mut candidates = candidates;
    if candidates.len() > 1 {
        let calls: Vec<&RecoveryToolCall> = candidates
            .iter()
            .map(|&index| ordered[index].call)
            .collect();
        let uids: Vec<Option<String>> = candidates
            .iter()
            .map(|&index| ordered[index].uid.clone())
            .collect();
        let hits = possible_calls(&calls, &uids, row);
        candidates = hits
            .into_iter()
            .filter_map(|index| candidates.get(index).copied())
            .collect();
    }
    let distinct: BTreeSet<String> = candidates
        .iter()
        .map(|&index| canonical_call(ordered[index].call))
        .collect();
    if distinct.len() > 1 {
        if let Some(entry) = shared
            .iter_mut()
            .find(|(key, _)| key.as_slice() == candidates.as_slice())
        {
            entry.1.conclusive.push(is_conclusive(row));
        } else {
            let conclusive = vec![is_conclusive(row)];
            shared.push((
                candidates.clone(),
                SharedSettlement {
                    candidates,
                    conclusive,
                },
            ));
        }
        return;
    }
    let picked = pick_occurrence(&candidates, ordered);
    if let Some(index) = picked
        && ordered[index].state != OccurrenceState::Done
    {
        ordered[index].state = if is_conclusive(row) {
            OccurrenceState::Done
        } else {
            OccurrenceState::Unknown
        };
    }
}

/// Only a conclusive reply for every one of `candidates` settles them;
/// anything less could hide the lost one.
fn settle_shared(ordered: &mut [Occurrence<'_>], candidates: &[usize], conclusive: &[bool]) {
    let done = conclusive.iter().filter(|flag| **flag).count() >= candidates.len()
        && conclusive.iter().all(|flag| *flag);
    for &index in candidates {
        if let Some(occurrence) = ordered.get_mut(index)
            && occurrence.state != OccurrenceState::Done
        {
            occurrence.state = if done {
                OccurrenceState::Done
            } else {
                OccurrenceState::Unknown
            };
        }
    }
}

/// A stored identity for one call, equal for equal name and arguments.
fn canonical_call(call: &RecoveryToolCall) -> String {
    serde_json::to_string(&serde_json::json!({
        "name": call.name,
        "arguments": call.arguments,
    }))
    .unwrap_or_default()
}

fn is_conclusive(row: &RecoveryMessage) -> bool {
    !row_is_unfinished(row)
}

/// Whether a row fails to prove its call finished.
fn row_is_unfinished(row: &RecoveryMessage) -> bool {
    row.content
        .as_deref()
        .is_none_or(|content| is_unfinished_tool_result(content, row.effect_disposition.as_deref()))
}

/// The occurrences of the nearest assistant row (since the last user turn)
/// naming `result_id`.
fn legacy_owner(
    rows: &[Vec<usize>],
    result_id: Option<&str>,
    occurrences: &[Occurrence<'_>],
) -> Vec<usize> {
    let variants = tool_result_id_variants(result_id).unwrap_or_default();
    if variants.is_empty() {
        return Vec::new();
    }
    for row in rows.iter().rev() {
        let named: Vec<usize> = row
            .iter()
            .copied()
            .filter(|index| {
                occurrences
                    .get(*index)
                    .is_some_and(|occurrence| !occurrence.variants.is_disjoint(&variants))
            })
            .collect();
        if !named.is_empty() {
            return named;
        }
    }
    Vec::new()
}

/// The first still-open, then still-unknown, occurrence in call order.
fn pick_occurrence(candidates: &[usize], occurrences: &[Occurrence<'_>]) -> Option<usize> {
    for state in [OccurrenceState::Open, OccurrenceState::Unknown] {
        if let Some(&index) = candidates
            .iter()
            .find(|&&index| occurrences.get(index).is_some_and(|occ| occ.state == state))
        {
            return Some(index);
        }
    }
    None
}

/// Occurrence uids of one row's calls, in call order.
///
/// The store keeps one uid per provider call id, so a scalar entry names every
/// occurrence carrying that id: calls sharing it share the uid, and so do their
/// replies. A list spells the uids out per occurrence instead, in call order.
fn occurrence_uids(message: &RecoveryMessage, calls: &[RecoveryToolCall]) -> Vec<Option<String>> {
    if message.tool_call_uids.is_empty() {
        return vec![None; calls.len()];
    }
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut uids = Vec::with_capacity(calls.len());
    for call in calls {
        let call_id =
            coalesce_tool_call_id(call.call_id.as_deref(), call.id.as_deref()).unwrap_or_default();
        let mapped = (!call_id.is_empty())
            .then(|| message.tool_call_uids.get(&call_id))
            .flatten();
        let selected = match mapped {
            Some(Value::String(uid)) => Some(uid.clone()),
            Some(Value::Array(values)) => {
                let next = seen.entry(call_id).or_insert(0);
                let ordinal = *next;
                *next = ordinal.saturating_add(1);
                values
                    .get(ordinal)
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            }
            _ => None,
        };
        uids.push(selected.filter(|uid| !uid.is_empty()));
    }
    uids
}

fn suffixed(base: &str, ordinal: usize) -> String {
    if ordinal <= 1 {
        base.to_owned()
    } else {
        format!("{base}#{ordinal}")
    }
}

/// One attempt: a call row with the results that answer it, and the durable
/// names it can be recognised by.
struct Attempt {
    rows: Vec<RecoveryMessage>,
    names: Vec<AttemptName>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum AttemptName {
    Message(String),
    Calls(Vec<String>),
}

/// Every saved call and result up to `session_id`, oldest first.
///
/// Carried attempts replace their original copies, and a copy keeps the word
/// of the lost replies it was carried with: a shortened copy never settles the
/// reply it was cut from, and only a further result settles the call. A row
/// whose name fits several rows, or that has none, replaces nothing. Restored
/// copies are remembered under their own identity, so a later rotation keeping
/// that identity finds their word wherever they lie.
pub fn saved_transcript<S: ArchiveSegmentStore>(
    store: &mut S,
    subagent_id: &str,
    session_id: &str,
) -> Result<Vec<RecoveryMessage>, ArchiveEvidenceError<S::Error>> {
    let segments = archive_segments_oldest_first(store, session_id)?;
    let mut evidence = Vec::<Attempt>::new();
    let mut known = BTreeMap::<AttemptName, Vec<usize>>::new();
    let mut lost = BTreeMap::<String, RecoveryMessage>::new();
    let mut raw_messages = 0_usize;
    for segment in segments {
        if segment != session_id && store.subagent_id(&segment)?.as_deref() != Some(subagent_id) {
            continue;
        }
        let rows = store.read_display(&segment)?;
        raw_messages = raw_messages
            .checked_add(rows.len())
            .ok_or(ArchiveEvidenceError::TooManyMessages)?;
        if raw_messages > MAX_SCANNED_HISTORY_MESSAGES {
            return Err(ArchiveEvidenceError::TooManyMessages);
        }
        let saved = assemble_segment_attempts(rows, &mut lost);
        replace_carried(&mut evidence, &mut known, &mut lost, saved);
    }
    Ok(evidence
        .into_iter()
        .flat_map(|attempt| attempt.rows)
        .collect())
}

/// Fold one segment's rows into attempts, remembering lost replies by their
/// identity and giving carried copies of them their word back.
#[allow(clippy::too_many_lines)]
fn assemble_segment_attempts(
    rows: Vec<ArchivedMessage>,
    lost: &mut BTreeMap<String, RecoveryMessage>,
) -> Vec<Attempt> {
    let mut saved = Vec::<Attempt>::new();
    for row in rows {
        let ArchivedMessage { message, .. } = row;
        if message.role == "tool" {
            let mut outcome = reduced_outcome(&message);
            let uid = message.message_uid.clone();
            if row_is_unfinished(&outcome) {
                if let Some(uid) = uid.filter(|uid| !uid.is_empty()) {
                    lost.insert(uid, outcome.clone());
                }
            } else if let Some(uid) = uid.filter(|uid| !uid.is_empty())
                && let Some(before) = lost.get(&uid).cloned()
            {
                restore_lost(&mut outcome, &before, lost);
            }
            if let Some(attempt) = saved.last_mut() {
                attempt.rows.push(outcome);
            } else {
                saved.push(Attempt {
                    rows: vec![outcome],
                    names: Vec::new(),
                });
            }
            continue;
        }
        let attempt = reduced_attempt(&message);
        let folds = !saved.is_empty()
            && message.role != "user"
            && attempt.rows.first().is_some_and(|kept| {
                kept.message_uid.is_none()
                    && kept.tool_calls.is_empty()
                    && kept.tool_call_uids.is_empty()
            });
        if folds {
            // A note between a call and its results stays with that call.
            if let (Some(kept), Some(last)) = (attempt.rows.into_iter().next(), saved.last_mut()) {
                last.rows.push(kept);
            }
        } else {
            saved.push(attempt);
        }
    }
    saved
}

fn reduced_attempt(message: &RecoveryMessage) -> Attempt {
    if message.role != "assistant" || message.tool_calls.is_empty() {
        // A note keeps its own identity, so a row that has one never folds into
        // the call before it: only a bare `role` row does.
        return Attempt {
            rows: vec![RecoveryMessage {
                role: message.role.clone(),
                message_uid: message.message_uid.clone(),
                ..RecoveryMessage::default()
            }],
            names: Vec::new(),
        };
    }
    let mut names = Vec::new();
    if let Some(uid) = nonempty(message.message_uid.as_deref()) {
        names.push(AttemptName::Message(uid.to_owned()));
    }
    let uids = occurrence_uids(message, &message.tool_calls);
    if uids.iter().all(Option::is_some) {
        names.push(AttemptName::Calls(uids.into_iter().flatten().collect()));
    }
    Attempt {
        rows: vec![RecoveryMessage {
            role: message.role.clone(),
            message_uid: message.message_uid.clone(),
            tool_calls: message.tool_calls.clone(),
            tool_call_uids: message.tool_call_uids.clone(),
            ..RecoveryMessage::default()
        }],
        names,
    }
}

/// A result row without the text of a finished result: a long-lived child's
/// outputs are most of its history. Its own identity is kept.
fn reduced_outcome(message: &RecoveryMessage) -> RecoveryMessage {
    let unfinished = row_is_unfinished(message);
    RecoveryMessage {
        role: message.role.clone(),
        tool_call_id: message.tool_call_id.clone(),
        tool_name: message.tool_name.clone(),
        name: message.name.clone(),
        message_uid: message.message_uid.clone(),
        tool_call_uid: message.tool_call_uid.clone(),
        effect_disposition: message.effect_disposition.clone(),
        content: if unfinished {
            message.content.clone()
        } else {
            Some(String::new())
        },
        ..RecoveryMessage::default()
    }
}

/// What a carried copy of a result can be recognised by, strongest first.
///
/// Calls sharing an id can share a uid too, so a full `call|item` id outranks
/// it and the name counts beside each.
fn reply_keys(row: &RecoveryMessage) -> [Option<ReplyKey>; 6] {
    let uid = row.tool_call_uid.as_deref().filter(|uid| !uid.is_empty());
    let call_id = row.tool_call_id.as_deref().filter(|id| !id.is_empty());
    let name = row_result_name(row);
    let full = call_id.filter(|id| id.contains('|'));
    let pair = |left: Option<&str>, right: Option<&str>| {
        left.zip(right)
            .map(|(left, right)| ReplyKey::Pair(left.to_owned(), right.to_owned()))
    };
    let single = |value: Option<&str>| value.map(|value| ReplyKey::Single(value.to_owned()));
    [
        pair(full, name),
        single(full),
        pair(uid, name),
        single(uid),
        pair(call_id, name),
        single(call_id),
    ]
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ReplyKey {
    Pair(String, String),
    Single(String),
}

/// Give `row`, a copy of the unfinished result `before`, back its word, and
/// remember it under the copy's own identity: a later rotation keeping that
/// identity carries this copy, not the original, so its copy is known wherever
/// it lies.
fn restore_lost(
    row: &mut RecoveryMessage,
    before: &RecoveryMessage,
    lost: &mut BTreeMap<String, RecoveryMessage>,
) {
    // The text is the row's word: copied as stored, even when an older build
    // kept none, so the shortened copy never stands in for it. A disposition is
    // copied only where the original states one.
    row.content.clone_from(&before.content);
    if before.effect_disposition.is_some() {
        row.effect_disposition
            .clone_from(&before.effect_disposition);
    }
    if let Some(uid) = row.message_uid.as_deref().filter(|uid| !uid.is_empty()) {
        lost.insert(uid.to_owned(), row.clone());
    }
}

/// Whether two results are told apart by what each row says of itself: their
/// own ids, or (when the rotation kept the message's identity, so it kept its
/// results' too) their own uids. A call key they share cannot make them one.
fn distinct(before: &RecoveryMessage, row: &RecoveryMessage, receipts_kept: bool) -> bool {
    let mut own: Vec<(&str, &str)> = Vec::new();
    if let (Some(a), Some(b)) = (
        before.tool_call_id.as_deref().filter(|id| !id.is_empty()),
        row.tool_call_id.as_deref().filter(|id| !id.is_empty()),
    ) {
        own.push((a, b));
    }
    if receipts_kept
        && let (Some(a), Some(b)) = (
            before.message_uid.as_deref().filter(|uid| !uid.is_empty()),
            row.message_uid.as_deref().filter(|uid| !uid.is_empty()),
        )
    {
        own.push((a, b));
    }
    own.iter().any(|(a, b)| a != b)
}

/// Keep the original's word on the copies of its lost results.
///
/// Results are carried with their call and may be shortened on the way, which
/// cuts what said a reply was lost. So the original's word on those stands and
/// only a further result settles the call. The copy's text is no evidence
/// either way: a shortened result can read like a finished one. A copy keeping
/// its own identity was already given back its word; a result with an identity
/// of its own on a call that kept its identity is a later one, not a copy.
/// Order pairs only results nothing else tells apart.
fn keep_lost_replies(
    original: &Attempt,
    copy: &mut Attempt,
    lost: &mut BTreeMap<String, RecoveryMessage>,
) {
    let left_all: Vec<usize> = result_indices(&original.rows);
    let mut carried: Vec<usize> = result_indices(&copy.rows);
    let receipts_kept = original
        .names
        .iter()
        .any(|name| matches!(name, AttemptName::Message(_)) && copy.names.contains(name));

    // The same receipt, carried: pair rows sharing the original's identity
    // before a weaker key may take their copy.
    let mut left: Vec<usize> = Vec::new();
    for before in left_all {
        let Some(uid) = original.rows[before]
            .message_uid
            .as_deref()
            .filter(|uid| !uid.is_empty())
        else {
            left.push(before);
            continue;
        };
        match carried
            .iter()
            .position(|&index| copy.rows[index].message_uid.as_deref() == Some(uid))
        {
            Some(position) => {
                carried.remove(position);
            }
            None => left.push(before),
        }
    }

    // Every result a stronger key names is paired before a weaker one may take
    // its copy.
    for rank in 0..6 {
        for before in std::mem::take(&mut left) {
            let row_keys = reply_keys(&original.rows[before]);
            let Some(key) = row_keys[rank].as_ref() else {
                left.push(before);
                continue;
            };
            let position = carried.iter().position(|&index| {
                let keys = reply_keys(&copy.rows[index]);
                keys[rank].as_ref() == Some(key)
                    && !distinct(&original.rows[before], &copy.rows[index], receipts_kept)
            });
            match position {
                Some(position) => {
                    let result = carried.remove(position);
                    if row_is_unfinished(&original.rows[before]) {
                        restore_lost(&mut copy.rows[result], &original.rows[before], lost);
                    }
                }
                None => left.push(before),
            }
        }
    }
}

/// Indices of the result rows that follow an attempt's call row.
fn result_indices(rows: &[RecoveryMessage]) -> Vec<usize> {
    rows.iter()
        .enumerate()
        .skip(1)
        .filter(|(_, row)| row.role == "tool")
        .map(|(index, _)| index)
        .collect()
}

/// Let each call `segment` carried over stand for its original in `known`:
/// the copy is what a later result answers.
///
/// The original goes with its own results, which could otherwise settle an
/// identical earlier attempt; its lost replies stay on the copy. A row without
/// a name, or whose name fits several rows, replaces nothing: a call counted
/// twice costs a readback, one taken for another runs again.
#[allow(clippy::needless_range_loop)]
fn replace_carried(
    evidence: &mut Vec<Attempt>,
    known: &mut BTreeMap<AttemptName, Vec<usize>>,
    lost: &mut BTreeMap<String, RecoveryMessage>,
    mut segment: Vec<Attempt>,
) {
    let mut named: BTreeMap<AttemptName, usize> = BTreeMap::new();
    for attempt in &segment {
        for name in &attempt.names {
            *named.entry(name.clone()).or_insert(0) += 1;
        }
    }
    for copy_index in 0..segment.len() {
        let original_index = segment[copy_index].names.iter().find_map(|name| {
            if named.get(name).copied().unwrap_or(0) != 1 {
                return None;
            }
            let candidates = known.get(name)?;
            (candidates.len() == 1).then(|| candidates[0])
        });
        let Some(original_index) = original_index else {
            continue;
        };
        if original_index >= evidence.len() {
            continue;
        }
        keep_lost_replies(&evidence[original_index], &mut segment[copy_index], lost);
        let original_names = evidence[original_index].names.clone();
        for name in &original_names {
            if let Some(candidates) = known.get_mut(name) {
                candidates.retain(|index| *index != original_index);
            }
        }
        if let Some(copy) = segment.get_mut(copy_index) {
            for name in original_names {
                if !copy.names.contains(&name) {
                    copy.names.push(name);
                }
            }
        }
        if let Some(original) = evidence.get_mut(original_index) {
            original.rows.clear();
        }
    }
    append_segment(evidence, known, segment);
}

fn append_segment(
    evidence: &mut Vec<Attempt>,
    known: &mut BTreeMap<AttemptName, Vec<usize>>,
    segment: Vec<Attempt>,
) {
    for attempt in segment {
        let index = evidence.len();
        for name in &attempt.names {
            known.entry(name.clone()).or_default().push(index);
        }
        evidence.push(attempt);
    }
}

fn nonempty(value: Option<&str>) -> Option<&str> {
    value.filter(|value| !value.is_empty())
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::assert_is_empty,
    clippy::too_many_lines,
    clippy::cognitive_complexity
)]
mod tests {
    use super::*;

    const WRITE: (&str, &str) = ("remote_submit", "{\"ticket\": \"T-1\"}");
    const OTHER_WRITE: (&str, &str) = ("remote_submit", "{\"ticket\": \"T-2\"}");
    const WRITE_ZERO: (&str, &str) = ("remote_submit", "{\"ticket\": \"T-0\"}");
    const WRITE_ONE: (&str, &str) = ("remote_submit", "{\"ticket\": \"T-1\"}");
    const READ: (&str, &str) = ("read_file", "{\"path\": \"a.md\"}");
    const OTHER_READ: (&str, &str) = ("read_file", "{\"path\": \"b.md\"}");
    const LOST: &str = "{\"error\": \"connection closed\", \"outcome_uncertain\": true}";
    const DONE: &str = "{\"result\": \"step\"}";
    const SHORT: &str = "[Old tool output cleared to save context space]";
    const READ_NAME: &str = "read_file";

    #[derive(Default)]
    struct Store {
        windows: BTreeMap<String, Vec<String>>,
        owners: BTreeMap<String, String>,
        rows: BTreeMap<String, Vec<ArchivedMessage>>,
    }

    impl ArchiveSegmentStore for Store {
        type Error = String;

        fn lineage(&mut self, session_id: &str) -> Result<Vec<String>, Self::Error> {
            Ok(self
                .windows
                .get(session_id)
                .cloned()
                .unwrap_or_else(|| vec![session_id.to_owned()]))
        }

        fn subagent_id(&mut self, session_id: &str) -> Result<Option<String>, Self::Error> {
            Ok(self.owners.get(session_id).cloned())
        }

        fn read_display(&mut self, session_id: &str) -> Result<Vec<ArchivedMessage>, Self::Error> {
            Ok(self.rows.get(session_id).cloned().unwrap_or_default())
        }
    }

    fn wire_call(id: &str, spec: (&str, &str)) -> RecoveryToolCall {
        RecoveryToolCall {
            id: Some(id.to_owned()),
            name: Some(spec.0.to_owned()),
            arguments: Some(Value::String(spec.1.to_owned())),
            ..RecoveryToolCall::default()
        }
    }

    fn item_call(id: &str, item: &str, spec: (&str, &str)) -> RecoveryToolCall {
        RecoveryToolCall {
            response_item_id: Some(item.to_owned()),
            ..wire_call(id, spec)
        }
    }

    fn assistant_row(calls: Vec<RecoveryToolCall>) -> RecoveryMessage {
        RecoveryMessage {
            role: "assistant".to_owned(),
            content: Some(String::new()),
            tool_calls: calls,
            ..RecoveryMessage::default()
        }
    }

    fn user_row(content: &str) -> RecoveryMessage {
        RecoveryMessage {
            role: "user".to_owned(),
            content: Some(content.to_owned()),
            ..RecoveryMessage::default()
        }
    }

    fn note_row(role: &str, content: &str) -> RecoveryMessage {
        RecoveryMessage {
            role: role.to_owned(),
            content: Some(content.to_owned()),
            ..RecoveryMessage::default()
        }
    }

    fn reply_row(call_id: &str, content: &str) -> RecoveryMessage {
        RecoveryMessage {
            role: "tool".to_owned(),
            tool_call_id: Some(call_id.to_owned()),
            content: Some(content.to_owned()),
            ..RecoveryMessage::default()
        }
    }

    fn with_message_uid(mut row: RecoveryMessage, uid: &str) -> RecoveryMessage {
        row.message_uid = Some(uid.to_owned());
        row
    }

    fn with_call_uid(mut row: RecoveryMessage, uid: &str) -> RecoveryMessage {
        row.tool_call_uid = Some(uid.to_owned());
        row
    }

    fn with_result_name(mut row: RecoveryMessage, field: &str, name: &str) -> RecoveryMessage {
        if field == "tool_name" {
            row.tool_name = Some(name.to_owned());
        } else {
            row.name = Some(name.to_owned());
        }
        row
    }

    /// `_tool_call_uids` naming one uid for the whole call id, as the store
    /// keeps it: every occurrence of that id shares the uid, and so do their
    /// replies (upstream `one_uid=True`).
    fn with_one_uid(mut row: RecoveryMessage, call_id: &str, uid: &str) -> RecoveryMessage {
        row.tool_call_uids
            .insert(call_id.to_owned(), Value::String(uid.to_owned()));
        row
    }

    /// `_tool_call_uids` spelling the uids out per occurrence, in call order.
    fn with_occurrence_uids(
        mut row: RecoveryMessage,
        call_id: &str,
        uids: &[&str],
    ) -> RecoveryMessage {
        row.tool_call_uids.insert(
            call_id.to_owned(),
            Value::Array(
                uids.iter()
                    .map(|uid| Value::String((*uid).to_owned()))
                    .collect(),
            ),
        );
        row
    }

    #[allow(clippy::unnecessary_wraps)]
    fn label(spec: (&str, &str)) -> Option<CallLabel> {
        Some(CallLabel {
            tool: spec.0.to_owned(),
            arguments: spec.1.to_owned(),
        })
    }

    fn spec_pair(spec: (&str, &str)) -> (String, String) {
        (spec.0.to_owned(), spec.1.to_owned())
    }

    fn pending_pairs(history: &[RecoveryMessage]) -> Vec<(String, String)> {
        pending_calls(history)
            .into_iter()
            .map(|pending| {
                let name = pending.call.name.clone().unwrap_or_default();
                let arguments = match pending.call.arguments.as_ref() {
                    Some(Value::String(encoded)) => encoded.clone(),
                    _ => String::new(),
                };
                (name, arguments)
            })
            .collect()
    }

    /// A shortened copy of a result row: the store keeps the word of an
    /// unfinished original as its own disposition.
    fn shortened(row: &RecoveryMessage) -> RecoveryMessage {
        RecoveryMessage {
            content: Some(SHORT.to_owned()),
            effect_disposition: row_is_unfinished(row).then_some("unknown".to_owned()),
            ..row.clone()
        }
    }

    fn archived(message: RecoveryMessage) -> ArchivedMessage {
        ArchivedMessage {
            message,
            timestamp: None,
        }
    }

    /// Rotate `from` into `to`, handing over exactly `carried` (identity kept)
    /// behind a summary row.
    fn carry(store: &mut Store, from: &str, to: &str, carried: Vec<RecoveryMessage>) {
        store
            .windows
            .insert(to.to_owned(), vec![to.to_owned(), from.to_owned()]);
        store.owners.insert(from.to_owned(), "child".to_owned());
        let mut rows = vec![user_row("SUMMARY")];
        rows.extend(carried);
        store
            .rows
            .insert(to.to_owned(), rows.into_iter().map(archived).collect());
    }

    fn named_row(calls: &[(&str, Option<&str>, (&str, &str))]) -> RecoveryMessage {
        assistant_row(
            calls
                .iter()
                .map(|(id, item, spec)| RecoveryToolCall {
                    response_item_id: item.map(str::to_owned),
                    ..wire_call(id, *spec)
                })
                .collect(),
        )
    }

    /// One assistant row whose calls all have id `c`, then replies for the
    /// calls at `order` (as stored), each saying `contents[index]`.
    fn sibling_history(
        calls: &[(&str, &str)],
        order: &[usize],
        contents: &[&str],
        uid: Option<&str>,
        name_field: Option<&str>,
    ) -> Vec<RecoveryMessage> {
        let mut assistant = assistant_row(calls.iter().map(|spec| wire_call("c", *spec)).collect());
        if let Some(uid) = uid {
            assistant = with_one_uid(assistant, "c", uid);
        }
        let mut rows = vec![assistant];
        for &index in order {
            let mut row = reply_row("c", contents[index]);
            if let Some(uid) = uid {
                row = with_call_uid(row, uid);
            }
            if let Some(field) = name_field {
                row = with_result_name(row, field, calls[index].0);
            }
            rows.push(row);
        }
        rows
    }

    #[test]
    fn a_result_of_calls_sharing_an_id_is_labelled_only_with_what_is_certain() {
        struct Case {
            batch: RecoveryMessage,
            reply: RecoveryMessage,
            expected: Option<(&'static str, &'static str)>,
        }
        let plain = reply_row("c1", "ok");
        let cases = vec![
            // only call
            Case {
                batch: assistant_row(vec![wire_call("c1", WRITE)]),
                reply: plain.clone(),
                expected: Some(WRITE),
            },
            // write by name
            Case {
                batch: assistant_row(vec![wire_call("c1", WRITE), wire_call("c1", READ)]),
                reply: with_result_name(plain.clone(), "tool_name", WRITE.0),
                expected: Some(WRITE),
            },
            // read by name
            Case {
                batch: assistant_row(vec![wire_call("c1", WRITE), wire_call("c1", READ)]),
                reply: with_result_name(plain.clone(), "name", READ.0),
                expected: Some(READ),
            },
            // by uid
            Case {
                batch: with_occurrence_uids(
                    assistant_row(vec![wire_call("c1", WRITE), wire_call("c1", OTHER_WRITE)]),
                    "c1",
                    &["u1", "u2"],
                ),
                reply: with_call_uid(plain.clone(), "u1"),
                expected: Some(WRITE),
            },
            // by item id
            Case {
                batch: assistant_row(vec![
                    item_call("c1", "fc_1", WRITE),
                    item_call("c1", "fc_2", OTHER_WRITE),
                ]),
                reply: reply_row("c1|fc_1", "ok"),
                expected: Some(WRITE),
            },
            // identical calls
            Case {
                batch: assistant_row(vec![wire_call("c1", WRITE), wire_call("c1", WRITE)]),
                reply: plain.clone(),
                expected: Some(WRITE),
            },
            // same name
            Case {
                batch: assistant_row(vec![wire_call("c1", READ), wire_call("c1", OTHER_READ)]),
                reply: with_result_name(plain.clone(), "tool_name", READ_NAME),
                expected: Some((READ.0, "")),
            },
            // write first
            Case {
                batch: assistant_row(vec![wire_call("c1", WRITE), wire_call("c1", READ)]),
                reply: plain.clone(),
                expected: None,
            },
            // read first
            Case {
                batch: assistant_row(vec![wire_call("c1", READ), wire_call("c1", WRITE)]),
                reply: plain.clone(),
                expected: None,
            },
            // contradicts both
            Case {
                batch: assistant_row(vec![wire_call("c1", WRITE), wire_call("c1", OTHER_WRITE)]),
                reply: with_result_name(plain, "tool_name", READ_NAME),
                expected: None,
            },
        ];
        for case in cases {
            let rows = vec![
                assistant_row(vec![wire_call("c1", OTHER_READ)]),
                reply_row("c1", "ok"),
                case.batch,
                case.reply,
                assistant_row(vec![wire_call("c1", OTHER_WRITE)]),
                reply_row("c1", "ok"),
            ];
            let labels = calls_for_rows(&rows);
            assert_eq!(labels[0], None);
            assert_eq!(labels[1], label(OTHER_READ));
            assert_eq!(labels[2], None);
            assert_eq!(labels[3], case.expected.and_then(label));
            assert_eq!(labels[4], None);
            assert_eq!(labels[5], label(OTHER_WRITE));
        }
    }

    #[test]
    fn a_lost_write_stays_uncertain_after_shortening_and_restart() {
        for calls in [[WRITE, READ], [READ, WRITE]] {
            for replies in [vec![0_usize], vec![1], vec![0, 1], vec![1, 0]] {
                for named in [true, false] {
                    let mut rows = vec![
                        user_row("go"),
                        assistant_row(calls.iter().map(|spec| wire_call("c1", *spec)).collect()),
                    ];
                    for &index in &replies {
                        let content = if calls[index].0 == WRITE.0 {
                            LOST
                        } else {
                            "ok"
                        };
                        let mut row = reply_row("c1", content);
                        if named {
                            row = with_result_name(row, "tool_name", calls[index].0);
                        }
                        rows.push(row);
                    }
                    rows.extend([
                        note_row("assistant", "a"),
                        user_row("b"),
                        note_row("assistant", "c"),
                    ]);
                    let mut shortened_rows = Vec::new();
                    for row in &rows {
                        if row.role == "tool" {
                            shortened_rows.push(shortened(row));
                        } else {
                            shortened_rows.push(row.clone());
                        }
                    }
                    assert_eq!(
                        pending_pairs(&shortened_rows),
                        pending_pairs(&rows),
                        "calls={calls:?} replies={replies:?} named={named}"
                    );
                    // A named reply settles the sibling it names; without
                    // names, the write's lost reply keeps the whole shared set
                    // pending.
                    let expected: Vec<(String, String)> = calls
                        .iter()
                        .enumerate()
                        .filter(|(index, _)| {
                            if named {
                                calls[*index].0 == WRITE.0 || !replies.contains(index)
                            } else {
                                true
                            }
                        })
                        .map(|(_, spec)| spec_pair(*spec))
                        .collect();
                    assert_eq!(
                        pending_pairs(&rows),
                        expected,
                        "calls={calls:?} replies={replies:?} named={named}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_result_is_labelled_for_archiving_although_a_sibling_read_an_archive_back() {
        // An earlier result was pruned to `archive/s-0.txt`, which the sibling
        // call reads back. The finished write is still archived: named on the
        // row it is labelled for itself, and unnamed the row proves no call at
        // all rather than the read-back.
        let read_back = (READ.0, "{\"path\": \"archive/s-0.txt\"}");
        for named in [true, false] {
            let batch = assistant_row(vec![wire_call("c1", WRITE), wire_call("c1", read_back)]);
            let mut reply = reply_row("c1", DONE);
            if named {
                reply = with_result_name(reply, "tool_name", WRITE.0);
            }
            let labels = calls_for_rows(&[batch, reply]);
            assert_ne!(labels[1], label(read_back), "named={named}");
            let expected = if named { label(WRITE) } else { None };
            assert_eq!(labels[1], expected, "named={named}");
        }
    }

    #[test]
    fn folding_two_messages_that_reuse_an_id_keeps_each_result_its_own() {
        // The replay repair folds the two rows into one assistant row whose map
        // spells the uids out per occurrence: each result still answers its own
        // call, so the write's result is the one archived.
        for named in [true, false] {
            for read_first in [false, true] {
                let batch = with_occurrence_uids(
                    assistant_row(vec![wire_call("c1", WRITE), wire_call("c1", READ)]),
                    "c1",
                    &["u1", "u2"],
                );
                let mut done = with_call_uid(reply_row("c1", DONE), "u1");
                let mut read_back = with_call_uid(reply_row("c1", "earlier output"), "u2");
                if named {
                    done = with_result_name(done, "tool_name", WRITE.0);
                    read_back = with_result_name(read_back, "tool_name", READ.0);
                }
                let mut rows = vec![user_row("go"), batch];
                if read_first {
                    rows.push(read_back);
                    rows.push(done);
                } else {
                    rows.push(done);
                    rows.push(read_back);
                }
                let labels = calls_for_rows(&rows);
                let done_at = rows
                    .iter()
                    .position(|row| row.content.as_deref() == Some(DONE))
                    .unwrap_or_default();
                let case = format!("named={named} read_first={read_first}");
                assert_eq!(labels[done_at], label(WRITE), "{case}");
                assert_eq!(labels[5 - done_at], label(READ), "{case}");
            }
        }
    }

    #[test]
    fn a_composite_id_is_looked_up_in_one_order_in_every_process() {
        for n in 0..40 {
            let left = format!("c{n}");
            let right = format!("g{n}");
            let rows = vec![
                named_row(&[
                    (left.as_str(), Some(format!("f{n}").as_str()), WRITE),
                    (format!("d{n}").as_str(), Some(right.as_str()), READ),
                ]),
                reply_row(&format!("{left}|{right}"), "ok"),
            ];
            assert_eq!(calls_for_rows(&rows)[1], label(WRITE), "n={n}");
        }
        for n in 0..40 {
            let whole = format!("c{n}|f{n}");
            let rows = vec![
                named_row(&[(whole.as_str(), None, WRITE)]),
                named_row(&[(format!("c{n}").as_str(), None, READ)]),
                reply_row(&whole, "ok"),
            ];
            // The id exactly as stored beats either half.
            assert_eq!(calls_for_rows(&rows)[2], label(WRITE), "n={n}");
        }
    }

    #[test]
    fn a_composite_id_names_the_newest_call_carrying_a_part_of_it() {
        for item in ["a1", "fc_1", "zz_1"] {
            for n in 0..40 {
                let older = named_row(&[("toolu_1", Some(item), READ)]);
                let newer = named_row(&[("toolu_1", None, WRITE)]);
                let rows = vec![older, newer, reply_row(&format!("toolu_1|{item}"), "ok")];
                assert_eq!(calls_for_rows(&rows)[2], label(WRITE), "n={n}");
            }
            let exact = named_row(&[(format!("toolu_1|{item}").as_str(), None, READ)]);
            let newer = named_row(&[("toolu_1", None, WRITE)]);
            let rows = vec![exact, newer, reply_row(&format!("toolu_1|{item}"), "ok")];
            // The id as stored still wins.
            assert_eq!(calls_for_rows(&rows)[2], label(READ));
        }
    }

    #[test]
    fn a_named_reply_settles_only_the_sibling_it_names() {
        for name_field in ["tool_name", "name"] {
            for uid in [None, Some("u1")] {
                for calls in [[WRITE, READ], [READ, WRITE]] {
                    for order in [vec![0_usize], vec![1], vec![0, 1], vec![1, 0]] {
                        for written in ["ok", LOST] {
                            let contents: Vec<&str> = calls
                                .iter()
                                .map(|spec| if *spec == WRITE { written } else { "ok" })
                                .collect();
                            let history =
                                sibling_history(&calls, &order, &contents, uid, Some(name_field));
                            let mut settled = [false; 2];
                            for &index in &order {
                                settled[index] = calls[index].0 == READ_NAME || written == "ok";
                            }
                            let expected: Vec<(String, String)> = calls
                                .iter()
                                .enumerate()
                                .filter(|(index, _)| !settled[*index])
                                .map(|(_, spec)| spec_pair(*spec))
                                .collect();
                            assert_eq!(
                                pending_pairs(&history),
                                expected,
                                "field={name_field} uid={uid:?} calls={calls:?} order={order:?} written={written}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_reply_that_different_siblings_could_own_settles_neither_until_all_are_answered() {
        for calls in [
            [WRITE, OTHER_WRITE],
            [OTHER_WRITE, WRITE],
            [WRITE, READ],
            [READ, WRITE],
        ] {
            for order in [vec![0_usize], vec![1], vec![0, 1], vec![1, 0]] {
                for lost in [None, Some(0_usize), Some(1)] {
                    let contents: Vec<&str> = (0..2)
                        .map(|index| if lost == Some(index) { LOST } else { "ok" })
                        .collect();
                    let history = sibling_history(&calls, &order, &contents, None, None);
                    let all_done = order.len() == 2 && lost.is_none();
                    let expected: Vec<(String, String)> = if all_done {
                        Vec::new()
                    } else {
                        calls.iter().map(|spec| spec_pair(*spec)).collect()
                    };
                    assert_eq!(
                        pending_pairs(&history),
                        expected,
                        "calls={calls:?} order={order:?} lost={lost:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_full_composite_id_names_one_sibling() {
        for answered in [0_usize, 1] {
            let specs = [WRITE, OTHER_WRITE];
            let calls = [
                item_call("c", "fc_0", specs[0]),
                item_call("c", "fc_1", specs[1]),
            ];
            let rows = vec![
                assistant_row(calls.to_vec()),
                reply_row(&format!("c|fc_{answered}"), "ok"),
            ];
            let expected = spec_pair(specs[1 - answered]);
            assert_eq!(pending_pairs(&rows), [expected], "answered={answered}");
        }
    }

    #[test]
    fn a_carried_call_with_a_new_uid_is_still_one_attempt() {
        for late in [None, Some(LOST), Some(DONE)] {
            let old = vec![with_message_uid(
                with_one_uid(
                    assistant_row(vec![wire_call("call_1", WRITE)]),
                    "call_1",
                    "u1",
                ),
                "m1",
            )];
            let mut carried = vec![with_message_uid(
                with_one_uid(
                    assistant_row(vec![wire_call("call_1", WRITE)]),
                    "call_1",
                    "u2",
                ),
                "m1",
            )];
            if let Some(content) = late {
                carried.push(with_call_uid(reply_row("call_1", content), "u2"));
            }
            let mut store = Store::default();
            carry(&mut store, "child-old", "tip", carried);
            store.rows.insert(
                "child-old".to_owned(),
                old.into_iter().map(archived).collect(),
            );
            let evidence = saved_transcript(&mut store, "child", "tip").unwrap_or_default();
            assert_eq!(
                evidence.len(),
                2 + usize::from(late.is_some()),
                "late={late:?}"
            );
            let mut expected = Vec::new();
            if !matches!(late, Some(DONE)) {
                expected.push(spec_pair(WRITE));
            }
            assert_eq!(pending_pairs(&evidence), expected, "late={late:?}");
        }
    }

    #[test]
    fn identical_attempts_without_identity_never_merge_or_settle_each_other() {
        let call = assistant_row(vec![wire_call("call_1", WRITE)]);
        let old = vec![call.clone(), reply_row("call_1", LOST)];
        let new = vec![call, reply_row("call_1", LOST)];
        let mut store = Store::default();
        carry(&mut store, "child-old", "tip", new);
        store.rows.insert(
            "child-old".to_owned(),
            old.into_iter().map(archived).collect(),
        );
        let evidence = saved_transcript(&mut store, "child", "tip").unwrap_or_default();
        assert_eq!(evidence.len(), 5);
        assert_eq!(
            pending_pairs(&evidence),
            [spec_pair(WRITE), spec_pair(WRITE)]
        );
    }

    #[test]
    fn an_attempt_identity_follows_its_call_through_rotations() {
        let old = vec![
            with_message_uid(
                with_one_uid(
                    assistant_row(vec![wire_call("call_1", WRITE)]),
                    "call_1",
                    "u1",
                ),
                "m1",
            ),
            with_call_uid(reply_row("call_1", LOST), "u1"),
        ];
        let mid = vec![with_message_uid(
            with_one_uid(
                assistant_row(vec![wire_call("call_1", WRITE)]),
                "call_1",
                "u2",
            ),
            "m1",
        )];
        let tip = vec![with_message_uid(
            with_one_uid(
                assistant_row(vec![wire_call("call_1", WRITE)]),
                "call_1",
                "u3",
            ),
            "m1",
        )];
        let mut store = Store::default();
        carry(&mut store, "child-old", "child-mid", mid);
        carry(&mut store, "child-mid", "tip", tip);
        store.rows.insert(
            "child-old".to_owned(),
            old.into_iter().map(archived).collect(),
        );
        let evidence = saved_transcript(&mut store, "child", "tip").unwrap_or_default();
        assert_eq!(
            evidence
                .iter()
                .filter(|row| row.role == "assistant")
                .count(),
            1,
            "the rotations carry one attempt, not three"
        );
        assert_eq!(pending_pairs(&evidence), vec![spec_pair(WRITE)]);
    }

    #[test]
    fn a_shortened_copy_never_settles_the_lost_reply_it_was_cut_from() {
        for keep_message_uids in [true, false] {
            for keep_call_uids in [true, false] {
                for (first, typed, late) in [
                    (LOST, false, None),
                    (DONE, true, None),
                    (LOST, false, Some(DONE)),
                    (DONE, false, None),
                ] {
                    let replaced = keep_message_uids || keep_call_uids;
                    let mut old_call = assistant_row(vec![wire_call("call_1", WRITE)]);
                    let mut old_reply = reply_row("call_1", first);
                    if typed {
                        old_reply.effect_disposition = Some("unknown".to_owned());
                    }
                    if keep_call_uids {
                        old_call = with_one_uid(old_call, "call_1", "u1");
                        old_reply = with_call_uid(old_reply, "u1");
                    }
                    if keep_message_uids {
                        old_call = with_message_uid(old_call, "m1");
                        old_reply = with_message_uid(old_reply, "m1r1");
                    }
                    let mut new_call = assistant_row(vec![wire_call("call_1", WRITE)]);
                    if keep_call_uids {
                        new_call = with_one_uid(new_call, "call_1", "u1");
                    }
                    if keep_message_uids {
                        new_call = with_message_uid(new_call, "m1");
                    }
                    let mut copy_reply = reply_row("call_1", SHORT);
                    if keep_call_uids {
                        copy_reply = with_call_uid(copy_reply, "u1");
                    }
                    if keep_message_uids {
                        copy_reply = with_message_uid(copy_reply, "m1r1");
                    }
                    let mut carried = vec![new_call, copy_reply];
                    if let Some(content) = late {
                        let mut late_reply = reply_row("call_1", content);
                        if keep_call_uids {
                            late_reply = with_call_uid(late_reply, "u1");
                        }
                        if keep_message_uids {
                            late_reply = with_message_uid(late_reply, "m1late");
                        }
                        carried.push(late_reply);
                    }
                    let mut store = Store::default();
                    carry(&mut store, "child-old", "tip", carried);
                    store.rows.insert(
                        "child-old".to_owned(),
                        vec![old_call, old_reply]
                            .into_iter()
                            .map(archived)
                            .collect(),
                    );
                    let evidence = saved_transcript(&mut store, "child", "tip").unwrap_or_default();
                    let settles = match (first, typed, replaced) {
                        (DONE, false, _) => true,
                        (LOST, _, true) => late == Some(DONE),
                        _ => false,
                    };
                    let mut expected = Vec::new();
                    if !settles {
                        expected.push(spec_pair(WRITE));
                    }
                    assert_eq!(
                        pending_pairs(&evidence),
                        expected,
                        "messages={keep_message_uids} calls={keep_call_uids} first={first} typed={typed} late={late:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn each_lost_reply_of_calls_sharing_an_id_survives_shortening() {
        let calls = vec![wire_call("call_1", WRITE), wire_call("call_1", OTHER_WRITE)];
        let old = vec![
            user_row("file both"),
            with_message_uid(
                with_one_uid(assistant_row(calls.clone()), "call_1", "u1"),
                "m1",
            ),
            with_message_uid(with_call_uid(reply_row("call_1", LOST), "u1"), "m1r1"),
            with_message_uid(with_call_uid(reply_row("call_1", LOST), "u1"), "m1r2"),
        ];
        let carried = vec![
            with_message_uid(with_one_uid(assistant_row(calls), "call_1", "u1"), "m1"),
            with_message_uid(with_call_uid(reply_row("call_1", SHORT), "u1"), "m1r1"),
            with_message_uid(with_call_uid(reply_row("call_1", SHORT), "u1"), "m1r2"),
        ];
        let mut store = Store::default();
        carry(&mut store, "child-old", "tip", carried);
        store.rows.insert(
            "child-old".to_owned(),
            old.into_iter().map(archived).collect(),
        );
        let evidence = saved_transcript(&mut store, "child", "tip").unwrap_or_default();
        assert_eq!(
            pending_pairs(&evidence),
            [spec_pair(WRITE), spec_pair(OTHER_WRITE)]
        );
    }

    #[test]
    fn a_legacy_write_with_an_earlier_ones_time_is_never_taken_for_it() {
        let call = assistant_row(vec![wire_call("call_1", WRITE)]);
        let rows = vec![
            call.clone(),
            reply_row("call_1", LOST),
            call,
            reply_row("call_1", LOST),
        ];
        assert_eq!(pending_pairs(&rows), [spec_pair(WRITE), spec_pair(WRITE)]);
        let mut with_late = rows;
        with_late.push(reply_row("call_1", DONE));
        // The late reply reaches only the nearest row, never the earlier one.
        assert_eq!(pending_pairs(&with_late), [spec_pair(WRITE)]);
    }

    #[test]
    fn a_lost_reply_stays_with_its_own_call_when_siblings_share_an_id() {
        let specs = [WRITE, READ];
        for calls_order in [[0_usize, 1], [1, 0]] {
            for stored in [[0_usize, 1], [1, 0]] {
                for copied in [[0_usize, 1], [1, 0]] {
                    for written in [LOST, DONE] {
                        for one_uid in [false, true] {
                            let calls: Vec<RecoveryToolCall> = calls_order
                                .iter()
                                .map(|&i| wire_call("call_1", specs[i]))
                                .collect();
                            let mut old_call = assistant_row(calls.clone());
                            if one_uid {
                                old_call = with_one_uid(old_call, "call_1", "u1");
                            }
                            let mut old_rows =
                                vec![user_row("file it"), with_message_uid(old_call, "m1")];
                            let mut replies = Vec::new();
                            for (position, &i) in stored.iter().enumerate() {
                                let mut reply =
                                    reply_row("call_1", if i == 0 { written } else { DONE });
                                reply = with_result_name(reply, "tool_name", specs[i].0);
                                reply = with_message_uid(reply, &format!("m1r{position}"));
                                if one_uid {
                                    reply = with_call_uid(reply, "u1");
                                }
                                replies.push(reply);
                            }
                            old_rows.extend(replies.clone());
                            let mut copy_call = assistant_row(calls);
                            if one_uid {
                                copy_call = with_one_uid(copy_call, "call_1", "u1");
                            }
                            let mut carried = vec![with_message_uid(copy_call, "m1")];
                            for &i in &copied {
                                let position =
                                    stored.iter().position(|&s| s == i).unwrap_or_default();
                                carried.push(shortened(&replies[position]));
                            }
                            let mut store = Store::default();
                            carry(&mut store, "child-old", "tip", carried);
                            store.rows.insert(
                                "child-old".to_owned(),
                                old_rows.into_iter().map(archived).collect(),
                            );
                            let evidence =
                                saved_transcript(&mut store, "child", "tip").unwrap_or_default();
                            let mut expected = Vec::new();
                            if written == LOST {
                                expected.push(spec_pair(WRITE));
                            }
                            assert_eq!(
                                pending_pairs(&evidence),
                                expected,
                                "calls_order={calls_order:?} stored={stored:?} copied={copied:?} written={written} one_uid={one_uid}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_item_id_on_a_reply_outranks_the_uid_two_writes_share() {
        for named in [true, false] {
            for stored in [[0_usize, 1], [1, 0]] {
                for copied in [vec![0_usize, 1], vec![1, 0], vec![0], vec![1]] {
                    let calls = vec![
                        item_call("call_1", "fc_0", WRITE_ZERO),
                        item_call("call_1", "fc_1", WRITE_ONE),
                    ];
                    let mut old_rows = vec![user_row("file both")];
                    old_rows.push(with_message_uid(
                        with_one_uid(assistant_row(calls.clone()), "call_1", "u1"),
                        "m1",
                    ));
                    let mut replies = Vec::new();
                    for (position, &i) in stored.iter().enumerate() {
                        let mut reply =
                            reply_row(&format!("call_1|fc_{i}"), if i == 0 { LOST } else { DONE });
                        reply = with_result_name(reply, "tool_name", WRITE_ZERO.0);
                        reply =
                            with_message_uid(with_call_uid(reply, "u1"), &format!("m1r{position}"));
                        replies.push(reply);
                    }
                    old_rows.extend(replies.clone());
                    let mut carried = vec![with_message_uid(
                        with_one_uid(assistant_row(calls), "call_1", "u1"),
                        "m1",
                    )];
                    for &i in &copied {
                        let position = stored.iter().position(|&s| s == i).unwrap_or_default();
                        carried.push(shortened(&replies[position]));
                    }
                    let mut store = Store::default();
                    carry(&mut store, "child-old", "tip", carried);
                    store.rows.insert(
                        "child-old".to_owned(),
                        old_rows.into_iter().map(archived).collect(),
                    );
                    let evidence = saved_transcript(&mut store, "child", "tip").unwrap_or_default();
                    let pending = pending_pairs(&evidence);
                    assert!(
                        pending.contains(&spec_pair(WRITE_ZERO)),
                        "named={named} stored={stored:?} copied={copied:?} pending={pending:?}"
                    );
                    assert_eq!(
                        pending.contains(&spec_pair(WRITE_ONE)),
                        !copied.contains(&1),
                        "named={named} stored={stored:?} copied={copied:?} pending={pending:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_later_reply_to_a_carried_call_is_its_own_receipt_not_the_lost_one() {
        for late in [None, Some(DONE)] {
            let old = vec![
                with_message_uid(
                    with_one_uid(
                        assistant_row(vec![wire_call("call_1", WRITE)]),
                        "call_1",
                        "u1",
                    ),
                    "m1",
                ),
                with_message_uid(with_call_uid(reply_row("call_1", LOST), "u1"), "m1r1"),
            ];
            let mut carried = vec![with_message_uid(
                with_one_uid(
                    assistant_row(vec![wire_call("call_1", WRITE)]),
                    "call_1",
                    "u1",
                ),
                "m1",
            )];
            if let Some(content) = late {
                carried.push(with_message_uid(
                    with_call_uid(reply_row("call_1", content), "u1"),
                    "m1r2",
                ));
            }
            let mut store = Store::default();
            carry(&mut store, "child-old", "tip", carried);
            store.rows.insert(
                "child-old".to_owned(),
                old.into_iter().map(archived).collect(),
            );
            let evidence = saved_transcript(&mut store, "child", "tip").unwrap_or_default();
            let mut expected = Vec::new();
            if late.is_none() {
                expected.push(spec_pair(WRITE));
            }
            assert_eq!(pending_pairs(&evidence), expected, "late={late:?}");
            let reply_uids: Vec<&str> = evidence
                .iter()
                .filter(|row| row.role == "tool")
                .filter_map(|row| row.message_uid.as_deref())
                .collect();
            if late.is_some() {
                assert_eq!(
                    reply_uids,
                    ["m1r2"],
                    "the later reply keeps its own receipt"
                );
            }
        }
    }

    #[test]
    fn a_shortened_lost_reply_keeps_its_word_wherever_it_is_carried() {
        let calls = vec![wire_call("call_1", WRITE)];
        let old = vec![
            user_row("file T-1"),
            with_message_uid(
                with_one_uid(assistant_row(calls.clone()), "call_1", "u1"),
                "m1",
            ),
            with_message_uid(with_call_uid(reply_row("call_1", LOST), "u1"), "m1r1"),
        ];

        // Carried with its call, a note folded between them.
        let carried = vec![
            with_message_uid(
                with_one_uid(assistant_row(calls.clone()), "call_1", "u1"),
                "m1",
            ),
            note_row("system", "note"),
            with_message_uid(with_call_uid(reply_row("call_1", SHORT), "u1"), "m1r1"),
        ];
        let mut store = Store::default();
        carry(&mut store, "child-old", "tip", carried);
        store.rows.insert(
            "child-old".to_owned(),
            old.clone().into_iter().map(archived).collect(),
        );
        let evidence = saved_transcript(&mut store, "child", "tip").unwrap_or_default();
        assert_eq!(pending_pairs(&evidence), [spec_pair(WRITE)]);
        let note_at = evidence
            .iter()
            .position(|row| row.role == "system")
            .unwrap_or_default();
        assert!(
            evidence[..note_at]
                .iter()
                .any(|row| row.role == "assistant")
                && evidence[note_at..].iter().any(|row| row.role == "tool"),
            "the note stays between the call and its result"
        );

        // Carried alone: the lost map gives the copy its word back.
        let alone = vec![with_message_uid(
            with_call_uid(reply_row("call_1", SHORT), "u1"),
            "m1r1",
        )];
        let mut store = Store::default();
        carry(&mut store, "child-old", "tip", alone);
        store.rows.insert(
            "child-old".to_owned(),
            old.clone().into_iter().map(archived).collect(),
        );
        let evidence = saved_transcript(&mut store, "child", "tip").unwrap_or_default();
        assert_eq!(pending_pairs(&evidence), [spec_pair(WRITE)]);

        // Carried a segment later, after the call was carried on its own.
        let mut store = Store::default();
        carry(
            &mut store,
            "child-old",
            "child-mid",
            vec![with_message_uid(
                with_one_uid(assistant_row(calls), "call_1", "u1"),
                "m1",
            )],
        );
        let later = vec![with_message_uid(
            with_call_uid(reply_row("call_1", SHORT), "u1"),
            "m1r1",
        )];
        carry(&mut store, "child-mid", "tip", later);
        store.rows.insert(
            "child-old".to_owned(),
            old.into_iter().map(archived).collect(),
        );
        let evidence = saved_transcript(&mut store, "child", "tip").unwrap_or_default();
        assert_eq!(pending_pairs(&evidence), [spec_pair(WRITE)]);
    }

    #[test]
    fn a_lost_reply_restored_by_its_call_keeps_its_word_through_a_second_rotation() {
        // The first rotation carries the call and its shortened lost reply, an
        // older build giving each copy an identity of its own: only the call
        // uid pairs the copy with the lost reply. The second keeps every
        // identity, so the copy's copy shares the restored copy's. Only a later
        // conclusive reply settles the call, and past a user turn the late
        // reply names no call at all.
        for rekeyed in [true, false] {
            for alone in [false, true] {
                for late in [None, Some(LOST), Some(DONE)] {
                    let calls = vec![wire_call("call_1", WRITE)];
                    let old = vec![
                        user_row("file T-1"),
                        with_message_uid(
                            with_one_uid(assistant_row(calls.clone()), "call_1", "u1"),
                            "m1",
                        ),
                        with_message_uid(with_call_uid(reply_row("call_1", LOST), "u1"), "m1r1"),
                    ];
                    // `uids kept` hands the same identities over; `re-keyed`
                    // mints new ones for every row of the next segment.
                    let (call_uid, copy_uid) = if rekeyed {
                        ("m2", "m2r")
                    } else {
                        ("m1", "m1r1")
                    };
                    let mid = vec![
                        with_message_uid(
                            with_one_uid(assistant_row(calls.clone()), "call_1", "u1"),
                            call_uid,
                        ),
                        with_message_uid(with_call_uid(reply_row("call_1", SHORT), "u1"), copy_uid),
                    ];
                    let mut carried = vec![with_message_uid(
                        with_one_uid(assistant_row(calls), "call_1", "u1"),
                        call_uid,
                    )];
                    if alone {
                        // A user turn between the call and the copy: past it
                        // nothing names the call a later reply answers.
                        carried.push(user_row("go on"));
                    }
                    carried.push(with_message_uid(
                        with_call_uid(reply_row("call_1", SHORT), "u1"),
                        copy_uid,
                    ));
                    if let Some(content) = late {
                        // An occurrence uid only the reply itself carries, as a
                        // build without per-call uids leaves it.
                        carried.push(with_message_uid(reply_row("call_1", content), "m2late"));
                    }
                    let mut store = Store::default();
                    carry(&mut store, "child-old", "child-mid", mid);
                    carry(&mut store, "child-mid", "tip", carried);
                    store.rows.insert(
                        "child-old".to_owned(),
                        old.into_iter().map(archived).collect(),
                    );
                    assert_eq!(
                        archive_segments_oldest_first(&mut store, "tip").unwrap_or_default(),
                        ["child-old", "child-mid", "tip"],
                        "the walk crosses both rotations"
                    );
                    let evidence = saved_transcript(&mut store, "child", "tip").unwrap_or_default();
                    let uncertain = alone || late != Some(DONE);
                    let mut expected = Vec::new();
                    if uncertain {
                        expected.push(spec_pair(WRITE));
                    }
                    assert_eq!(
                        pending_pairs(&evidence),
                        expected,
                        "rekeyed={rekeyed} alone={alone} late={late:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_uid_two_writes_share_never_pairs_replies_with_different_ids() {
        let calls = vec![
            item_call("call_1", "fc_0", WRITE_ZERO),
            item_call("call_1", "fc_1", WRITE_ONE),
        ];
        let old = vec![
            user_row("file both"),
            with_message_uid(
                with_one_uid(assistant_row(calls.clone()), "call_1", "u1"),
                "m1",
            ),
            with_message_uid(
                with_call_uid(
                    with_result_name(reply_row("fc_0", DONE), "tool_name", WRITE_ZERO.0),
                    "u1",
                ),
                "m1r0",
            ),
            with_message_uid(
                with_call_uid(
                    with_result_name(reply_row("fc_1", LOST), "tool_name", WRITE_ONE.0),
                    "u1",
                ),
                "m1r1",
            ),
        ];
        let carried = vec![
            with_message_uid(with_one_uid(assistant_row(calls), "call_1", "u1"), "m2"),
            with_message_uid(
                with_call_uid(
                    with_result_name(reply_row("fc_1", SHORT), "tool_name", WRITE_ONE.0),
                    "u1",
                ),
                "m2r1",
            ),
        ];
        let mut store = Store::default();
        carry(&mut store, "child-old", "tip", carried);
        store.rows.insert(
            "child-old".to_owned(),
            old.into_iter().map(archived).collect(),
        );
        let evidence = saved_transcript(&mut store, "child", "tip").unwrap_or_default();
        assert_eq!(
            pending_pairs(&evidence),
            [spec_pair(WRITE_ZERO), spec_pair(WRITE_ONE)]
        );
    }
}
