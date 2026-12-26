//! Effect-occurrence pairing and durable fencing for resumed subagent writes.
//!
//! A child stopped by a crash, restart, or limit can leave a mutating tool call
//! with no recorded result: it may or may not have run.  Before a resume, the
//! pending call occurrences in the saved transcript are paired with their
//! results (durable occurrence identifiers first, provider ids second), any
//! declared readback is consulted, and every call that cannot be proven absent
//! is fenced.  While fenced, an identical call from that child is refused with a
//! `blocked` receipt instead of being submitted again; reads and different
//! calls still run.
//!
//! Recorded operations store only a redacted digest of the tool and canonical
//! arguments, never the arguments themselves.  Durable records live under
//! `<profile home>/subagents/effect_fences/` and are written through the
//! symlink-refusing, owner-only path helpers in [`crate::paths`].

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::error::{HermesError, HermesResult};
use crate::paths::{
    TempFileGuard, ensure_private_dir, read_regular_string_bounded,
    sync_parent_directory_best_effort, write_private_new,
};
use crate::replay_ids::{
    MAX_REPLAY_TURNS, coalesce_tool_call_id, tool_call_id_variants, tool_result_id_variants,
};
use crate::replay_recovery::{
    MAX_BRIDGE_ARGS_BYTES, NO_EFFECT_TOOL_NAMES, RecoveryMessage, RecoveryToolCall, TOOL_CALL_NAME,
    normalize_tool_call_entries,
};
use crate::tool_outcomes::is_unfinished_tool_result;

/// Maximum serialized byte length accepted for one durable effect-fence record.
pub const MAX_EFFECT_FENCE_RECORD_BYTES: u64 = 1024 * 1024;

/// Maximum recorded operations accepted per subagent fence record and per live
/// session fence.
pub const MAX_EFFECT_FENCE_OPS: usize = 256;

/// Maximum transcript messages inspected while pairing pending tool calls.
///
/// [`pending_calls`] reads no more than this many history rows.  A longer
/// history is truncated at the bound; [`EffectFence::reconcile`] refuses a
/// truncated scan instead of fencing only part of it, while direct callers see
/// a conservative prefix in which later results cannot yet resolve an earlier
/// call.  The bound is four times the [`MAX_REPLAY_TURNS`] replay-transcript
/// limit (16_384 messages), leaving room for call and result rows plus user
/// turns.
pub const MAX_SCANNED_HISTORY_MESSAGES: usize = MAX_REPLAY_TURNS.saturating_mul(4);

/// Maximum tool-call occurrences tracked while pairing pending tool calls.
///
/// Occurrence, uid, and ordering maps allocate at most this many entries before
/// collection stops.  A history with more calls is truncated at the bound;
/// [`EffectFence::reconcile`] refuses it instead of fencing only part of it.
/// The bound is sixteen times [`MAX_EFFECT_FENCE_OPS`] (4_096 occurrences), so
/// ordinary histories with resolved calls retain headroom while hostile
/// histories stay bounded.
pub const MAX_SCANNED_OCCURRENCES: usize = MAX_EFFECT_FENCE_OPS.saturating_mul(16);

/// Maximum subagent fence records retained in memory at once.
pub const MAX_TRACKED_SUBAGENTS: usize = 256;

/// Maximum sessions holding live fences or attempt refusals in memory.
pub const MAX_TRACKED_SESSIONS: usize = 512;

/// Maximum refused tool names retained per session.
pub const MAX_REFUSED_PER_SESSION: usize = 64;

/// Maximum byte length accepted for one raw argument payload while extracting
/// underlying tool names a failed bridge batch named.
const MAX_RAW_BATCH_PARSE_BYTES: usize = 1024 * 1024;

/// Maximum nesting depth walked inside one failed bridge batch payload.
const MAX_RAW_BATCH_DEPTH: usize = 2;

/// Maximum byte length accepted for one operation, digest, or record owner field.
const MAX_EFFECT_FENCE_TEXT_BYTES: usize = 256;

/// Maximum byte length accepted for one recorded tool name.
const MAX_EFFECT_FENCE_TOOL_BYTES: usize = 128;

/// Maximum byte length accepted for one canonical operation-arguments document.
const MAX_CANONICAL_JSON_BYTES: usize = 1024 * 1024;

/// Maximum JSON nodes inspected while canonicalizing one operation.
const MAX_CANONICAL_JSON_NODES: usize = 65_536;

/// Maximum nesting depth canonicalized inside one operation-arguments
/// document.  The walk itself is iterative, so this bounds the walk's working
/// set, not the call stack.
const MAX_CANONICAL_JSON_DEPTH: usize = 4_096;

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

/// One pending tool-call occurrence from a saved transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingToolCall<'a> {
    /// Assistant tool call that has no conclusive result.
    pub call: &'a RecoveryToolCall,
    /// Stable occurrence identity within this history.
    pub occurrence: String,
}

/// One underlying mutating call extracted from a pending occurrence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UncertainEffectCall {
    /// Underlying tool name (the real call, not a `tool_call` bridge wrapper).
    pub tool: String,
    /// Underlying tool arguments (empty when unresolved).
    pub arguments: Map<String, Value>,
    /// Occurrence identity, including the bridge-batch position.
    pub occurrence: String,
    /// Fixed-size redacted fingerprint (never the payload) of raw arguments
    /// that could not be parsed or bounded: the fence then blocks every call to
    /// the tool by name instead of by digest.
    pub unresolved_fingerprint: Option<String>,
}

impl UncertainEffectCall {
    /// Whether this call's arguments cannot be trusted for digest matching.
    pub fn is_unresolved(&self) -> bool {
        self.unresolved_fingerprint.is_some()
    }
}

/// Lifecycle state of one recorded operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FenceStatus {
    /// Readback proved the operation did not take effect.
    Absent,
    /// Readback proved the operation took effect.
    Present,
    /// Readback could not prove either outcome.
    Unresolved,
    /// The owning parent explicitly released the operation.
    Approved,
}

impl FenceStatus {
    /// Lowercase wire spelling used in records and receipts.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Absent => "absent",
            Self::Present => "present",
            Self::Unresolved => "unresolved",
            Self::Approved => "approved",
        }
    }

    /// Whether this status must refuse an identical replay.
    pub const fn blocks_replay(self) -> bool {
        matches!(self, Self::Present | Self::Unresolved)
    }
}

/// How a recorded operation identifies the calls it blocks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FenceKind {
    /// The operation is identified by an exact redacted argument digest.
    #[default]
    Exact,
    /// The call's arguments exceeded the bridge or canonical bound, or failed
    /// to parse, so no trustworthy digest exists: every call to the named tool
    /// is refused until the parent approves the operation.
    OversizedUnresolved,
}

impl FenceKind {
    /// Whether this kind matches calls by exact digest only.
    pub const fn is_exact(&self) -> bool {
        matches!(self, Self::Exact)
    }
}

/// One durable fenced operation, with its redacted identity only.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FencedOperation {
    /// Occurrence-scoped operation identity.
    pub operation: String,
    /// Redacted digest of the tool and its canonical arguments.
    pub digest: String,
    /// Accepted redacted digests, including any coerced-argument spelling.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub digests: Vec<String>,
    /// Underlying tool name.
    pub tool: String,
    /// Current lifecycle state.
    pub status: FenceStatus,
    /// How this operation matches replayed calls.
    #[serde(default, skip_serializing_if = "FenceKind::is_exact")]
    pub kind: FenceKind,
}

impl FencedOperation {
    /// Status this operation must enforce.
    ///
    /// A wildcard `Absent` predates digest-less wildcard handling: no readback
    /// can prove a call with no trustworthy digest absent, so the legacy value
    /// is never trusted to release the fence.
    fn effective_status(&self) -> FenceStatus {
        if self.kind == FenceKind::OversizedUnresolved && self.status == FenceStatus::Absent {
            FenceStatus::Unresolved
        } else {
            self.status
        }
    }

    /// Rewrite a stored legacy wildcard `Absent` to `Unresolved`.
    fn normalize_legacy_wildcard(&mut self) {
        self.status = self.effective_status();
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
struct EffectFenceRecord {
    owner: String,
    subagent_id: String,
    session_id: String,
    ops: Vec<FencedOperation>,
}

impl EffectFenceRecord {
    /// Repair every stored legacy wildcard `Absent` in one record.
    fn normalize_legacy_wildcards(&mut self) {
        for operation in &mut self.ops {
            operation.normalize_legacy_wildcard();
        }
    }
}

type OperationMap = BTreeMap<String, FencedOperation>;
type SessionFences = BTreeMap<String, OperationMap>;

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

/// Why a bounded history scan stopped before pairing the whole input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScanStatus {
    /// Every message and occurrence fit inside the scan window.
    Complete,
    /// [`MAX_SCANNED_HISTORY_MESSAGES`] or [`MAX_SCANNED_OCCURRENCES`] capped
    /// the history scan.
    HistoryBound,
    /// Collecting fenceable calls reached the caller's call limit.
    CallLimit,
}

/// Return every assistant tool call in `history` that has no conclusive result.
///
/// Results pair with exactly one occurrence:
///
/// - an explicit `tool_call_uid` pairs only with an occurrence minted that uid;
///   a uid naming no open occurrence pairs nothing and never falls back to id
///   matching;
/// - a legacy result pairs with the nearest preceding assistant row naming any
///   variant of its `tool_call_id`, never across a user turn, and within that row
///   with the first still-unpaired occurrence in call order;
/// - an `effect_disposition="unknown"` result or an executor interrupt marker
///   fills its slot but leaves the occurrence pending, so a later conclusive
///   result can still resolve it.
///
/// Every ambiguity resolves toward "pending": a false pending only costs a
/// readback, while a false resolution could re-run an effect.
///
/// Pairing inspects at most [`MAX_SCANNED_HISTORY_MESSAGES`] messages and
/// tracks at most [`MAX_SCANNED_OCCURRENCES`] tool-call occurrences, so one
/// oversized or hostile history cannot allocate without limit.  A capped scan
/// returns only that prefix, which [`EffectFence::reconcile`] detects and
/// refuses instead of fencing only part of the history; within the prefix, a
/// result beyond the cap cannot resolve a retained call, so direct callers err
/// toward "pending" rather than a false resolution.
pub fn pending_calls(history: &[RecoveryMessage]) -> Vec<PendingToolCall<'_>> {
    pending_calls_bounded(history).0
}

/// Bounded form of [`pending_calls`] that also reports whether scanning
/// stopped at a history cap.
fn pending_calls_bounded(history: &[RecoveryMessage]) -> (Vec<PendingToolCall<'_>>, ScanStatus) {
    let (occurrences, status) = collect_occurrences(history);
    let mut explicit_by_message: BTreeMap<usize, BTreeSet<String>> = BTreeMap::new();
    for occurrence in &occurrences {
        if let Some(uid) = occurrence.uid.as_ref() {
            explicit_by_message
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
        let reserved = explicit_by_message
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
            pending.push(PendingToolCall {
                call: occurrence.call,
                occurrence: candidate,
            });
        }
    }
    (pending, status)
}

fn suffixed(base: &str, ordinal: usize) -> String {
    if ordinal <= 1 {
        base.to_owned()
    } else {
        format!("{base}#{ordinal}")
    }
}

#[allow(clippy::cognitive_complexity, clippy::too_many_lines)]
fn collect_occurrences(history: &[RecoveryMessage]) -> (Vec<Occurrence<'_>>, ScanStatus) {
    let mut status = if history.len() > MAX_SCANNED_HISTORY_MESSAGES {
        ScanStatus::HistoryBound
    } else {
        ScanStatus::Complete
    };
    let mut ordered: Vec<Occurrence<'_>> = Vec::new();
    let mut by_uid: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut since_user: Vec<Vec<usize>> = Vec::new();
    'messages: for (msg_index, message) in history
        .iter()
        .take(MAX_SCANNED_HISTORY_MESSAGES)
        .enumerate()
    {
        match message.role.as_str() {
            "user" => since_user.clear(),
            "assistant" => {
                // Check the occurrence budget before building the uid vector
                // or pushing any occurrence, so one assistant message cannot
                // pre-allocate past the tracked bound.
                let remaining = MAX_SCANNED_OCCURRENCES.saturating_sub(ordered.len());
                let take = message.tool_calls.len().min(remaining);
                let overflow = message.tool_calls.len() > remaining;
                let calls = &message.tool_calls[..take];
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
                if overflow {
                    status = ScanStatus::HistoryBound;
                    break 'messages;
                }
            }
            "tool" => {
                let uid = message
                    .tool_call_uid
                    .as_deref()
                    .filter(|uid| !uid.is_empty());
                let candidate = if let Some(uid) = uid {
                    by_uid
                        .get(uid)
                        .and_then(|indices| pick_occurrence(indices, &ordered))
                } else {
                    let indices =
                        legacy_owner(&since_user, message.tool_call_id.as_deref(), &ordered);
                    pick_occurrence(&indices, &ordered)
                };
                if let Some(index) = candidate
                    && let Some(occurrence) = ordered.get_mut(index)
                    && occurrence.state != OccurrenceState::Done
                {
                    occurrence.state = if is_unfinished_tool_result(
                        message.content.as_deref().unwrap_or_default(),
                        message.effect_disposition.as_deref(),
                    ) {
                        OccurrenceState::Unknown
                    } else {
                        OccurrenceState::Done
                    };
                }
            }
            _ => {}
        }
    }
    (ordered, status)
}

fn occurrence_uids(message: &RecoveryMessage, calls: &[RecoveryToolCall]) -> Vec<Option<String>> {
    if message.tool_call_uids.is_empty() {
        return vec![None; calls.len()];
    }
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    let mut uids = Vec::with_capacity(calls.len());
    for call in calls {
        let call_id =
            coalesce_tool_call_id(call.call_id.as_deref(), call.id.as_deref()).unwrap_or_default();
        let mapped_uid = (!call_id.is_empty())
            .then_some(message.tool_call_uids.get(&call_id))
            .flatten();
        let selected = mapped_uid
            .and_then(|value| match value {
                Value::String(uid) => Some(uid.clone()),
                Value::Array(values) => {
                    let next = seen.entry(call_id.clone()).or_insert(0);
                    let selected = values.get(*next).and_then(Value::as_str).map(str::to_owned);
                    *next = (*next).saturating_add(1);
                    selected
                }
                Value::Null | Value::Bool(_) | Value::Number(_) | Value::Object(_) => None,
            })
            .filter(|uid| !uid.is_empty());
        if !matches!(mapped_uid, Some(Value::Array(_))) {
            let next = seen.entry(call_id).or_insert(0);
            *next = (*next).saturating_add(1);
        }
        uids.push(selected);
    }
    uids
}

fn pick_occurrence(indices: &[usize], occurrences: &[Occurrence<'_>]) -> Option<usize> {
    for state in [OccurrenceState::Open, OccurrenceState::Unknown] {
        if let Some(index) = indices.iter().copied().find(|index| {
            occurrences
                .get(*index)
                .is_some_and(|occ| occ.state == state)
        }) {
            return Some(index);
        }
    }
    None
}

fn legacy_owner(
    rows: &[Vec<usize>],
    result_id: Option<&str>,
    occurrences: &[Occurrence<'_>],
) -> Vec<usize> {
    let Ok(variants) = tool_result_id_variants(result_id) else {
        return Vec::new();
    };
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

/// Return the stable redacted identity of one call: equal for equal tool and
/// canonical arguments.
pub fn operation_digest(tool: &str, arguments: &Map<String, Value>) -> HermesResult<String> {
    let canonical = canonical_json_map(arguments)?;
    Ok(sha_prefix(&format!("{tool}\u{0}{canonical}"), 24))
}

/// Return the occurrence-scoped operation identity recorded by the fence.
pub fn operation_identity(digest: &str, occurrence: &str) -> HermesResult<String> {
    let canonical = canonical_json(&json!([digest, { "occurrence": occurrence }]))?;
    Ok(sha_prefix(&canonical, 32))
}

/// Return every unresolved mutation in `history`, unwrapping `tool_call` bridge
/// batches so a wrapped original and a direct replay share one identity.
///
/// Collection stops at [`MAX_EFFECT_FENCE_OPS`] calls and never inspects more
/// than [`MAX_SCANNED_HISTORY_MESSAGES`] messages or
/// [`MAX_SCANNED_OCCURRENCES`] tool-call occurrences, so a corrupt or hostile
/// history cannot allocate without limit.  Reconciliation scans through
/// `scan_uncertain_calls` and refuses a history that exceeds any bound instead
/// of fencing only part of it.
pub fn uncertain_calls(history: &[RecoveryMessage]) -> Vec<UncertainEffectCall> {
    let (uncertain, _) = scan_uncertain_calls(history, MAX_EFFECT_FENCE_OPS);
    uncertain
}

/// Collect fenceable calls up to `limit`, reporting where a bounded scan
/// stopped.
///
/// Scanning stops as soon as the call budget is exhausted, before another
/// pending payload is cloned; the pending set itself is capped by the history
/// scan bounds, so the collected set - never the whole history - bounds memory.
fn scan_uncertain_calls(
    history: &[RecoveryMessage],
    limit: usize,
) -> (Vec<UncertainEffectCall>, ScanStatus) {
    let (pending, status) = pending_calls_bounded(history);
    // A truncated history scan is the stronger diagnosis: the call count
    // cannot be known until the whole history is readable.
    let limit_status = if status == ScanStatus::HistoryBound {
        ScanStatus::HistoryBound
    } else {
        ScanStatus::CallLimit
    };
    let mut uncertain = Vec::new();
    for pending in pending {
        let tool = pending.call.name.as_deref().unwrap_or_default();
        // Direct read-only calls can never add a fenceable operation, so skip
        // them before cloning arguments or unfolding a bridge batch.
        if tool.is_empty() || NO_EFFECT_TOOL_NAMES.contains(&tool) {
            continue;
        }
        // Once the caller's limit is reached, do not clone another payload:
        // the scan is already over budget.  A bridge wrapper is treated the
        // same way even when its batch might name only read-only tools;
        // refusing is safer than unfolding unbounded payloads past the limit.
        if uncertain.len() >= limit {
            return (uncertain, limit_status);
        }
        let arguments = call_arguments(pending.call, tool);
        for (index, (name, arguments, unresolved_fingerprint)) in
            underlying_calls(tool, arguments).into_iter().enumerate()
        {
            if name.is_empty() || NO_EFFECT_TOOL_NAMES.contains(&name.as_str()) {
                continue;
            }
            if uncertain.len() >= limit {
                return (uncertain, limit_status);
            }
            uncertain.push(UncertainEffectCall {
                tool: name,
                arguments,
                occurrence: format!("{}:{index}", pending.occurrence),
                unresolved_fingerprint,
            });
        }
    }
    (uncertain, status)
}

/// One pending call's arguments as saved, before bridge unwrapping.
enum SavedArguments {
    /// Parsed object arguments, possibly empty.
    Object(Map<String, Value>),
    /// String-encoded arguments that exceeded the bridge bound or failed to
    /// parse as a JSON object: no digest can identify the call, so it is fenced
    /// by tool name.  The payload is fingerprinted while it is still borrowed,
    /// and retained only while it fits the bound needed to extract the tool
    /// names a failed batch named.
    Unresolvable {
        /// Redacted SHA-256 of the whole payload.
        fingerprint: String,
        /// Payload kept for tool-name extraction; `None` once oversized.
        retained: Option<String>,
    },
    /// In-memory object arguments beyond a canonical depth, node, or width
    /// bound.  The tree is never cloned, because cloning it would recurse
    /// before the canonicalizer could reject it; only tool names at genuine
    /// batch-entry positions are retained for wildcard fencing.
    Unbounded {
        /// Empty marker: no digest can identify an unbounded tree.
        fingerprint: String,
        /// Tools named at genuine batch-entry positions.
        names: Vec<String>,
    },
}

fn call_arguments(call: &RecoveryToolCall, name: &str) -> SavedArguments {
    match call.arguments.as_ref() {
        Some(Value::Object(arguments)) => bounded_saved_arguments(name, arguments),
        Some(Value::String(encoded)) if !encoded.trim().is_empty() => {
            if encoded.len() <= MAX_BRIDGE_ARGS_BYTES
                && let Ok(Value::Object(arguments)) = serde_json::from_str::<Value>(encoded)
            {
                return SavedArguments::Object(arguments);
            }
            SavedArguments::Unresolvable {
                fingerprint: raw_arguments_fingerprint(encoded),
                retained: (name == TOOL_CALL_NAME && encoded.len() <= MAX_RAW_BATCH_PARSE_BYTES)
                    .then(|| encoded.clone()),
            }
        }
        // A call without arguments genuinely carries `{}`; a replayed call
        // presents the same object arguments and shares the digest.
        _ => SavedArguments::Object(Map::new()),
    }
}

/// Clone object arguments only after an iterative borrowed check proves they
/// fit the canonical depth, node, and width bounds.
///
/// `serde_json::Value::clone` is recursive, so an over-deep in-memory tree can
/// overflow the stack before the canonicalizer's iterative walk ever sees it.
/// The borrowed check fails closed instead, and a bridge wrapper still yields
/// the tool names at genuine batch-entry positions for wildcard fencing.
fn bounded_saved_arguments(name: &str, arguments: &Map<String, Value>) -> SavedArguments {
    if validate_canonical_json_map(arguments).is_err() {
        let names = if name == TOOL_CALL_NAME {
            raw_batch_tool_names_map(arguments)
        } else {
            Vec::new()
        };
        return SavedArguments::Unbounded {
            fingerprint: String::new(),
            names,
        };
    }
    SavedArguments::Object(arguments.clone())
}

/// Unfold one pending call into the underlying mutating calls it may repeat.
///
/// The third element marks calls whose arguments could not be parsed or
/// bounded: the fence blocks them by tool name, never by digest.  It carries a
/// redacted fingerprint, so a multi-megabyte payload is never cloned once per
/// tool a failed batch named.
fn underlying_calls(
    name: &str,
    arguments: SavedArguments,
) -> Vec<(String, Map<String, Value>, Option<String>)> {
    match arguments {
        SavedArguments::Object(arguments) => {
            if name != TOOL_CALL_NAME {
                return vec![(name.to_owned(), arguments, None)];
            }
            let wrapper = Value::Object(arguments);
            let normalized = normalize_tool_call_entries(&wrapper);
            match normalized {
                Ok(entries) if !entries.is_empty() => entries
                    .into_iter()
                    .map(|entry| (entry.name, entry.arguments, None))
                    .collect(),
                // The batch could not be normalized (oversized or unparseable
                // entries): the wrapper keeps its exact raw identity, and every
                // tool named inside the payload is additionally fenced by name
                // so a direct replay cannot bypass the fence.
                _ => {
                    let fingerprint = raw_arguments_fingerprint(&wrapper.to_string());
                    let named = raw_batch_tool_names(&wrapper);
                    let mut calls = Vec::with_capacity(named.len().saturating_add(1));
                    if let Value::Object(arguments) = wrapper {
                        calls.push((name.to_owned(), arguments, None));
                    }
                    for tool in named {
                        calls.push((tool, Map::new(), Some(fingerprint.clone())));
                    }
                    calls
                }
            }
        }
        SavedArguments::Unbounded { fingerprint, names } => {
            let mut calls = vec![(name.to_owned(), Map::new(), Some(fingerprint.clone()))];
            for tool in names {
                calls.push((tool, Map::new(), Some(fingerprint.clone())));
            }
            calls
        }
        SavedArguments::Unresolvable {
            fingerprint,
            retained,
        } => {
            let mut calls = vec![(name.to_owned(), Map::new(), Some(fingerprint.clone()))];
            if name == TOOL_CALL_NAME
                && let Some(raw) = retained.as_deref()
                && let Ok(parsed) = serde_json::from_str::<Value>(raw)
            {
                for tool in raw_batch_tool_names(&parsed) {
                    calls.push((tool, Map::new(), Some(fingerprint.clone())));
                }
            }
            calls
        }
    }
}

/// Best-effort underlying tool names inside a `tool_call` batch payload that
/// could not be normalized.  Used only to fence by tool name, so at most
/// [`MAX_EFFECT_FENCE_OPS`] names are collected, stringified payloads are only
/// parsed inside the parse bound, and the payload is never cloned.
fn raw_batch_tool_names(arguments: &Value) -> Vec<String> {
    let mut names = Vec::new();
    match arguments {
        Value::Object(object) => collect_raw_batch_names_from_object(object, &mut names),
        Value::Array(_) | Value::String(_) => {
            collect_raw_batch_names(arguments, 0, RawBatchPosition::Batch, &mut names);
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
    names
}

/// Best-effort batch names from one argument object, either the `calls` /
/// `tool_calls` batch payload or the legacy single-call top-level object.
fn raw_batch_tool_names_map(object: &Map<String, Value>) -> Vec<String> {
    let mut names = Vec::new();
    collect_raw_batch_names_from_object(object, &mut names);
    names
}

fn collect_raw_batch_names_from_object(object: &Map<String, Value>, names: &mut Vec<String>) {
    if let Some(payload) = raw_batch_payload(object) {
        collect_raw_batch_names(payload, 0, RawBatchPosition::Batch, names);
    } else {
        // Legacy single-call shape `{name, arguments}` names its tool directly.
        collect_raw_batch_entry(object, names);
    }
}

/// Batch payload carried by one object under `calls` or `tool_calls`.
///
/// A null value means the key is absent for normalization purposes, so the
/// caller falls back to the legacy single-call shape.
fn raw_batch_payload(object: &Map<String, Value>) -> Option<&Value> {
    object
        .get("calls")
        .filter(|payload| !payload.is_null())
        .or_else(|| {
            object
                .get("tool_calls")
                .filter(|payload| !payload.is_null())
        })
}

/// Where one value sits inside a batch payload.
#[derive(Clone, Copy)]
enum RawBatchPosition {
    /// A batch payload: an array of entries, one entry object, or a string
    /// encoding either of those.
    Batch,
    /// One batch entry: an object naming a tool, or a string encoding one.
    Entry,
}

/// Collect tool names from the genuine entry positions of one failed batch
/// payload.
///
/// Only direct elements of a batch array and a single batch-entry object name
/// tools, plus a legacy top-level call object and stringified payloads parsed
/// at those same positions.  A nameless batch payload object that itself
/// carries a `calls` / `tool_calls` key is followed as the payload wrapper it
/// is, but nested arrays, `arguments` sub-objects, and arbitrary nested payload
/// fields are never treated as entries.  A crafted payload can therefore
/// neither spoof a fence name nor hide a genuine zero-argument call: an entry
/// carrying a non-empty string `name` names its tool whether `arguments` is
/// present, null, or omitted, matching the batch normalizer.
///
/// Nesting is capped at [`MAX_RAW_BATCH_DEPTH`] parses, so a hostile payload
/// cannot amplify memory by stacking stringified batches inside each other.
fn collect_raw_batch_names(
    value: &Value,
    depth: usize,
    position: RawBatchPosition,
    names: &mut Vec<String>,
) {
    if depth > MAX_RAW_BATCH_DEPTH || names.len() >= MAX_EFFECT_FENCE_OPS {
        return;
    }
    match position {
        RawBatchPosition::Batch => match value {
            Value::Array(entries) => {
                for entry in entries {
                    if names.len() >= MAX_EFFECT_FENCE_OPS {
                        return;
                    }
                    collect_raw_batch_names(entry, depth, RawBatchPosition::Entry, names);
                }
            }
            Value::Object(object) => {
                // A name makes this a genuine single batch entry; extra fields
                // (including a nested `calls`) are that entry's data.  Only a
                // nameless payload wrapper is followed to its batch payload.
                if raw_batch_entry_name(object).is_some() {
                    collect_raw_batch_entry(object, names);
                } else if let Some(payload) = raw_batch_payload(object) {
                    collect_raw_batch_names(
                        payload,
                        depth.saturating_add(1),
                        RawBatchPosition::Batch,
                        names,
                    );
                }
            }
            Value::String(encoded) => {
                if encoded.len() <= MAX_RAW_BATCH_PARSE_BYTES
                    && let Ok(parsed) = serde_json::from_str::<Value>(encoded)
                {
                    collect_raw_batch_names(
                        &parsed,
                        depth.saturating_add(1),
                        RawBatchPosition::Batch,
                        names,
                    );
                }
            }
            Value::Null | Value::Bool(_) | Value::Number(_) => {}
        },
        RawBatchPosition::Entry => match value {
            Value::Object(object) => collect_raw_batch_entry(object, names),
            Value::String(encoded) => {
                if encoded.len() <= MAX_RAW_BATCH_PARSE_BYTES
                    && let Ok(parsed) = serde_json::from_str::<Value>(encoded)
                {
                    collect_raw_batch_names(
                        &parsed,
                        depth.saturating_add(1),
                        RawBatchPosition::Entry,
                        names,
                    );
                }
            }
            Value::Array(_) | Value::Null | Value::Bool(_) | Value::Number(_) => {}
        },
    }
}

/// Non-empty string `name` carried by one batch-entry-shaped object.
fn raw_batch_entry_name(object: &Map<String, Value>) -> Option<&str> {
    object
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|name| !name.is_empty())
}

fn collect_raw_batch_entry(object: &Map<String, Value>, names: &mut Vec<String>) {
    if names.len() >= MAX_EFFECT_FENCE_OPS {
        return;
    }
    let Some(name) = raw_batch_entry_name(object) else {
        return;
    };
    if NO_EFFECT_TOOL_NAMES.contains(&name) || names.iter().any(|known| known.as_str() == name) {
        return;
    }
    names.push(name.to_owned());
}

/// Redacted fingerprint of a raw argument payload.
///
/// Computed while the payload is still borrowed, so an oversized payload is
/// neither retained nor cloned once per tool a failed batch named.
fn raw_arguments_fingerprint(raw: &str) -> String {
    sha256_hex(raw.as_bytes())
}

/// Redacted digest of a call whose arguments cannot be canonicalized.
///
/// An empty `fingerprint` marks arguments that exceeded the canonical bound.
fn unresolved_digest(tool: &str, fingerprint: &str) -> String {
    sha_prefix(&format!("{tool}\u{0}{fingerprint}"), 24)
}

/// Return the sentence a resume message carries for fenced calls.
pub fn fence_note(fenced: &[FencedOperation]) -> String {
    if fenced.is_empty() {
        return String::new();
    }
    let names = fenced
        .iter()
        .map(|operation| {
            format!(
                "{} (operation {}, {})",
                operation.tool,
                operation.operation,
                operation.status.as_str()
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        " These calls may already have taken effect and are fenced: {names}. Repeating one identically is \
         refused; check its effect with a read instead. If you cannot establish it, finish with a result that \
         starts with \"BLOCKED:\" naming it."
    )
}

/// In-memory fence state plus optional durable storage under one profile home.
///
/// Callers that share a fence between tasks must wrap it in a `Mutex`; methods
/// take `&mut self` so the state machine has a single writer.
#[derive(Debug, Default)]
pub struct EffectFence {
    home: Option<PathBuf>,
    records: BTreeMap<String, EffectFenceRecord>,
    fences: SessionFences,
    refused: BTreeMap<String, BTreeSet<String>>,
}

impl EffectFence {
    /// Create an in-memory fence with no durable records.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a fence whose records persist under `home/subagents/effect_fences`.
    pub fn with_home(home: impl Into<PathBuf>) -> Self {
        Self {
            home: Some(home.into()),
            ..Self::default()
        }
    }

    /// Read back every uncertain attempt, fence what cannot be proven absent,
    /// and return the currently fenced operations.
    ///
    /// `readback` returns [`FenceStatus::Absent`] or [`FenceStatus::Present`];
    /// every other verdict is treated as [`FenceStatus::Unresolved`].  Calls
    /// whose arguments are oversized or unparseable skip the readback and are
    /// fenced unresolved by tool name.  A history carrying more fenceable calls
    /// than the fence can hold is refused instead of fenced only in part.
    ///
    /// Stored operations left `Absent` by a legacy wildcard readback are
    /// repaired to [`FenceStatus::Unresolved`] before the history is scanned,
    /// so they stay fenced even when no matching call is replayed.
    ///
    /// The session's live fence is then recomputed from every cached record on
    /// that session, so the caller's in-memory view also carries the operations
    /// another instance merged into the durable record, and an operation this
    /// run resolved never drops a fence another record still holds.  The
    /// returned operations are taken from the post-merge durable record, so a
    /// caller's verdict also carries the operations another instance merged
    /// during this call.  When the record previously lived on another session,
    /// that prior session's live fence is rebuilt too, so it never keeps an
    /// operation whose record moved.
    #[allow(clippy::cognitive_complexity, clippy::too_many_lines)]
    pub fn reconcile<F>(
        &mut self,
        subagent_id: &str,
        owner: &str,
        session_id: &str,
        history: &[RecoveryMessage],
        mut readback: F,
    ) -> HermesResult<Vec<FencedOperation>>
    where
        F: FnMut(&str, &Map<String, Value>) -> FenceStatus,
    {
        let mut record = self.record_for(subagent_id)?;
        if !record.owner.is_empty() && record.owner != owner {
            return Err(HermesError::Conflict(
                "saved effect fence belongs to a different parent".to_owned(),
            ));
        }
        let mut operations: OperationMap = record
            .ops
            .iter()
            .cloned()
            .map(|mut operation| {
                // Repair every stored legacy wildcard before history is
                // scanned: without this, an `Absent` wildcard would stay
                // non-blocking whenever no matching call reappears (including
                // an empty history), and the bad status would be persisted
                // again.
                operation.normalize_legacy_wildcard();
                (operation.operation.clone(), operation)
            })
            .collect();
        // Collect at most one call beyond the operation bound: a history that
        // needs more, or one that exceeds the bounded scan window, is refused
        // below instead of being fenced only in part.
        let scan_limit = MAX_EFFECT_FENCE_OPS.saturating_add(1);
        let (calls, scan_status) = scan_uncertain_calls(history, scan_limit);
        match scan_status {
            ScanStatus::Complete => {}
            ScanStatus::HistoryBound => {
                return Err(HermesError::Security(format!(
                    "effect fence history exceeds the bounded scan window ({MAX_SCANNED_HISTORY_MESSAGES} messages, {MAX_SCANNED_OCCURRENCES} tool-call occurrences) during reconciliation"
                )));
            }
            ScanStatus::CallLimit => {
                return Err(HermesError::Security(format!(
                    "effect fence found more than {scan_limit} uncertain calls during reconciliation"
                )));
            }
        }
        for call in calls {
            let (digest, kind) = match call.unresolved_fingerprint.as_ref() {
                Some(fingerprint) => (
                    unresolved_digest(&call.tool, fingerprint),
                    FenceKind::OversizedUnresolved,
                ),
                None => match operation_digest(&call.tool, &call.arguments) {
                    Ok(digest) => (digest, FenceKind::Exact),
                    // Arguments beyond the canonical bound cannot be
                    // fingerprinted: fence the tool by name instead of failing
                    // the whole resume.
                    Err(_) => (
                        unresolved_digest(&call.tool, ""),
                        FenceKind::OversizedUnresolved,
                    ),
                },
            };
            let operation = operation_identity(&digest, &call.occurrence)?;
            // An exact operation proven absent, or any explicitly approved
            // operation, is resolved.  A wildcard `Absent` was normalized to
            // `Unresolved` above, so it is never skipped here.
            if operations.get(&operation).is_some_and(|existing| {
                existing.status == FenceStatus::Approved
                    || (existing.kind.is_exact() && existing.status == FenceStatus::Absent)
            }) {
                continue;
            }
            // Enforce the operation bound during the loop, before any further
            // readback is invoked or the map grows without limit.
            if !operations.contains_key(&operation) && operations.len() >= MAX_EFFECT_FENCE_OPS {
                return Err(HermesError::Security(format!(
                    "effect fence exceeds the {MAX_EFFECT_FENCE_OPS}-operation limit during reconciliation"
                )));
            }
            // A wildcard can also come from direct-object arguments beyond the
            // canonical bound, which carry no unresolved fingerprint.  The
            // kind alone must skip the readback so an `Absent` verdict can
            // never drop the fence.
            let unresolved = kind == FenceKind::OversizedUnresolved;
            let status = if unresolved {
                FenceStatus::Unresolved
            } else {
                normalize_readback(readback(&call.tool, &call.arguments))
            };
            operations.insert(
                operation.clone(),
                FencedOperation {
                    operation,
                    digest: digest.clone(),
                    digests: vec![digest],
                    tool: call.tool,
                    status,
                    kind,
                },
            );
        }
        if operations.is_empty() {
            // A purely in-memory store has nothing durable to consult.
            if self.home.is_none() {
                return Ok(Vec::new());
            }
            // No local operation was found, but a sibling instance may have
            // persisted one after this record was read.  Re-read the durable
            // record under its lock before concluding that nothing is fenced;
            // the locked read never creates a record that does not exist.
            let Some(mut stored) = self.refresh_durable_record(subagent_id)? else {
                return Ok(Vec::new());
            };
            if !stored.owner.is_empty() && stored.owner != owner {
                return Err(HermesError::Conflict(
                    "saved effect fence belongs to a different parent".to_owned(),
                ));
            }
            // An older record can omit its session.  Bind the cached copy to
            // the session being rebuilt so the live fence and the returned
            // operations cannot disagree about where the fence applies.
            if stored.session_id.is_empty() {
                session_id.clone_into(&mut stored.session_id);
            }
            let target_session = stored.session_id.clone();
            if !self.records.contains_key(subagent_id)
                && self.records.len() >= MAX_TRACKED_SUBAGENTS
            {
                return Err(HermesError::Security(format!(
                    "effect fence tracks more than {MAX_TRACKED_SUBAGENTS} subagents"
                )));
            }
            // Cache the sibling's record before rebuilding: the live session
            // fence is recomputed from every cached record on that session.
            self.records.insert(subagent_id.to_owned(), stored.clone());
            self.rebuild_session_fence(&target_session)?;
            return Ok(fenced_operations(&stored.ops));
        }
        let prior_session = record.session_id.clone();
        owner.clone_into(&mut record.owner);
        subagent_id.clone_into(&mut record.subagent_id);
        session_id.clone_into(&mut record.session_id);
        record.ops = operations.into_values().collect();
        // `store_record` returns the post-merge durable record: another
        // instance may have added an operation after this record was loaded.
        // The verdict is derived from that merged set, never from the local
        // map alone, so a sibling's unresolved operation always fences.
        let stored = self.store_record(record)?;
        let target_session = if stored.session_id.is_empty() {
            session_id
        } else {
            stored.session_id.as_str()
        };
        self.rebuild_session_fence(target_session)?;
        if !prior_session.is_empty() && prior_session != target_session {
            // The record moved to another session: rebuild the prior session's
            // live fence so it never keeps an operation whose record moved.
            self.rebuild_session_fence(&prior_session)?;
        }
        Ok(fenced_operations(&stored.ops))
    }

    /// Release only this unresolved attempt on the current session segment.
    ///
    /// Returns `false` when the owner differs, the operation is unknown, or it
    /// was already resolved.
    pub fn approve(
        &mut self,
        subagent_id: &str,
        owner: &str,
        operation: &str,
    ) -> HermesResult<bool> {
        let mut record = self.record_for(subagent_id)?;
        if record.owner != owner {
            return Ok(false);
        }
        let Some(recorded) = record
            .ops
            .iter_mut()
            .find(|recorded| recorded.operation == operation)
        else {
            return Ok(false);
        };
        if !recorded.status.blocks_replay() {
            return Ok(false);
        }
        recorded.status = FenceStatus::Approved;
        let stored = self.store_record(record)?;
        // Approval releases this record's fence only: recomputing the live map
        // keeps an identical operation fenced while any other record on the
        // session still holds it unresolved.
        self.rebuild_session_fence(&stored.session_id)?;
        Ok(true)
    }

    /// Keep an interrupted child's unresolved operations across a compression
    /// rotation.
    ///
    /// Fences already live on the current session are merged, never clobbered:
    /// for one operation identity the most conclusive verdict wins, so a
    /// `Present` proof on the current session is never downgraded to an
    /// unresolved copy from the previous session.  A rotation that would exceed
    /// the fence limits fails explicitly with both fence sets preserved.
    pub fn carry_fence(&mut self, previous: &str, current: &str) -> HermesResult<()> {
        if previous.is_empty() || current.is_empty() || previous == current {
            return Ok(());
        }
        if let Some(refused) = self.refused.remove(previous) {
            match self.refused.get_mut(current) {
                Some(entry) => {
                    let capacity = MAX_REFUSED_PER_SESSION.saturating_sub(entry.len());
                    entry.extend(refused.into_iter().take(capacity));
                }
                None => {
                    if self.refused.len() < MAX_TRACKED_SESSIONS {
                        let capacity = MAX_REFUSED_PER_SESSION;
                        self.refused.insert(
                            current.to_owned(),
                            refused.into_iter().take(capacity).collect(),
                        );
                    }
                    // Attempt refusals are diagnostics: a full map never fails
                    // the rotation, it only stops growing.
                }
            }
        }
        if let Some(fenced) = self.fences.remove(previous) {
            let exceeds_sessions =
                !self.fences.contains_key(current) && self.fences.len() >= MAX_TRACKED_SESSIONS;
            let merged_len = self
                .fences
                .get(current)
                .map_or(fenced.len(), |destination| {
                    destination.len().saturating_add(
                        fenced
                            .iter()
                            .filter(|(operation, _)| !destination.contains_key(*operation))
                            .count(),
                    )
                });
            if exceeds_sessions || merged_len > MAX_EFFECT_FENCE_OPS {
                // Preserve both fence sets and fail the rotation explicitly.
                self.fences.insert(previous.to_owned(), fenced);
                return Err(HermesError::Security(
                    "carrying fences onto the current session would exceed its fence limits"
                        .to_owned(),
                ));
            }
            let destination = self.fences.entry(current.to_owned()).or_default();
            for (operation, fenced_operation) in fenced {
                // Merging never downgrades the destination: a `Present` proof
                // already live on the current session is never clobbered by an
                // unresolved copy from the previous session, while a stronger
                // verdict still upgrades the live entry.
                match destination.get_mut(&operation) {
                    Some(existing) => {
                        if blocking_rank(fenced_operation.status) > blocking_rank(existing.status) {
                            *existing = fenced_operation;
                        }
                    }
                    None => {
                        destination.insert(operation, fenced_operation);
                    }
                }
            }
        }
        let records: Vec<EffectFenceRecord> = self
            .records
            .values()
            .filter(|record| record.session_id == previous)
            .cloned()
            .collect();
        for mut record in records {
            current.clone_into(&mut record.session_id);
            self.store_record(record)?;
        }
        Ok(())
    }

    /// Return a `blocked` receipt when this session repeats a fenced call.
    ///
    /// A call whose saved arguments were oversized or unparseable is refused by
    /// tool name before any digest attempt: every repeat of that tool is
    /// blocked, not just byte-identical replays, and an oversized replay of its
    /// own cannot turn the refusal into a digest-limit error.
    pub fn refusal(
        &mut self,
        session_id: Option<&str>,
        tool: &str,
        arguments: &Map<String, Value>,
    ) -> HermesResult<Option<String>> {
        let Some(session_id) = session_id.filter(|session| !session.is_empty()) else {
            return Ok(None);
        };
        let fenced: Vec<FencedOperation> = self
            .fences
            .get(session_id)
            .map_or_default(|operations| operations.values().cloned().collect());
        if fenced.is_empty() {
            return Ok(None);
        }
        // Validate the borrowed replay arguments before any clone: cloning an
        // over-deep tree would recurse before the canonicalizer could reject
        // it.  An over-bound tree still yields a wildcard candidate by name.
        let saved = bounded_saved_arguments(tool, arguments);
        for (candidate_tool, candidate_arguments, unresolved_fingerprint) in
            underlying_calls(tool, saved)
        {
            // Wildcard fences match by tool name alone.  They must be
            // consulted before any digest attempt: an oversized replay's own
            // arguments may exceed the canonical bound, and a digest error
            // must never hide an already-certain wildcard refusal.  The
            // effective status repairs a legacy `Absent` wildcard, which must
            // block even if a live map was populated before reconciliation.
            let wildcard_fence = fenced.iter().find(|operation| {
                operation.kind == FenceKind::OversizedUnresolved
                    && operation.tool == candidate_tool
                    && operation.effective_status().blocks_replay()
            });
            let operation = if let Some(operation) = wildcard_fence {
                operation
            } else {
                let digest = match operation_digest(&candidate_tool, &candidate_arguments) {
                    Ok(digest) => digest,
                    // Oversized or pathologically nested replay arguments
                    // cannot match an exact digest.  Wildcards were checked
                    // above, so skip this candidate instead of failing the
                    // whole refusal path.
                    Err(HermesError::Security(_)) => continue,
                    Err(error) => return Err(error),
                };
                let Some(operation) = fenced.iter().find(|operation| {
                    operation.kind.is_exact() && digest_matches(operation, &digest)
                }) else {
                    continue;
                };
                operation
            };
            self.record_refusal(session_id, &candidate_tool);
            let status = operation.effective_status().as_str();
            let mut receipt = json!({
                "status": "blocked",
                "operation": operation.operation.clone(),
                "tool": candidate_tool.clone(),
                "readback": status,
                "error": format!(
                    "BLOCKED: this exact {candidate_tool} call may already have run before the restart \
                     ({status}); it was not submitted again. Look its effect up with a read, or report \
                     BLOCKED to your parent."
                ),
            });
            let wildcard = unresolved_fingerprint.is_some()
                || operation.kind == FenceKind::OversizedUnresolved;
            if wildcard && let Value::Object(fields) = &mut receipt {
                fields.insert("arguments".to_owned(), json!("unresolved"));
            }
            return Ok(Some(receipt.to_string()));
        }
        Ok(None)
    }

    /// Record a refused tool name for the session's diagnostics, bounded by
    /// the global session and per-session caps.
    fn record_refusal(&mut self, session_id: &str, tool: &str) {
        if let Some(entry) = self.refused.get_mut(session_id) {
            if entry.len() < MAX_REFUSED_PER_SESSION {
                entry.insert(tool.to_owned());
            }
            return;
        }
        if self.refused.len() >= MAX_TRACKED_SESSIONS {
            // Refusal diagnostics are bounded best-effort; the refusal receipt
            // itself is never suppressed.
            return;
        }
        self.refused
            .entry(session_id.to_owned())
            .or_default()
            .insert(tool.to_owned());
    }

    /// Names of the tools whose fenced call this session tried and was refused
    /// since the last take (never their arguments).
    pub fn take_refusals(&mut self, session_id: Option<&str>) -> Vec<String> {
        let Some(session_id) = session_id.filter(|session| !session.is_empty()) else {
            return Vec::new();
        };
        self.refused
            .remove(session_id)
            .map_or_else(Vec::new, |tools| tools.into_iter().collect())
    }

    /// Fast check whether `session_id` currently holds any active fence.
    pub fn has_fence(&self, session_id: &str) -> bool {
        self.fences
            .get(session_id)
            .is_some_and(|operations| !operations.is_empty())
    }

    /// Drop the in-memory fence, attempt-local refusals, and cached records of
    /// a finished run; the durable records stay.
    pub fn release(&mut self, session_id: &str) {
        self.fences.remove(session_id);
        self.refused.remove(session_id);
        self.records
            .retain(|_, record| record.session_id != session_id);
    }

    /// Load the record for `subagent_id` from memory or disk without caching
    /// it: callers validate ownership and only [`Self::store_record`] inserts
    /// a validated record.
    ///
    /// A disk read takes the same per-record sidecar lock every writer holds,
    /// so it never races the atomic rename that replaces the record.
    fn record_for(&self, subagent_id: &str) -> HermesResult<EffectFenceRecord> {
        if let Some(record) = self.records.get(subagent_id) {
            return Ok(record.clone());
        }
        let mut record = match self.home.clone() {
            Some(home) => load_record(&home, subagent_id)?,
            None => EffectFenceRecord::default(),
        };
        if record.subagent_id.is_empty() {
            subagent_id.clone_into(&mut record.subagent_id);
        }
        Ok(record)
    }

    /// Cache and durably store one record, returning the record that is now
    /// current: with a profile home this is the post-merge record read back
    /// under the lock, so callers see operations another instance added.
    fn store_record(&mut self, mut record: EffectFenceRecord) -> HermesResult<EffectFenceRecord> {
        // Never persist a legacy wildcard `Absent`, whatever path built the
        // record: it can only release a fence it never proved absent.
        record.normalize_legacy_wildcards();
        validate_record(&record)?;
        if !self.records.contains_key(&record.subagent_id)
            && self.records.len() >= MAX_TRACKED_SUBAGENTS
        {
            return Err(HermesError::Security(format!(
                "effect fence tracks more than {MAX_TRACKED_SUBAGENTS} subagents"
            )));
        }
        let subagent_id = record.subagent_id.clone();
        let stored = match self.home.clone() {
            Some(home) => store_record_locked(&home, &record)?,
            None => record,
        };
        self.records.insert(subagent_id, stored.clone());
        Ok(stored)
    }

    /// Re-read one durable record under its exclusive lock without writing.
    ///
    /// Returns the record only when an operation is already on disk.  No
    /// record directory, lock file, or record file is created for a subagent
    /// that has no durable state, so a refresh can prove absence without
    /// materializing it.  The read takes the same per-record lock a writer
    /// holds, so a concurrent merge is either fully visible here or not
    /// visible at all, never half-written.
    fn refresh_durable_record(
        &mut self,
        subagent_id: &str,
    ) -> HermesResult<Option<EffectFenceRecord>> {
        let Some(home) = self.home.clone() else {
            return Ok(None);
        };
        let path = record_path(&home, subagent_id);
        // Check before locking: creating the lock and its parent directory for
        // a record that does not exist would itself write durable state.  A
        // record written after this check is concurrent with this reconciliation
        // and is picked up by the next one.
        match std::fs::symlink_metadata(&path) {
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(err.into()),
        }
        let lock = acquire_record_lock(&path)?;
        let stored = load_record_locked(&home, subagent_id)?;
        drop(lock);
        if stored.ops.is_empty() {
            return Ok(None);
        }
        Ok(Some(stored))
    }

    /// Recompute one session's live fence from every cached record on it.
    ///
    /// Records are per subagent while the live fence is per session, and two
    /// subagents can share one operation identity when they issue the same
    /// `call_id` with the same arguments.  Removing a resolved or approved
    /// identity from the live map is therefore only safe after every record on
    /// the session stops blocking it, which is what aggregating the records
    /// themselves guarantees.  It also refreshes the caller's view with
    /// operations merged into a durable record by another instance.
    fn rebuild_session_fence(&mut self, session_id: &str) -> HermesResult<()> {
        let mut aggregated = OperationMap::new();
        for record in self.records.values() {
            if record.session_id != session_id {
                continue;
            }
            for operation in &record.ops {
                // Defense in depth: a legacy wildcard `Absent` never proved
                // absence, so it must block here even when the live fence is
                // rebuilt before reconciliation repairs the stored record.
                let status = operation.effective_status();
                if !status.blocks_replay() {
                    continue;
                }
                let mut normalized = operation.clone();
                normalized.status = status;
                // Identical identities keep the most conclusive receipt so
                // the result never depends on record iteration order.
                if let Some(existing) = aggregated.get_mut(&operation.operation) {
                    if blocking_rank(status) > blocking_rank(existing.status) {
                        existing.clone_from(&normalized);
                    }
                } else {
                    if aggregated.len() >= MAX_EFFECT_FENCE_OPS {
                        return Err(HermesError::Security(format!(
                            "session effect fence exceeds the {MAX_EFFECT_FENCE_OPS}-operation limit"
                        )));
                    }
                    aggregated.insert(operation.operation.clone(), normalized);
                }
            }
        }
        if aggregated.is_empty() {
            self.fences.remove(session_id);
            return Ok(());
        }
        if !self.fences.contains_key(session_id) && self.fences.len() >= MAX_TRACKED_SESSIONS {
            return Err(HermesError::Security(format!(
                "effect fence tracks more than {MAX_TRACKED_SESSIONS} sessions"
            )));
        }
        self.fences.insert(session_id.to_owned(), aggregated);
        Ok(())
    }
}

/// Rank a blocking status so aggregation keeps the strongest receipt.
const fn blocking_rank(status: FenceStatus) -> u8 {
    match status {
        FenceStatus::Present => 2,
        FenceStatus::Unresolved => 1,
        FenceStatus::Absent | FenceStatus::Approved => 0,
    }
}

/// Whether an exact fence accepts `digest`.
fn digest_matches(operation: &FencedOperation, digest: &str) -> bool {
    if operation.digests.is_empty() {
        operation.digest.as_str() == digest
    } else {
        operation
            .digests
            .iter()
            .any(|known| known.as_str() == digest)
    }
}

/// Blocking operations from one stored record, normalized and sorted by
/// identity so a resume verdict never depends on merge order.
fn fenced_operations(operations: &[FencedOperation]) -> Vec<FencedOperation> {
    let mut fenced: Vec<FencedOperation> = operations
        .iter()
        .map(|operation| {
            let mut operation = operation.clone();
            operation.normalize_legacy_wildcard();
            operation
        })
        .filter(|operation| operation.status.blocks_replay())
        .collect();
    fenced.sort_by_key(|operation| operation.operation.clone());
    fenced
}

fn normalize_readback(status: FenceStatus) -> FenceStatus {
    match status {
        FenceStatus::Absent | FenceStatus::Present => status,
        FenceStatus::Unresolved | FenceStatus::Approved => FenceStatus::Unresolved,
    }
}

fn record_path(home: &Path, subagent_id: &str) -> PathBuf {
    home.join("subagents")
        .join("effect_fences")
        .join(format!("{}.json", sha_prefix(subagent_id, 32)))
}

/// Load one durable record under the per-record sidecar lock.
///
/// Writers replace the record with an atomic rename while holding this lock,
/// which changes the inode behind the path.  An unlocked read can therefore
/// observe the rename between `symlink_metadata` and `open` and report a
/// spurious "changed while opening"; taking the same lock at read time makes
/// a legitimate replacement and the read mutually exclusive.  The lock is
/// advisory and only serializes cooperative writers: the no-follow,
/// regular-file, and opened-descriptor inode checks inside the read still fail
/// closed on a symlink, non-regular file, or adversarial path swap.
///
/// A record that does not exist is returned empty without creating the record
/// directory or lock file.  A record created after this check is concurrent
/// with the caller and is picked up by the next locked merge.
fn load_record(home: &Path, subagent_id: &str) -> HermesResult<EffectFenceRecord> {
    let path = record_path(home, subagent_id);
    match std::fs::symlink_metadata(&path) {
        Ok(_) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Ok(EffectFenceRecord::default());
        }
        Err(err) => return Err(err.into()),
    }
    let lock = acquire_record_lock(&path)?;
    let record = load_record_locked(home, subagent_id)?;
    drop(lock);
    Ok(record)
}

/// Read one durable record while the caller already holds its sidecar lock.
///
/// Callers either acquired the lock themselves (`load_record` or
/// `EffectFence::refresh_durable_record`) or are the writer that is about to
/// merge and replace the record (`store_record_locked`).  Acquiring the lock
/// here again would self-deadlock: the sidecar lock is not reentrant across
/// separate descriptors.
fn load_record_locked(home: &Path, subagent_id: &str) -> HermesResult<EffectFenceRecord> {
    let path = record_path(home, subagent_id);
    let Some(raw) =
        read_regular_string_bounded(&path, MAX_EFFECT_FENCE_RECORD_BYTES, "effect fence record")?
    else {
        return Ok(EffectFenceRecord::default());
    };
    let mut record: EffectFenceRecord = serde_json::from_str(&raw)
        .map_err(|_| HermesError::Validation("effect fence record is not valid JSON".to_owned()))?;
    validate_record(&record)?;
    // A record written by an older release may still carry a wildcard
    // `Absent`; repair it on load so no caller can treat it as resolved.
    record.normalize_legacy_wildcards();
    Ok(record)
}

/// Store one record durably under the per-record exclusive lock.
///
/// The on-disk record is re-read while the lock is held and the caller's
/// operations are merged over it monotonically, so two instances updating
/// different operations of the same subagent never clobber each other's
/// durable record.  A verdict another instance already persisted is never
/// downgraded by this instance's stale in-memory copy: a persisted
/// [`FenceStatus::Approved`] release is terminal, and a persisted
/// [`FenceStatus::Present`] proof is only released by an explicit approval.
/// The returned record is the post-merge value that was written, so a caller's
/// verdict can include operations added by another instance during this call.
/// Ownership conflicts fail closed.
fn store_record_locked(home: &Path, record: &EffectFenceRecord) -> HermesResult<EffectFenceRecord> {
    let path = record_path(home, &record.subagent_id);
    let Some(parent) = path.parent() else {
        return Err(HermesError::Validation(
            "effect fence record path has no parent directory".to_owned(),
        ));
    };
    ensure_private_dir(parent)?;
    let lock = acquire_record_lock(&path)?;
    let mut merged = load_record_locked(home, &record.subagent_id)?;
    if !merged.owner.is_empty() && !record.owner.is_empty() && merged.owner != record.owner {
        return Err(HermesError::Conflict(
            "saved effect fence belongs to a different parent".to_owned(),
        ));
    }
    if merged.owner.is_empty() {
        merged.owner.clone_from(&record.owner);
    }
    merged.subagent_id.clone_from(&record.subagent_id);
    merged.session_id.clone_from(&record.session_id);
    for operation in &record.ops {
        if let Some(existing) = merged
            .ops
            .iter_mut()
            .find(|existing| existing.operation == operation.operation)
        {
            // Monotonic merge: keep the persisted verdict whenever it is one
            // this instance's stale copy must not overwrite.
            let persisted_is_terminal = existing.status == FenceStatus::Approved
                || (existing.status == FenceStatus::Present
                    && operation.status != FenceStatus::Approved);
            if !persisted_is_terminal {
                *existing = operation.clone();
            }
        } else {
            if merged.ops.len() >= MAX_EFFECT_FENCE_OPS {
                return Err(HermesError::Security(format!(
                    "effect fence record exceeds the {MAX_EFFECT_FENCE_OPS}-operation limit"
                )));
            }
            merged.ops.push(operation.clone());
        }
    }
    validate_record(&merged)?;
    write_record_atomic(&path, &merged)?;
    drop(lock);
    Ok(merged)
}

/// Acquire the exclusive per-record lock file, blocking until it is held.
///
/// The lock path is created `O_CREAT | O_EXCL | O_NOFOLLOW` with mode `0o600`,
/// so a symlink, directory, or special file planted at the lock path is never
/// followed.  An existing lock file is re-opened with `O_NOFOLLOW` on Unix and
/// `FILE_FLAG_OPEN_REPARSE_POINT` on Windows; the regular-file decision is
/// taken on the opened descriptor itself (including rejecting a Windows
/// reparse-point attribute), so there is no check/open window a re-planted path
/// could slip through.  The lock releases when the returned file is dropped.
fn acquire_record_lock(path: &Path) -> HermesResult<std::fs::File> {
    use std::io::ErrorKind;

    let lock_path = path.with_extension("json.lock");
    let file = match create_lock_file(&lock_path) {
        Ok(file) => file,
        Err(err) if err.kind() == ErrorKind::AlreadyExists => open_existing_lock_file(&lock_path)?,
        Err(err) => return Err(err.into()),
    };
    if !file.metadata()?.is_file() {
        return Err(HermesError::Security(
            EFFECT_FENCE_LOCK_NOT_REGULAR.to_owned(),
        ));
    }
    file.lock()?;
    Ok(file)
}

/// Refusal text for a lock path that is not a regular file.
///
/// Deliberately generic: the lock path sits under the profile home, which must
/// never appear in an error string.
const EFFECT_FENCE_LOCK_NOT_REGULAR: &str = "effect fence lock path must be a regular file";

/// Create a new owner-only lock file, never following an existing path.
fn create_lock_file(lock_path: &Path) -> std::io::Result<std::fs::File> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true).write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;

        options.mode(0o600).custom_flags(unix_nofollow_flag());
    }
    options.open(lock_path)
}

/// Open an existing lock file without following a symlink or reparse-point
/// leaf.
fn open_existing_lock_file(lock_path: &Path) -> HermesResult<std::fs::File> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;

        options.custom_flags(unix_nofollow_flag());
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;

        options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    let file = options.open(lock_path)?;
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;

        let metadata = file.metadata()?;
        if (metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 || !metadata.is_file() {
            return Err(HermesError::Security(
                EFFECT_FENCE_LOCK_NOT_REGULAR.to_owned(),
            ));
        }
    }
    Ok(file)
}

/// Windows flag that opens a reparse-point leaf itself instead of following it.
#[cfg(windows)]
const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

/// Windows file attribute marking a symlink or other reparse point.
#[cfg(windows)]
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

/// `O_NOFOLLOW` for the target ABI.
///
/// `hermes-core` keeps its dependency set unchanged, so no `libc` is available,
/// and Linux does not share one `fcntl.h` layout across architectures:
/// `O_NOFOLLOW` is `0o0_100_000` on arm/aarch64 (and several other ABIs) but
/// `0o0_400_000` on x86/x86_64, riscv, s390x, loongarch64, mips, and sparc.
/// Unknown Unix targets fail compilation instead of falling back to a flag that
/// may mean something else; on non-Unix targets the caller opens without it.
#[cfg(unix)]
const fn unix_nofollow_flag() -> i32 {
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        target_os = "netbsd",
    ))]
    const FLAG: i32 = 0o0400; // O_NOFOLLOW

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64",
            target_arch = "m68k",
        )
    ))]
    const FLAG: i32 = 0o0_100_000; // O_NOFOLLOW

    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_arch = "riscv32",
            target_arch = "riscv64",
            target_arch = "s390x",
            target_arch = "loongarch64",
        )
    ))]
    const FLAG: i32 = 0o0_400_000; // O_NOFOLLOW

    #[cfg(all(target_os = "linux", any(target_arch = "mips", target_arch = "mips64")))]
    const FLAG: i32 = 0o0_400_000; // O_NOFOLLOW

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "sparc", target_arch = "sparc64")
    ))]
    const FLAG: i32 = 0o0_400_000; // O_NOFOLLOW

    #[cfg(all(
        target_os = "android",
        any(target_arch = "x86", target_arch = "x86_64", target_arch = "riscv64")
    ))]
    const FLAG: i32 = 0o0_400_000; // O_NOFOLLOW

    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        target_os = "netbsd",
        all(
            target_os = "linux",
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "m68k",
                target_arch = "x86",
                target_arch = "x86_64",
                target_arch = "riscv32",
                target_arch = "riscv64",
                target_arch = "s390x",
                target_arch = "loongarch64",
                target_arch = "mips",
                target_arch = "mips64",
                target_arch = "sparc",
                target_arch = "sparc64",
            )
        ),
        all(
            target_os = "android",
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "m68k",
                target_arch = "x86",
                target_arch = "x86_64",
                target_arch = "riscv64",
            )
        ),
    )))]
    compile_error!("unsupported Unix target for O_NOFOLLOW");

    FLAG
}

fn write_record_atomic(path: &Path, record: &EffectFenceRecord) -> HermesResult<()> {
    let bytes = serde_json::to_vec(record)?;
    if bytes.len() as u64 > MAX_EFFECT_FENCE_RECORD_BYTES {
        return Err(HermesError::Security(format!(
            "effect fence record exceeds the {MAX_EFFECT_FENCE_RECORD_BYTES}-byte limit"
        )));
    }
    let temporary = path.with_extension(format!("json.tmp.{}", uuid::Uuid::new_v4()));
    write_private_new(&temporary, &bytes)?;
    let mut guard = TempFileGuard::new(&temporary);
    std::fs::rename(&temporary, path)?;
    sync_parent_directory_best_effort(path);
    guard.disarm();
    Ok(())
}

fn validate_record(record: &EffectFenceRecord) -> HermesResult<()> {
    for (label, value) in [
        ("owner", record.owner.as_str()),
        ("subagent_id", record.subagent_id.as_str()),
        ("session_id", record.session_id.as_str()),
    ] {
        if value.len() > MAX_EFFECT_FENCE_TEXT_BYTES {
            return Err(HermesError::Security(format!(
                "effect fence {label} exceeds the {MAX_EFFECT_FENCE_TEXT_BYTES}-byte limit"
            )));
        }
    }
    if record.ops.len() > MAX_EFFECT_FENCE_OPS {
        return Err(HermesError::Security(format!(
            "effect fence record exceeds the {MAX_EFFECT_FENCE_OPS}-operation limit"
        )));
    }
    for operation in &record.ops {
        if operation.operation.len() > MAX_EFFECT_FENCE_TEXT_BYTES
            || operation.digest.len() > MAX_EFFECT_FENCE_TEXT_BYTES
            || operation.tool.len() > MAX_EFFECT_FENCE_TOOL_BYTES
            || operation.digests.len() > MAX_EFFECT_FENCE_OPS
            || operation
                .digests
                .iter()
                .any(|digest| digest.len() > MAX_EFFECT_FENCE_TEXT_BYTES)
        {
            return Err(HermesError::Security(
                "effect fence operation exceeds its bounded identity".to_owned(),
            ));
        }
    }
    Ok(())
}

enum CanonicalStep<'a> {
    Value(&'a Value, usize),
    Map(&'a Map<String, Value>, usize),
    Text(String),
}

/// Fail closed when the running node total plus the width of one container
/// about to be expanded would exceed the canonical node budget.
fn check_canonical_width(nodes: usize, width: usize) -> HermesResult<()> {
    if nodes.saturating_add(width) > MAX_CANONICAL_JSON_NODES {
        return Err(HermesError::Security(format!(
            "effect operation arguments exceed the {MAX_CANONICAL_JSON_NODES}-node limit"
        )));
    }
    Ok(())
}

fn push_canonical_map<'a>(
    map: &'a Map<String, Value>,
    depth: usize,
    nodes: usize,
    output: &mut String,
    stack: &mut Vec<CanonicalStep<'a>>,
) -> HermesResult<()> {
    append_canonical(output, "{")?;
    // The node budget is checked before the sorted key vector or any child step
    // is allocated, so one very wide object fails closed instead of allocating
    // past the budget.
    check_canonical_width(nodes, map.len())?;
    let mut keys: Vec<&String> = map.keys().collect();
    keys.sort_unstable();
    if keys.is_empty() {
        append_canonical(output, "}")?;
        return Ok(());
    }
    stack.push(CanonicalStep::Text("}".to_owned()));
    for (index, key) in keys.into_iter().enumerate().rev() {
        if let Some(child) = map.get(key) {
            stack.push(CanonicalStep::Value(child, depth.saturating_add(1)));
        }
        stack.push(CanonicalStep::Text(":".to_owned()));
        stack.push(CanonicalStep::Text(
            Value::String((*key).clone()).to_string(),
        ));
        if index > 0 {
            stack.push(CanonicalStep::Text(",".to_owned()));
        }
    }
    Ok(())
}

/// Validate the canonical depth, node, and width bounds of one borrowed
/// argument map without cloning or recursing.
///
/// Callers run this before `serde_json::Value::clone`, whose recursion would
/// overflow the stack on an over-deep in-memory tree before the canonicalizer
/// could reject it.  The walk mirrors the canonicalizer's node accounting so a
/// tree accepted here is not rejected later for depth, width, or node count.
fn validate_canonical_json_map(map: &Map<String, Value>) -> HermesResult<()> {
    // The root map is one node, exactly as the canonicalizer counts it.
    let mut nodes = 1usize;
    check_canonical_width(nodes, map.len())?;
    let mut stack: Vec<(&Value, usize)> = map.values().map(|value| (value, 1usize)).collect();
    while let Some((value, depth)) = stack.pop() {
        nodes = nodes.saturating_add(1);
        if nodes > MAX_CANONICAL_JSON_NODES {
            return Err(HermesError::Security(format!(
                "effect operation arguments exceed the {MAX_CANONICAL_JSON_NODES}-node limit"
            )));
        }
        if depth > MAX_CANONICAL_JSON_DEPTH {
            return Err(HermesError::Security(format!(
                "effect operation arguments exceed the {MAX_CANONICAL_JSON_DEPTH}-level nesting limit"
            )));
        }
        match value {
            Value::Object(map) => {
                // Check width before allocating child steps, so one very wide
                // object fails closed instead of stacking past the budget.
                check_canonical_width(nodes, map.len())?;
                stack.extend(map.values().map(|child| (child, depth.saturating_add(1))));
            }
            Value::Array(items) => {
                check_canonical_width(nodes, items.len())?;
                stack.extend(items.iter().map(|child| (child, depth.saturating_add(1))));
            }
            _ => {}
        }
    }
    Ok(())
}

fn canonical_json_map(map: &Map<String, Value>) -> HermesResult<String> {
    canonical_json_steps(CanonicalStep::Map(map, 0))
}

fn canonical_json(value: &Value) -> HermesResult<String> {
    canonical_json_steps(CanonicalStep::Value(value, 0))
}

fn canonical_json_steps(initial: CanonicalStep<'_>) -> HermesResult<String> {
    let mut output = String::new();
    let mut stack = vec![initial];
    let mut nodes = 0usize;
    while let Some(step) = stack.pop() {
        match step {
            CanonicalStep::Text(text) => append_canonical(&mut output, &text)?,
            CanonicalStep::Map(map, depth) => {
                nodes = nodes.saturating_add(1);
                if nodes > MAX_CANONICAL_JSON_NODES {
                    return Err(HermesError::Security(format!(
                        "effect operation arguments exceed the {MAX_CANONICAL_JSON_NODES}-node limit"
                    )));
                }
                if depth > MAX_CANONICAL_JSON_DEPTH {
                    return Err(HermesError::Security(format!(
                        "effect operation arguments exceed the {MAX_CANONICAL_JSON_DEPTH}-level nesting limit"
                    )));
                }
                push_canonical_map(map, depth, nodes, &mut output, &mut stack)?;
            }
            CanonicalStep::Value(current, depth) => {
                nodes = nodes.saturating_add(1);
                if nodes > MAX_CANONICAL_JSON_NODES {
                    return Err(HermesError::Security(format!(
                        "effect operation arguments exceed the {MAX_CANONICAL_JSON_NODES}-node limit"
                    )));
                }
                if depth > MAX_CANONICAL_JSON_DEPTH {
                    return Err(HermesError::Security(format!(
                        "effect operation arguments exceed the {MAX_CANONICAL_JSON_DEPTH}-level nesting limit"
                    )));
                }
                match current {
                    Value::Object(map) => {
                        push_canonical_map(map, depth, nodes, &mut output, &mut stack)?;
                    }
                    Value::Array(items) => {
                        append_canonical(&mut output, "[")?;
                        // The node budget is checked before any child step is
                        // allocated, so one very wide array fails closed
                        // instead of stacking past the budget.
                        check_canonical_width(nodes, items.len())?;
                        if items.is_empty() {
                            append_canonical(&mut output, "]")?;
                            continue;
                        }
                        stack.push(CanonicalStep::Text("]".to_owned()));
                        for (index, item) in items.iter().enumerate().rev() {
                            stack.push(CanonicalStep::Value(item, depth.saturating_add(1)));
                            if index > 0 {
                                stack.push(CanonicalStep::Text(",".to_owned()));
                            }
                        }
                    }
                    _ => append_canonical(&mut output, &current.to_string())?,
                }
            }
        }
    }
    Ok(output)
}

fn append_canonical(output: &mut String, text: &str) -> HermesResult<()> {
    let Some(length) = output.len().checked_add(text.len()) else {
        return Err(HermesError::Security(
            "effect operation arguments exceed the canonical bound".to_owned(),
        ));
    };
    if length > MAX_CANONICAL_JSON_BYTES {
        return Err(HermesError::Security(format!(
            "effect operation arguments exceed the {MAX_CANONICAL_JSON_BYTES}-byte canonical bound"
        )));
    }
    output.push_str(text);
    Ok(())
}

const SHA256_INITIAL: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const SHA256_ROUND: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

/// Return a lowercase SHA-256 hex digest for an identity fingerprint.
///
/// This is a self-contained compatibility digest so `hermes-core` keeps its
/// dependency set unchanged; it is never used to authenticate or protect
/// secret material.
#[allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop
)]
fn sha256_hex(input: &[u8]) -> String {
    let bit_length = u64::try_from(input.len())
        .unwrap_or(u64::MAX)
        .wrapping_mul(8);
    let mut padded = Vec::with_capacity(input.len().saturating_add(72));
    padded.extend_from_slice(input);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_length.to_be_bytes());

    let mut state = SHA256_INITIAL;
    for block in padded.as_chunks::<64>().0 {
        let mut words = [0_u32; 64];
        for (index, chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            words[index] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for index in 16..64 {
            let s0 = words[index - 15].rotate_right(7)
                ^ words[index - 15].rotate_right(18)
                ^ (words[index - 15] >> 3);
            let s1 = words[index - 2].rotate_right(17)
                ^ words[index - 2].rotate_right(19)
                ^ (words[index - 2] >> 10);
            words[index] = words[index - 16]
                .wrapping_add(s0)
                .wrapping_add(words[index - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for index in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let choice = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(choice)
                .wrapping_add(SHA256_ROUND[index])
                .wrapping_add(words[index]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(majority);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    let mut encoded = String::with_capacity(64);
    for word in state {
        for byte in word.to_be_bytes() {
            encoded.push(char::from(HEX_LOWER[usize::from(byte >> 4)]));
            encoded.push(char::from(HEX_LOWER[usize::from(byte & 0x0f)]));
        }
    }
    encoded
}

fn sha_prefix(input: &str, characters: usize) -> String {
    sha256_hex(input.as_bytes())
        .chars()
        .take(characters)
        .collect()
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::needless_pass_by_value
)]
mod tests {
    use serde_json::json;

    use super::*;

    fn call(id: &str, name: &str) -> RecoveryToolCall {
        RecoveryToolCall {
            id: Some(id.to_owned()),
            name: Some(name.to_owned()),
            arguments: Some(json!({})),
            ..RecoveryToolCall::default()
        }
    }

    fn assistant(calls: Vec<RecoveryToolCall>) -> RecoveryMessage {
        RecoveryMessage {
            role: "assistant".to_owned(),
            tool_calls: calls,
            ..RecoveryMessage::default()
        }
    }

    fn assistant_with(
        calls: Vec<RecoveryToolCall>,
        uids: Option<Value>,
        message_uid: Option<&str>,
    ) -> RecoveryMessage {
        let mut message = assistant(calls);
        if let Some(uids) = uids {
            let Value::Object(map) = uids else {
                panic!("test uids must be an object");
            };
            message.tool_call_uids = map.into_iter().collect();
        }
        message.message_uid = message_uid.map(str::to_owned);
        message
    }

    fn tool_result(
        call_id: &str,
        content: &str,
        uid: Option<&str>,
        disposition: Option<&str>,
    ) -> RecoveryMessage {
        RecoveryMessage {
            role: "tool".to_owned(),
            tool_call_id: Some(call_id.to_owned()),
            tool_call_uid: uid.map(str::to_owned),
            content: Some(content.to_owned()),
            effect_disposition: disposition.map(str::to_owned),
            ..RecoveryMessage::default()
        }
    }

    fn occurrences(history: &[RecoveryMessage]) -> Vec<String> {
        pending_calls(history)
            .into_iter()
            .map(|pending| pending.occurrence)
            .collect()
    }

    #[test]
    fn sha256_known_vectors_pin_the_identity_digest() {
        assert_eq!(
            sha_prefix("", 64),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha_prefix("abc", 64),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha_prefix(
                "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
                64
            ),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn reused_ids_unknown_outcomes_and_legacy_order_pair_one_occurrence() {
        let first = call("call_x", "write_file");
        let second = call("call_x", "write_file");
        assert_eq!(
            pending_calls(&[
                assistant(vec![first]),
                tool_result("call_x", "ok", None, None)
            ])
            .len(),
            0
        );
        let messages = vec![
            assistant(vec![call("call_x", "write_file")]),
            tool_result("call_x", "ok", None, None),
            assistant(vec![second.clone()]),
        ];
        let pending = pending_calls(&messages);
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].call, &second);
        assert_eq!(pending[0].occurrence, "call_x#2");

        let unknown = [
            assistant(vec![call("c1", "write_file")]),
            tool_result("c1", "[Orphan recovery: ...]", None, Some("unknown")),
        ];
        assert_eq!(occurrences(&unknown), ["c1"]);
        let mut resolved = unknown.to_vec();
        resolved.push(tool_result("c1", "ok", None, None));
        assert_eq!(occurrences(&resolved), Vec::<String>::new());

        let interrupted = [
            assistant(vec![call("c2", "terminal")]),
            tool_result(
                "c2",
                "{\"exit_code\":130,\"output\":\"partial\\n[Command interrupted]\"}",
                None,
                None,
            ),
        ];
        assert_eq!(occurrences(&interrupted), ["c2"]);

        let folded = assistant(vec![
            call("dup", "write_file"),
            call("dup", "write_file"),
            call("dup", "write_file"),
        ]);
        assert_eq!(
            occurrences(&[folded, tool_result("dup", "ok", None, None)]),
            ["dup#2", "dup#3"]
        );

        assert_eq!(
            occurrences(&[
                assistant(vec![call("x", "write_file")]),
                tool_result("x", "ok", None, None),
                assistant(vec![call("x", "write_file")]),
                tool_result("x", "ok", None, None),
                assistant(vec![call("x#2", "write_file")]),
            ]),
            ["x#2#2"]
        );

        assert_eq!(
            occurrences(&[
                assistant(vec![call("x", "write_file")]),
                tool_result("x", "ok", None, None),
                assistant(vec![call("x", "write_file")]),
                tool_result("x", "ok", None, None),
                assistant_with(
                    vec![call("y", "write_file")],
                    Some(json!({"y": "x#2"})),
                    None
                ),
            ]),
            ["x#2#2"]
        );

        assert_ne!(
            occurrences(&[assistant_with(
                vec![call("call_1", "write_file")],
                Some(json!({})),
                Some("msg-a")
            )]),
            occurrences(&[assistant_with(
                vec![call("call_1", "write_file")],
                Some(json!({})),
                Some("msg-b")
            )])
        );

        assert_eq!(
            occurrences(&[
                assistant(vec![call("c3", "write_file")]),
                RecoveryMessage {
                    role: "user".to_owned(),
                    content: Some("hi".to_owned()),
                    ..RecoveryMessage::default()
                },
                tool_result("c3", "ok", None, None),
            ]),
            ["c3"]
        );
    }

    #[test]
    fn explicit_uids_are_exact_and_win_over_provider_ids() {
        let first = call("call_x", "write_file");
        let second = call("call_x", "write_file");
        let history = [
            assistant_with(vec![first], Some(json!({"call_x": "u1"})), None),
            assistant_with(vec![second.clone()], Some(json!({"call_x": "u2"})), None),
            tool_result("call_x", "ok", Some("u1"), None),
        ];
        let pending = pending_calls(&history);
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].call, &second);
        assert_eq!(pending[0].occurrence, "u2");

        assert_eq!(
            occurrences(&[
                assistant_with(
                    vec![call("c", "write_file")],
                    Some(json!({"c": "uA"})),
                    None
                ),
                tool_result("c", "ok", Some("zzz"), None),
            ]),
            ["uA"]
        );

        let folded = assistant_with(
            vec![call("k", "write_file"), call("k", "write_file")],
            Some(json!({"k": ["k1", "k2"]})),
            None,
        );
        assert_eq!(
            occurrences(&[folded, tool_result("k", "ok", Some("k2"), None)]),
            ["k1"]
        );

        let anonymous = RecoveryToolCall {
            name: Some("terminal".to_owned()),
            arguments: Some(json!({})),
            ..RecoveryToolCall::default()
        };
        assert_eq!(
            occurrences(&[assistant_with(vec![anonymous], Some(json!({})), Some("m9"))]),
            ["anon:m9:0"]
        );

        let mixed = assistant_with(
            vec![
                call("x", "write_file"),
                call("x", "write_file"),
                call("y", "write_file"),
            ],
            Some(json!({"y": "x#2"})),
            None,
        );
        assert_eq!(occurrences(&[mixed]), ["x", "x#3", "x#2"]);
    }

    #[test]
    fn canonical_operation_identity_is_order_independent_and_bounded() {
        let left = Map::from_iter([
            ("b".to_owned(), json!(2)),
            ("a".to_owned(), json!({"d": 4, "c": 3})),
        ]);
        let right = Map::from_iter([
            ("a".to_owned(), json!({"c": 3, "d": 4})),
            ("b".to_owned(), json!(2)),
        ]);
        let first = operation_digest("write_file", &left).unwrap();
        let second = operation_digest("write_file", &right).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.len(), 24);
        assert_ne!(
            operation_identity(&first, "u1").unwrap(),
            operation_identity(&first, "u2").unwrap()
        );

        // A pathological nesting depth is handled iteratively, never by
        // recursing on the stack.
        let mut deep = json!(1);
        for _ in 0..2_000 {
            deep = Value::Array(vec![deep]);
        }
        let mut arguments = Map::new();
        arguments.insert("deep".to_owned(), deep);
        assert!(operation_digest("write_file", &arguments).is_ok());
    }

    #[test]
    fn uncertain_calls_unwrap_bridges_and_skip_read_only_tools() {
        let wrapped = RecoveryToolCall {
            id: Some("c1".to_owned()),
            name: Some(TOOL_CALL_NAME.to_owned()),
            arguments: Some(json!({
                "calls": [{"name": "remote_submit", "arguments": {"ticket": "A1"}}]
            })),
            ..RecoveryToolCall::default()
        };
        let direct = RecoveryToolCall {
            id: Some("c2".to_owned()),
            name: Some("write_file".to_owned()),
            arguments: Some(json!({ "path": "out.txt", "content": "v1" })),
            ..RecoveryToolCall::default()
        };
        let read_only = call("c3", "read_file");
        let uncertain = uncertain_calls(&[assistant(vec![wrapped, direct, read_only])]);
        assert_eq!(uncertain.len(), 2);
        assert_eq!(uncertain[0].tool, "remote_submit");
        assert_eq!(uncertain[0].arguments.get("ticket"), Some(&json!("A1")));
        assert_eq!(uncertain[0].occurrence, "c1:0");
        assert_eq!(uncertain[1].tool, "write_file");
        assert_eq!(uncertain[1].occurrence, "c2:0");
    }

    fn remote_history(ticket: &str) -> Vec<RecoveryMessage> {
        vec![
            RecoveryMessage {
                role: "user".to_owned(),
                content: Some("file the ticket".to_owned()),
                ..RecoveryMessage::default()
            },
            assistant(vec![RecoveryToolCall {
                id: Some("call_1".to_owned()),
                name: Some("remote_submit".to_owned()),
                arguments: Some(json!({ "ticket": ticket })),
                ..RecoveryToolCall::default()
            }]),
        ]
    }

    fn ticket(ticket: &str) -> Map<String, Value> {
        Map::from_iter([("ticket".to_owned(), json!(ticket))])
    }

    #[test]
    fn fenced_repeats_are_blocked_but_lookups_and_different_calls_run() {
        let mut fence = EffectFence::new();
        let history = remote_history("T-1");
        let fenced = fence
            .reconcile("sa-1", "parent", "child", &history, |_, _| {
                FenceStatus::Unresolved
            })
            .unwrap();
        assert_eq!(fenced.len(), 1);
        assert_eq!(fenced[0].status, FenceStatus::Unresolved);
        assert!(fence_note(&fenced).contains("remote_submit"));

        let blocked = fence
            .refusal(Some("child"), "remote_submit", &ticket("T-1"))
            .unwrap()
            .expect("the identical call is fenced");
        let receipt: Value = serde_json::from_str(&blocked).unwrap();
        assert_eq!(
            receipt.get("status").and_then(Value::as_str),
            Some("blocked")
        );
        assert!(
            receipt
                .get("error")
                .and_then(Value::as_str)
                .is_some_and(|error| error.starts_with("BLOCKED:"))
        );
        assert!(receipt.get("ok").is_none());
        assert!(
            fence
                .refusal(Some("child"), "remote_submit", &ticket("T-2"))
                .unwrap()
                .is_none()
        );
        assert!(
            fence
                .refusal(Some("child"), "read_file", &ticket("T-1"))
                .unwrap()
                .is_none()
        );
        assert!(
            fence
                .refusal(Some("other"), "remote_submit", &ticket("T-1"))
                .unwrap()
                .is_none()
        );
        assert_eq!(fence.take_refusals(Some("child")), ["remote_submit"]);
        assert_eq!(fence.take_refusals(Some("child")), Vec::<String>::new());

        assert!(
            !fence
                .approve("sa-1", "someone-else", &fenced[0].operation)
                .unwrap()
        );
        assert!(
            fence
                .approve("sa-1", "parent", &fenced[0].operation)
                .unwrap()
        );
        assert!(
            fence
                .refusal(Some("child"), "remote_submit", &ticket("T-1"))
                .unwrap()
                .is_none()
        );
        assert!(!fence.has_fence("child"));
    }

    #[test]
    fn readback_absence_allows_the_replay_and_presence_fences() {
        let mut fence = EffectFence::new();
        let history = remote_history("T-1");
        assert_eq!(
            fence
                .reconcile("sa-2", "parent", "child", &history, |_, _| {
                    FenceStatus::Absent
                })
                .unwrap(),
            Vec::<FencedOperation>::new()
        );
        assert!(
            fence
                .refusal(Some("child"), "remote_submit", &ticket("T-1"))
                .unwrap()
                .is_none()
        );

        let mut present = EffectFence::new();
        let fenced = present
            .reconcile("sa-3", "parent", "child", &history, |_, _| {
                FenceStatus::Present
            })
            .unwrap();
        assert_eq!(fenced[0].status, FenceStatus::Present);
        assert!(
            present
                .refusal(Some("child"), "remote_submit", &ticket("T-1"))
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn durable_records_store_only_digests_and_survive_a_restart() {
        let directory = tempfile::tempdir().unwrap();
        let mut fence = EffectFence::with_home(directory.path());
        let history = remote_history("T-SECRET");
        let fenced = fence
            .reconcile("sa-durable", "parent", "child", &history, |_, _| {
                FenceStatus::Unresolved
            })
            .unwrap();
        let record_path = record_path(directory.path(), "sa-durable");
        let raw = std::fs::read_to_string(&record_path).unwrap();
        assert!(!raw.contains("T-SECRET"));
        assert!(raw.contains(&fenced[0].digest));

        let mut restarted = EffectFence::with_home(directory.path());
        let replayed = restarted
            .reconcile("sa-durable", "parent", "child", &history, |_, _| {
                FenceStatus::Unresolved
            })
            .unwrap();
        assert_eq!(replayed, fenced);
        assert!(
            restarted
                .refusal(Some("child"), "remote_submit", &ticket("T-SECRET"))
                .unwrap()
                .is_some()
        );
        assert!(
            restarted
                .approve("sa-durable", "parent", &fenced[0].operation)
                .unwrap()
        );

        let mut stranger = EffectFence::with_home(directory.path());
        let other_history = remote_history("T-1");
        assert!(
            stranger
                .reconcile(
                    "sa-durable",
                    "other-parent",
                    "child",
                    &other_history,
                    |_, _| { FenceStatus::Unresolved }
                )
                .is_err()
        );
    }

    /// Cache the empty view of a record this store read before a sibling
    /// persisted an operation for the same subagent.
    fn cache_empty_record(
        fence: &mut EffectFence,
        subagent_id: &str,
        owner: &str,
        session_id: &str,
    ) {
        fence.records.insert(
            subagent_id.to_owned(),
            EffectFenceRecord {
                owner: owner.to_owned(),
                subagent_id: subagent_id.to_owned(),
                session_id: session_id.to_owned(),
                ops: Vec::new(),
            },
        );
    }

    #[test]
    fn an_empty_reconcile_reads_a_sibling_record_and_refuses_resume() {
        let home = tempfile::tempdir().unwrap();
        let mut store = EffectFence::with_home(home.path());

        // With no operation on either side, the refresh must not materialize
        // the record directory, a lock file, or an empty record file.
        cache_empty_record(&mut store, "sa-quiet", "parent", "child");
        let quiet = store
            .reconcile("sa-quiet", "parent", "child", &[], |_, _| {
                FenceStatus::Unresolved
            })
            .unwrap();
        assert_eq!(quiet, Vec::new());
        let quiet_path = record_path(home.path(), "sa-quiet");
        assert!(!quiet_path.exists());
        assert!(!quiet_path.with_extension("json.lock").exists());
        assert!(!home.path().join("subagents").exists());

        // A sibling sharing the profile home persists an unresolved operation.
        let mut sibling_store = EffectFence::with_home(home.path());
        let sibling = sibling_store
            .reconcile(
                "sa-shared",
                "parent",
                "child",
                &remote_history("T-SIBLING"),
                |_, _| FenceStatus::Unresolved,
            )
            .unwrap();
        assert_eq!(sibling.len(), 1);
        assert_eq!(sibling[0].status, FenceStatus::Unresolved);

        // This store still holds the empty view it read before that write
        // landed; only a fresh locked read can see the durable operation.
        cache_empty_record(&mut store, "sa-shared", "parent", "child");
        let fenced = store
            .reconcile("sa-shared", "parent", "child", &[], |_, _| {
                FenceStatus::Unresolved
            })
            .unwrap();
        assert_eq!(fenced, sibling);

        // A resume policy that refuses whenever reconciliation reports a fence
        // resumes only when this list is empty.
        let resume = fenced.is_empty();
        assert!(
            !resume,
            "the sibling's unresolved operation must refuse the resume"
        );
        assert!(fenced.iter().any(|operation| {
            operation.operation == sibling[0].operation
                && operation.tool == "remote_submit"
                && operation.status == FenceStatus::Unresolved
        }));
        assert!(store.has_fence("child"));
        assert!(
            store
                .refusal(Some("child"), "remote_submit", &ticket("T-SIBLING"))
                .unwrap()
                .is_some()
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_durable_record_is_refused() {
        let directory = tempfile::tempdir().unwrap();
        let mut fence = EffectFence::with_home(directory.path());
        let history = remote_history("T-1");
        fence
            .reconcile("sa-link", "parent", "child", &history, |_, _| {
                FenceStatus::Unresolved
            })
            .unwrap();
        let path = record_path(directory.path(), "sa-link");
        let target = path.with_extension("json.real");
        std::fs::rename(&path, &target).unwrap();
        std::os::unix::fs::symlink(&target, &path).unwrap();

        let mut restarted = EffectFence::with_home(directory.path());
        let error = restarted
            .reconcile("sa-link", "parent", "child", &history, |_, _| {
                FenceStatus::Unresolved
            })
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn the_record_lock_is_owner_only_and_never_follows_a_symlink() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().unwrap();
        let mut fence = EffectFence::with_home(directory.path());
        fence
            .reconcile(
                "sa-lock",
                "parent",
                "child",
                &remote_history("T-1"),
                |_, _| FenceStatus::Unresolved,
            )
            .unwrap();

        let path = record_path(directory.path(), "sa-lock");
        let lock_path = path.with_extension("json.lock");
        let mode = std::fs::metadata(&lock_path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);

        // A symlink planted at the lock path fails the no-follow open instead
        // of being followed, and the refusal never names the profile path.
        let target = path.with_extension("json.lock-target");
        std::fs::write(&target, b"").unwrap();
        std::fs::remove_file(&lock_path).unwrap();
        std::os::unix::fs::symlink(&target, &lock_path).unwrap();
        let error = fence
            .reconcile(
                "sa-lock",
                "parent",
                "child",
                &remote_history("T-2"),
                |_, _| FenceStatus::Unresolved,
            )
            .unwrap_err();
        assert!(
            matches!(error, HermesError::Security(_) | HermesError::Io(_)),
            "{error}"
        );
        assert!(
            !error
                .to_string()
                .contains(&directory.path().display().to_string())
        );
    }

    #[test]
    fn fences_follow_a_compression_rotation_and_release_on_completion() {
        let directory = tempfile::tempdir().unwrap();
        let mut fence = EffectFence::with_home(directory.path());
        let history = remote_history("T-1");
        let fenced = fence
            .reconcile("sa-carry", "parent", "child", &history, |_, _| {
                FenceStatus::Unresolved
            })
            .unwrap();
        fence.carry_fence("child", "rotated-child").unwrap();
        assert!(
            fence
                .refusal(Some("rotated-child"), "remote_submit", &ticket("T-1"))
                .unwrap()
                .is_some()
        );
        assert!(
            fence
                .refusal(Some("different-child"), "remote_submit", &ticket("T-1"))
                .unwrap()
                .is_none()
        );
        let record = load_record(directory.path(), "sa-carry").unwrap();
        assert_eq!(record.session_id, "rotated-child");
        fence.release("rotated-child");
        assert!(
            fence
                .refusal(Some("rotated-child"), "remote_submit", &ticket("T-1"))
                .unwrap()
                .is_none()
        );
        assert!(fenced[0].status.blocks_replay());
    }

    #[test]
    fn a_bridge_wrapper_and_direct_replay_share_one_fenced_identity() {
        let mut fence = EffectFence::new();
        let wrapper_args = json!({
            "calls": [{"name": "remote_submit", "arguments": {"ticket": "A1"}}]
        });
        let history = [assistant(vec![RecoveryToolCall {
            id: Some("c1".to_owned()),
            name: Some(TOOL_CALL_NAME.to_owned()),
            arguments: Some(wrapper_args.clone()),
            ..RecoveryToolCall::default()
        }])];
        let fenced = fence
            .reconcile("sa-bridge", "parent", "child", &history, |_, _| {
                FenceStatus::Unresolved
            })
            .unwrap();
        assert_eq!(fenced[0].tool, "remote_submit");
        assert!(
            fence
                .refusal(Some("child"), "remote_submit", &ticket("A1"))
                .unwrap()
                .is_some()
        );
        let wrapper = wrapper_args.as_object().cloned().unwrap();
        assert!(
            fence
                .refusal(Some("child"), TOOL_CALL_NAME, &wrapper)
                .unwrap()
                .is_some()
        );
    }

    fn oversized_call(id: &str, name: &str) -> RecoveryToolCall {
        let encoded = format!("{{\"ticket\":\"{}\"}}", "T".repeat(MAX_BRIDGE_ARGS_BYTES));
        RecoveryToolCall {
            id: Some(id.to_owned()),
            name: Some(name.to_owned()),
            arguments: Some(Value::String(encoded)),
            ..RecoveryToolCall::default()
        }
    }

    #[test]
    fn an_oversized_effectful_call_cannot_bypass_effect_fencing() {
        let mut fence = EffectFence::new();
        let history = [assistant(vec![oversized_call("c1", "remote_submit")])];
        let readbacks = std::cell::Cell::new(0usize);
        let fenced = fence
            .reconcile("sa-oversized", "parent", "child", &history, |_, _| {
                readbacks.set(readbacks.get() + 1);
                FenceStatus::Absent
            })
            .unwrap();
        // The unresolvable call skips the readback entirely and is fenced
        // unresolved by tool name, never by a mismatched `{}` digest.
        assert_eq!(readbacks.get(), 0);
        assert_eq!(fenced.len(), 1);
        assert_eq!(fenced[0].tool, "remote_submit");
        assert_eq!(fenced[0].status, FenceStatus::Unresolved);
        assert_eq!(fenced[0].kind, FenceKind::OversizedUnresolved);

        // Every repeat of the tool is refused, whatever arguments it carries.
        let blocked = fence
            .refusal(Some("child"), "remote_submit", &ticket("T-1"))
            .unwrap()
            .expect("an oversized call must fence its tool");
        let receipt: Value = serde_json::from_str(&blocked).unwrap();
        assert_eq!(
            receipt.get("status").and_then(Value::as_str),
            Some("blocked")
        );
        assert_eq!(
            receipt.get("arguments").and_then(Value::as_str),
            Some("unresolved")
        );
        assert!(
            fence
                .refusal(Some("child"), "remote_submit", &ticket("OTHER"))
                .unwrap()
                .is_some()
        );
        // Different tools still run.
        assert!(
            fence
                .refusal(Some("child"), "remote_submit_lookup", &ticket("T-1"))
                .unwrap()
                .is_none()
        );
        assert_eq!(fence.take_refusals(Some("child")), ["remote_submit"]);
    }

    fn oversized_direct_arguments() -> Map<String, Value> {
        Map::from_iter([(
            "content".to_owned(),
            Value::String("x".repeat(MAX_CANONICAL_JSON_BYTES.saturating_add(1))),
        )])
    }

    #[test]
    fn oversized_direct_object_arguments_keep_their_wildcard_fence() {
        let arguments = oversized_direct_arguments();
        let history = [assistant(vec![RecoveryToolCall {
            id: Some("c1".to_owned()),
            name: Some("remote_submit".to_owned()),
            arguments: Some(Value::Object(arguments.clone())),
            ..RecoveryToolCall::default()
        }])];
        let mut fence = EffectFence::new();
        let readbacks = std::cell::Cell::new(0usize);
        let fenced = fence
            .reconcile(
                "sa-direct-oversized",
                "parent",
                "child",
                &history,
                |_, _| {
                    readbacks.set(readbacks.get() + 1);
                    FenceStatus::Absent
                },
            )
            .unwrap();
        // Direct-object arguments beyond the canonical bound carry no
        // unresolved fingerprint, so only the fence kind can keep the readback
        // from proving them absent.
        assert_eq!(readbacks.get(), 0);
        assert_eq!(fenced.len(), 1);
        assert_eq!(fenced[0].tool, "remote_submit");
        assert_eq!(fenced[0].status, FenceStatus::Unresolved);
        assert_eq!(fenced[0].kind, FenceKind::OversizedUnresolved);

        // Replaying the same oversized direct-object call matches the wildcard
        // before any digest attempt, so it returns a BLOCKED receipt rather
        // than a digest-limit error.
        let blocked = fence
            .refusal(Some("child"), "remote_submit", &arguments)
            .unwrap()
            .expect("an oversized direct replay must stay fenced");
        let receipt: Value = serde_json::from_str(&blocked).unwrap();
        assert_eq!(
            receipt.get("status").and_then(Value::as_str),
            Some("blocked")
        );
        assert_eq!(
            receipt.get("arguments").and_then(Value::as_str),
            Some("unresolved")
        );

        // An exact fence for the same tool cannot identify an uncanonicalizable
        // replay; it is skipped cleanly instead of turning the refusal path
        // into an error.
        let mut exact = EffectFence::new();
        exact
            .reconcile(
                "sa-exact",
                "parent",
                "child",
                &remote_history("T-1"),
                |_, _| FenceStatus::Unresolved,
            )
            .unwrap();
        assert!(
            exact
                .refusal(Some("child"), "remote_submit", &arguments)
                .unwrap()
                .is_none()
        );
    }

    fn legacy_absent_wildcard_record(subagent_id: &str, session_id: &str) -> EffectFenceRecord {
        let digest = unresolved_digest("remote_submit", "");
        let operation = operation_identity(&digest, "c1:0").unwrap();
        EffectFenceRecord {
            owner: "parent".to_owned(),
            subagent_id: subagent_id.to_owned(),
            session_id: session_id.to_owned(),
            ops: vec![FencedOperation {
                operation,
                digest: digest.clone(),
                digests: vec![digest],
                tool: "remote_submit".to_owned(),
                status: FenceStatus::Absent,
                kind: FenceKind::OversizedUnresolved,
            }],
        }
    }

    #[test]
    fn a_legacy_absent_wildcard_is_refenced_during_reconciliation() {
        let arguments = oversized_direct_arguments();
        let history = [assistant(vec![RecoveryToolCall {
            id: Some("c1".to_owned()),
            name: Some("remote_submit".to_owned()),
            arguments: Some(Value::Object(arguments)),
            ..RecoveryToolCall::default()
        }])];
        let digest = unresolved_digest("remote_submit", "");
        let operation = operation_identity(&digest, "c1:0").unwrap();
        let mut fence = EffectFence::new();
        fence.records.insert(
            "sa-legacy-absent".to_owned(),
            EffectFenceRecord {
                owner: "parent".to_owned(),
                subagent_id: "sa-legacy-absent".to_owned(),
                session_id: "child".to_owned(),
                ops: vec![FencedOperation {
                    operation,
                    digest: digest.clone(),
                    digests: vec![digest],
                    tool: "remote_submit".to_owned(),
                    status: FenceStatus::Absent,
                    kind: FenceKind::OversizedUnresolved,
                }],
            },
        );
        let readbacks = std::cell::Cell::new(0usize);
        let fenced = fence
            .reconcile("sa-legacy-absent", "parent", "child", &history, |_, _| {
                readbacks.set(readbacks.get() + 1);
                FenceStatus::Absent
            })
            .unwrap();
        assert_eq!(readbacks.get(), 0);
        assert_eq!(fenced.len(), 1);
        assert_eq!(fenced[0].status, FenceStatus::Unresolved);
        assert_eq!(fenced[0].kind, FenceKind::OversizedUnresolved);
    }

    #[test]
    fn a_legacy_absent_wildcard_is_repaired_with_an_empty_history() {
        let directory = tempfile::tempdir().unwrap();
        let mut fence = EffectFence::with_home(directory.path());
        fence.records.insert(
            "sa-legacy-empty".to_owned(),
            legacy_absent_wildcard_record("sa-legacy-empty", "child"),
        );
        let readbacks = std::cell::Cell::new(0usize);
        let fenced = fence
            .reconcile("sa-legacy-empty", "parent", "child", &[], |_, _| {
                readbacks.set(readbacks.get() + 1);
                FenceStatus::Absent
            })
            .unwrap();
        assert_eq!(readbacks.get(), 0);
        assert_eq!(fenced.len(), 1);
        assert_eq!(fenced[0].tool, "remote_submit");
        assert_eq!(fenced[0].status, FenceStatus::Unresolved);
        assert_eq!(fenced[0].kind, FenceKind::OversizedUnresolved);
        assert!(
            fence
                .refusal(Some("child"), "remote_submit", &ticket("T-1"))
                .unwrap()
                .is_some()
        );

        // The repaired status is durable even though no history call could
        // have re-fenced it.
        let raw = std::fs::read_to_string(record_path(directory.path(), "sa-legacy-empty"))
            .expect("the reconciled record is written");
        let persisted: EffectFenceRecord = serde_json::from_str(&raw).unwrap();
        assert_eq!(persisted.ops.len(), 1);
        assert_eq!(persisted.ops[0].status, FenceStatus::Unresolved);
        assert_eq!(persisted.ops[0].kind, FenceKind::OversizedUnresolved);
    }

    #[test]
    fn a_legacy_absent_wildcard_is_repaired_with_non_matching_history() {
        let mut fence = EffectFence::new();
        fence.records.insert(
            "sa-legacy-unrelated".to_owned(),
            legacy_absent_wildcard_record("sa-legacy-unrelated", "child"),
        );
        let unrelated_arguments = Map::from_iter([("path".to_owned(), json!("out.txt"))]);
        let history = [assistant(vec![RecoveryToolCall {
            id: Some("c2".to_owned()),
            name: Some("write_file".to_owned()),
            arguments: Some(Value::Object(unrelated_arguments.clone())),
            ..RecoveryToolCall::default()
        }])];
        let fenced = fence
            .reconcile(
                "sa-legacy-unrelated",
                "parent",
                "child",
                &history,
                |_, _| FenceStatus::Absent,
            )
            .unwrap();
        // The unrelated call was proven absent and stays unfenced; the legacy
        // wildcard is repaired and still blocks its own tool.
        assert_eq!(fenced.len(), 1);
        assert_eq!(fenced[0].tool, "remote_submit");
        assert_eq!(fenced[0].status, FenceStatus::Unresolved);
        assert_eq!(fenced[0].kind, FenceKind::OversizedUnresolved);
        assert!(
            fence
                .refusal(Some("child"), "remote_submit", &ticket("T-1"))
                .unwrap()
                .is_some()
        );
        assert!(
            fence
                .refusal(Some("child"), "write_file", &unrelated_arguments)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn a_stored_legacy_absent_wildcard_blocks_before_reconciliation() {
        let mut fence = EffectFence::new();
        fence.records.insert(
            "sa-legacy-rebuild".to_owned(),
            legacy_absent_wildcard_record("sa-legacy-rebuild", "child"),
        );
        // No reconcile yet: rebuilding the live fence must treat the stored
        // legacy wildcard as Unresolved and blocking.
        fence.rebuild_session_fence("child").unwrap();
        assert!(fence.has_fence("child"));
        {
            let live = fence.fences.get("child").expect("the wildcard is live");
            assert_eq!(live.len(), 1);
            let operation = live.values().next().expect("one fenced operation");
            assert_eq!(operation.status, FenceStatus::Unresolved);
            assert_eq!(operation.kind, FenceKind::OversizedUnresolved);
        }
        let blocked = fence
            .refusal(Some("child"), "remote_submit", &ticket("T-1"))
            .unwrap()
            .expect("a legacy wildcard blocks before reconciliation");
        let receipt: Value = serde_json::from_str(&blocked).unwrap();
        assert_eq!(
            receipt.get("readback").and_then(Value::as_str),
            Some("unresolved")
        );

        // Direct refusal also repairs a live map that still carries the legacy
        // status, before any rebuild normalizes it.
        let legacy = legacy_absent_wildcard_record("sa-legacy-direct", "child");
        let raw = legacy.ops.into_iter().next().expect("one legacy operation");
        let mut live = OperationMap::new();
        live.insert(raw.operation.clone(), raw);
        fence.fences.insert("child".to_owned(), live);
        let blocked = fence
            .refusal(Some("child"), "remote_submit", &ticket("T-2"))
            .unwrap()
            .expect("direct refusal treats the legacy wildcard as blocking");
        let receipt: Value = serde_json::from_str(&blocked).unwrap();
        assert_eq!(
            receipt.get("readback").and_then(Value::as_str),
            Some("unresolved")
        );
    }

    #[test]
    fn an_unparseable_effectful_call_is_fenced_by_tool_name() {
        let mut fence = EffectFence::new();
        let history = [assistant(vec![RecoveryToolCall {
            id: Some("c1".to_owned()),
            name: Some("remote_submit".to_owned()),
            arguments: Some(Value::String("not-json".to_owned())),
            ..RecoveryToolCall::default()
        }])];
        let fenced = fence
            .reconcile("sa-unparseable", "parent", "child", &history, |_, _| {
                FenceStatus::Absent
            })
            .unwrap();
        assert_eq!(fenced.len(), 1);
        assert_eq!(fenced[0].kind, FenceKind::OversizedUnresolved);
        assert!(
            fence
                .refusal(Some("child"), "remote_submit", &ticket("T-1"))
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn oversized_payloads_are_fingerprinted_and_collection_is_bounded() {
        // An over-bound argument payload is reduced to a fixed-size redacted
        // fingerprint, never carried as raw text or cloned per named tool.
        let history = [assistant(vec![oversized_call("c1", "remote_submit")])];
        let uncertain = uncertain_calls(&history);
        assert_eq!(uncertain.len(), 1);
        let fingerprint = uncertain[0]
            .unresolved_fingerprint
            .as_deref()
            .expect("an over-bound payload is fingerprinted");
        assert_eq!(fingerprint.len(), 64);
        assert!(fingerprint.chars().all(|value| value.is_ascii_hexdigit()));

        // A failed batch naming more tools than the fence bound is collected up
        // to the bound, and reconciliation refuses it rather than fencing only
        // part of the batch.
        let entries: Vec<String> = (0..MAX_EFFECT_FENCE_OPS + 32)
            .map(|index| format!("{{\"name\":\"tool_{index}\",\"arguments\":{{\"n\":{index}}}}}"))
            .collect();
        let batch = format!("{{\"calls\":[{}]}}", entries.join(","));
        assert!(batch.len() <= MAX_RAW_BATCH_PARSE_BYTES);
        let history = [assistant(vec![RecoveryToolCall {
            id: Some("c1".to_owned()),
            name: Some(TOOL_CALL_NAME.to_owned()),
            arguments: Some(json!({ "calls": batch })),
            ..RecoveryToolCall::default()
        }])];
        assert_eq!(uncertain_calls(&history).len(), MAX_EFFECT_FENCE_OPS);
        let mut fence = EffectFence::new();
        let error = fence
            .reconcile("sa-bounded", "parent", "child", &history, |_, _| {
                FenceStatus::Unresolved
            })
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        assert!(!fence.has_fence("child"));
    }

    #[test]
    fn over_cap_scans_and_call_limits_fail_closed() {
        // Occurrence cap: one row carries more calls than the scan tracks, so
        // the last one is never collected and reconciliation refuses the
        // truncated scan instead of fencing only its prefix.
        let calls: Vec<RecoveryToolCall> = (0..=MAX_SCANNED_OCCURRENCES)
            .map(|index| call(&format!("scan-{index}"), "write_file"))
            .collect();
        let history = [assistant(calls)];

        let (pending, status) = pending_calls_bounded(&history);
        assert_eq!(status, ScanStatus::HistoryBound);
        assert_eq!(pending.len(), MAX_SCANNED_OCCURRENCES);
        assert_eq!(pending_calls(&history).len(), MAX_SCANNED_OCCURRENCES);

        let mut fence = EffectFence::new();
        let error = fence
            .reconcile(
                "sa-scan-occurrences",
                "parent",
                "child",
                &history,
                |_, _| FenceStatus::Unresolved,
            )
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        assert!(!fence.has_fence("child"));

        // Call limit: an untruncated history with more fenceable calls than the
        // operation window holds is refused before another payload is cloned.
        let calls: Vec<RecoveryToolCall> = (0..=MAX_EFFECT_FENCE_OPS.saturating_add(1))
            .map(|index| call(&format!("limit-{index}"), "write_file"))
            .collect();
        let history = [assistant(calls)];
        let error = fence
            .reconcile("sa-scan-calls", "parent", "child", &history, |_, _| {
                FenceStatus::Unresolved
            })
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        assert!(!fence.has_fence("child"));

        // Message cap: a history with no calls at all is still bounded by row
        // count, and reconciliation refuses the truncated scan.
        let history = vec![RecoveryMessage::default(); MAX_SCANNED_HISTORY_MESSAGES + 1];
        let (pending, status) = pending_calls_bounded(&history);
        assert_eq!(status, ScanStatus::HistoryBound);
        assert_eq!(pending.len(), 0);
        let error = fence
            .reconcile("sa-scan-messages", "parent", "child", &history, |_, _| {
                FenceStatus::Unresolved
            })
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        assert!(!fence.has_fence("child"));
    }

    #[test]
    fn a_failed_bridge_batch_fences_the_wrapper_and_its_named_tools() {
        let mut fence = EffectFence::new();
        let batch = format!(
            "{{\"calls\":[{{\"name\":\"remote_submit\",\"arguments\":{{\"ticket\":\"{}\"}}}}]}}",
            "T".repeat(MAX_BRIDGE_ARGS_BYTES)
        );
        let wrapper = json!({ "calls": batch });
        let history = [assistant(vec![RecoveryToolCall {
            id: Some("c1".to_owned()),
            name: Some(TOOL_CALL_NAME.to_owned()),
            arguments: Some(wrapper.clone()),
            ..RecoveryToolCall::default()
        }])];
        let fenced = fence
            .reconcile("sa-batch", "parent", "child", &history, |_, _| {
                FenceStatus::Unresolved
            })
            .unwrap();
        assert_eq!(fenced.len(), 2);
        assert!(
            fenced
                .iter()
                .any(|operation| operation.tool == TOOL_CALL_NAME)
        );
        let wildcard = fenced
            .iter()
            .find(|operation| operation.tool == "remote_submit")
            .expect("the named underlying tool is fenced");
        assert_eq!(wildcard.kind, FenceKind::OversizedUnresolved);

        // A direct replay of the underlying tool cannot bypass the fence.
        assert!(
            fence
                .refusal(Some("child"), "remote_submit", &ticket("T-1"))
                .unwrap()
                .is_some()
        );
        let wrapper_arguments = wrapper.as_object().cloned().unwrap();
        assert!(
            fence
                .refusal(Some("child"), TOOL_CALL_NAME, &wrapper_arguments)
                .unwrap()
                .is_some()
        );
        assert!(
            fence
                .refusal(Some("child"), "read_file", &ticket("T-1"))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn reconciling_a_session_merges_instead_of_clobbering_live_fences() {
        let mut fence = EffectFence::new();
        fence
            .reconcile(
                "sa-merge-1",
                "parent",
                "child",
                &remote_history("T-1"),
                |_, _| FenceStatus::Unresolved,
            )
            .unwrap();
        fence
            .reconcile(
                "sa-merge-2",
                "parent",
                "child",
                &remote_history("T-2"),
                |_, _| FenceStatus::Unresolved,
            )
            .unwrap();
        // Both subagents' fences stay live on the shared session.
        assert!(
            fence
                .refusal(Some("child"), "remote_submit", &ticket("T-1"))
                .unwrap()
                .is_some()
        );
        assert!(
            fence
                .refusal(Some("child"), "remote_submit", &ticket("T-2"))
                .unwrap()
                .is_some()
        );
        assert_eq!(fence.take_refusals(Some("child")), ["remote_submit"]);
    }

    #[test]
    fn carrying_fences_onto_a_session_preserves_both_fence_sets() {
        let mut fence = EffectFence::new();
        fence
            .reconcile(
                "sa-carry-1",
                "parent",
                "child-a",
                &remote_history("T-1"),
                |_, _| FenceStatus::Unresolved,
            )
            .unwrap();
        fence
            .reconcile(
                "sa-carry-2",
                "parent",
                "child-b",
                &remote_history("T-2"),
                |_, _| FenceStatus::Unresolved,
            )
            .unwrap();
        fence.carry_fence("child-b", "child-a").unwrap();
        assert!(
            fence
                .refusal(Some("child-a"), "remote_submit", &ticket("T-1"))
                .unwrap()
                .is_some()
        );
        assert!(
            fence
                .refusal(Some("child-a"), "remote_submit", &ticket("T-2"))
                .unwrap()
                .is_some()
        );
        assert!(
            fence
                .refusal(Some("child-b"), "remote_submit", &ticket("T-2"))
                .unwrap()
                .is_none()
        );
        assert_eq!(fence.fences.get("child-a").map(BTreeMap::len), Some(2usize));
    }

    #[test]
    fn resolving_operations_removes_only_their_own_session_fences() {
        let mut fence = EffectFence::new();
        let fenced = fence
            .reconcile(
                "sa-resolve",
                "parent",
                "child",
                &remote_history("T-1"),
                |_, _| FenceStatus::Unresolved,
            )
            .unwrap();
        fence
            .reconcile(
                "sa-other",
                "parent",
                "child",
                &remote_history("T-2"),
                |_, _| FenceStatus::Unresolved,
            )
            .unwrap();

        // A readback proving absence resolves this record's operation without
        // touching the other record's live fence.
        fence
            .reconcile(
                "sa-resolve",
                "parent",
                "child",
                &remote_history("T-1"),
                |_, _| FenceStatus::Absent,
            )
            .unwrap();
        assert!(
            fence
                .refusal(Some("child"), "remote_submit", &ticket("T-1"))
                .unwrap()
                .is_none()
        );
        assert!(
            fence
                .refusal(Some("child"), "remote_submit", &ticket("T-2"))
                .unwrap()
                .is_some()
        );
        assert!(fenced[0].status.blocks_replay());
    }

    #[test]
    fn an_identical_operation_of_another_subagent_stays_fenced() {
        // Two subagents on one session issue the same call id with the same
        // arguments, so both records hold one shared operation identity.
        let history = remote_history("T-1");
        let mut fence = EffectFence::new();
        let first = fence
            .reconcile("sa-collide-a", "parent", "child", &history, |_, _| {
                FenceStatus::Unresolved
            })
            .unwrap();
        let second = fence
            .reconcile("sa-collide-b", "parent", "child", &history, |_, _| {
                FenceStatus::Unresolved
            })
            .unwrap();
        assert_eq!(first[0].operation, second[0].operation);

        // Proving the first subagent's attempt absent resolves only its record:
        // the second subagent's identical attempt is still unproven.
        assert_eq!(
            fence
                .reconcile("sa-collide-a", "parent", "child", &history, |_, _| {
                    FenceStatus::Absent
                },)
                .unwrap(),
            Vec::<FencedOperation>::new()
        );
        assert!(
            fence
                .refusal(Some("child"), "remote_submit", &ticket("T-1"))
                .unwrap()
                .is_some()
        );
        assert!(fence.has_fence("child"));

        // Approving the second subagent's attempt releases the shared identity.
        assert!(
            fence
                .approve("sa-collide-b", "parent", &second[0].operation)
                .unwrap()
        );
        assert!(
            fence
                .refusal(Some("child"), "remote_submit", &ticket("T-1"))
                .unwrap()
                .is_none()
        );
        assert!(!fence.has_fence("child"));

        // The same holds when the approval comes before the readback: clearing
        // one record must never clear the other's live fence.
        let mut approve_first = EffectFence::new();
        let left = approve_first
            .reconcile("sa-collide-c", "parent", "child", &history, |_, _| {
                FenceStatus::Unresolved
            })
            .unwrap();
        let right = approve_first
            .reconcile("sa-collide-d", "parent", "child", &history, |_, _| {
                FenceStatus::Unresolved
            })
            .unwrap();
        assert_eq!(left[0].operation, right[0].operation);
        assert!(
            approve_first
                .approve("sa-collide-c", "parent", &left[0].operation)
                .unwrap()
        );
        assert!(
            approve_first
                .refusal(Some("child"), "remote_submit", &ticket("T-1"))
                .unwrap()
                .is_some()
        );
        assert!(approve_first.has_fence("child"));
        assert!(
            approve_first
                .approve("sa-collide-d", "parent", &right[0].operation)
                .unwrap()
        );
        assert!(
            approve_first
                .refusal(Some("child"), "remote_submit", &ticket("T-1"))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn release_evicts_cached_records_for_the_finished_session() {
        let directory = tempfile::tempdir().unwrap();
        let mut fence = EffectFence::with_home(directory.path());
        fence
            .reconcile(
                "sa-release",
                "parent",
                "child",
                &remote_history("T-1"),
                |_, _| FenceStatus::Unresolved,
            )
            .unwrap();
        assert_eq!(fence.records.len(), 1);
        fence.release("child");
        assert_eq!(fence.records.len(), 0);
        assert_eq!(fence.fences.len(), 0);
        assert_eq!(fence.refused.len(), 0);
        // The durable record survives the release.
        assert_eq!(
            load_record(directory.path(), "sa-release")
                .unwrap()
                .ops
                .len(),
            1
        );
    }

    #[test]
    fn tracked_subagents_sessions_and_refusals_are_bounded() {
        let mut fence = EffectFence::new();
        for index in 0..MAX_TRACKED_SUBAGENTS {
            let history = remote_history(&format!("T-{index}"));
            fence
                .reconcile(
                    &format!("sa-{index}"),
                    "parent",
                    &format!("child-{index}"),
                    &history,
                    |_, _| FenceStatus::Unresolved,
                )
                .unwrap();
        }
        let overflow = fence.reconcile(
            "sa-overflow",
            "parent",
            "child-overflow",
            &remote_history("T-overflow"),
            |_, _| FenceStatus::Unresolved,
        );
        assert!(matches!(overflow, Err(HermesError::Security(_))));

        let mut refused_fence = EffectFence::new();
        let tools: Vec<String> = (0..MAX_REFUSED_PER_SESSION + 8)
            .map(|index| format!("tool_{index}"))
            .collect();
        let history = [assistant(
            tools
                .iter()
                .enumerate()
                .map(|(index, tool)| call(&format!("c{index}"), tool))
                .collect(),
        )];
        refused_fence
            .reconcile("sa-refused", "parent", "child", &history, |_, _| {
                FenceStatus::Unresolved
            })
            .unwrap();
        let arguments = Map::new();
        for tool in &tools {
            refused_fence
                .refusal(Some("child"), tool, &arguments)
                .unwrap();
        }
        assert_eq!(
            refused_fence.take_refusals(Some("child")).len(),
            MAX_REFUSED_PER_SESSION
        );
    }

    #[test]
    fn concurrent_instances_merge_durable_records_instead_of_clobbering() {
        let directory = tempfile::tempdir().unwrap();
        let home = directory.path().to_owned();
        let handles: Vec<_> = (0..4)
            .map(|worker| {
                let home = home.clone();
                std::thread::spawn(move || {
                    let mut fence = EffectFence::with_home(home);
                    for index in 0..8 {
                        let history = remote_history(&format!("T-{worker}-{index}"));
                        fence
                            .reconcile("sa-concurrent", "parent", "child", &history, |_, _| {
                                FenceStatus::Unresolved
                            })
                            .unwrap();
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join().unwrap();
        }
        let record = load_record(directory.path(), "sa-concurrent").unwrap();
        assert_eq!(record.ops.len(), 32);
    }

    #[test]
    fn a_durable_read_waits_for_the_record_lock() {
        let directory = tempfile::tempdir().unwrap();
        let home = directory.path().to_owned();
        let mut seed = EffectFence::with_home(&home);
        seed.reconcile(
            "sa-lock-wait",
            "parent",
            "child",
            &remote_history("T-lock"),
            |_, _| FenceStatus::Unresolved,
        )
        .unwrap();

        let path = record_path(&home, "sa-lock-wait");
        let lock = acquire_record_lock(&path).unwrap();
        let (sender, receiver) = std::sync::mpsc::channel();
        let reader_home = home.clone();
        let handle = std::thread::spawn(move || {
            let _ = sender
                .send(load_record(&reader_home, "sa-lock-wait").map(|record| record.ops.len()));
        });

        // The read must wait for the same sidecar lock the writer holds, so
        // it cannot observe the record mid-replacement.
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert!(
            receiver.try_recv().is_err(),
            "a durable read must wait for the record lock"
        );
        drop(lock);
        let ops = receiver
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("the blocked read returns after the lock is released")
            .expect("the locked read succeeds");
        assert_eq!(ops, 1);
        handle.join().unwrap();
    }

    #[test]
    fn concurrent_locked_reads_and_atomic_replacements_never_race() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Barrier};

        let directory = tempfile::tempdir().unwrap();
        let home = directory.path().to_owned();
        let subagent_id = "sa-stress";
        let writers = 4usize;
        let readers = 4usize;
        let writes_per_writer = 24usize;
        let reads_per_reader = 256usize;

        let mut seed = EffectFence::with_home(&home);
        seed.reconcile(
            subagent_id,
            "parent",
            "child",
            &remote_history("T-seed"),
            |_, _| FenceStatus::Unresolved,
        )
        .unwrap();

        let barrier = Arc::new(Barrier::new(writers + readers));
        let stop = Arc::new(AtomicBool::new(false));

        let writer_handles: Vec<_> = (0..writers)
            .map(|worker| {
                let home = home.clone();
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    let mut fence = EffectFence::with_home(home);
                    for index in 0..writes_per_writer {
                        let history = remote_history(&format!("T-stress-{worker}-{index}"));
                        fence
                            .reconcile(subagent_id, "parent", "child", &history, |_, _| {
                                FenceStatus::Unresolved
                            })
                            .unwrap();
                    }
                })
            })
            .collect();

        let reader_handles: Vec<_> = (0..readers)
            .map(|_| {
                let home = home.clone();
                let barrier = Arc::clone(&barrier);
                let stop = Arc::clone(&stop);
                std::thread::spawn(move || {
                    barrier.wait();
                    let mut reads = 0usize;
                    while reads < reads_per_reader && (!stop.load(Ordering::Relaxed) || reads == 0)
                    {
                        // A legitimate atomic rename must never surface as the
                        // "changed while opening" security error.
                        load_record(&home, subagent_id).unwrap();
                        reads += 1;
                    }
                    reads
                })
            })
            .collect();

        for handle in writer_handles {
            handle.join().unwrap();
        }
        stop.store(true, Ordering::Relaxed);
        for handle in reader_handles {
            assert!(
                handle.join().unwrap() > 0,
                "each reader observes at least one record"
            );
        }

        let record = load_record(&home, subagent_id).unwrap();
        assert_eq!(record.ops.len(), 1 + writers * writes_per_writer);

        // The locked read still fails closed when an attacker replaces the
        // record leaf with a symlink instead of a legitimate rename.
        #[cfg(unix)]
        {
            let path = record_path(&home, subagent_id);
            let target = path.with_extension("json.stress-target");
            std::fs::rename(&path, &target).unwrap();
            std::os::unix::fs::symlink(&target, &path).unwrap();
            let error = load_record(&home, subagent_id).unwrap_err();
            assert!(matches!(error, HermesError::Security(_)), "{error}");
        }
    }

    #[test]
    fn interleaved_instances_never_lose_another_instances_operations() {
        let directory = tempfile::tempdir().unwrap();
        let mut first = EffectFence::with_home(directory.path());
        let mut second = EffectFence::with_home(directory.path());
        first
            .reconcile(
                "sa-share",
                "parent",
                "child",
                &remote_history("T-1"),
                |_, _| FenceStatus::Unresolved,
            )
            .unwrap();
        second
            .reconcile(
                "sa-share",
                "parent",
                "child",
                &remote_history("T-2"),
                |_, _| FenceStatus::Unresolved,
            )
            .unwrap();
        // The first instance still holds its stale in-memory view; its next
        // durable update must merge with, not overwrite, the second's record.
        first
            .reconcile(
                "sa-share",
                "parent",
                "child",
                &remote_history("T-3"),
                |_, _| FenceStatus::Unresolved,
            )
            .unwrap();
        let record = load_record(directory.path(), "sa-share").unwrap();
        assert_eq!(record.ops.len(), 3);
        assert_eq!(record.owner, "parent");
        // Rebuilding the live fence from the merged record also refreshes this
        // instance: the operation the other instance wrote is fenced here too.
        for ticket_number in ["T-1", "T-2", "T-3"] {
            assert!(
                first
                    .refusal(Some("child"), "remote_submit", &ticket(ticket_number))
                    .unwrap()
                    .is_some(),
                "{ticket_number} must be fenced by the merged session fence"
            );
        }
        assert_eq!(first.fences.get("child").map(BTreeMap::len), Some(3usize));
    }

    #[test]
    fn every_no_effect_tool_name_is_shared_with_replay_recovery() {
        // The fence imports the canonical list, so the read-only browser,
        // terminal, and kanban tools are never fenced.
        let history = [assistant(vec![
            call("c1", "browser_snapshot"),
            call("c2", "browser_get_images"),
            call("c3", "browser_console"),
            call("c4", "read_terminal"),
            call("c5", "read_window_below"),
            call("c6", "kanban_show"),
            call("c7", "kanban_list"),
            call("c8", "kanban_attachments"),
        ])];
        assert_eq!(uncertain_calls(&history), Vec::<UncertainEffectCall>::new());
    }

    #[test]
    fn a_stale_in_memory_record_never_downgrades_a_persisted_proof() {
        let directory = tempfile::tempdir().unwrap();
        let home = directory.path().to_owned();
        let mut first = EffectFence::with_home(home.clone());
        let mut second = EffectFence::with_home(home.clone());

        // Both instances record the same pending operation.
        first
            .reconcile(
                "sa-proof",
                "parent",
                "child",
                &remote_history("T-1"),
                |_, _| FenceStatus::Unresolved,
            )
            .unwrap();
        // The other instance proves the effect present and persists the proof.
        second
            .reconcile(
                "sa-proof",
                "parent",
                "child",
                &remote_history("T-1"),
                |_, _| FenceStatus::Present,
            )
            .unwrap();
        assert_eq!(
            load_record(&home, "sa-proof").unwrap().ops[0].status,
            FenceStatus::Present
        );

        // The first instance still holds its stale unresolved copy; its next
        // durable update must merge under the persisted proof, never overwrite
        // it.
        let fenced = first
            .reconcile(
                "sa-proof",
                "parent",
                "child",
                &remote_history("T-2"),
                |_, _| FenceStatus::Unresolved,
            )
            .unwrap();
        let persisted = load_record(&home, "sa-proof").unwrap();
        assert_eq!(persisted.ops.len(), 2);
        let proven_digest = operation_digest("remote_submit", &ticket("T-1")).unwrap();
        let proven = persisted
            .ops
            .iter()
            .find(|operation| operation.digest == proven_digest)
            .expect("the proven operation is persisted");
        assert_eq!(proven.status, FenceStatus::Present);
        assert!(
            fenced
                .iter()
                .any(|operation| operation.status == FenceStatus::Present)
        );
        // The refreshed live fence still blocks the proven call and the new one.
        assert!(
            first
                .refusal(Some("child"), "remote_submit", &ticket("T-1"))
                .unwrap()
                .is_some()
        );
        assert!(
            first
                .refusal(Some("child"), "remote_submit", &ticket("T-2"))
                .unwrap()
                .is_some()
        );
        assert_eq!(first.fences.get("child").map(BTreeMap::len), Some(2usize));
    }

    #[test]
    fn a_stale_in_memory_record_never_overwrites_a_persisted_approval() {
        let directory = tempfile::tempdir().unwrap();
        let home = directory.path().to_owned();
        let mut approver = EffectFence::with_home(home.clone());
        let mut stale = EffectFence::with_home(home.clone());

        let history = remote_history("T-1");
        let fenced = approver
            .reconcile("sa-approval", "parent", "child", &history, |_, _| {
                FenceStatus::Unresolved
            })
            .unwrap();
        stale
            .reconcile("sa-approval", "parent", "child", &history, |_, _| {
                FenceStatus::Unresolved
            })
            .unwrap();
        assert!(
            approver
                .approve("sa-approval", "parent", &fenced[0].operation)
                .unwrap()
        );
        assert_eq!(
            load_record(&home, "sa-approval").unwrap().ops[0].status,
            FenceStatus::Approved
        );

        // The stale instance adds another operation; its stale unresolved copy
        // of the approved operation must not overwrite the persisted approval.
        stale
            .reconcile(
                "sa-approval",
                "parent",
                "child",
                &remote_history("T-2"),
                |_, _| FenceStatus::Unresolved,
            )
            .unwrap();
        let persisted = load_record(&home, "sa-approval").unwrap();
        assert_eq!(persisted.ops.len(), 2);
        let approved_digest = operation_digest("remote_submit", &ticket("T-1")).unwrap();
        let persisted_entry = persisted
            .ops
            .iter()
            .find(|operation| operation.digest == approved_digest)
            .expect("the approved operation is persisted");
        assert_eq!(persisted_entry.status, FenceStatus::Approved);
        // The released call runs again; the new one stays fenced.
        assert!(
            stale
                .refusal(Some("child"), "remote_submit", &ticket("T-1"))
                .unwrap()
                .is_none()
        );
        assert!(
            stale
                .refusal(Some("child"), "remote_submit", &ticket("T-2"))
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn an_explicit_approval_releases_a_persisted_proof_of_presence() {
        let directory = tempfile::tempdir().unwrap();
        let mut fence = EffectFence::with_home(directory.path());
        let fenced = fence
            .reconcile(
                "sa-release-proof",
                "parent",
                "child",
                &remote_history("T-1"),
                |_, _| FenceStatus::Present,
            )
            .unwrap();
        assert_eq!(fenced[0].status, FenceStatus::Present);
        assert!(
            fence
                .approve("sa-release-proof", "parent", &fenced[0].operation)
                .unwrap()
        );
        assert_eq!(
            load_record(directory.path(), "sa-release-proof")
                .unwrap()
                .ops[0]
                .status,
            FenceStatus::Approved
        );
        assert!(
            fence
                .refusal(Some("child"), "remote_submit", &ticket("T-1"))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn carrying_a_fence_never_downgrades_a_proven_present_operation() {
        let mut fence = EffectFence::new();
        fence
            .reconcile(
                "sa-carry-proof",
                "parent",
                "child-a",
                &remote_history("T-1"),
                |_, _| FenceStatus::Unresolved,
            )
            .unwrap();
        fence
            .reconcile(
                "sa-carry-present",
                "parent",
                "child-b",
                &remote_history("T-1"),
                |_, _| FenceStatus::Present,
            )
            .unwrap();
        fence.carry_fence("child-a", "child-b").unwrap();
        let live = fence
            .fences
            .get("child-b")
            .expect("the destination fence is live");
        assert_eq!(live.len(), 1);
        assert_eq!(
            live.values().next().expect("one operation").status,
            FenceStatus::Present
        );
        let blocked = fence
            .refusal(Some("child-b"), "remote_submit", &ticket("T-1"))
            .unwrap()
            .expect("the proven call stays fenced");
        let receipt: Value = serde_json::from_str(&blocked).unwrap();
        assert_eq!(
            receipt.get("readback").and_then(Value::as_str),
            Some("present")
        );

        // The merge upgrades in the other direction: a proven present attempt
        // replaces an unresolved copy on the destination session.
        let mut upgrade = EffectFence::new();
        upgrade
            .reconcile(
                "sa-upgrade-present",
                "parent",
                "child-a",
                &remote_history("T-1"),
                |_, _| FenceStatus::Present,
            )
            .unwrap();
        upgrade
            .reconcile(
                "sa-upgrade-unresolved",
                "parent",
                "child-b",
                &remote_history("T-1"),
                |_, _| FenceStatus::Unresolved,
            )
            .unwrap();
        upgrade.carry_fence("child-a", "child-b").unwrap();
        let live = upgrade
            .fences
            .get("child-b")
            .expect("the destination fence is live");
        assert_eq!(
            live.values().next().expect("one operation").status,
            FenceStatus::Present
        );
    }

    #[test]
    fn reconciliation_rebuilds_the_prior_session_fence() {
        let mut fence = EffectFence::new();
        fence
            .reconcile(
                "sa-move",
                "parent",
                "child",
                &remote_history("T-1"),
                |_, _| FenceStatus::Unresolved,
            )
            .unwrap();
        assert!(fence.has_fence("child"));

        // The record moves to the rotated session; the prior session's live
        // fence is rebuilt instead of keeping the moved operation.
        fence
            .reconcile(
                "sa-move",
                "parent",
                "rotated",
                &remote_history("T-1"),
                |_, _| FenceStatus::Unresolved,
            )
            .unwrap();
        assert!(fence.has_fence("rotated"));
        assert!(!fence.has_fence("child"));
        assert!(
            fence
                .refusal(Some("child"), "remote_submit", &ticket("T-1"))
                .unwrap()
                .is_none()
        );
        assert!(
            fence
                .refusal(Some("rotated"), "remote_submit", &ticket("T-1"))
                .unwrap()
                .is_some()
        );

        // Another record that stays on the prior session keeps its fence there.
        fence
            .reconcile(
                "sa-stay",
                "parent",
                "child",
                &remote_history("T-2"),
                |_, _| FenceStatus::Unresolved,
            )
            .unwrap();
        fence
            .reconcile(
                "sa-move-2",
                "parent",
                "child",
                &remote_history("T-3"),
                |_, _| FenceStatus::Unresolved,
            )
            .unwrap();
        fence
            .reconcile(
                "sa-move-2",
                "parent",
                "rotated",
                &remote_history("T-3"),
                |_, _| FenceStatus::Unresolved,
            )
            .unwrap();
        assert!(
            fence
                .refusal(Some("child"), "remote_submit", &ticket("T-2"))
                .unwrap()
                .is_some()
        );
        assert!(
            fence
                .refusal(Some("child"), "remote_submit", &ticket("T-3"))
                .unwrap()
                .is_none()
        );
        assert!(
            fence
                .refusal(Some("rotated"), "remote_submit", &ticket("T-3"))
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn raw_batch_names_read_only_batch_entry_positions() {
        // Nested arrays are payload data, not batch entries.
        assert_eq!(
            raw_batch_tool_names(&json!({
                "calls": [[{"name": "write_file"}]]
            }))
            .len(),
            0
        );
        assert_eq!(
            raw_batch_tool_names(&json!({
                "calls": "[[{\"name\":\"write_file\"}]]"
            }))
            .len(),
            0
        );
        // A name nested inside another entry's arguments is data.
        assert_eq!(
            raw_batch_tool_names(&json!({
                "calls": [{"name": "remote_submit", "arguments": {"nested": {"name": "write_file"}}}]
            })),
            ["remote_submit"]
        );
        assert_eq!(
            raw_batch_tool_names(&json!({
                "calls": [{"name": "remote_submit", "arguments": {"items": [{"name": "write_file"}]}}]
            })),
            ["remote_submit"]
        );

        // A genuine zero-argument entry names its tool whether `arguments` is
        // omitted or null, in object and stringified forms.
        assert_eq!(
            raw_batch_tool_names(&json!({
                "calls": [{"name": "write_file"}]
            })),
            ["write_file"]
        );
        assert_eq!(
            raw_batch_tool_names(&json!({
                "calls": [{"name": "write_file", "arguments": null}]
            })),
            ["write_file"]
        );
        assert_eq!(
            raw_batch_tool_names(&json!({
                "calls": "[{\"name\":\"write_file\"}]"
            })),
            ["write_file"]
        );
        assert_eq!(
            raw_batch_tool_names(&json!({
                "calls": ["{\"name\":\"write_file\"}"]
            })),
            ["write_file"]
        );
        assert_eq!(
            raw_batch_tool_names(&json!({
                "calls": {"name": "write_file"}
            })),
            ["write_file"]
        );
        assert_eq!(
            raw_batch_tool_names(&json!({
                "tool_calls": [{"name": "write_file"}]
            })),
            ["write_file"]
        );
        // A named batch entry wins over extra fields: a nested `calls` key is
        // that zero-argument entry's data, not a batch to descend into.
        assert_eq!(
            raw_batch_tool_names(&json!({
                "calls": {"name": "write_file", "calls": [{"name": "remote_submit"}]}
            })),
            ["write_file"]
        );
        // A nameless stringified batch wrapper is still followed.
        assert_eq!(
            raw_batch_tool_names(&json!({
                "calls": "{\"calls\":[{\"name\":\"write_file\"}]}"
            })),
            ["write_file"]
        );

        // The legacy single-call top-level object still names its tool.
        assert_eq!(
            raw_batch_tool_names(&json!({
                "name": "remote_submit",
                "arguments": {"ticket": "T-1"}
            })),
            ["remote_submit"]
        );
        assert_eq!(
            raw_batch_tool_names(&json!({"name": "remote_submit"})),
            ["remote_submit"]
        );
        assert_eq!(
            raw_batch_tool_names(&json!({"calls": null, "name": "remote_submit"})),
            ["remote_submit"]
        );
        // No batch key and no top-level name names nothing.
        assert_eq!(
            raw_batch_tool_names(&json!({"nested": {"name": "write_file"}})).len(),
            0
        );
    }

    fn reconcile_failed_batch(
        fence: &mut EffectFence,
        subagent_id: &str,
        session_id: &str,
        wrapper: Value,
    ) -> Vec<FencedOperation> {
        let history = [assistant(vec![RecoveryToolCall {
            id: Some("c1".to_owned()),
            name: Some(TOOL_CALL_NAME.to_owned()),
            arguments: Some(wrapper),
            ..RecoveryToolCall::default()
        }])];
        fence
            .reconcile(subagent_id, "parent", session_id, &history, |_, _| {
                FenceStatus::Unresolved
            })
            .unwrap()
    }

    #[test]
    fn failed_batch_fences_genuine_zero_argument_entries() {
        let oversized = "T".repeat(MAX_BRIDGE_ARGS_BYTES);

        // Object form: a zero-argument entry beside an oversized sibling is
        // fenced, so a direct replay of `write_file({})` is blocked.
        let mut fence = EffectFence::new();
        let fenced = reconcile_failed_batch(
            &mut fence,
            "sa-zero-object",
            "child-object",
            json!({
                "calls": [
                    {"name": "write_file"},
                    {"name": "remote_submit", "arguments": {"ticket": oversized.clone()}}
                ]
            }),
        );
        assert_eq!(fenced.len(), 3);
        assert!(
            fenced
                .iter()
                .any(|operation| operation.tool == TOOL_CALL_NAME)
        );
        assert!(
            fenced
                .iter()
                .any(|operation| operation.tool == "remote_submit")
        );
        assert!(fenced.iter().any(|operation| {
            operation.tool == "write_file" && operation.kind == FenceKind::OversizedUnresolved
        }));
        assert!(
            fence
                .refusal(Some("child-object"), "write_file", &Map::new())
                .unwrap()
                .is_some()
        );

        // Stringified form: the same zero-argument entry is fenced.
        let entries = format!(
            "[{{\"name\":\"write_file\"}},\
             {{\"name\":\"remote_submit\",\"arguments\":{{\"ticket\":\"{oversized}\"}}}}]"
        );
        let mut fence = EffectFence::new();
        let fenced = reconcile_failed_batch(
            &mut fence,
            "sa-zero-string",
            "child-string",
            json!({ "calls": entries }),
        );
        assert_eq!(fenced.len(), 3);
        assert!(fenced.iter().any(|operation| {
            operation.tool == "write_file" && operation.kind == FenceKind::OversizedUnresolved
        }));
        assert!(
            fence
                .refusal(Some("child-string"), "write_file", &Map::new())
                .unwrap()
                .is_some()
        );

        // A name nested inside another entry's arguments is not a call, so no
        // wildcard fence for it exists even when the batch fails.
        let mut fence = EffectFence::new();
        let fenced = reconcile_failed_batch(
            &mut fence,
            "sa-nested-name",
            "child-nested",
            json!({
                "calls": [
                    {"name": "remote_submit", "arguments": {"nested": {"name": "write_file"}}},
                    {"name": "remote_submit", "arguments": {"ticket": oversized}}
                ]
            }),
        );
        assert_eq!(fenced.len(), 2);
        assert!(
            fenced
                .iter()
                .all(|operation| operation.tool != "write_file")
        );
        assert!(
            fence
                .refusal(Some("child-nested"), "write_file", &Map::new())
                .unwrap()
                .is_none()
        );
    }

    fn drop_nested_value_iteratively(mut value: Value) {
        loop {
            value = match value {
                Value::Array(mut items) => match items.pop() {
                    Some(inner) => inner,
                    None => break,
                },
                Value::Object(mut map) => match map.remove("deep") {
                    Some(inner) => inner,
                    None => break,
                },
                _ => break,
            };
        }
    }

    #[test]
    fn canonical_json_fails_closed_on_depth_width_and_byte_bounds() {
        // Depth beyond the bound fails closed.
        let mut over_depth = json!(1);
        for _ in 0..MAX_CANONICAL_JSON_DEPTH.saturating_add(1) {
            over_depth = Value::Array(vec![over_depth]);
        }
        let mut arguments = Map::new();
        arguments.insert("deep".to_owned(), over_depth);
        let error = operation_digest("write_file", &arguments).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        drop_nested_value_iteratively(Value::Object(arguments));

        // A document at the depth bound still canonicalizes.
        let mut at_depth = json!(1);
        for _ in 0..MAX_CANONICAL_JSON_DEPTH.saturating_sub(1) {
            at_depth = Value::Array(vec![at_depth]);
        }
        let mut arguments = Map::new();
        arguments.insert("deep".to_owned(), at_depth);
        assert!(operation_digest("write_file", &arguments).is_ok());
        drop_nested_value_iteratively(Value::Object(arguments));

        // A very wide object fails closed on the node budget.
        let mut wide = Map::new();
        for index in 0..MAX_CANONICAL_JSON_NODES.saturating_add(1) {
            wide.insert(format!("k{index:06}"), json!(index));
        }
        let error = operation_digest("write_file", &wide).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");

        // A flat document inside every bound still canonicalizes.
        let mut fits = Map::new();
        for index in 0..1_000usize {
            fits.insert(format!("k{index:04}"), json!(index));
        }
        assert!(operation_digest("write_file", &fits).is_ok());

        // A document beyond the byte bound fails closed.
        let oversized = Value::String("x".repeat(MAX_CANONICAL_JSON_BYTES.saturating_add(1)));
        let error = canonical_json(&oversized).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
    }

    fn nested_arrays(levels: usize) -> Value {
        let mut value = json!(1);
        for _ in 0..levels {
            value = Value::Array(vec![value]);
        }
        value
    }

    #[test]
    fn reconcile_hardens_over_deep_arguments_before_clone() {
        let mut arguments = Map::new();
        arguments.insert(
            "deep".to_owned(),
            nested_arrays(MAX_CANONICAL_JSON_DEPTH.saturating_add(1)),
        );
        let mut history = vec![assistant(vec![RecoveryToolCall {
            id: Some("c1".to_owned()),
            name: Some("write_file".to_owned()),
            arguments: Some(Value::Object(arguments)),
            ..RecoveryToolCall::default()
        }])];
        let mut fence = EffectFence::new();
        let fenced = fence
            .reconcile("sa-deep", "parent", "child", &history, |_, _| {
                FenceStatus::Unresolved
            })
            .unwrap();
        // The over-deep tree is fenced by name without ever being cloned.
        assert_eq!(fenced.len(), 1);
        assert_eq!(fenced[0].tool, "write_file");
        assert_eq!(fenced[0].kind, FenceKind::OversizedUnresolved);
        assert_eq!(fenced[0].status, FenceStatus::Unresolved);
        assert!(
            fence
                .refusal(Some("child"), "write_file", &Map::new())
                .unwrap()
                .is_some()
        );

        // Remove the tree before the history drops, so test cleanup is
        // iterative instead of recursive.
        let mut message = history.pop().unwrap();
        let mut call = message.tool_calls.pop().unwrap();
        drop_nested_value_iteratively(call.arguments.take().unwrap());
    }

    #[test]
    fn refusal_hardens_over_deep_arguments_before_clone() {
        let mut fence = EffectFence::new();
        // An unparseable call installs the wildcard fence this path consults.
        let history = [assistant(vec![RecoveryToolCall {
            id: Some("c1".to_owned()),
            name: Some("remote_submit".to_owned()),
            arguments: Some(Value::String("not-json".to_owned())),
            ..RecoveryToolCall::default()
        }])];
        let fenced = fence
            .reconcile("sa-deep-refusal", "parent", "child", &history, |_, _| {
                FenceStatus::Unresolved
            })
            .unwrap();
        assert_eq!(fenced.len(), 1);
        assert_eq!(fenced[0].kind, FenceKind::OversizedUnresolved);

        let mut arguments = Map::new();
        arguments.insert(
            "deep".to_owned(),
            nested_arrays(MAX_CANONICAL_JSON_DEPTH.saturating_add(1)),
        );
        // A wildcard fence still blocks the replay before any digest attempt.
        assert!(
            fence
                .refusal(Some("child"), "remote_submit", &arguments)
                .unwrap()
                .is_some()
        );
        // An unfenced tool with the same over-deep arguments is declined
        // without cloning the tree.
        assert!(
            fence
                .refusal(Some("child"), "write_file", &arguments)
                .unwrap()
                .is_none()
        );
        drop_nested_value_iteratively(Value::Object(arguments));
    }
}
