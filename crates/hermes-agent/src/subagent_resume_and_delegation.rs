//! Archived-effect recovery and fail-closed delegation route validation.
//!
//! A resumed child is checked against every saved segment, not only the live
//! replay window. The returned [`RecoveryMessage`] rows contain calls and
//! outcomes without completed result bodies, so [`hermes_core::uncertain_calls`]
//! can fence an unresolved write without undoing compaction in the model's
//! context. Store errors return no partial evidence.
//!
//! Automatic resume retries only typed storage outages known to happen before
//! child construction. Corruption and failures after construction stop automatic
//! retries. Delegation `model` and `provider` values never select a route: they
//! are validated against the route the child would actually start on.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

use hermes_core::effect_fence::MAX_SCANNED_HISTORY_MESSAGES;
use hermes_core::{RecoveryMessage, RecoveryToolCall, is_unfinished_tool_result};
use hermes_tools::registry::{
    LEGACY_TOOLSET_ALIAS_TARGETS, LEGACY_TOOLSET_MEMBERS, known_toolsets, resolve_toolset_members,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Maximum archive segments visited by one resume evidence walk.
pub const MAX_ARCHIVE_SEGMENTS: usize = 4_096;

/// One display-view message plus the timestamp needed for legacy carry pairing.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ArchivedMessage {
    /// Pairing fields used by the effect fence.
    #[serde(flatten)]
    pub message: RecoveryMessage,
    /// Original row clock, retained across rotations by older stores.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp: Option<Value>,
}

/// Storage operations needed for complete, unrepaired archive evidence.
///
/// `lineage` may return only a bounded newest-first window. The walker keeps
/// asking the oldest newly discovered segment until no older segment appears.
/// `read_display` must not repair alternation: an unanswered assistant call is
/// the crash-after-effect evidence this walk exists to preserve.
pub trait ArchiveSegmentStore {
    /// Store error preserved for the caller's outage classification.
    type Error;

    /// Return a newest-first lineage window for `session_id`.
    fn lineage(&mut self, session_id: &str) -> Result<Vec<String>, Self::Error>;

    /// Return the real delegated child ID stamped on an archived segment.
    fn subagent_id(&mut self, session_id: &str) -> Result<Option<String>, Self::Error>;

    /// Read display rows without dropping unanswered tool calls.
    fn read_display(&mut self, session_id: &str) -> Result<Vec<ArchivedMessage>, Self::Error>;
}

/// Why no trustworthy archive evidence can be returned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArchiveEvidenceError<E> {
    /// A storage read failed. No rows read from other segments are returned.
    Store(E),
    /// The walk exceeded its absolute segment bound.
    TooManySegments,
    /// Raw evidence exceeded the effect fence's complete-scan bound.
    TooManyMessages,
    /// Legacy identity could not be encoded deterministically.
    EvidenceEncoding(String),
}

impl<E: fmt::Display> fmt::Display for ArchiveEvidenceError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Store(error) => write!(formatter, "archive evidence read failed: {error}"),
            Self::TooManySegments => {
                formatter.write_str("archive evidence exceeds the segment limit")
            }
            Self::TooManyMessages => {
                formatter.write_str("archive evidence exceeds the message limit")
            }
            Self::EvidenceEncoding(error) => {
                write!(
                    formatter,
                    "archive evidence identity could not be encoded: {error}"
                )
            }
        }
    }
}

impl<E> From<E> for ArchiveEvidenceError<E> {
    fn from(error: E) -> Self {
        Self::Store(error)
    }
}

impl<E: Error + 'static> Error for ArchiveEvidenceError<E> {}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum AttemptName {
    Message(String),
    Calls(Vec<String>),
    Time(String),
}

#[derive(Debug, Default)]
struct Attempt {
    rows: Vec<RecoveryMessage>,
    names: Vec<AttemptName>,
}

/// Collect every saved call and outcome up to `session_id`, oldest first.
///
/// Carried attempts replace their original copies. A copy inherits the
/// original message ID and all unambiguous names, while results stay with the
/// copy that later outcomes answer. Ambiguous names replace nothing. Old
/// segments lacking the expected child ID are ignored so another child's rows
/// cannot masquerade as this parent's continuation.
pub fn saved_transcript<S: ArchiveSegmentStore>(
    store: &mut S,
    subagent_id: &str,
    session_id: &str,
) -> Result<Vec<RecoveryMessage>, ArchiveEvidenceError<S::Error>> {
    let segments = archive_segments_oldest_first(store, session_id)?;
    let mut evidence = Vec::<Attempt>::new();
    let mut known = BTreeMap::<AttemptName, Vec<usize>>::new();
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
        let segment_attempts = attempts_for_segment(rows)?;
        replace_carried(&mut evidence, &mut known, segment_attempts);
    }
    Ok(evidence
        .into_iter()
        .flat_map(|attempt| attempt.rows)
        .collect())
}

/// Walk bounded newest-first lineage windows until the oldest segment is found.
/// Cycles terminate naturally; unbounded unique lineages fail closed.
pub fn archive_segments_oldest_first<S: ArchiveSegmentStore>(
    store: &mut S,
    session_id: &str,
) -> Result<Vec<String>, ArchiveEvidenceError<S::Error>> {
    let mut newest_first = vec![session_id.to_owned()];
    let mut seen = BTreeSet::from([session_id.to_owned()]);
    loop {
        if newest_first.len() > MAX_ARCHIVE_SEGMENTS {
            return Err(ArchiveEvidenceError::TooManySegments);
        }
        let Some(tip) = newest_first.last() else {
            return Ok(Vec::new());
        };
        let walked = store.lineage(tip)?;
        let mut found_older = false;
        for segment in walked.into_iter().rev() {
            if seen.insert(segment.clone()) {
                newest_first.push(segment);
                found_older = true;
            }
        }
        if !found_older {
            newest_first.reverse();
            return Ok(newest_first);
        }
    }
}

fn attempts_for_segment<E>(
    rows: Vec<ArchivedMessage>,
) -> Result<Vec<Attempt>, ArchiveEvidenceError<E>> {
    let mut attempts = Vec::<Attempt>::new();
    for row in rows {
        if row.message.role == "tool" {
            let outcome = reduced_outcome(&row.message);
            if let Some(attempt) = attempts.last_mut() {
                attempt.rows.push(outcome);
            } else {
                attempts.push(Attempt {
                    rows: vec![outcome],
                    names: Vec::new(),
                });
            }
        } else {
            attempts.push(reduced_attempt(&row)?);
        }
    }
    Ok(attempts)
}

fn reduced_attempt<E>(row: &ArchivedMessage) -> Result<Attempt, ArchiveEvidenceError<E>> {
    let message = &row.message;
    if message.role != "assistant" || message.tool_calls.is_empty() {
        return Ok(Attempt {
            rows: vec![RecoveryMessage {
                role: message.role.clone(),
                ..RecoveryMessage::default()
            }],
            names: Vec::new(),
        });
    }

    let mut names = Vec::new();
    if let Some(uid) = nonempty(message.message_uid.as_deref()) {
        names.push(AttemptName::Message(uid.to_owned()));
    }
    let uids = occurrence_uids(message);
    if uids.iter().all(Option::is_some) {
        names.push(AttemptName::Calls(
            uids.into_iter().flatten().map(str::to_owned).collect(),
        ));
    } else if uids.iter().all(Option::is_none)
        && let Some(timestamp) = &row.timestamp
    {
        let encoded = serde_json::to_vec(&(timestamp, &message.content, &message.tool_calls))
            .map_err(|error| ArchiveEvidenceError::EvidenceEncoding(error.to_string()))?;
        names.push(AttemptName::Time(hex_digest(&encoded)));
    }
    Ok(Attempt {
        rows: vec![RecoveryMessage {
            role: message.role.clone(),
            message_uid: message.message_uid.clone(),
            tool_calls: message.tool_calls.clone(),
            tool_call_uids: message.tool_call_uids.clone(),
            ..RecoveryMessage::default()
        }],
        names,
    })
}

fn reduced_outcome(message: &RecoveryMessage) -> RecoveryMessage {
    let unfinished = message.content.as_deref().is_none_or(|content| {
        is_unfinished_tool_result(content, message.effect_disposition.as_deref())
    });
    RecoveryMessage {
        role: message.role.clone(),
        tool_call_id: message.tool_call_id.clone(),
        tool_call_uid: message.tool_call_uid.clone(),
        content: if unfinished {
            message.content.clone()
        } else {
            Some(String::new())
        },
        effect_disposition: message.effect_disposition.clone(),
        ..RecoveryMessage::default()
    }
}

fn occurrence_uids(message: &RecoveryMessage) -> Vec<Option<&str>> {
    let mut seen = BTreeMap::<String, usize>::new();
    message
        .tool_calls
        .iter()
        .map(|call| {
            let id = call_identifier(call)?;
            let nth = seen.get(&id).copied().unwrap_or(0);
            seen.insert(id.clone(), nth.saturating_add(1));
            match message.tool_call_uids.get(&id) {
                Some(Value::String(uid)) => nonempty(Some(uid)),
                Some(Value::Array(uids)) => uids
                    .get(nth)
                    .and_then(Value::as_str)
                    .and_then(|uid| nonempty(Some(uid))),
                _ => None,
            }
        })
        .collect()
}

fn call_identifier(call: &RecoveryToolCall) -> Option<String> {
    let id = hermes_core::coalesce_tool_call_id(call.call_id.as_deref(), call.id.as_deref())
        .unwrap_or_default();
    if !id.is_empty() {
        return Some(id);
    }
    nonempty(call.response_item_id.as_deref()).map(str::to_owned)
}

fn nonempty(value: Option<&str>) -> Option<&str> {
    value.filter(|value| !value.is_empty())
}

fn hex_digest(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut output = String::with_capacity(digest.len().saturating_mul(2));
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(output, "{byte:02x}");
    }
    output
}

fn replace_carried(
    evidence: &mut Vec<Attempt>,
    known: &mut BTreeMap<AttemptName, Vec<usize>>,
    mut segment: Vec<Attempt>,
) {
    let mut segment_name_counts = BTreeMap::<AttemptName, usize>::new();
    for attempt in &segment {
        for name in &attempt.names {
            segment_name_counts
                .entry(name.clone())
                .and_modify(|count| *count = count.saturating_add(1))
                .or_insert(1);
        }
    }

    for copy_index in 0..segment.len() {
        let original_index = segment[copy_index].names.iter().find_map(|name| {
            if segment_name_counts.get(name) != Some(&1) {
                return None;
            }
            let candidates = known.get(name)?;
            (candidates.len() == 1).then(|| candidates[0])
        });
        let Some(original_index) = original_index else {
            continue;
        };
        let Some(original) = evidence.get(original_index) else {
            continue;
        };
        let original_names = original.names.clone();
        let original_uid = original
            .rows
            .first()
            .and_then(|row| row.message_uid.clone());
        for name in &original_names {
            if let Some(candidates) = known.get_mut(name) {
                candidates.retain(|index| *index != original_index);
            }
        }
        if let Some(original) = evidence.get_mut(original_index) {
            original.rows.clear();
        }
        if let Some(copy) = segment.get_mut(copy_index) {
            if let Some(first) = copy.rows.first_mut() {
                first.message_uid = original_uid;
            }
            for name in original_names {
                if !copy.names.contains(&name) {
                    copy.names.push(name);
                }
            }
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

/// Stages at which a resume can fail before or after a child may exist.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResumeFailureStage {
    /// Resolve the newest child segment.
    SegmentTip,
    /// Read the model-facing replay history.
    ReplayHistory,
    /// Verify durable parent ownership.
    Ownership,
    /// Read archived calls and outcomes.
    ArchiveEvidence,
    /// Load the existing effect fence.
    LoadFence,
    /// Persist the reconciled effect fence.
    SaveFence,
    /// Build the child or resolve its workspace.
    ChildConstruction,
    /// Admit or execute a child batch.
    Dispatch,
}

/// Typed failure class; display wording is deliberately not inspected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResumeFailureKind {
    /// I/O, replacement, unavailability, or another transient store outage.
    StorageOutage,
    /// Malformed durable state or a corrupt store.
    CorruptRecord,
    /// The record belongs to another parent.
    OwnershipConflict,
    /// The resume request or saved record is invalid.
    InvalidRecord,
    /// Any other non-retryable failure.
    Other,
}

/// Scheduler action for a failed automatic resume.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutomaticResumeDisposition {
    /// Nothing ran: refund the attempt and keep the child resumable.
    RetryWithoutChargingAttempt,
    /// Do not retry automatically; charge the failed attempt and turn auto off.
    DisableAndChargeAttempt,
}

/// Decide whether an automatic resume is safely retryable.
///
/// Storage outages are refundable only through fence persistence. Once child
/// construction starts, even an I/O error may leave a run behind and therefore
/// ends automatic retries. Corruption and ownership conflicts never retry.
#[must_use]
pub const fn automatic_resume_disposition(
    stage: ResumeFailureStage,
    kind: ResumeFailureKind,
) -> AutomaticResumeDisposition {
    let pre_dispatch = matches!(
        stage,
        ResumeFailureStage::SegmentTip
            | ResumeFailureStage::ReplayHistory
            | ResumeFailureStage::Ownership
            | ResumeFailureStage::ArchiveEvidence
            | ResumeFailureStage::LoadFence
            | ResumeFailureStage::SaveFence
    );
    if pre_dispatch && matches!(kind, ResumeFailureKind::StorageOutage) {
        AutomaticResumeDisposition::RetryWithoutChargingAttempt
    } else {
        AutomaticResumeDisposition::DisableAndChargeAttempt
    }
}

/// Either the `model` or `provider` request field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum RouteField {
    /// Requested model identifier.
    Model,
    /// Requested provider identifier.
    Provider,
}

impl RouteField {
    /// Stable request field spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Model => "model",
            Self::Provider => "provider",
        }
    }
}

/// Unadvertised route values sent on a delegation call or one of its tasks.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RouteRequest {
    /// Optional JSON model value. Non-string values name a malformed route.
    pub model: Option<Value>,
    /// Optional JSON provider value. Non-string values name a malformed route.
    pub provider: Option<Value>,
}

impl RouteRequest {
    /// Construct a request from ordinary optional strings.
    #[must_use]
    pub fn from_strings(model: Option<&str>, provider: Option<&str>) -> Self {
        Self {
            model: model.map(|value| Value::String(value.to_owned())),
            provider: provider.map(|value| Value::String(value.to_owned())),
        }
    }

    fn get(&self, field: RouteField) -> Option<&Value> {
        match field {
            RouteField::Model => self.model.as_ref(),
            RouteField::Provider => self.provider.as_ref(),
        }
    }
}

/// Provider and model a task's child starts on after startup normalization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChildStart {
    /// Effective provider runtime ID.
    pub provider: String,
    /// Effective, configured, and requested provider aliases.
    pub provider_names: BTreeSet<String>,
    /// Model after startup spelling and any endpoint-forced replacement.
    pub model: String,
    /// Whether the endpoint replaced the configured model with its only model.
    pub endpoint_picks_model: bool,
}

impl ChildStart {
    /// Construct a normalized child start. Empty aliases are discarded.
    #[must_use]
    pub fn new(
        provider: &str,
        provider_aliases: impl IntoIterator<Item = impl AsRef<str>>,
        startup_model: &str,
        endpoint_picks_model: bool,
    ) -> Self {
        let mut provider_names = BTreeSet::new();
        for alias in provider_aliases {
            let normalized = alias.as_ref().trim().to_lowercase();
            if !normalized.is_empty() {
                provider_names.insert(normalized);
            }
        }
        provider_names.insert(provider.trim().to_lowercase());
        Self {
            provider: provider.trim().to_lowercase(),
            provider_names,
            model: startup_model.to_owned(),
            endpoint_picks_model,
        }
    }

    fn runs_on<F>(&self, field: RouteField, value: &Value, startup_spelling: &mut F) -> bool
    where
        F: FnMut(&str, &str) -> String,
    {
        let Some(asked) = value.as_str().map(str::trim) else {
            return false;
        };
        match field {
            RouteField::Provider => self.provider_names.contains(&asked.to_lowercase()),
            RouteField::Model => {
                let actual = self.model.to_lowercase();
                actual == asked.to_lowercase()
                    || actual == startup_spelling(asked, &self.provider).to_lowercase()
            }
        }
    }
}

/// One resolved task route. `None` means routing already failed and runs no
/// model, so a route conflict must not hide that earlier refusal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedTaskRoute {
    /// Actual startup identity when the task is otherwise routable.
    pub start: Option<ChildStart>,
    /// Backend label used in an actionable conflict refusal.
    pub backend: String,
}

/// A whole-call delegation refusal. No task in the call may be dispatched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DelegationRefusal {
    /// Zero-based conflicting task, or `None` for a continue preflight.
    pub task: Option<usize>,
    /// First conflicting field.
    pub field: RouteField,
    /// Actionable message containing the actual route, not the rejected value.
    pub message: String,
}

impl fmt::Display for DelegationRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl Error for DelegationRefusal {}

/// Structural delegation inputs that cannot be validated consistently.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TaskRouteCountMismatch;

impl fmt::Display for TaskRouteCountMismatch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("delegation task and resolved route counts differ")
    }
}

impl Error for TaskRouteCountMismatch {}

/// Refuse any model or provider a continued child cannot be known to keep.
/// Values in the call and every carried task are checked before claiming it.
#[must_use]
pub fn continue_route_refusal(
    requested: &RouteRequest,
    tasks: &[RouteRequest],
) -> Option<DelegationRefusal> {
    for field in [RouteField::Model, RouteField::Provider] {
        let named = names_route(requested.get(field))
            || tasks.iter().any(|task| names_route(task.get(field)));
        if named {
            let name = field.as_str();
            return Some(DelegationRefusal {
                task: None,
                field,
                message: format!(
                    "Not continued: a continued subagent keeps the route it ran on, and delegate_task does not take '{name}'. No subagent was started. Resend without '{name}'."
                ),
            });
        }
    }
    None
}

/// Validate every requested model and provider against the actual child start.
///
/// Restating a normalized startup identity is accepted. Blank strings and
/// `null` name nothing; numbers, arrays, objects, and booleans fail closed. The
/// first conflict refuses the entire batch. `startup_spelling` performs only
/// provider model normalization, never an endpoint-forced replacement.
pub fn validate_delegation_routes<F>(
    requested: &RouteRequest,
    tasks: &[RouteRequest],
    routes: &[ResolvedTaskRoute],
    mut startup_spelling: F,
) -> Result<Option<DelegationRefusal>, TaskRouteCountMismatch>
where
    F: FnMut(&str, &str) -> String,
{
    if tasks.len() != routes.len() {
        return Err(TaskRouteCountMismatch);
    }
    for (index, (task, route)) in tasks.iter().zip(routes).enumerate() {
        let Some(start) = &route.start else {
            continue;
        };
        for field in [RouteField::Model, RouteField::Provider] {
            if !names_route(requested.get(field)) && !names_route(task.get(field)) {
                continue;
            }
            let matches = [requested.get(field), task.get(field)]
                .into_iter()
                .flatten()
                .filter(|value| names_route(Some(value)))
                .all(|value| start.runs_on(field, value, &mut startup_spelling));
            if !matches {
                let name = field.as_str();
                let actual = match field {
                    RouteField::Model => &start.model,
                    RouteField::Provider => &start.provider,
                };
                let otherwise = if field == RouteField::Model && start.endpoint_picks_model {
                    "tell the user that this provider's endpoint serves only that model".to_owned()
                } else if route.backend == "default" {
                    format!("tell the user that delegation.{name} in config.yaml decides it")
                } else {
                    let backend = &route.backend;
                    format!("tell the user that the delegation backend '{backend}' decides it")
                };
                return Ok(Some(DelegationRefusal {
                    task: Some(index),
                    field,
                    message: format!(
                        "Task {index} would run on {name} {actual:?}, but this call names another {name}: delegate_task does not take '{name}'. No subagent was started for any task in this call. To accept that route, resend without '{name}'; otherwise {otherwise}."
                    ),
                }));
            }
        }
    }
    Ok(None)
}

/// Whether a JSON value names a route. `null` and blank text do not; malformed
/// values do so they are rejected instead of silently ignored.
#[must_use]
pub fn names_route(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::String(text)) => !text.trim().is_empty(),
        Some(_) => true,
    }
}

/// Toolsets and tools available to one subagent launch.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolsetAvailability {
    /// Every toolset name this session knows, including plugin and alias names.
    pub known: BTreeSet<String>,
    /// Toolsets the parent session enables, or `None` when it is unrestricted.
    pub parent_enabled: Option<BTreeSet<String>>,
    /// Tools each toolset defines before role, selection, or availability filtering.
    pub declared: BTreeMap<String, BTreeSet<String>>,
    /// Toolsets the parent disables for the child.
    pub disabled: BTreeSet<String>,
    /// Toolsets a child cannot carry after role or local availability filtering.
    pub unavailable: BTreeSet<String>,
    /// Tools a child inherits from the parent's MCP toolsets.
    pub inherited_mcp_tools: BTreeSet<String>,
}

/// Toolsets and tools a validated subagent request may carry.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolsetSelection {
    /// Requested toolset names, in request order.
    pub toolsets: Vec<String>,
    /// Tools selected from those toolsets after filtering.
    pub tools: BTreeSet<String>,
    /// Whether the child starts with only inherited MCP tools.
    pub inherited_mcp_only: bool,
}

/// Why a subagent toolset request is refused before any child is built.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolsetRefusal {
    /// Requested names are not toolsets.
    Unknown {
        /// One entry per unknown name, naming the closest toolset when one is close.
        hints: Vec<String>,
    },
    /// The parent session does not enable requested toolsets.
    ParentLacks {
        /// Requested toolsets missing from the parent's enabled list.
        missing: Vec<String>,
    },
    /// The requested toolsets give the child no tool of its own.
    NoTools {
        /// Requested toolset names.
        toolsets: Vec<String>,
    },
}

impl fmt::Display for ToolsetRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unknown { hints } => write!(
                formatter,
                "Unknown toolsets: {}. Nothing was started.",
                hints.join(", ")
            ),
            Self::ParentLacks { missing } => write!(
                formatter,
                "Requested toolsets would broaden parent permissions: this session lacks {}. Nothing was started.",
                missing.join(", ")
            ),
            Self::NoTools { toolsets } => write!(
                formatter,
                "The requested toolsets ({}) give a subagent no tool in this session: they are disabled or unavailable here. Nothing was started.",
                toolsets.join(", ")
            ),
        }
    }
}

impl Error for ToolsetRefusal {}

/// Registry-backed toolset availability for one parent session.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionToolsetAvailability {
    /// Toolsets the parent enables, or `None` when it is unrestricted.
    pub parent_enabled: Option<BTreeSet<String>>,
    /// Toolsets the parent disables for the child.
    pub disabled: BTreeSet<String>,
    /// Toolsets a child cannot carry after role or platform filtering.
    pub unavailable: BTreeSet<String>,
    /// Tools a child inherits from the parent's MCP toolsets.
    pub inherited_mcp_tools: BTreeSet<String>,
    /// Plugin toolsets and the tools each declares.
    pub plugin_toolsets: BTreeMap<String, BTreeSet<String>>,
}

impl SessionToolsetAvailability {
    /// Build the registry-backed toolset inventory this session exposes.
    #[must_use]
    pub fn inventory(&self) -> ToolsetAvailability {
        let mut known: BTreeSet<String> = known_toolsets().into_iter().map(str::to_owned).collect();
        known.extend(
            LEGACY_TOOLSET_ALIAS_TARGETS
                .iter()
                .map(|entry| entry.0.to_owned()),
        );
        known.extend(
            LEGACY_TOOLSET_MEMBERS
                .iter()
                .map(|entry| entry.0.to_owned()),
        );
        known.insert("all".to_owned());
        known.insert("*".to_owned());
        known.extend(self.plugin_toolsets.keys().cloned());
        if let Some(enabled) = &self.parent_enabled {
            known.extend(enabled.iter().cloned());
        }

        let mut declared = BTreeMap::new();
        for name in &known {
            if let Some(tools) = resolve_toolset_members(name) {
                declared.insert(name.clone(), tools.into_iter().collect());
            }
        }
        declared.extend(self.plugin_toolsets.clone());

        ToolsetAvailability {
            known,
            parent_enabled: self.parent_enabled.clone(),
            declared,
            disabled: self.disabled.clone(),
            unavailable: self.unavailable.clone(),
            inherited_mcp_tools: self.inherited_mcp_tools.clone(),
        }
    }
}

/// Validate a subagent's requested toolsets against this session's registry.
///
/// # Errors
///
/// Returns [`ToolsetRefusal`] when a requested name is unknown, the parent does
/// not enable it, or every selected tool is filtered out before the child is
/// built. The refusal is returned before any child-side work starts.
pub fn validate_requested_toolsets(
    session: &SessionToolsetAvailability,
    requested: &[String],
) -> Result<ToolsetSelection, ToolsetRefusal> {
    validate_subagent_toolsets(&session.inventory(), requested)
}

/// Validate one subagent's requested toolsets before any child is built.
///
/// Unknown names are refused with the closest known toolset, names the parent
/// does not enable are refused explicitly, and a list whose tools all disappear
/// under role, selection, or availability filtering is refused instead of
/// starting a child with no tool of its own. A list naming only inherited MCP
/// tools is accepted with [`ToolsetSelection::inherited_mcp_only`] set. A known
/// toolset that declares no tools cannot be judged and is accepted unchanged.
///
/// # Errors
///
/// Returns [`ToolsetRefusal`] when a requested name is unknown, the parent
/// session lacks it, or every selected tool is filtered out.
pub fn validate_subagent_toolsets(
    availability: &ToolsetAvailability,
    requested: &[String],
) -> Result<ToolsetSelection, ToolsetRefusal> {
    if requested.is_empty() {
        return Ok(ToolsetSelection::default());
    }

    let mut candidates: BTreeSet<&str> = availability.known.iter().map(String::as_str).collect();
    if let Some(enabled) = &availability.parent_enabled {
        candidates.extend(enabled.iter().map(String::as_str));
    }
    let unknown: BTreeSet<&str> = requested
        .iter()
        .map(String::as_str)
        .filter(|name| !availability.known.contains(*name))
        .collect();
    if !unknown.is_empty() {
        let hints = unknown
            .iter()
            .map(|name| match closest_toolset(name, &candidates) {
                Some(close) => format!("{name} (did you mean '{close}'?)"),
                None => (*name).to_owned(),
            })
            .collect();
        return Err(ToolsetRefusal::Unknown { hints });
    }

    if let Some(enabled) = &availability.parent_enabled {
        let mut missing: Vec<String> = requested
            .iter()
            .filter(|name| !enabled.contains(name.as_str()))
            .cloned()
            .collect();
        if !missing.is_empty() {
            missing.sort();
            missing.dedup();
            return Err(ToolsetRefusal::ParentLacks { missing });
        }
    }

    let mut declared = BTreeSet::new();
    let mut selected = BTreeSet::new();
    for name in requested {
        let Some(tools) = availability.declared.get(name) else {
            continue;
        };
        declared.extend(tools.iter().cloned());
        if !availability.disabled.contains(name) && !availability.unavailable.contains(name) {
            selected.extend(tools.iter().cloned());
        }
    }

    if selected.is_empty() {
        if declared.is_empty() {
            return Ok(ToolsetSelection {
                toolsets: requested.to_vec(),
                tools: selected,
                inherited_mcp_only: false,
            });
        }
        if availability.inherited_mcp_tools.is_empty() {
            return Err(ToolsetRefusal::NoTools {
                toolsets: requested.to_vec(),
            });
        }
        return Ok(ToolsetSelection {
            toolsets: requested.to_vec(),
            tools: availability.inherited_mcp_tools.clone(),
            inherited_mcp_only: true,
        });
    }

    Ok(ToolsetSelection {
        toolsets: requested.to_vec(),
        tools: selected,
        inherited_mcp_only: false,
    })
}

/// Closest candidate accepted by a similarity cutoff, or `None` when none is close.
fn closest_toolset<'a>(name: &str, candidates: &'a BTreeSet<&str>) -> Option<&'a str> {
    let mut best: Option<(&str, usize)> = None;
    for candidate in candidates {
        let candidate = *candidate;
        let distance = edit_distance(name, candidate);
        if best.is_none_or(|(_, best_distance)| distance < best_distance) {
            best = Some((candidate, distance));
        }
    }
    let (candidate, distance) = best?;
    let longest = name.chars().count().max(candidate.chars().count());
    (longest > 0 && distance.saturating_mul(5) <= longest.saturating_mul(2)).then_some(candidate)
}

/// Restricted Damerau-Levenshtein distance, compared without case.
fn edit_distance(left: &str, right: &str) -> usize {
    let left: Vec<char> = left.to_lowercase().chars().collect();
    let right: Vec<char> = right.to_lowercase().chars().collect();
    if left.is_empty() {
        return right.len();
    }
    if right.is_empty() {
        return left.len();
    }

    let mut two_rows_up = vec![0_usize; right.len().saturating_add(1)];
    let mut previous: Vec<usize> = (0..=right.len()).collect();
    let mut current = vec![0_usize; right.len().saturating_add(1)];
    for (row, left_character) in left.iter().enumerate() {
        current[0] = row.saturating_add(1);
        for (column, right_character) in right.iter().enumerate() {
            let substitution = usize::from(left_character != right_character);
            let mut distance = previous[column.saturating_add(1)]
                .saturating_add(1)
                .min(current[column].saturating_add(1))
                .min(previous[column].saturating_add(substitution));
            if row > 0
                && column > 0
                && left.get(row.saturating_sub(1)) == Some(right_character)
                && Some(left_character) == right.get(column.saturating_sub(1))
                && let Some(transposition) = two_rows_up.get(column.saturating_sub(1))
            {
                distance = distance.min(transposition.saturating_add(1));
            }
            current[column.saturating_add(1)] = distance;
        }
        std::mem::swap(&mut two_rows_up, &mut previous);
        std::mem::swap(&mut previous, &mut current);
    }
    previous[right.len()]
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use hermes_core::uncertain_calls;

    use super::*;

    #[derive(Default)]
    struct Store {
        windows: BTreeMap<String, Vec<String>>,
        owners: BTreeMap<String, String>,
        rows: BTreeMap<String, Vec<ArchivedMessage>>,
        fail_lineage: bool,
        fail_read: Option<String>,
        reads: Vec<String>,
    }

    impl ArchiveSegmentStore for Store {
        type Error = String;

        fn lineage(&mut self, session_id: &str) -> Result<Vec<String>, Self::Error> {
            if self.fail_lineage {
                return Err("lineage unavailable".to_owned());
            }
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
            self.reads.push(session_id.to_owned());
            if self.fail_read.as_deref() == Some(session_id) {
                return Err("archive unavailable".to_owned());
            }
            Ok(self.rows.get(session_id).cloned().unwrap_or_default())
        }
    }

    fn archived(message: RecoveryMessage) -> ArchivedMessage {
        ArchivedMessage {
            message,
            timestamp: None,
        }
    }

    fn call(message_uid: &str, call_uid: &str) -> RecoveryMessage {
        RecoveryMessage {
            role: "assistant".to_owned(),
            message_uid: Some(message_uid.to_owned()),
            tool_calls: vec![RecoveryToolCall {
                id: Some("provider-reused-id".to_owned()),
                name: Some("remote_submit".to_owned()),
                arguments: Some(serde_json::json!({"ticket": "T-1"})),
                ..RecoveryToolCall::default()
            }],
            tool_call_uids: BTreeMap::from([(
                "provider-reused-id".to_owned(),
                Value::String(call_uid.to_owned()),
            )]),
            ..RecoveryMessage::default()
        }
    }

    fn outcome(call_uid: &str, content: &str, disposition: Option<&str>) -> RecoveryMessage {
        RecoveryMessage {
            role: "tool".to_owned(),
            tool_call_id: Some("provider-reused-id".to_owned()),
            tool_call_uid: Some(call_uid.to_owned()),
            content: Some(content.to_owned()),
            effect_disposition: disposition.map(str::to_owned),
            ..RecoveryMessage::default()
        }
    }

    #[test]
    fn uid_lookup_prefers_the_base_of_a_composite_call_id_over_the_wire_id() {
        let message = RecoveryMessage {
            role: "assistant".to_owned(),
            tool_calls: vec![RecoveryToolCall {
                id: Some("provider-reused-id".to_owned()),
                call_id: Some(" call-1|response-item-1 ".to_owned()),
                ..RecoveryToolCall::default()
            }],
            tool_call_uids: BTreeMap::from([
                ("call-1".to_owned(), Value::String("call-uid-1".to_owned())),
                (
                    "provider-reused-id".to_owned(),
                    Value::String("wrong-wire-uid".to_owned()),
                ),
            ]),
            ..RecoveryMessage::default()
        };

        assert_eq!(occurrence_uids(&message), vec![Some("call-uid-1")]);
    }

    #[test]
    fn segment_walk_goes_past_each_bounded_lineage_window() {
        let mut store = Store::default();
        store.windows.insert(
            "seg3".to_owned(),
            vec!["seg3".to_owned(), "seg2".to_owned()],
        );
        store.windows.insert(
            "seg2".to_owned(),
            vec!["seg2".to_owned(), "seg1".to_owned()],
        );
        store
            .windows
            .insert("seg1".to_owned(), vec!["seg1".to_owned()]);

        assert_eq!(
            archive_segments_oldest_first(&mut store, "seg3").unwrap(),
            vec!["seg1", "seg2", "seg3"]
        );
    }

    #[test]
    fn lineage_cycles_stop_without_discarding_segments() {
        let mut store = Store::default();
        store
            .windows
            .insert("new".to_owned(), vec!["new".to_owned(), "old".to_owned()]);
        store
            .windows
            .insert("old".to_owned(), vec!["old".to_owned(), "new".to_owned()]);

        assert_eq!(
            archive_segments_oldest_first(&mut store, "new").unwrap(),
            vec!["old", "new"]
        );
    }

    #[test]
    fn archived_unanswered_write_is_fenced_even_when_live_replay_omits_it() {
        let mut store = Store::default();
        store
            .windows
            .insert("new".to_owned(), vec!["new".to_owned(), "old".to_owned()]);
        store
            .windows
            .insert("old".to_owned(), vec!["old".to_owned()]);
        store.owners.insert("old".to_owned(), "child".to_owned());
        store.rows.insert(
            "old".to_owned(),
            vec![archived(call("message-1", "call-uid-1"))],
        );
        store.rows.insert(
            "new".to_owned(),
            vec![archived(RecoveryMessage {
                role: "user".to_owned(),
                content: Some("continue".to_owned()),
                ..RecoveryMessage::default()
            })],
        );

        let evidence = saved_transcript(&mut store, "child", "new").unwrap();

        assert_eq!(uncertain_calls(&evidence).len(), 1);
        assert!(
            evidence
                .iter()
                .all(|row| row.content.as_deref() != Some("old report body"))
        );
    }

    #[test]
    fn carried_call_pairs_with_outcome_and_finished_body_stays_out_of_evidence() {
        let mut store = Store::default();
        store
            .windows
            .insert("new".to_owned(), vec!["new".to_owned(), "old".to_owned()]);
        store
            .windows
            .insert("old".to_owned(), vec!["old".to_owned()]);
        store.owners.insert("old".to_owned(), "child".to_owned());
        store.rows.insert(
            "old".to_owned(),
            vec![archived(call("message-1", "call-uid-1"))],
        );
        store.rows.insert(
            "new".to_owned(),
            vec![
                archived(call("message-1", "call-uid-1")),
                archived(outcome("call-uid-1", "large finished output", Some("none"))),
            ],
        );

        let evidence = saved_transcript(&mut store, "child", "new").unwrap();

        assert!(uncertain_calls(&evidence).is_empty());
        assert_eq!(evidence.len(), 2);
        assert_eq!(evidence[1].content.as_deref(), Some(""));
    }

    #[test]
    fn original_outcome_does_not_settle_a_later_carried_attempt() {
        let mut store = Store::default();
        store
            .windows
            .insert("new".to_owned(), vec!["new".to_owned(), "old".to_owned()]);
        store
            .windows
            .insert("old".to_owned(), vec!["old".to_owned()]);
        store.owners.insert("old".to_owned(), "child".to_owned());
        store.rows.insert(
            "old".to_owned(),
            vec![
                archived(call("message-1", "call-uid-1")),
                archived(outcome("call-uid-1", "finished", Some("none"))),
            ],
        );
        store.rows.insert(
            "new".to_owned(),
            vec![archived(call("message-1", "call-uid-1"))],
        );

        let evidence = saved_transcript(&mut store, "child", "new").unwrap();

        assert_eq!(evidence.len(), 1);
        assert_eq!(uncertain_calls(&evidence).len(), 1);
    }

    #[test]
    fn unknown_outcome_body_is_retained_and_remains_pending() {
        let mut store = Store::default();
        store
            .windows
            .insert("new".to_owned(), vec!["new".to_owned()]);
        store.rows.insert(
            "new".to_owned(),
            vec![
                archived(call("message-1", "call-uid-1")),
                archived(outcome("call-uid-1", "reply lost", Some("unknown"))),
            ],
        );

        let evidence = saved_transcript(&mut store, "child", "new").unwrap();

        assert_eq!(evidence[1].content.as_deref(), Some("reply lost"));
        assert_eq!(uncertain_calls(&evidence).len(), 1);
    }

    #[test]
    fn legacy_timestamp_pairs_a_rotation_without_content_deduplication() {
        let mut original = call("", "");
        original.message_uid = None;
        original.tool_call_uids.clear();
        let carried = original.clone();
        let old = ArchivedMessage {
            message: original,
            timestamp: Some(serde_json::json!(123)),
        };
        let new = ArchivedMessage {
            message: carried.clone(),
            timestamp: Some(serde_json::json!(123)),
        };
        let mut later_identical = carried;
        later_identical.message_uid = None;
        let later = ArchivedMessage {
            message: later_identical,
            timestamp: Some(serde_json::json!(124)),
        };
        let mut store = Store::default();
        store
            .windows
            .insert("new".to_owned(), vec!["new".to_owned(), "old".to_owned()]);
        store
            .windows
            .insert("old".to_owned(), vec!["old".to_owned()]);
        store.owners.insert("old".to_owned(), "child".to_owned());
        store.rows.insert("old".to_owned(), vec![old]);
        store.rows.insert("new".to_owned(), vec![new, later]);

        let evidence = saved_transcript(&mut store, "child", "new").unwrap();

        assert_eq!(evidence.len(), 2);
        assert_eq!(uncertain_calls(&evidence).len(), 2);
    }

    #[test]
    fn unrelated_child_segments_and_failed_reads_never_return_partial_evidence() {
        let mut store = Store::default();
        store
            .windows
            .insert("new".to_owned(), vec!["new".to_owned(), "other".to_owned()]);
        store
            .windows
            .insert("other".to_owned(), vec!["other".to_owned()]);
        store
            .owners
            .insert("other".to_owned(), "another-child".to_owned());
        store.rows.insert(
            "other".to_owned(),
            vec![archived(call("other", "other-call"))],
        );
        store.rows.insert(
            "new".to_owned(),
            vec![archived(call("message-1", "call-uid-1"))],
        );
        let evidence = saved_transcript(&mut store, "child", "new").unwrap();
        assert_eq!(evidence.len(), 1);
        assert_eq!(store.reads, vec!["new"]);

        store.fail_read = Some("new".to_owned());
        assert_eq!(
            saved_transcript(&mut store, "child", "new"),
            Err(ArchiveEvidenceError::Store(
                "archive unavailable".to_owned()
            ))
        );
        store.fail_lineage = true;
        assert!(matches!(
            archive_segments_oldest_first(&mut store, "new"),
            Err(ArchiveEvidenceError::Store(_))
        ));
    }

    #[test]
    fn every_pre_dispatch_storage_outage_is_refunded_at_each_stage() {
        for stage in [
            ResumeFailureStage::SegmentTip,
            ResumeFailureStage::ReplayHistory,
            ResumeFailureStage::Ownership,
            ResumeFailureStage::ArchiveEvidence,
            ResumeFailureStage::LoadFence,
            ResumeFailureStage::SaveFence,
        ] {
            assert_eq!(
                automatic_resume_disposition(stage, ResumeFailureKind::StorageOutage),
                AutomaticResumeDisposition::RetryWithoutChargingAttempt,
                "{stage:?}"
            );
        }
    }

    #[test]
    fn corrupt_records_and_post_construction_io_never_retry_as_outages() {
        for kind in [
            ResumeFailureKind::CorruptRecord,
            ResumeFailureKind::OwnershipConflict,
            ResumeFailureKind::InvalidRecord,
            ResumeFailureKind::Other,
        ] {
            assert_eq!(
                automatic_resume_disposition(ResumeFailureStage::ArchiveEvidence, kind),
                AutomaticResumeDisposition::DisableAndChargeAttempt
            );
        }
        for stage in [
            ResumeFailureStage::ChildConstruction,
            ResumeFailureStage::Dispatch,
        ] {
            assert_eq!(
                automatic_resume_disposition(stage, ResumeFailureKind::StorageOutage),
                AutomaticResumeDisposition::DisableAndChargeAttempt
            );
        }
    }

    fn start() -> ChildStart {
        ChildStart::new(
            "runtime-provider",
            ["configured-provider", "runtime-provider"],
            "provider/model-a",
            false,
        )
    }

    fn route(start: Option<ChildStart>) -> ResolvedTaskRoute {
        ResolvedTaskRoute {
            start,
            backend: "default".to_owned(),
        }
    }

    #[test]
    fn delegation_restating_normalized_route_is_accepted() {
        let requested = RouteRequest::from_strings(Some("model-a"), Some("configured-provider"));
        let tasks = vec![RouteRequest::default()];

        let refusal =
            validate_delegation_routes(&requested, &tasks, &[route(Some(start()))], |model, _| {
                format!("provider/{model}")
            })
            .unwrap();

        assert_eq!(refusal, None);
    }

    #[test]
    fn conflicting_task_or_call_route_refuses_the_whole_batch_atomically() {
        let requested = RouteRequest::default();
        let tasks = vec![
            RouteRequest::default(),
            RouteRequest::from_strings(Some("model-b"), None),
        ];
        let mut named_backend = route(Some(start()));
        named_backend.backend = "named-backend".to_owned();
        let routes = vec![route(Some(start())), named_backend];

        let refusal = validate_delegation_routes(&requested, &tasks, &routes, |model, _| {
            format!("provider/{model}")
        })
        .unwrap()
        .unwrap();

        assert_eq!(refusal.task, Some(1));
        assert_eq!(refusal.field, RouteField::Model);
        assert!(
            refusal
                .message
                .contains("No subagent was started for any task")
        );
        assert!(
            refusal
                .message
                .contains("delegation backend 'named-backend' decides it")
        );
        assert!(
            !refusal.message.contains("model-b"),
            "rejected value leaked into actionable text"
        );
    }

    #[test]
    fn malformed_route_values_fail_closed_but_blank_and_null_name_nothing() {
        let malformed = RouteRequest {
            model: Some(serde_json::json!(42)),
            provider: Some(Value::Null),
        };
        let tasks = vec![RouteRequest::default()];
        let refusal =
            validate_delegation_routes(&malformed, &tasks, &[route(Some(start()))], |model, _| {
                format!("provider/{model}")
            })
            .unwrap();
        assert!(refusal.is_some());

        let blank = RouteRequest::from_strings(Some("  "), Some(""));
        assert_eq!(
            validate_delegation_routes(&blank, &tasks, &[route(Some(start()))], |model, _| {
                format!("provider/{model}")
            })
            .unwrap(),
            None
        );
    }

    #[test]
    fn endpoint_selected_model_uses_startup_model_not_configured_spelling() {
        let selected = ChildStart::new("special", ["special"], "endpoint-only-model", true);
        let requested = RouteRequest::from_strings(Some("configured-model"), None);
        let tasks = vec![RouteRequest::default()];

        let refusal = validate_delegation_routes(
            &requested,
            &tasks,
            &[route(Some(selected.clone()))],
            |model, _| model.to_owned(),
        )
        .unwrap()
        .unwrap();

        assert_eq!(refusal.field, RouteField::Model);
        assert!(refusal.message.contains("endpoint-only-model"));
        assert!(refusal.message.contains("endpoint serves only that model"));
        let accepted = RouteRequest::from_strings(Some("endpoint-only-model"), None);
        assert_eq!(
            validate_delegation_routes(&accepted, &tasks, &[route(Some(selected))], |model, _| {
                model.to_owned()
            })
            .unwrap(),
            None
        );
    }

    #[test]
    fn provider_alias_must_match_and_unknown_provider_is_refused() {
        let good = RouteRequest::from_strings(None, Some(" CONFIGURED-PROVIDER "));
        let bad = RouteRequest::from_strings(None, Some("other-provider"));
        let tasks = vec![RouteRequest::default()];
        let routes = vec![route(Some(start()))];

        assert_eq!(
            validate_delegation_routes(&good, &tasks, &routes, |model, _| model.to_owned())
                .unwrap(),
            None
        );
        assert_eq!(
            validate_delegation_routes(&bad, &tasks, &routes, |model, _| model.to_owned())
                .unwrap()
                .unwrap()
                .field,
            RouteField::Provider
        );
    }

    #[test]
    fn route_count_mismatch_and_route_errors_fail_without_false_conflicts() {
        let tasks = vec![RouteRequest::from_strings(Some("anything"), None)];
        assert_eq!(
            validate_delegation_routes(&RouteRequest::default(), &tasks, &[], |model, _| model
                .to_owned()),
            Err(TaskRouteCountMismatch)
        );
        assert_eq!(
            validate_delegation_routes(
                &RouteRequest::default(),
                &tasks,
                &[route(None)],
                |model, _| model.to_owned()
            )
            .unwrap(),
            None
        );
    }

    #[test]
    fn continue_refuses_any_named_route_before_claiming_child() {
        for request in [
            RouteRequest::from_strings(Some("same-model"), None),
            RouteRequest::from_strings(None, Some("same-provider")),
            RouteRequest {
                model: Some(serde_json::json!({"bad": true})),
                provider: None,
            },
        ] {
            assert!(continue_route_refusal(&request, &[]).is_some());
        }
        assert!(
            continue_route_refusal(
                &RouteRequest::default(),
                &[RouteRequest::from_strings(Some("m"), None)]
            )
            .is_some()
        );
        assert_eq!(
            continue_route_refusal(&RouteRequest::from_strings(Some(""), None), &[]),
            None
        );
    }

    fn names(values: &[&str]) -> BTreeSet<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    fn requested(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    #[test]
    fn a_toolset_typo_names_the_closest_registry_toolset() {
        let error = validate_requested_toolsets(
            &SessionToolsetAvailability::default(),
            &requested(&["fiel"]),
        )
        .unwrap_err();

        assert_eq!(
            error,
            ToolsetRefusal::Unknown {
                hints: vec!["fiel (did you mean 'file'?)".to_owned()]
            }
        );
        let message = error.to_string();
        assert!(message.contains("did you mean 'file'"));
        assert!(message.ends_with("Nothing was started."));
    }

    #[test]
    fn a_toolset_the_parent_lacks_is_named_before_building_a_child() {
        let session = SessionToolsetAvailability {
            parent_enabled: Some(names(&["file"])),
            ..SessionToolsetAvailability::default()
        };

        let error =
            validate_requested_toolsets(&session, &requested(&["file", "web"])).unwrap_err();

        assert_eq!(
            error,
            ToolsetRefusal::ParentLacks {
                missing: vec!["web".to_owned()]
            }
        );
        assert!(error.to_string().contains("lacks web"));
    }

    #[test]
    fn an_unavailable_toolset_that_leaves_no_tool_is_refused() {
        let session = SessionToolsetAvailability {
            unavailable: names(&["image_gen"]),
            ..SessionToolsetAvailability::default()
        };

        let error = validate_requested_toolsets(&session, &requested(&["image_gen"])).unwrap_err();

        assert_eq!(
            error,
            ToolsetRefusal::NoTools {
                toolsets: vec!["image_gen".to_owned()]
            }
        );
        assert!(error.to_string().contains("no tool"));
        assert!(error.to_string().ends_with("Nothing was started."));
    }

    #[test]
    fn a_disabled_toolset_that_leaves_no_tool_is_refused() {
        let session = SessionToolsetAvailability {
            disabled: names(&["file"]),
            ..SessionToolsetAvailability::default()
        };

        let error = validate_requested_toolsets(&session, &requested(&["file"])).unwrap_err();

        assert_eq!(
            error,
            ToolsetRefusal::NoTools {
                toolsets: vec!["file".to_owned()]
            }
        );
    }

    #[test]
    fn a_valid_request_keeps_the_same_registry_tools() {
        let expected: BTreeSet<String> = resolve_toolset_members("file")
            .unwrap_or_default()
            .into_iter()
            .collect();

        let selection = validate_requested_toolsets(
            &SessionToolsetAvailability::default(),
            &requested(&["file"]),
        )
        .unwrap();

        assert_eq!(selection.toolsets, requested(&["file"]));
        assert_eq!(selection.tools, expected);
        assert!(!selection.inherited_mcp_only);
    }

    #[test]
    fn inherited_mcp_tools_keep_a_filtered_request_running() {
        let session = SessionToolsetAvailability {
            unavailable: names(&["image_gen"]),
            inherited_mcp_tools: names(&["mcp__net__get"]),
            ..SessionToolsetAvailability::default()
        };

        let selection = validate_requested_toolsets(&session, &requested(&["image_gen"])).unwrap();

        assert!(selection.inherited_mcp_only);
        assert_eq!(selection.tools, names(&["mcp__net__get"]));
    }

    #[test]
    fn a_registered_toolset_without_tools_is_not_judged_here() {
        let selection = validate_requested_toolsets(
            &SessionToolsetAvailability::default(),
            &requested(&["context_engine"]),
        )
        .unwrap();

        assert_eq!(selection.tools, BTreeSet::new());
        assert!(!selection.inherited_mcp_only);
    }

    #[test]
    fn a_plugin_toolset_is_known_and_keeps_its_tools() {
        let mut session = SessionToolsetAvailability::default();
        session
            .plugin_toolsets
            .insert("plugin-tools".to_owned(), names(&["plugin_tool"]));

        let selection =
            validate_requested_toolsets(&session, &requested(&["plugin-tools"])).unwrap();

        assert_eq!(selection.tools, names(&["plugin_tool"]));
    }

    #[test]
    fn an_empty_request_is_accepted_without_a_child_restriction() {
        let selection =
            validate_requested_toolsets(&SessionToolsetAvailability::default(), &[]).unwrap();

        assert_eq!(selection, ToolsetSelection::default());
    }
}
