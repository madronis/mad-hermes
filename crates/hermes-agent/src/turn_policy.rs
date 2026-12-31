//! Pure policy helpers for turn recovery, empty replies, and tool-call admission.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use hermes_core::{HermesError, Message, Role, STEER_DISPLAY_KIND, SecretScope, ToolCall};
use hermes_providers::types::{CompletionMetadata, is_normal_stop_finish};
use hermes_security::Redactor;

use crate::hooks::is_bidi_or_format;

const RETRY_NOTICE: &str = "The Hermes turn failed safely; please retry.";
pub(crate) const VERIFY_EFFECTS_NOTICE: &str = "This turn did not complete. Some actions may already have run; verify their effects before resending.";

/// Maximum characters retained from a provider/model label in failure copy.
pub const MAX_FAILURE_LABEL_CHARS: usize = 80;
/// Maximum characters in one rendered batch trace line.
pub const MAX_BATCH_TRACE_LINE_CHARS: usize = 512;
/// Maximum call entries rendered on one batch trace line.
pub const MAX_BATCH_TRACE_ENTRIES: usize = 12;

/// Typed reason attached to a terminal turn failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnFailureReason {
    /// Every recovery round spent on tool arguments that were not JSON objects.
    MalformedToolCall,
}

impl TurnFailureReason {
    /// Stable wire spelling used by the error surface.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MalformedToolCall => crate::error_surface::MALFORMED_TOOL_CALL_REASON,
        }
    }

    /// Whether the failure may be retried without a new turn.
    #[must_use]
    pub const fn retryable(self) -> bool {
        match self {
            Self::MalformedToolCall => false,
        }
    }
}

/// User-facing copy for a turn that never produced a JSON-object tool call.
///
/// The provider label is trimmed, stripped of control and invisible Unicode
/// format characters, and bounded so a hostile configuration cannot forge
/// additional lines or exhaust the surface.
#[must_use]
pub fn malformed_tool_call_copy(model: &str) -> String {
    let label = sanitized_failure_label(model);
    format!(
        "{label} kept sending tool calls whose arguments were not valid JSON objects, so none of \
         them ran, even after being shown the error. Nothing was changed. Switch to a different \
         model with /model, or ask for the work in smaller steps."
    )
}

/// Build the typed `malformed_tool_call` failure returned to the turn caller.
///
/// The full provider label is redacted before the 80-character display label is
/// truncated, then the rendered copy is redacted again after invisible format
/// characters have been stripped. A credential can therefore never leak as a
/// prefix at the truncation boundary or be reassembled by format stripping.
#[must_use]
pub fn malformed_tool_call_failure(model: &str, secrets: Option<&SecretScope>) -> HermesError {
    let redacted_model = Redactor::redact_text(model, secrets);
    let copy = Redactor::redact_text(&malformed_tool_call_copy(&redacted_model), secrets);
    HermesError::Provider(format!(
        "{}: {copy}",
        TurnFailureReason::MalformedToolCall.as_str()
    ))
}

/// Recover the typed failure reason from a surfaced turn error.
///
/// Typed failures travel as a provider error whose text starts with the reason
/// spelling and a colon, so the error taxonomy keeps its existing variants while
/// the reason itself stays typed.
#[must_use]
pub fn failure_reason_from_error(error: &HermesError) -> Option<TurnFailureReason> {
    let HermesError::Provider(message) = error else {
        return None;
    };
    match crate::error_surface::typed_failure_reason(message) {
        Some(reason) if reason == crate::error_surface::MALFORMED_TOOL_CALL_REASON => {
            Some(TurnFailureReason::MalformedToolCall)
        }
        _ => None,
    }
}

fn sanitized_failure_label(model: &str) -> String {
    let mut label = String::new();
    for character in model
        .trim()
        .chars()
        .filter(|character| !is_bidi_or_format(*character))
        .take(MAX_FAILURE_LABEL_CHARS)
    {
        if character.is_control() {
            if !label.ends_with(' ') {
                label.push(' ');
            }
        } else {
            label.push(character);
        }
    }
    let label = label.trim();
    if label.is_empty() {
        "The configured model".to_owned()
    } else {
        label.to_owned()
    }
}

/// Notice written when a chat turn was lost while Hermes restarted uncleanly. The request is
/// never re-run; the chat is told so and keeps accepting messages.
pub const LOST_CHAT_TURN_NOTICE: &str = "Hermes restarted before it finished your last message, so that request was stopped and will not be run again. It may have partly run: check what it did before you send it again. The conversation is not paused, so your next message runs normally.";

/// Display kind of the Hermes-authored assistant row that closes a failed turn.
pub const FAILED_TURN_DISPLAY_KIND: &str = "failed_turn";

/// Provenance of a candidate row passed to [`untyped_failed_turn_display_kind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailedTurnRowOrigin {
    /// A row read back from durable storage without a persisted display kind.
    LegacyStored,
    /// A row emitted by the live turn loop, including model-authored text.
    Live,
}

/// Return [`FAILED_TURN_DISPLAY_KIND`] for an untyped failed-turn boundary row persisted before
/// the closers tagged it, mirroring the upstream read-side helper.
///
/// Only [`FailedTurnRowOrigin::LegacyStored`] rows qualify. Live assistant text is never
/// inspected, so a model reply that copies a notice verbatim cannot claim the display kind.
/// The notice comparison trims surrounding whitespace but is otherwise exact, so a real reply
/// quoting a notice stays a reply.
#[must_use]
pub fn untyped_failed_turn_display_kind(
    role: Role,
    content: &str,
    origin: FailedTurnRowOrigin,
) -> Option<&'static str> {
    (origin == FailedTurnRowOrigin::LegacyStored
        && role == Role::Assistant
        && matches!(
            content.trim(),
            RETRY_NOTICE | VERIFY_EFFECTS_NOTICE | LOST_CHAT_TURN_NOTICE
        ))
    .then_some(FAILED_TURN_DISPLAY_KIND)
}

/// Whether provider metadata carries a value that makes an otherwise empty reply meaningful.
#[must_use]
pub fn has_meaningful_provider_data(provider_data: Option<&serde_json::Value>) -> bool {
    fn meaningful(value: &serde_json::Value) -> bool {
        match value {
            serde_json::Value::Null => false,
            serde_json::Value::String(text) => !text.trim().is_empty(),
            serde_json::Value::Array(items) => !items.is_empty(),
            serde_json::Value::Object(fields) => !fields.is_empty(),
            serde_json::Value::Bool(_) | serde_json::Value::Number(_) => true,
        }
    }

    match provider_data {
        None | Some(serde_json::Value::Null) => false,
        Some(serde_json::Value::Object(fields)) => fields.values().any(meaningful),
        Some(value) => meaningful(value),
    }
}

/// Whether a normally stopped assistant reply (OpenAI `stop` or Anthropic
/// `end_turn`) has no content worth accepting or anchoring.
#[must_use]
pub fn is_blank_stop(
    message: &Message,
    finish_reason: &str,
    provider_data: Option<&serde_json::Value>,
) -> bool {
    message.role == Role::Assistant
        && is_normal_stop_finish(finish_reason)
        && message.content.trim().is_empty()
        && message.images.is_empty()
        && message.videos.is_empty()
        && message.tool_calls.is_empty()
        && message
            .reasoning
            .as_deref()
            .is_none_or(|reasoning| reasoning.trim().is_empty())
        && !has_meaningful_provider_data(provider_data)
}

/// Whether a clean stop is only vetoed reasoning and must take the empty ladder.
///
/// Signed thinking and Google-marked thoughts are never promoted into the
/// answer, so a reply containing only that reasoning is as blank as an empty
/// reply. Tool-call replies remain actionable even when their accompanying
/// thought is vetoed.
#[must_use]
pub fn is_vetoed_reasoning_stop(
    message: &Message,
    finish_reason: &str,
    metadata: CompletionMetadata,
) -> bool {
    message.role == Role::Assistant
        && is_normal_stop_finish(finish_reason)
        && message.content.trim().is_empty()
        && message.images.is_empty()
        && message.videos.is_empty()
        && message.tool_calls.is_empty()
        && metadata.reasoning_promotion_veto()
}

/// How a response with malformed tool arguments may proceed without partial side effects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolArgumentBatchAction {
    /// Every call has an argument object and may proceed normally.
    Dispatch,
    /// Broken calls receive their own errors while well-formed read siblings run.
    DispatchReadSiblings,
    /// No call runs until the whole response has been retried or recovered.
    RetryResponse,
}

/// Per-call malformed argument assessment for one assistant response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolArgumentBatchPlan {
    /// Safe next action for the whole response.
    pub action: ToolArgumentBatchAction,
    /// Positions of calls whose arguments are not JSON objects.
    pub malformed_indices: Vec<usize>,
    /// Whether the response or one malformed argument string looks cut off.
    pub truncated: bool,
}

/// Invalid-argument result text paired with the broken call's own ID.
pub const INVALID_TOOL_ARGUMENTS_OUTPUT: &str = "Error: Invalid JSON arguments. Arguments must be a JSON object. For tools with no required parameters, use an empty object: {}. Please retry with valid JSON.";

/// Result text for a valid call deliberately not run beside a malformed sibling.
pub const SKIPPED_MALFORMED_SIBLING_OUTPUT: &str =
    "Skipped: other tool call in this response had invalid JSON.";

/// Why one call appeared on the batch-planner trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchTraceReason {
    /// The call's arguments are not a JSON object.
    MalformedArguments,
    /// The response looks cut off before the arguments closed.
    TruncatedArguments,
    /// The call owns an effect and keeps the batch sequential.
    EffectfulSibling,
    /// The call is an explicitly known read-only sibling.
    ReadSibling,
}

impl BatchTraceReason {
    /// Stable short code used on the trace line.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MalformedArguments => "malformed_args",
            Self::TruncatedArguments => "truncated_args",
            Self::EffectfulSibling => "effectful",
            Self::ReadSibling => "read",
        }
    }
}

/// One bounded trace entry: a call position and its admission reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchTraceEntry {
    /// Zero-based position in the response's call list.
    pub call_index: usize,
    /// Why the planner treated the call this way.
    pub reason: BatchTraceReason,
}

/// Explain every call in a planned batch.
///
/// Entries carry only indices and reason codes; arguments, paths, and result
/// text never enter the trace.
#[must_use]
pub fn plan_batch_trace(
    calls: &[ToolCall],
    plan: &ToolArgumentBatchPlan,
    mut is_effectful: impl FnMut(&ToolCall) -> bool,
) -> Vec<BatchTraceEntry> {
    if calls.is_empty() {
        return Vec::new();
    }
    calls
        .iter()
        .enumerate()
        .map(|(call_index, call)| BatchTraceEntry {
            call_index,
            reason: if plan.malformed_indices.contains(&call_index) {
                if plan.truncated {
                    BatchTraceReason::TruncatedArguments
                } else {
                    BatchTraceReason::MalformedArguments
                }
            } else if is_effectful(call) {
                BatchTraceReason::EffectfulSibling
            } else {
                BatchTraceReason::ReadSibling
            },
        })
        .collect()
}

/// Render a batch trace on exactly one deterministic line.
///
/// At most [`MAX_BATCH_TRACE_ENTRIES`] entries are shown and the completed line,
/// including any `(+N more)` suffix, stays within [`MAX_BATCH_TRACE_LINE_CHARS`].
/// An empty entry list renders as an empty string, so callers can skip the log.
#[must_use]
pub fn render_batch_trace(entries: &[BatchTraceEntry]) -> String {
    if entries.is_empty() {
        return String::new();
    }
    let prefix = "serialized=";
    let suffix = format!(" (+{} more)", entries.len().saturating_sub(1));
    let mut line = String::from(prefix);
    let reserved = suffix.chars().count();
    let mut rendered = 0_usize;
    for entry in entries.iter().take(MAX_BATCH_TRACE_ENTRIES) {
        let token = format!(
            "{}{}:{}",
            if rendered == 0 { "" } else { "," },
            entry.call_index,
            entry.reason.as_str()
        );
        let projected = line
            .chars()
            .count()
            .saturating_add(token.chars().count())
            .saturating_add(reserved);
        if projected > MAX_BATCH_TRACE_LINE_CHARS {
            break;
        }
        line.push_str(&token);
        rendered = rendered.saturating_add(1);
    }
    if rendered == 0 {
        return String::new();
    }
    if rendered < entries.len() {
        let _ = write!(line, " (+{} more)", entries.len().saturating_sub(rendered));
    }
    line
}

fn malformed_argument_looks_truncated(call: &ToolCall) -> bool {
    let Some(raw) = call.arguments.as_str() else {
        return false;
    };
    if serde_json::from_str::<serde_json::Value>(raw).is_ok() {
        return false;
    }
    let trimmed = raw.trim();
    (trimmed.starts_with('{') && !trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && !trimmed.ends_with(']'))
}

/// Judge malformed arguments by call position, never by a shared tool name.
#[must_use]
pub fn plan_tool_argument_batch(
    calls: &[ToolCall],
    finish_reason: &str,
    mut can_run_read: impl FnMut(&ToolCall) -> bool,
) -> ToolArgumentBatchPlan {
    let malformed_indices: Vec<usize> = calls
        .iter()
        .enumerate()
        .filter_map(|(index, call)| (!call.arguments.is_object()).then_some(index))
        .collect();
    let truncated = !malformed_indices.is_empty()
        && (finish_reason == "length"
            || malformed_indices.iter().any(|index| {
                calls
                    .get(*index)
                    .is_some_and(malformed_argument_looks_truncated)
            }));
    let action = if truncated {
        ToolArgumentBatchAction::RetryResponse
    } else if malformed_indices.is_empty() {
        ToolArgumentBatchAction::Dispatch
    } else {
        let mut runnable = calls
            .iter()
            .enumerate()
            .filter(|(index, _)| !malformed_indices.contains(index))
            .map(|(_, call)| call)
            .peekable();
        if runnable.peek().is_some() && runnable.all(&mut can_run_read) {
            ToolArgumentBatchAction::DispatchReadSiblings
        } else {
            ToolArgumentBatchAction::RetryResponse
        }
    };
    ToolArgumentBatchPlan {
        action,
        malformed_indices,
        truncated,
    }
}

/// Whether a toolset owns effects that keep its calls out of a read-only batch.
///
/// Context-engine and memory providers mutate their own stores while answering,
/// so a sibling call from one of them must never run beside a malformed batch.
#[must_use]
pub fn is_effectful_toolset(toolset: &str) -> bool {
    matches!(
        toolset.trim().to_ascii_lowercase().as_str(),
        "context_engine" | "memory" | "memory_provider"
    )
}

/// Whether a tool name belongs to an effectful context-engine or memory owner.
///
/// Unknown names are not read-only either; this helper exists so owner-prefixed
/// names stay effectful even when a registry advertises a generic toolset.
#[must_use]
pub fn is_effectful_owned_name(name: &str) -> bool {
    let normalized = name.trim().to_ascii_lowercase();
    normalized == "skills"
        || normalized == "kanban"
        || normalized.starts_with("context_engine")
        || normalized.starts_with("ctx_")
        || normalized.starts_with("memory")
        || normalized.starts_with("mem_")
}

/// Whether a resolved tool identity is explicitly known to perform a side-effect-free read.
#[must_use]
pub fn is_no_effect_read_name(resolved_name: &str, _arguments: &serde_json::Value) -> bool {
    if is_effectful_owned_name(resolved_name) {
        return false;
    }
    matches!(
        resolved_name,
        "read_file"
            | "search_files"
            | "session_search"
            | "skill_view"
            | "web_fetch"
            | "web_search"
            | "vision_analyze"
            | "browser_snapshot"
            | "browser_get_images"
            | "browser_console"
            | "read_terminal"
            | "read_window_below"
    )
}

/// Select the message suffix relevant to failed-turn retry guidance.
///
/// A `current_turn_user_idx` that points to a non-steer user message takes precedence
/// over `storage_offset`, allowing callers to retain the correct boundary after in-place
/// compaction. An absent, non-user, steer-tagged, or out-of-range anchor is rejected and
/// uses `storage_offset` when it is in bounds. An offset beyond the message count falls
/// back to the last non-steer user message, or an empty slice when no such message exists.
/// The returned slice is also empty when the selected boundary resolves to the end of
/// `messages`.
#[must_use]
pub fn failed_turn_slice(
    messages: &[Message],
    current_turn_user_idx: Option<usize>,
    storage_offset: usize,
) -> &[Message] {
    let start = match current_turn_user_idx {
        Some(index)
            if messages.get(index).is_some_and(|message| {
                message.role == Role::User
                    && message.display_kind.as_deref() != Some(STEER_DISPLAY_KIND)
            }) =>
        {
            index
        }
        _ if storage_offset <= messages.len() => storage_offset,
        _ => messages
            .iter()
            .rposition(|message| {
                message.role == Role::User
                    && message.display_kind.as_deref() != Some(STEER_DISPLAY_KIND)
            })
            .unwrap_or(messages.len()),
    };
    messages.get(start..).unwrap_or_default()
}

/// Return retry guidance based only on activity in the failed turn's message suffix.
///
/// A valid current-turn user anchor takes precedence over the storage offset, as
/// described by [`failed_turn_slice`]. A tool result or structured call in the
/// selected suffix produces verify-effects guidance; no activity or an empty suffix
/// produces plain retry guidance.
#[must_use]
pub fn failed_turn_notice(
    messages: &[Message],
    current_turn_user_idx: Option<usize>,
    storage_offset: usize,
) -> &'static str {
    if failed_turn_slice(messages, current_turn_user_idx, storage_offset)
        .iter()
        .any(|message| message.role == Role::Tool || !message.tool_calls.is_empty())
    {
        VERIFY_EFFECTS_NOTICE
    } else {
        RETRY_NOTICE
    }
}

/// Maximum ticketed steering instructions one turn remembers at a time.
pub const MAX_TRACKED_STEERS: usize = 256;

/// Maximum unadmitted delivery tickets tracked without an admission record.
///
/// Unadmitted `deliver` calls are untrusted bookkeeping; capping them separately
/// keeps them from consuming the admission budget and refusing real steers.
const MAX_UNKNOWN_STEER_TICKETS: usize = MAX_TRACKED_STEERS / 8;

/// Notice used when queued corrections could not be reconciled at all.
///
/// A failed reconciliation must never offer a resend: the correction may
/// already have reached the model.
pub const STEER_RECONCILE_FAILED_NOTICE: &str = "Queued corrections could not be confirmed; check the conversation before sending anything again.";

/// What a queued steering instruction reached before its turn ended.
///
/// A ticketed steer is a correction transferred into a running turn (its
/// ticket is the admission identity). `Pending` is the only state that is ever
/// sent again; every other state means the turn took it and a resend would run
/// the correction twice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SteerEvidence {
    /// Still buffered: no turn took it, so it runs exactly once later.
    Pending,
    /// A model response returned after the turn was handed this instruction.
    /// This is delivery evidence, not a claim the model acted on it.
    Consumed,
    /// The turn was handed it but no model response came back. It never
    /// re-runs; the user decides what to do with it.
    NeedsConfirmation,
    /// A drain took it without recorded delivery evidence.
    Unknown,
}

impl SteerEvidence {
    /// Return the stable wire spelling of this state.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Consumed => "consumed",
            Self::NeedsConfirmation => "needs_confirmation",
            Self::Unknown => "unknown",
        }
    }

    /// Return whether this instruction may still be offered for a resend.
    ///
    /// Only a still-buffered instruction is resendable. Anything a turn took
    /// never runs again, so offering a resend would duplicate it.
    #[must_use]
    pub const fn is_resendable(self) -> bool {
        matches!(self, Self::Pending)
    }
}

/// Internal delivery state recorded per admitted steering ticket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SteerDelivery {
    /// Admitted and still buffered.
    Queued,
    /// Handed to a running turn, no model response seen yet.
    Delivered,
    /// Handed to a running turn and a model response came back afterwards.
    Answered,
    /// Handed to a running turn without an admission record.
    DeliveredUnknown,
}

/// Book-keeping for ticketed steering instructions, keyed by admission id.
///
/// Drains and model responses both run on the turn loop, so a response noted
/// after a drain belongs to a request that carried the instruction. Every
/// transition is monotonic (`Queued` -> `Delivered` -> `Answered`) so a late
/// or repeated callback can never claim a stronger state than was observed.
#[derive(Debug, Default, Clone)]
pub struct SteerEvidenceLedger {
    deliveries: BTreeMap<u64, SteerDelivery>,
}

impl SteerEvidenceLedger {
    /// Construct an empty ledger.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record that `ticket` was admitted (buffered) for a turn.
    ///
    /// Re-admission succeeds only while the existing record is still `Queued`.
    /// A ticket that was already delivered, answered, or settled cannot be
    /// admitted again. Returns `false` when the ledger already holds the
    /// maximum number of tracked instructions; the caller must reject the
    /// admission.
    pub fn admit(&mut self, ticket: u64) -> bool {
        if let Some(state) = self.deliveries.get(&ticket) {
            return *state == SteerDelivery::Queued;
        }
        if self.deliveries.len() >= MAX_TRACKED_STEERS {
            return false;
        }
        self.deliveries.insert(ticket, SteerDelivery::Queued);
        true
    }

    /// Record that a drain handed `ticket` to the turn.
    ///
    /// An unadmitted ticket is remembered as delivered without evidence
    /// instead of being dropped, so reconciliation can report it as unknown.
    /// Those unadmitted records are separately bounded so a stream of unknown
    /// tickets cannot consume the capacity reserved for real admissions.
    pub fn deliver(&mut self, ticket: u64) {
        match self.deliveries.get(&ticket).copied() {
            Some(SteerDelivery::Queued) => {
                self.deliveries.insert(ticket, SteerDelivery::Delivered);
            }
            Some(_) => {}
            None => {
                let unknown_tickets = self
                    .deliveries
                    .values()
                    .filter(|state| **state == SteerDelivery::DeliveredUnknown)
                    .count();
                if unknown_tickets < MAX_UNKNOWN_STEER_TICKETS
                    && self.deliveries.len() < MAX_TRACKED_STEERS
                {
                    self.deliveries
                        .insert(ticket, SteerDelivery::DeliveredUnknown);
                }
            }
        }
    }

    /// Record the response boundary: every instruction sent so far was read.
    ///
    /// Instructions delivered without an admission record stay `Unknown`;
    /// there is no evidence that the returned response carried them.
    pub fn note_model_response(&mut self) {
        for state in self.deliveries.values_mut() {
            if *state == SteerDelivery::Delivered {
                *state = SteerDelivery::Answered;
            }
        }
    }

    /// Settle one admission and return what it reached.
    ///
    /// `None` means the ledger never admitted the ticket.
    pub fn withdraw(&mut self, ticket: u64) -> Option<SteerEvidence> {
        let state = self.deliveries.remove(&ticket)?;
        Some(match state {
            SteerDelivery::Queued => SteerEvidence::Pending,
            SteerDelivery::Delivered => SteerEvidence::NeedsConfirmation,
            SteerDelivery::Answered => SteerEvidence::Consumed,
            SteerDelivery::DeliveredUnknown => SteerEvidence::Unknown,
        })
    }

    /// Return what `ticket` reached without settling it.
    #[must_use]
    pub fn evidence(&self, ticket: u64) -> Option<SteerEvidence> {
        self.deliveries.get(&ticket).map(|state| match state {
            SteerDelivery::Queued => SteerEvidence::Pending,
            SteerDelivery::Delivered => SteerEvidence::NeedsConfirmation,
            SteerDelivery::Answered => SteerEvidence::Consumed,
            SteerDelivery::DeliveredUnknown => SteerEvidence::Unknown,
        })
    }

    /// Reconcile every tracked admission against the tickets still buffered.
    ///
    /// A ticket that is still buffered is `Pending` no matter what was
    /// recorded: settlement returns it to its queue place where it runs once.
    /// A `Queued` ticket that is no longer buffered was taken without recorded
    /// delivery evidence, so it is `Unknown` rather than resendable `Pending`.
    #[must_use]
    pub fn reconcile(&self, buffered: &BTreeSet<u64>) -> BTreeMap<u64, SteerEvidence> {
        let mut states = BTreeMap::new();
        for (ticket, state) in &self.deliveries {
            let evidence = if buffered.contains(ticket) {
                SteerEvidence::Pending
            } else {
                match state {
                    SteerDelivery::Delivered => SteerEvidence::NeedsConfirmation,
                    SteerDelivery::Answered => SteerEvidence::Consumed,
                    SteerDelivery::Queued | SteerDelivery::DeliveredUnknown => {
                        SteerEvidence::Unknown
                    }
                }
            };
            states.insert(*ticket, evidence);
        }
        states
    }

    /// Forget every admission that is no longer tracked by the turn.
    pub fn retain(&mut self, tracked: &BTreeSet<u64>) {
        self.deliveries.retain(|ticket, _| tracked.contains(ticket));
    }

    /// Return the number of tracked admissions.
    #[must_use]
    pub fn len(&self) -> usize {
        self.deliveries.len()
    }

    /// Return whether no admission is tracked.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.deliveries.is_empty()
    }
}

/// Abort-notice guidance for reconciled queued corrections.
///
/// A plain resend is offered only when the turn held no correction at all.
/// Every other state explains what happened to the correction and never
/// invites a resend of something the model already read.
#[must_use]
pub fn steer_resend_guidance(states: &BTreeMap<u64, SteerEvidence>) -> String {
    if states.is_empty() {
        return "You can retry your message.".to_owned();
    }
    let mut by_state: BTreeMap<SteerEvidence, Vec<String>> = BTreeMap::new();
    for (ticket, state) in states {
        by_state.entry(*state).or_default().push(ticket.to_string());
    }
    let copy = [
        (
            SteerEvidence::Consumed,
            "Read by the model before the stall (do not resend): {}.",
        ),
        (
            SteerEvidence::NeedsConfirmation,
            "Sent to the model but unanswered; check the result before resending: {}.",
        ),
        (
            SteerEvidence::Unknown,
            "Delivery could not be confirmed; check the result before resending: {}.",
        ),
        (
            SteerEvidence::Pending,
            "Not yet read; kept queued and will run once: {}.",
        ),
    ];
    copy.iter()
        .filter_map(|(state, template)| {
            let tickets = by_state.get(state)?;
            Some(template.replace("{}", &tickets.join(", ")))
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Who a background process's completion notice counts for.
///
/// A notice belongs to the task that spawned the process, and only when the
/// process was started in the profile a delivery runs under: an API client
/// names its session, so another profile can hold the same task id. `home`
/// of `None` counts every profile; an event with no owner counts for nobody.
#[must_use]
pub fn completion_notice_is_owned(
    owner: &str,
    owner_home: &str,
    owners: &[&str],
    home: Option<&str>,
) -> bool {
    if owner.is_empty() || !owners.contains(&owner) {
        return false;
    }
    home.is_none_or(|home| same_profile(owner_home, home))
}

/// Whether a process started in `started_home` belongs to `home`: an unknown
/// start profile matches any home, and the home's own profile matches itself.
#[must_use]
pub fn same_profile(started_home: &str, home: &str) -> bool {
    started_home.is_empty() || started_home == home
}

#[cfg(test)]
mod tests {
    use hermes_core::ToolCall;
    use serde_json::json;

    use super::*;

    fn assistant_call(id: &str) -> Message {
        Message::assistant(
            "",
            None,
            vec![ToolCall {
                id: id.to_owned(),
                name: "example".to_owned(),
                arguments: json!({}),
            }],
        )
    }

    fn quiet_history() -> Vec<Message> {
        vec![
            Message::user("earlier"),
            assistant_call("earlier"),
            Message::user("current"),
            Message::assistant("pending", None, Vec::new()),
        ]
    }

    #[test]
    fn valid_anchor_ignores_earlier_retained_calls() {
        let messages = quiet_history();

        assert_eq!(failed_turn_slice(&messages, Some(2), 0), &messages[2..]);
        assert_eq!(failed_turn_notice(&messages, Some(2), 0), RETRY_NOTICE);
    }

    #[test]
    fn compaction_shifted_anchor_scopes_current_turn_activity() {
        let compacted = vec![
            Message::system("summary"),
            assistant_call("retained"),
            Message::user("current"),
            assistant_call("current"),
        ];

        assert_eq!(failed_turn_slice(&compacted, Some(2), 0), &compacted[2..]);
        assert_eq!(
            failed_turn_notice(&compacted, Some(2), 0),
            VERIFY_EFFECTS_NOTICE
        );
    }

    #[test]
    fn missing_anchor_uses_storage_offset() {
        let messages = quiet_history();

        assert_eq!(failed_turn_slice(&messages, None, 2), &messages[2..]);
        assert_eq!(failed_turn_notice(&messages, None, 2), RETRY_NOTICE);
    }

    #[test]
    fn non_user_anchor_uses_storage_offset() {
        let messages = quiet_history();

        assert_eq!(failed_turn_slice(&messages, Some(1), 2), &messages[2..]);
        assert_eq!(failed_turn_notice(&messages, Some(1), 2), RETRY_NOTICE);
    }

    #[test]
    fn steer_anchor_falls_back_to_storage_offset() {
        let mut steer = Message::user("steer");
        steer.display_kind = Some(STEER_DISPLAY_KIND.to_owned());
        let messages = vec![
            Message::user("opening"),
            Message::assistant("working", None, Vec::new()),
            steer,
        ];

        assert_eq!(failed_turn_slice(&messages, Some(2), 1), &messages[1..]);
    }

    #[test]
    fn out_of_range_anchor_uses_storage_offset() {
        let messages = quiet_history();

        assert_eq!(
            failed_turn_slice(&messages, Some(usize::MAX), 2),
            &messages[2..]
        );
        assert_eq!(
            failed_turn_notice(&messages, Some(usize::MAX), 2),
            RETRY_NOTICE
        );
    }

    #[test]
    fn stale_storage_offset_scans_backward_to_last_user() {
        let messages = vec![
            Message::system("summary"),
            assistant_call("retained"),
            Message::user("current"),
            assistant_call("current"),
            Message::tool_result("current", "example", "completed"),
        ];

        assert_eq!(
            failed_turn_slice(&messages, None, messages.len() + 1),
            &messages[2..]
        );
        assert_eq!(
            failed_turn_notice(&messages, None, messages.len() + 1),
            VERIFY_EFFECTS_NOTICE
        );
    }

    #[test]
    fn stale_storage_offset_fallback_skips_steer_tagged_user_rows() {
        let mut steer = Message::user("queued correction");
        steer.display_kind = Some(STEER_DISPLAY_KIND.to_owned());
        let messages = vec![Message::user("current"), assistant_call("current"), steer];

        assert_eq!(
            failed_turn_slice(&messages, None, messages.len() + 1),
            &messages[..]
        );
        assert_eq!(
            failed_turn_notice(&messages, None, messages.len() + 1),
            VERIFY_EFFECTS_NOTICE
        );
    }

    #[test]
    fn stale_storage_offset_without_user_returns_empty() {
        let messages = vec![
            Message::system("summary"),
            assistant_call("retained"),
            Message::tool_result("retained", "example", "completed"),
        ];

        assert_eq!(failed_turn_slice(&messages, None, messages.len() + 1), []);
        assert_eq!(
            failed_turn_notice(&messages, None, messages.len() + 1),
            RETRY_NOTICE
        );
    }

    #[test]
    fn end_and_empty_inputs_return_empty_scope_and_plain_notice() {
        let messages = quiet_history();

        assert_eq!(failed_turn_slice(&messages, None, messages.len()), []);
        assert_eq!(
            failed_turn_notice(&messages, None, messages.len()),
            RETRY_NOTICE
        );
        assert_eq!(failed_turn_slice(&[], Some(0), usize::MAX), []);
        assert_eq!(failed_turn_notice(&[], Some(0), usize::MAX), RETRY_NOTICE);
    }

    #[test]
    fn tool_result_alone_toggles_guidance() {
        let messages = vec![
            Message::user("current"),
            Message::tool_result("current", "example", "completed"),
        ];

        assert_eq!(
            failed_turn_notice(&messages, Some(0), 0),
            VERIFY_EFFECTS_NOTICE
        );
    }

    #[test]
    fn scoped_call_presence_toggles_guidance() {
        let mut messages = vec![
            Message::user("current"),
            Message::assistant("pending", None, Vec::new()),
        ];

        assert_eq!(failed_turn_notice(&messages, Some(0), 0), RETRY_NOTICE);
        messages.push(assistant_call("current"));
        assert_eq!(
            failed_turn_notice(&messages, Some(0), 0),
            VERIFY_EFFECTS_NOTICE
        );
        messages.truncate(2);
        assert_eq!(failed_turn_notice(&messages, Some(0), 0), RETRY_NOTICE);
    }

    #[test]
    fn lost_chat_turn_notice_is_recognized_as_failed_turn_display_kind() {
        assert_eq!(
            LOST_CHAT_TURN_NOTICE,
            "Hermes restarted before it finished your last message, so that request was stopped and will not be run again. It may have partly run: check what it did before you send it again. The conversation is not paused, so your next message runs normally."
        );
        for notice in [RETRY_NOTICE, VERIFY_EFFECTS_NOTICE, LOST_CHAT_TURN_NOTICE] {
            assert_eq!(
                untyped_failed_turn_display_kind(
                    Role::Assistant,
                    notice,
                    FailedTurnRowOrigin::LegacyStored
                ),
                Some(FAILED_TURN_DISPLAY_KIND)
            );
            // A live assistant reply that copies the notice verbatim never
            // claims the failed-turn display kind.
            assert_eq!(
                untyped_failed_turn_display_kind(
                    Role::Assistant,
                    notice,
                    FailedTurnRowOrigin::Live
                ),
                None
            );
        }
        assert_eq!(
            untyped_failed_turn_display_kind(
                Role::Assistant,
                &format!("\n{LOST_CHAT_TURN_NOTICE}\t"),
                FailedTurnRowOrigin::LegacyStored
            ),
            Some(FAILED_TURN_DISPLAY_KIND)
        );
        assert_eq!(
            untyped_failed_turn_display_kind(
                Role::User,
                LOST_CHAT_TURN_NOTICE,
                FailedTurnRowOrigin::LegacyStored
            ),
            None
        );
        assert_eq!(
            untyped_failed_turn_display_kind(
                Role::Assistant,
                &format!("Quoted: {LOST_CHAT_TURN_NOTICE}"),
                FailedTurnRowOrigin::LegacyStored
            ),
            None
        );
    }

    #[test]
    fn blank_stop_ignores_whitespace_reasoning_and_empty_provider_data() {
        let blank = Message::assistant(" \n\t", Some(" \n".to_owned()), Vec::new());
        assert!(is_blank_stop(&blank, "stop", None));
        for data in [
            json!(null),
            json!({}),
            json!({"reasoning_content": ""}),
            json!({"reasoning": " \n"}),
            json!({"extra_content": {}}),
            json!({"items": []}),
        ] {
            assert!(is_blank_stop(&blank, "stop", Some(&data)), "{data}");
            assert!(!has_meaningful_provider_data(Some(&data)), "{data}");
        }
    }

    #[test]
    fn blank_stop_preserves_meaningful_replies_and_other_finish_reasons() {
        assert!(!is_blank_stop(
            &Message::assistant("answer", None, Vec::new()),
            "stop",
            None
        ));
        assert!(!is_blank_stop(
            &Message::assistant("", Some("reasoning".to_owned()), Vec::new()),
            "stop",
            None
        ));
        assert!(!is_blank_stop(&assistant_call("call-1"), "stop", None));
        assert!(!is_blank_stop(
            &Message::assistant("", None, Vec::new()),
            "length",
            None
        ));
        assert!(!is_blank_stop(
            &Message::assistant("", None, Vec::new()),
            "stop",
            Some(&json!({"response_id": "response-1"}))
        ));
        assert!(!is_blank_stop(&Message::user(""), "stop", None));
    }

    #[test]
    fn anthropic_end_turn_triggers_the_same_blank_and_veto_guards_as_openai_stop() {
        let blank = Message::assistant(" \n", None, Vec::new());
        for reason in ["stop", "end_turn", " END_TURN\t"] {
            assert!(is_normal_stop_finish(reason), "{reason}");
            assert!(is_blank_stop(&blank, reason, None), "{reason}");
        }

        let reasoning_only = Message::assistant("", Some("private thought".to_owned()), Vec::new());
        let google = CompletionMetadata::default().with_google_thought();
        let signed = CompletionMetadata::default()
            .with_typed_reasoning(true)
            .with_signed_thinking(true);
        for metadata in [google, signed] {
            assert!(is_vetoed_reasoning_stop(&reasoning_only, "stop", metadata));
            assert!(is_vetoed_reasoning_stop(
                &reasoning_only,
                "end_turn",
                metadata
            ));
        }

        assert!(!is_blank_stop(&blank, "length", None));
        assert!(!is_vetoed_reasoning_stop(&reasoning_only, "length", google));
        assert_eq!(
            hermes_providers::types::promoted_reasoning_answer(
                &reasoning_only,
                &CompletionMetadata::default(),
                "END_Turn",
                true,
            ),
            Some("private thought")
        );
    }

    #[test]
    fn vetoed_google_and_signed_reasoning_take_the_empty_ladder() {
        let reasoning_only = Message::assistant("", Some("private thought".to_owned()), Vec::new());
        for metadata in [
            CompletionMetadata::default().with_google_thought(),
            CompletionMetadata::default()
                .with_typed_reasoning(true)
                .with_signed_thinking(true),
            CompletionMetadata::default()
                .with_typed_reasoning(true)
                .with_signed_thinking(true)
                .with_separate_reasoning(true),
        ] {
            assert!(is_vetoed_reasoning_stop(&reasoning_only, "stop", metadata));
        }

        assert!(!is_vetoed_reasoning_stop(
            &reasoning_only,
            "length",
            CompletionMetadata::default().with_google_thought()
        ));
        assert!(!is_vetoed_reasoning_stop(
            &Message::assistant("answer", Some("thought".to_owned()), Vec::new()),
            "stop",
            CompletionMetadata::default().with_google_thought()
        ));
        assert!(!is_vetoed_reasoning_stop(
            &assistant_call("call-1"),
            "stop",
            CompletionMetadata::default().with_google_thought()
        ));
    }

    #[test]
    fn trusted_routes_still_never_promote_vetoed_reasoning() {
        let reasoning_only = Message::assistant("", Some("private thought".to_owned()), Vec::new());
        let signed = CompletionMetadata::default()
            .with_typed_reasoning(true)
            .with_signed_thinking(true);
        let google = CompletionMetadata::default().with_google_thought();
        assert_eq!(
            hermes_providers::types::promoted_reasoning_answer(
                &reasoning_only,
                &signed,
                "stop",
                true
            ),
            None
        );
        assert_eq!(
            hermes_providers::types::promoted_reasoning_answer(
                &reasoning_only,
                &google,
                "stop",
                true
            ),
            None
        );
        assert_eq!(
            hermes_providers::types::promoted_reasoning_answer(
                &reasoning_only,
                &CompletionMetadata::default(),
                "stop",
                false
            ),
            None
        );
        assert_eq!(
            hermes_providers::types::promoted_reasoning_answer(
                &reasoning_only,
                &CompletionMetadata::default(),
                "stop",
                true
            ),
            Some("private thought")
        );
    }

    fn argument_call(id: &str, name: &str, arguments: serde_json::Value) -> ToolCall {
        ToolCall {
            id: id.to_owned(),
            name: name.to_owned(),
            arguments,
        }
    }

    #[test]
    fn malformed_argument_batch_is_judged_per_call_not_shared_name() {
        let calls = vec![
            argument_call("call_good", "read_file", json!({"path": "a.txt"})),
            argument_call("call_bad", "read_file", json!("{\"path\": b.txt}")),
        ];
        let plan = plan_tool_argument_batch(&calls, "tool_calls", |call| {
            is_no_effect_read_name(&call.name, &call.arguments)
        });

        assert_eq!(plan.action, ToolArgumentBatchAction::DispatchReadSiblings);
        assert_eq!(plan.malformed_indices, vec![1]);
        assert!(!plan.truncated);
    }

    #[test]
    fn complete_non_object_values_are_malformed_but_not_truncated() {
        for arguments in [
            json!("\"done\""),
            json!("done"),
            json!("42"),
            json!(42),
            json!(true),
        ] {
            let plan = plan_tool_argument_batch(
                &[argument_call("call_bad", "read_file", arguments)],
                "tool_calls",
                |_| true,
            );
            assert_eq!(plan.malformed_indices, vec![0]);
            assert!(!plan.truncated, "{plan:?}");
        }
    }

    #[test]
    fn cutoff_shape_not_finished_syntax_errors_controls_truncation() {
        let complete = argument_call("call_bad", "read_file", json!("{\"path\": b.txt}"));
        let complete_plan =
            plan_tool_argument_batch(std::slice::from_ref(&complete), "tool_calls", |_| true);
        assert!(!complete_plan.truncated);
        assert_eq!(complete_plan.action, ToolArgumentBatchAction::RetryResponse);

        for (finish_reason, raw, truncated) in [
            ("tool_calls", "{\"path\": \"b.t", true),
            ("length", "{\"path\": b.txt}", true),
        ] {
            let plan = plan_tool_argument_batch(
                &[argument_call("call_bad", "read_file", json!(raw))],
                finish_reason,
                |_| true,
            );
            assert_eq!(plan.truncated, truncated);
            assert_eq!(plan.action, ToolArgumentBatchAction::RetryResponse);
        }
    }

    #[test]
    fn mismatched_closing_delimiters_are_treated_as_truncated() {
        for raw in ["{\"items\": [1]", "[\"unterminated}"] {
            let plan = plan_tool_argument_batch(
                &[argument_call("call_bad", "read_file", json!(raw))],
                "tool_calls",
                |_| true,
            );
            assert!(plan.truncated, "raw={raw}");
            assert_eq!(plan.action, ToolArgumentBatchAction::RetryResponse);
        }
    }

    #[test]
    fn effectful_or_unknown_siblings_keep_whole_response_retry() {
        for name in ["write_file", "memory", "deferred_lookup"] {
            let calls = vec![
                argument_call("call_valid", name, json!({})),
                argument_call("call_bad", "read_file", json!("{\"path\": b.txt}")),
            ];
            let plan = plan_tool_argument_batch(&calls, "tool_calls", |call| {
                is_no_effect_read_name(&call.name, &call.arguments)
            });
            assert_eq!(plan.action, ToolArgumentBatchAction::RetryResponse);
            assert!(!plan.truncated);
        }
    }

    #[test]
    fn context_engine_and_memory_owners_stay_effectful_by_name_and_toolset() {
        for name in [
            "memory",
            "memory_search",
            "memory_provider_recall",
            "ctx_lookup",
            "context_engine_search",
            "skills",
            "kanban",
        ] {
            assert!(is_effectful_owned_name(name), "{name} must own effects");
        }
        for name in [
            "memory_search",
            "context_engine_search",
            "deferred_lookup",
            "unknown_tool",
        ] {
            assert!(
                !is_no_effect_read_name(name, &json!({})),
                "{name} must not batch as a read"
            );
        }
        for toolset in ["context_engine", " MEMORY ", "memory_provider"] {
            assert!(is_effectful_toolset(toolset), "{toolset}");
        }
        for toolset in ["web", "files", "terminal"] {
            assert!(!is_effectful_toolset(toolset), "{toolset}");
        }
        assert!(is_no_effect_read_name(
            "read_file",
            &json!({"path": "a.txt"})
        ));
    }

    #[test]
    fn batch_trace_is_one_bounded_line_without_arguments_or_paths() {
        let calls = (0..40)
            .map(|index| {
                argument_call(
                    &format!("call_{index}"),
                    if index == 0 {
                        "read_file"
                    } else {
                        "write_file"
                    },
                    if index == 1 {
                        json!("sensitive-argument-1")
                    } else {
                        json!({"blob": format!("sensitive-argument-{index}")})
                    },
                )
            })
            .collect::<Vec<_>>();
        let plan = plan_tool_argument_batch(&calls, "tool_calls", |call| {
            is_no_effect_read_name(&call.name, &call.arguments)
        });
        assert_eq!(plan.action, ToolArgumentBatchAction::RetryResponse);
        let entries = plan_batch_trace(&calls, &plan, |call| {
            !is_no_effect_read_name(&call.name, &call.arguments)
        });
        assert_eq!(entries.len(), calls.len());
        let line = render_batch_trace(&entries);
        assert!(line.starts_with("serialized=0:read,1:malformed_args,2:effectful"));
        assert!(line.chars().count() <= MAX_BATCH_TRACE_LINE_CHARS);
        assert!(line.contains("more)"));
        assert!(!line.contains("sensitive-argument"));
        assert!(!line.contains("path-"));
        assert_eq!(line.lines().count(), 1);

        let empty = render_batch_trace(&[]);
        assert_eq!(empty, "");
        let single = render_batch_trace(&entries[..1]);
        assert_eq!(single, "serialized=0:read");

        let cutoff = [argument_call(
            "call_cut",
            "read_file",
            json!("{\"path\": \"unfinished"),
        )];
        let cutoff_plan = plan_tool_argument_batch(&cutoff, "tool_calls", |_| true);
        assert!(cutoff_plan.truncated);
        let cutoff_entries = plan_batch_trace(&cutoff, &cutoff_plan, |_| false);
        assert_eq!(
            cutoff_entries[0].reason,
            BatchTraceReason::TruncatedArguments
        );
        assert_eq!(
            render_batch_trace(&cutoff_entries),
            "serialized=0:truncated_args"
        );
    }

    #[test]
    fn malformed_tool_call_copy_is_typed_bounded_and_redacted() {
        let copy = malformed_tool_call_copy(" provider\nname ");
        assert!(copy.starts_with("provider name kept sending"));
        assert!(copy.contains("Switch to a different model with /model"));
        assert!(!copy.contains('\n'));
        let empty = malformed_tool_call_copy("  \n ");
        assert!(empty.starts_with("The configured model kept sending"));

        let secret = "sk-abcdefghijklmnopqrstuvwxyz";
        let scoped = SecretScope::in_memory();
        let failure = malformed_tool_call_failure(secret, Some(&scoped));
        let HermesError::Provider(message) = &failure else {
            panic!("expected a typed provider failure");
        };
        assert_eq!(
            crate::error_surface::typed_failure_reason(message),
            Some(crate::error_surface::MALFORMED_TOOL_CALL_REASON)
        );
        assert!(!message.contains(secret));
        assert!(message.contains("[REDACTED]"));
        assert_eq!(
            failure_reason_from_error(&failure),
            Some(TurnFailureReason::MalformedToolCall)
        );
        assert_eq!(
            failure_reason_from_error(&HermesError::Timeout("slow".to_owned())),
            None
        );
        assert!(!TurnFailureReason::MalformedToolCall.retryable());
        assert_eq!(
            TurnFailureReason::MalformedToolCall.as_str(),
            "malformed_tool_call"
        );
    }

    #[test]
    fn malformed_tool_call_failure_redacts_before_truncating_the_label() {
        let secret = "sk-abcdefghijklmnopqrstuvwxyz";
        // The 80-character label ends partway through the credential; redacting
        // the truncated copy would leave its visible prefix in the message.
        let model = format!("{} {secret} trailing", "p".repeat(70));
        let failure = malformed_tool_call_failure(&model, None);
        let HermesError::Provider(message) = &failure else {
            panic!("expected a typed provider failure");
        };
        assert!(!message.contains(secret), "{message}");
        assert!(!message.contains("sk-abcdef"), "{message}");
        assert!(message.contains("[REDACTE"), "{message}");
    }

    #[test]
    fn malformed_tool_call_copy_strips_format_characters_and_redacts_reassembled_secrets() {
        let copy = malformed_tool_call_copy("provider\u{202E}name\u{200B} suffix");
        assert!(copy.starts_with("providername suffix kept sending"));
        assert!(!copy.chars().any(is_bidi_or_format));

        let secret = format!("sk-{}", "a".repeat(20));
        let split = format!("{}{}{}", &secret[..8], '\u{200B}', &secret[8..]);
        let failure = malformed_tool_call_failure(&split, None);
        let HermesError::Provider(message) = &failure else {
            panic!("expected a typed provider failure");
        };
        assert!(!message.contains(&secret), "{message}");
        assert!(message.contains("[REDACTED]"), "{message}");
    }

    fn states(entries: &[(u64, SteerEvidence)]) -> BTreeMap<u64, SteerEvidence> {
        entries.iter().copied().collect()
    }

    #[test]
    fn steer_evidence_tracks_each_admission_through_the_response_boundary() {
        let mut ledger = SteerEvidenceLedger::new();
        assert!(ledger.admit(7));
        assert_eq!(ledger.evidence(7), Some(SteerEvidence::Pending));
        assert!(SteerEvidence::Pending.is_resendable());

        ledger.deliver(7);
        assert_eq!(ledger.evidence(7), Some(SteerEvidence::NeedsConfirmation));
        assert!(!SteerEvidence::NeedsConfirmation.is_resendable());

        ledger.note_model_response();
        assert_eq!(ledger.evidence(7), Some(SteerEvidence::Consumed));
        assert!(!SteerEvidence::Consumed.is_resendable());

        assert_eq!(ledger.withdraw(7), Some(SteerEvidence::Consumed));
        assert_eq!(ledger.withdraw(7), None);
        assert!(ledger.is_empty());
    }

    #[test]
    fn steer_evidence_never_downgrades_or_invents_an_answer() {
        let mut ledger = SteerEvidenceLedger::new();
        assert!(ledger.admit(1));
        assert!(ledger.admit(1));
        assert_eq!(ledger.evidence(1), Some(SteerEvidence::Pending));

        ledger.deliver(1);
        assert!(!ledger.admit(1));
        assert_eq!(ledger.evidence(1), Some(SteerEvidence::NeedsConfirmation));
        ledger.note_model_response();
        assert!(!ledger.admit(1));
        assert_eq!(ledger.evidence(1), Some(SteerEvidence::Consumed));
        // A later drain callback cannot move it back.
        ledger.deliver(1);
        assert_eq!(ledger.evidence(1), Some(SteerEvidence::Consumed));
        // A response boundary invents no evidence for unadmitted tickets.
        ledger.deliver(2);
        assert!(!ledger.admit(2));
        ledger.note_model_response();
        assert_eq!(ledger.evidence(2), Some(SteerEvidence::Unknown));
    }

    #[test]
    fn steer_reconciliation_returns_buffered_tickets_to_pending() {
        let mut ledger = SteerEvidenceLedger::new();
        assert!(ledger.admit(11));
        assert!(ledger.admit(12));
        assert!(ledger.admit(13));
        ledger.deliver(11);
        ledger.note_model_response();
        ledger.deliver(12);
        // Ticket 12 was drained but settlement put it back in the queue.
        let buffered = BTreeSet::from([12]);
        let reconciled = ledger.reconcile(&buffered);
        assert_eq!(reconciled.get(&11), Some(&SteerEvidence::Consumed));
        assert_eq!(reconciled.get(&12), Some(&SteerEvidence::Pending));
        assert_eq!(reconciled.get(&13), Some(&SteerEvidence::Unknown));
        assert!(!SteerEvidence::Unknown.is_resendable());
        // Reconciliation never mutates the ledger.
        assert_eq!(ledger.evidence(12), Some(SteerEvidence::NeedsConfirmation));
        assert_eq!(ledger.evidence(13), Some(SteerEvidence::Pending));
    }

    #[test]
    fn steer_ledger_is_bounded_and_retains_only_tracked_tickets() {
        let mut ledger = SteerEvidenceLedger::new();
        for ticket in 0..MAX_TRACKED_STEERS as u64 {
            assert!(ledger.admit(ticket));
        }
        assert!(!ledger.admit(u64::MAX));
        assert_eq!(ledger.len(), MAX_TRACKED_STEERS);
        const {
            assert!(MAX_TRACKED_STEERS < 1024, "ledger must stay small");
        }
        ledger.retain(&BTreeSet::from([3, 9]));
        assert_eq!(ledger.len(), 2);
        assert_eq!(ledger.evidence(3), Some(SteerEvidence::Pending));
        assert_eq!(ledger.evidence(4), None);
    }

    #[test]
    fn unadmitted_deliveries_are_bounded_without_blocking_new_admissions() {
        let mut ledger = SteerEvidenceLedger::new();
        for ticket in 0..(MAX_TRACKED_STEERS as u64 * 2) {
            ledger.deliver(ticket);
        }
        assert_eq!(ledger.len(), MAX_UNKNOWN_STEER_TICKETS);
        assert_eq!(ledger.evidence(0), Some(SteerEvidence::Unknown));
        assert_eq!(ledger.evidence(MAX_UNKNOWN_STEER_TICKETS as u64), None);

        assert!(ledger.admit(u64::MAX));
        assert_eq!(ledger.evidence(u64::MAX), Some(SteerEvidence::Pending));
        assert_eq!(ledger.len(), MAX_UNKNOWN_STEER_TICKETS + 1);
    }

    #[test]
    fn steer_guidance_offers_a_resend_only_when_nothing_was_held() {
        assert_eq!(
            steer_resend_guidance(&BTreeMap::new()),
            "You can retry your message."
        );
        assert_eq!(
            STEER_RECONCILE_FAILED_NOTICE,
            "Queued corrections could not be confirmed; check the conversation before sending anything again."
        );

        let guidance = steer_resend_guidance(&states(&[
            (4, SteerEvidence::NeedsConfirmation),
            (2, SteerEvidence::Consumed),
            (9, SteerEvidence::Unknown),
            (13, SteerEvidence::Pending),
        ]));
        assert!(!guidance.contains("You can retry your message"));
        assert!(guidance.contains("Read by the model before the stall (do not resend): 2."));
        assert!(
            guidance.contains(
                "Sent to the model but unanswered; check the result before resending: 4."
            )
        );
        assert!(
            guidance
                .contains("Delivery could not be confirmed; check the result before resending: 9.")
        );
        assert!(guidance.contains("Not yet read; kept queued and will run once: 13."));
        assert!(
            !guidance.contains("Applied before the stall"),
            "the notice never claims the model applied a change"
        );
    }

    #[test]
    fn steer_evidence_wire_spellings_are_stable() {
        for (state, expected) in [
            (SteerEvidence::Pending, "pending"),
            (SteerEvidence::Consumed, "consumed"),
            (SteerEvidence::NeedsConfirmation, "needs_confirmation"),
            (SteerEvidence::Unknown, "unknown"),
        ] {
            assert_eq!(state.as_str(), expected);
        }
    }

    #[test]
    fn a_completion_notice_counts_only_for_its_owning_task_in_its_profile() {
        let owners = ["task-1", "task-2"];
        assert!(completion_notice_is_owned(
            "task-1",
            "/profiles/a",
            &owners,
            Some("/profiles/a")
        ));
        // Another profile reused the task id: the notice is not this delivery's.
        assert!(!completion_notice_is_owned(
            "task-1",
            "/profiles/b",
            &owners,
            Some("/profiles/a")
        ));
        // An unknown start profile matches any home; an empty home matches every profile.
        assert!(completion_notice_is_owned(
            "task-1",
            "",
            &owners,
            Some("/profiles/a")
        ));
        assert!(completion_notice_is_owned(
            "task-1",
            "/profiles/b",
            &owners,
            None
        ));
        // A task that is not an owner, or no owner at all, counts for nobody.
        assert!(!completion_notice_is_owned(
            "task-3",
            "/profiles/a",
            &owners,
            Some("/profiles/a")
        ));
        assert!(!completion_notice_is_owned(
            "",
            "/profiles/a",
            &owners,
            None
        ));
        assert!(same_profile("", "/anywhere"));
        assert!(same_profile("/profiles/a", "/profiles/a"));
        assert!(!same_profile("/profiles/a", "/profiles/b"));
    }
}
