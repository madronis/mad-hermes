//! Per-request busy policy for `POST /v1/runs` and the queued-run withdraw.
//!
//! A run aimed at a session whose turn is still running waits in that
//! session's queue by default. The optional `if_busy` request field lets the
//! caller choose, for that one request, what happens instead:
//!
//! - `queue`: the run waits its turn (what an absent `if_busy` also does);
//! - `steer`: the text joins the running turn and this run settles with it;
//! - `interrupt`: the running turn is stopped and this run runs next.
//!
//! `steer` and `interrupt` act only on a running turn that the same caller
//! started (the same non-empty owner scope) and only when nothing else the run
//! would carry is lost. Anything else stays queued. A steer is additionally
//! bound to the exact turn generation the policy observed: when that turn
//! rotated before the handoff, the caller hears `409 busy_turn_rotated`
//! instead of the text joining a replacement turn it does not own, and a
//! steer or interrupt whose run is withdrawn before its side effect begins
//! answers `409 run_cancelled` - a cancellation that wins the race never
//! leaves the side effects behind. Any value
//! outside the three accepted spellings is rejected with `400 invalid_if_busy`
//! before a run is admitted, so an unknown policy can never silently fall back
//! to a weaker one.
//!
//! Admission is capped: the gateway tracks at most 64 pending (`queued` or
//! `running`) runs, at most 16 per session, and a request over either cap is
//! answered with `429 too_many_runs` before any task is spawned or any
//! session is created. Settled records are trimmed first and pending records
//! are never evicted.
//!
//! `POST /v1/runs/{run_id}/cancel` withdraws a still-queued run and answers
//! `409 run_not_cancellable` for anything else. A run bound to an owner scope
//! is withdrawn only by a caller presenting the same scope; anything else is
//! answered with `403 run_owner_mismatch`. A present-but-invalid
//! `x-hermes-session-id` header is rejected with `400 invalid_session_id`
//! instead of silently aiming the run at another session.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path as AxumPath, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use hermes_agent::turn_retry_receipt::{
    ClassifiedTurnOutcome, TurnOutcomeFacts, classify_turn_outcome, is_hermes_notice_reply,
    prepare_turn_result,
};
use hermes_core::{HermesError, SecretScope, SessionId};
use hermes_security::Redactor;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use uuid::Uuid;

use crate::server::{
    InterruptClaim, RuntimeState, SteerHandoff, TurnApprovalContext, TurnControls, TurnOutput,
    ensure_session_for_agent, error_response, has_json_content_type, hermes_error,
    http_turn_approval_context, queue_ws_steering_for_generation, request_origin_allowed,
    run_blocking_storage, run_controlled_turn_prebooked_with_broker_and_context,
    sanitize_hermes_error_message, shutdown_requested, valid_session_id,
};
use crate::settled_outcome_and_cooldown_parity::{EndReason, StopOrigin, terminal_state};

/// Maximum JSON request body accepted by `POST /v1/runs`.
const RUNS_BODY_LIMIT_BYTES: usize = 256 * 1024;
/// Maximum accepted length of a run's input text.
const MAX_RUN_INPUT_BYTES: usize = 128 * 1024;
/// Maximum output retained with one settled run.
const MAX_STORED_OUTPUT_BYTES: usize = 64 * 1024;
/// Maximum failure text retained with one settled run.
const MAX_STORED_ERROR_BYTES: usize = 64 * 1024;
/// Maximum accepted length of a run or session identifier.
const MAX_RUN_ID_BYTES: usize = 128;
/// Maximum accepted length of an opaque run owner scope.
const MAX_OWNER_SCOPE_BYTES: usize = 256;
/// Maximum run records retained in memory.
const MAX_TRACKED_RUNS: usize = 256;
/// Maximum pending (queued or running) runs tracked across the gateway.
const MAX_PENDING_RUNS: usize = 64;
/// Maximum pending (queued or running) runs tracked for one session.
const MAX_PENDING_RUNS_PER_SESSION: usize = 16;
/// Maximum sessions the run surface may auto-create over its lifetime.
const MAX_TOTAL_AUTO_SESSIONS: usize = 10_000;
/// Longest a queued run waits for the session to become idle before it fails.
const RUN_START_TIMEOUT: Duration = Duration::from_secs(600);
/// Longest an executing run may hold its turn permit and session turn.
const RUN_EXECUTION_TIMEOUT: Duration = Duration::from_mins(30);
/// [`RUN_EXECUTION_TIMEOUT`] in milliseconds for atomic storage.
const RUN_EXECUTION_TIMEOUT_MILLIS: u64 = RUN_EXECUTION_TIMEOUT.as_secs() * 1_000;
/// Fallback delay while a queued run waits for a turn or queue notification.
const RUN_IDLE_POLL: Duration = Duration::from_millis(25);

/// What the `model` field of one OpenAI-compatible request selects.
///
/// The precedence follows the upstream request override gate. The advertised
/// agent model is a virtual name that means "the gateway default", so asking
/// for it is not a selection. A bare model is honored only under the opt-in
/// `direct_model_requests` flag, because generic OpenAI clients routinely
/// hardcode model names and existing deployments rely on those falling back to
/// the gateway model. A value that is not honored is never reported back as if
/// it had run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RequestModelSelection {
    /// The request selected no model (none was sent, or it named the advertised
    /// agent model); the advertised model serves the turn.
    Default,
    /// A bare model ignored because `direct_model_requests` is off; the
    /// advertised model serves the turn.
    Ignored(String),
    /// A model the turn runs on, selected by the request.
    Honored(String),
}

impl RequestModelSelection {
    /// The model the response reports before the turn has served anything.
    #[must_use]
    pub(crate) fn label<'a>(&'a self, advertised: &'a str) -> &'a str {
        match self {
            Self::Default | Self::Ignored(_) => advertised,
            Self::Honored(model) => model,
        }
    }

    /// The model the turn runs under when it differs from the advertised one.
    #[must_use]
    pub(crate) fn turn_model(&self, advertised: &str) -> Option<String> {
        match self {
            Self::Honored(model) if model != advertised => Some(model.clone()),
            _ => None,
        }
    }

    /// The model the request selected and that the turn runs on, when it did.
    ///
    /// `model_not_found` is decided for this value only: a request whose model
    /// was ignored or virtual keeps the generic agent failure when the model
    /// that ran in its place fails, so the client is never blamed for a model
    /// it did not get.
    #[must_use]
    pub(crate) fn honored(&self) -> Option<&str> {
        match self {
            Self::Default | Self::Ignored(_) => None,
            Self::Honored(model) => Some(model),
        }
    }
}

/// Resolve the `model` field of one OpenAI-compatible request.
///
/// `advertised` is the agent model `GET /v1/models` names, and
/// `direct_model_requests` is the opt-in that honors a bare model.
#[must_use]
pub(crate) fn select_request_model(
    requested: Option<&str>,
    advertised: &str,
    direct_model_requests: bool,
) -> RequestModelSelection {
    let Some(requested) = requested.map(str::trim).filter(|model| !model.is_empty()) else {
        return RequestModelSelection::Default;
    };
    if requested == advertised {
        return RequestModelSelection::Default;
    }
    if direct_model_requests {
        RequestModelSelection::Honored(requested.to_owned())
    } else {
        RequestModelSelection::Ignored(requested.to_owned())
    }
}

/// The model selection of one OpenAI-compatible request, resolved once.
///
/// Every door (streaming or not, chat or responses) derives its response label
/// and its `model_not_found` decision from this one value, so a request is
/// answered consistently and never re-planned from a later configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResponseModelPlan {
    /// The agent model the gateway advertises.
    advertised: String,
    /// What the request selected.
    selection: RequestModelSelection,
}

impl ResponseModelPlan {
    /// Resolve the plan for a request that sent `requested`.
    #[must_use]
    pub(crate) fn resolve(
        requested: Option<&str>,
        advertised: &str,
        direct_model_requests: bool,
    ) -> Self {
        Self {
            advertised: advertised.to_owned(),
            selection: select_request_model(requested, advertised, direct_model_requests),
        }
    }

    /// The model the response reports: the honored selection, else the
    /// advertised agent model, never an ignored value.
    #[must_use]
    pub(crate) fn label(&self) -> &str {
        self.selection.label(&self.advertised)
    }

    /// The model the turn runs under when it differs from the advertised one.
    #[must_use]
    pub(crate) fn turn_model(&self) -> Option<String> {
        self.selection.turn_model(&self.advertised)
    }

    /// The model whose terminal rejection the provider returned, when recorded.
    ///
    /// `rejected` names every model the provider refused while the turn ran, in
    /// refusal order. A fallback chain returns its last route's error, so the
    /// last refused model owns that error. An explicitly selected model is the
    /// fallback only when no refusal was recorded. A request whose model was
    /// ignored or virtual selected nothing and keeps the generic agent failure.
    pub(crate) fn rejected_model<'a>(
        &'a self,
        error: &HermesError,
        rejected: &'a [String],
    ) -> Option<&'a str> {
        let refused = hermes_providers::ProviderFailureClass::from_agent_error(error)
            == Some(hermes_providers::ProviderFailureClass::ModelNotFound);
        let honored = self.selection.honored()?;
        if !refused {
            return None;
        }
        rejected.last().map(String::as_str).or(Some(honored))
    }

    /// The model the response reports once the turn ran: the model the
    /// provider named as having served it, else the planned label.
    ///
    /// A fallback route answers on another model than the one the turn planned
    /// on. A provider that named no model gives the plan nothing to correct.
    #[must_use]
    pub(crate) fn served_model<'a>(&'a self, served: Option<&'a str>) -> &'a str {
        served
            .map(str::trim)
            .filter(|model| !model.is_empty())
            .unwrap_or_else(|| self.label())
    }
}

/// OpenAI's error object for a requested model the provider does not serve.
///
/// The selected model is client input, so it is redacted against every secret
/// scope the door redacts its other responses with.
#[must_use]
pub(crate) fn model_not_found_error(selection: &str, scopes: &[Option<&SecretScope>]) -> Value {
    let mut message = format!(
        "The model '{selection}' does not exist or is not available on this Hermes deployment."
    );
    for scope in scopes {
        message = Redactor::redact_text(&message, *scope);
    }
    json!({
        "message": message,
        "type": "invalid_request_error",
        "param": "model",
        "code": "model_not_found",
    })
}

/// The `404 model_not_found` response for a requested model the provider
/// does not serve.
pub(crate) fn model_not_found_response(
    selection: &str,
    scopes: &[Option<&SecretScope>],
) -> Response {
    (
        StatusCode::NOT_FOUND,
        Json(json!({ "error": model_not_found_error(selection, scopes) })),
    )
        .into_response()
}

/// Build the authenticated `/v1/runs` routes.
///
/// Authentication is enforced by the gateway's outer guard. Origin and content
/// type are checked per handler because the queued-run withdraw is a POST with
/// no body and must not be held to a JSON content type.
pub(crate) fn routes(_state: Arc<RuntimeState>) -> Router<Arc<RuntimeState>> {
    Router::new()
        .route("/v1/runs", post(create_run))
        .route("/v1/runs/{run_id}/cancel", post(cancel_run))
        .layer(DefaultBodyLimit::max(RUNS_BODY_LIMIT_BYTES))
}

/// Per-request policy for a run that finds its session busy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IfBusy {
    /// Wait in the session's queue.
    Queue,
    /// Hand the text to the running turn and settle with it.
    Steer,
    /// Stop the running turn; this run runs next.
    Interrupt,
}

impl IfBusy {
    /// Accepted wire spellings, in the order the error message lists them.
    pub(crate) const VALUES: [&'static str; 3] = ["queue", "steer", "interrupt"];

    /// Parse the optional `if_busy` request field.
    ///
    /// Absent and `null` mean "no policy". Every other value must match one of
    /// [`Self::VALUES`] exactly: no trimming, case folding, or coercion, so a
    /// misspelled policy fails closed instead of silently queueing.
    pub(crate) fn parse(value: Option<&Value>) -> Result<Option<Self>, IfBusyError> {
        match value {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(value)) => match value.as_str() {
                "queue" => Ok(Some(Self::Queue)),
                "steer" => Ok(Some(Self::Steer)),
                "interrupt" => Ok(Some(Self::Interrupt)),
                _ => Err(IfBusyError),
            },
            Some(_) => Err(IfBusyError),
        }
    }

    /// Return the exact wire spelling of this policy.
    #[cfg(test)]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Queue => "queue",
            Self::Steer => "steer",
            Self::Interrupt => "interrupt",
        }
    }
}

/// Marker for a rejected `if_busy` value; its message lists the accepted ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct IfBusyError;

impl IfBusyError {
    /// Return the client-facing message for a rejected value.
    pub(crate) fn message() -> String {
        format!("'if_busy' must be one of: {}", IfBusy::VALUES.join(", "))
    }
}

/// Where an admitted run actually went.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum RunDelivery {
    /// The session was idle; the run started.
    Started,
    /// The run waits in the session's queue.
    Queued,
    /// The text joined the running turn; this run settles with it.
    Steered,
    /// The running turn was stopped; this run runs next.
    Interrupted,
}

/// The running turn a new run contends with, as far as the policy may act on it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BusyTurn {
    /// Generation of the running turn, used to cancel exactly that turn.
    pub(crate) generation: u64,
    /// Run id of the running turn when the run surface started it.
    pub(crate) run_id: String,
    /// Opaque caller scope of the running turn.
    pub(crate) owner_scope: String,
    /// Whether the run surface admitted and started the running turn.
    pub(crate) api_owned: bool,
}

/// One run's inputs as the busy policy sees them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RunAttempt {
    /// Prompt text the run would carry.
    pub(crate) text: String,
    /// Opaque caller scope bound to this run.
    pub(crate) owner_scope: String,
    /// Whether the run carries nothing but text (no history or media) and the
    /// same turn inputs as the running turn.
    pub(crate) lossless: bool,
}

/// Decision for one `if_busy` request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BusyOutcome {
    /// What the 202 reports.
    pub(crate) delivery: RunDelivery,
    /// Text to hand the running turn when `delivery` is [`RunDelivery::Steered`].
    pub(crate) steer_text: Option<String>,
    /// Generation the interrupt must cancel when `delivery` is
    /// [`RunDelivery::Interrupted`].
    pub(crate) head_generation: Option<u64>,
    /// Run id of the turn being interrupted.
    pub(crate) head_run_id: Option<String>,
}

impl BusyOutcome {
    fn started() -> Self {
        Self {
            delivery: RunDelivery::Started,
            steer_text: None,
            head_generation: None,
            head_run_id: None,
        }
    }

    fn queued() -> Self {
        Self {
            delivery: RunDelivery::Queued,
            steer_text: None,
            head_generation: None,
            head_run_id: None,
        }
    }
}

/// Decide what a request's `if_busy` policy does without side effects.
///
/// `running` is the turn currently holding the session, if any. A turn that
/// the run surface did not start, or whose caller scope differs, is never
/// steered or interrupted: the new run keeps its own place in the queue.
#[must_use]
pub(crate) fn decide_if_busy(
    policy: IfBusy,
    running: Option<&BusyTurn>,
    attempt: &RunAttempt,
) -> BusyOutcome {
    let Some(running) = running else {
        return BusyOutcome::started();
    };
    let same_owner = running.api_owned && scopes_match(&running.owner_scope, &attempt.owner_scope);
    match policy {
        IfBusy::Queue => BusyOutcome::queued(),
        IfBusy::Steer => {
            if !same_owner || !attempt.lossless || attempt.text.trim().is_empty() {
                return BusyOutcome::queued();
            }
            BusyOutcome {
                delivery: RunDelivery::Steered,
                steer_text: Some(attempt.text.clone()),
                head_generation: Some(running.generation),
                head_run_id: Some(running.run_id.clone()),
            }
        }
        IfBusy::Interrupt => {
            if !same_owner {
                return BusyOutcome::queued();
            }
            BusyOutcome {
                delivery: RunDelivery::Interrupted,
                steer_text: None,
                head_generation: Some(running.generation),
                head_run_id: Some(running.run_id.clone()),
            }
        }
    }
}

/// Compare two opaque owner scopes without an early exit.
///
/// An empty scope never matches: a caller that sent none may not steer or
/// interrupt somebody else's turn.
fn scopes_match(left: &str, right: &str) -> bool {
    let (left, right) = (left.as_bytes(), right.as_bytes());
    let length_difference = left.len() ^ right.len();
    (0..MAX_OWNER_SCOPE_BYTES).fold(length_difference, |difference, index| {
        let left_byte = left.get(index).copied().unwrap_or_default();
        let right_byte = right.get(index).copied().unwrap_or_default();
        difference | usize::from(left_byte ^ right_byte)
    }) | usize::from(left.is_empty())
        | usize::from(right.is_empty())
        | usize::from(left.len() > MAX_OWNER_SCOPE_BYTES)
        | usize::from(right.len() > MAX_OWNER_SCOPE_BYTES)
        == 0
}

/// Lifecycle state of one admitted run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum RunState {
    /// Admitted and waiting for the session.
    Queued,
    /// Holding the session's turn.
    Running,
    /// Returned an answer.
    Completed,
    /// Withdrawn or interrupted before it answered.
    Cancelled,
    /// Failed before answering.
    Failed,
}

impl RunState {
    /// Whether a run in this state is still waiting for or holding the turn.
    const fn is_pending(self) -> bool {
        matches!(self, RunState::Queued | RunState::Running)
    }

    /// Whether a run in this state can no longer change; only settled runs
    /// may be evicted from the registry.
    const fn is_terminal(self) -> bool {
        matches!(
            self,
            RunState::Completed | RunState::Cancelled | RunState::Failed
        )
    }
}

/// Why `RunRegistry::register` refused to admit a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RunAdmissionError {
    /// The gateway already tracks its maximum number of pending runs.
    TooManyPendingRuns,
    /// The target session already holds its maximum number of pending runs.
    TooManyPendingRunsForSession,
}

impl RunAdmissionError {
    /// HTTP status every admission refusal maps to.
    pub(crate) const fn status() -> StatusCode {
        StatusCode::TOO_MANY_REQUESTS
    }

    /// Machine-readable error code for an admission refusal.
    pub(crate) const fn code() -> &'static str {
        "too_many_runs"
    }

    /// Client-facing admission refusal message.
    pub(crate) fn message(self) -> String {
        match self {
            Self::TooManyPendingRuns => {
                format!("the gateway already tracks {MAX_PENDING_RUNS} pending runs")
            }
            Self::TooManyPendingRunsForSession => {
                format!("the session already holds {MAX_PENDING_RUNS_PER_SESSION} pending runs")
            }
        }
    }
}

/// Why `RunRegistry::withdraw` was refused before it touched the run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WithdrawRefusal {
    /// The run exists but belongs to a different owner scope.
    OwnerMismatch,
}

/// Projection of one admitted run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct RunRecord {
    /// Opaque run identifier.
    pub(crate) run_id: String,
    /// Session the run targets.
    pub(crate) session_id: String,
    /// Current lifecycle state.
    pub(crate) status: RunState,
    /// Where the busy policy put the run, when the request sent one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) delivery: Option<RunDelivery>,
    /// Final answer text, once completed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) output: Option<String>,
    /// Sanitized failure text, once failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) error: Option<String>,
    /// Canonical turn outcome, stamped when the run settles.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) turn_outcome: Option<ClassifiedTurnOutcome>,
    /// Bounded terminal end reason, stamped when the run settles.
    ///
    /// It comes from the one terminal-state owner, so a run's outcome and the
    /// reason it ended always agree and a detail never carries raw exception
    /// text onto the wire.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) end_reason: Option<EndReason>,
    /// Opaque caller scope; never serialized.
    #[serde(skip)]
    pub(crate) owner_scope: Option<String>,
}

/// The canonical outcome of a run withdrawn before it answered.
fn interrupted_run_outcome() -> ClassifiedTurnOutcome {
    classify_turn_outcome(&TurnOutcomeFacts {
        interrupted: true,
        completed: Some(false),
        ..TurnOutcomeFacts::default()
    })
}

/// Canonical terminal settlement of one run record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RunSettlement {
    outcome: ClassifiedTurnOutcome,
    end_reason: EndReason,
}

/// Settle the facts a run record carries through the shared terminal owner.
fn settle_run_facts(facts: &TurnOutcomeFacts<'_>) -> RunSettlement {
    RunSettlement {
        outcome: classify_turn_outcome(facts),
        end_reason: terminal_state(facts).end_reason,
    }
}

/// The `turn_exit_reason` a run that outlived its execution deadline reports.
const DEADLINE_RUN_EXIT_REASON: &str = "timed_out(run_deadline)";
/// The `turn_exit_reason` a run that never started in time reports.
const START_DEADLINE_RUN_EXIT_REASON: &str = "timed_out(run_start)";
/// The `turn_exit_reason` a run stopped by gateway shutdown reports.
const SHUTDOWN_RUN_EXIT_REASON: &str = "interrupted_by_system(gateway)";
/// The `turn_exit_reason` a run the caller withdrew reports.
const USER_CANCEL_RUN_EXIT_REASON: &str = "user_cancelled";

/// The `turn_exit_reason` a stopped run reports, named by its own claim.
///
/// The claim latches who asked for the stop, so a system producer (a shutdown,
/// a deadline teardown) stamps [`EndReason::SystemAborted`] instead of
/// collapsing every stop into a user cancellation.
fn stopped_run_exit_reason(claim: Option<&InterruptClaim>) -> &'static str {
    match claim.and_then(InterruptClaim::stop_origin) {
        Some(StopOrigin::SystemAborted) => SHUTDOWN_RUN_EXIT_REASON,
        Some(StopOrigin::UserCancelled) | None => USER_CANCEL_RUN_EXIT_REASON,
    }
}

/// Settle a run withdrawn before it answered.
///
/// The caller that withdrew it is the one that stopped it, so the withdrawal
/// reports a user cancellation exactly like a finished stop does.
fn mark_withdrawn(record: &mut RunRecord) {
    record.status = RunState::Cancelled;
    record.turn_outcome = Some(interrupted_run_outcome());
    record.end_reason = Some(EndReason::UserCancelled);
}

/// The run currently holding a session's turn, with the generation of the
/// turn it obtained.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ActiveRun {
    run_id: String,
    generation: Option<u64>,
}

#[derive(Debug, Default)]
struct RunRegistryInner {
    records: HashMap<String, RunRecord>,
    order: VecDeque<String>,
    /// Session -> the run currently holding that session's turn.
    active: HashMap<String, ActiveRun>,
    /// Deterministic per-session start order, with interrupts at the front.
    queues: HashMap<String, VecDeque<String>>,
    /// Runs whose steer or interrupt side effects are executing right now.
    direct_dispatches: HashSet<String>,
    /// Per-run withdrawal flag observed by a queued run before it starts.
    cancels: HashMap<String, Arc<AtomicBool>>,
}

/// Bounded in-memory run records shared by the HTTP surface and its tasks.
#[derive(Debug)]
pub(crate) struct RunRegistry {
    inner: Mutex<RunRegistryInner>,
    turn_ready: tokio::sync::Notify,
    /// Sessions auto-created through this registry over its lifetime.
    auto_sessions: AtomicUsize,
    /// Lifetime quota for [`Self::auto_sessions`].
    max_auto_sessions: AtomicUsize,
    /// Post-admission execution deadline in milliseconds.
    execution_timeout_millis: AtomicU64,
}

impl Default for RunRegistry {
    fn default() -> Self {
        Self {
            inner: Mutex::new(RunRegistryInner::default()),
            turn_ready: tokio::sync::Notify::new(),
            auto_sessions: AtomicUsize::new(0),
            max_auto_sessions: AtomicUsize::new(MAX_TOTAL_AUTO_SESSIONS),
            execution_timeout_millis: AtomicU64::new(RUN_EXECUTION_TIMEOUT_MILLIS),
        }
    }
}

impl RunRegistry {
    /// Reserve one lifetime slot for a session the run surface would create.
    ///
    /// The compare-and-set makes the quota check and the increment one
    /// operation, so concurrent requests cannot overshoot the cap.
    fn try_reserve_auto_session(&self) -> bool {
        let limit = self.max_auto_sessions.load(Ordering::Acquire);
        self.auto_sessions
            .try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                (count < limit).then_some(count.saturating_add(1))
            })
            .is_ok()
    }

    /// Return one reservation that did not create a durable session.
    fn release_auto_session(&self) {
        let _ = self
            .auto_sessions
            .try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                count.checked_sub(1)
            });
    }

    /// The deadline an admitted run may spend executing its turn.
    fn execution_timeout(&self) -> Duration {
        Duration::from_millis(self.execution_timeout_millis.load(Ordering::Acquire))
    }

    /// Number of lifetime auto-session reservations currently held.
    #[cfg(test)]
    pub(crate) fn auto_session_count(&self) -> usize {
        self.auto_sessions.load(Ordering::Acquire)
    }

    /// Override the lifetime auto-session quota for a test.
    #[cfg(test)]
    pub(crate) fn set_auto_session_limit(&self, limit: usize) {
        self.max_auto_sessions.store(limit, Ordering::Release);
    }

    /// Override the post-admission execution deadline for a test.
    #[cfg(test)]
    pub(crate) fn set_execution_timeout(&self, timeout: Duration) {
        let millis = u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX);
        self.execution_timeout_millis
            .store(millis, Ordering::Release);
    }

    /// Admit a run record and return its withdrawal flag.
    ///
    /// Admission fails closed when the gateway or the target session already
    /// holds its maximum number of pending runs, before the caller spawns
    /// anything for the run.
    pub(crate) fn register(&self, record: RunRecord) -> Result<Arc<AtomicBool>, RunAdmissionError> {
        let cancel = Arc::new(AtomicBool::new(false));
        let run_id = record.run_id.clone();
        let session_id = record.session_id.clone();
        let pending = record.status.is_pending();
        let interrupted = pending && record.delivery == Some(RunDelivery::Interrupted);
        let mut inner = match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if inner
            .records
            .values()
            .filter(|tracked| tracked.status.is_pending())
            .count()
            >= MAX_PENDING_RUNS
        {
            return Err(RunAdmissionError::TooManyPendingRuns);
        }
        if inner
            .records
            .values()
            .filter(|tracked| {
                tracked.status.is_pending() && tracked.session_id == record.session_id
            })
            .count()
            >= MAX_PENDING_RUNS_PER_SESSION
        {
            return Err(RunAdmissionError::TooManyPendingRunsForSession);
        }
        inner.order.push_back(run_id.clone());
        inner.records.insert(run_id.clone(), record);
        inner.cancels.insert(run_id.clone(), Arc::clone(&cancel));
        if pending {
            let queue = inner.queues.entry(session_id).or_default();
            if interrupted {
                queue.push_front(run_id.clone());
            } else {
                queue.push_back(run_id.clone());
            }
        }
        while inner.order.len() > MAX_TRACKED_RUNS {
            // Pending records are never evicted, so trimming looks past them
            // for the oldest settled record instead of stopping at the front.
            let Some(index) = inner.order.iter().position(|tracked| {
                inner
                    .records
                    .get(tracked)
                    .is_some_and(|settled| settled.status.is_terminal())
            }) else {
                break;
            };
            let Some(evicted) = inner.order.remove(index) else {
                break;
            };
            if let Some(record) = inner.records.remove(&evicted) {
                inner.cancels.remove(&evicted);
                inner.direct_dispatches.remove(&evicted);
                Self::remove_queued(&mut inner, &record.session_id, &evicted);
            }
        }
        drop(inner);
        if pending {
            self.turn_ready.notify_waiters();
        }
        Ok(cancel)
    }

    /// Record the decision the 202 reported and prioritize a new interrupt.
    pub(crate) fn set_delivery(&self, run_id: &str, delivery: Option<RunDelivery>) {
        let mut inner = self.lock();
        let session_id = inner.records.get_mut(run_id).and_then(|record| {
            record.delivery = delivery;
            (record.status.is_pending() && delivery == Some(RunDelivery::Interrupted))
                .then(|| record.session_id.clone())
        });
        let Some(session_id) = session_id else {
            return;
        };
        Self::remove_queued(&mut inner, &session_id, run_id);
        inner
            .queues
            .entry(session_id)
            .or_default()
            .push_front(run_id.to_owned());
        drop(inner);
        self.turn_ready.notify_waiters();
    }

    /// Mark the run as executing and bind it to its session's turn.
    ///
    /// The transition is a compare-and-set from `Queued`: a withdraw that
    /// reached the record first leaves it `Cancelled`, so this returns `false`
    /// and the run must not execute. A settled run is equally refused. An
    /// already-running run may only rebind its recorded turn generation.
    /// Every path checks the withdrawal flag, including generation rebinds.
    ///
    /// `generation` is the turn the run obtained, recorded with the binding
    /// so `active_turn` can refuse to splice a stale run's owner
    /// scope onto a newer turn.
    pub(crate) fn mark_running(&self, run_id: &str, generation: u64) -> bool {
        let mut inner = self.lock();
        let Some(record) = inner.records.get(run_id) else {
            return false;
        };
        let (session_id, status) = (record.session_id.clone(), record.status);
        let cancelled = inner
            .cancels
            .get(run_id)
            .is_some_and(|cancel| cancel.load(Ordering::Acquire));
        if cancelled {
            if status.is_pending()
                && let Some(record) = inner.records.get_mut(run_id)
            {
                mark_withdrawn(record);
            }
            inner.direct_dispatches.remove(run_id);
            Self::clear_active(&mut inner, &session_id, run_id);
            Self::remove_queued(&mut inner, &session_id, run_id);
            drop(inner);
            self.turn_ready.notify_waiters();
            return false;
        }
        if !matches!(status, RunState::Queued | RunState::Running) {
            return false;
        }
        if let Some(record) = inner.records.get_mut(run_id) {
            record.status = RunState::Running;
        }
        inner.direct_dispatches.remove(run_id);
        inner.active.insert(
            session_id.clone(),
            ActiveRun {
                run_id: run_id.to_owned(),
                generation: Some(generation),
            },
        );
        Self::remove_queued(&mut inner, &session_id, run_id);
        drop(inner);
        self.turn_ready.notify_waiters();
        true
    }

    /// Claim a run for the direct dispatch of its busy-policy side effects.
    ///
    /// The separate claim prevents withdrawal only while a steer or interrupt
    /// side effect executes. The record stays `Queued` until it actually
    /// acquires a turn, so a fallback or interrupted run remains cancellable.
    pub(crate) fn begin_direct_dispatch(&self, run_id: &str) -> bool {
        let mut inner = self.lock();
        let Some(record) = inner.records.get(run_id) else {
            return false;
        };
        if record.status != RunState::Queued || inner.direct_dispatches.contains(run_id) {
            return false;
        }
        let session_id = record.session_id.clone();
        let cancelled = inner
            .cancels
            .get(run_id)
            .is_some_and(|cancel| cancel.load(Ordering::Acquire));
        if cancelled {
            if let Some(record) = inner.records.get_mut(run_id) {
                mark_withdrawn(record);
            }
            Self::remove_queued(&mut inner, &session_id, run_id);
            drop(inner);
            self.turn_ready.notify_waiters();
            return false;
        }
        inner.direct_dispatches.insert(run_id.to_owned())
    }

    /// Release a direct-dispatch claim before its run joins the start queue.
    fn end_direct_dispatch(&self, run_id: &str) {
        self.lock().direct_dispatches.remove(run_id);
    }

    /// Close a run with its final state and the reason its turn ended.
    ///
    /// `turn_exit_reason` is the producer's `code` or `code(detail)` string. It
    /// is threaded into the shared terminal-state owner, so a deadline-killed
    /// run stamps [`EndReason::TimedOut`] and a system stop stamps
    /// [`EndReason::SystemAborted`] instead of collapsing into a plain failure
    /// or a user cancellation.
    ///
    /// A withdrawn run keeps its terminal `Cancelled` state: a completion or
    /// failure arriving after the withdrawal can never rewrite it.
    pub(crate) fn finish(
        &self,
        run_id: &str,
        status: RunState,
        output: Option<String>,
        error: Option<String>,
        turn_exit_reason: Option<&str>,
    ) {
        let output = output.map(|text| cap_stored_text(text, MAX_STORED_OUTPUT_BYTES));
        let error = error.map(|text| cap_stored_text(text, MAX_STORED_ERROR_BYTES));
        // The registry records the run's terminal projection through the one
        // turn-outcome and terminal-state owners, so a settled run never
        // reports a status, an outcome, and an end reason that disagree.
        let settlement = status.is_terminal().then(|| {
            settle_run_facts(&TurnOutcomeFacts {
                final_response: output.as_deref(),
                interrupted: status == RunState::Cancelled,
                failed: status == RunState::Failed,
                completed: Some(status == RunState::Completed),
                error: error.as_deref(),
                turn_exit_reason,
                // A Hermes stop notice is never the run's kept model text, so
                // the settled facts say so even when the producer did not.
                answer_kept: is_hermes_notice_reply(
                    output.as_deref(),
                    output.as_deref(),
                    turn_exit_reason,
                )
                .then_some(false),
                ..TurnOutcomeFacts::default()
            })
        });
        let mut inner = self.lock();
        let Some(session_id) = inner
            .records
            .get(run_id)
            .map(|record| record.session_id.clone())
        else {
            return;
        };
        if let Some(record) = inner.records.get_mut(run_id)
            && record.status != RunState::Cancelled
        {
            record.status = status;
            record.output = output;
            record.error = error;
            record.turn_outcome = settlement.map(|settled| settled.outcome);
            record.end_reason = settlement.map(|settled| settled.end_reason);
        }
        inner.direct_dispatches.remove(run_id);
        Self::clear_active(&mut inner, &session_id, run_id);
        Self::remove_queued(&mut inner, &session_id, run_id);
        drop(inner);
        self.turn_ready.notify_waiters();
    }

    /// Withdraw a still-queued run, returning its cancelled projection.
    ///
    /// Returns `Ok(None)` while direct-dispatch side effects are executing,
    /// when the run is running, already settled, or unknown. Scopeless runs
    /// accept only a scopeless caller; scoped runs require an exact match.
    pub(crate) fn withdraw(
        &self,
        run_id: &str,
        caller_scope: &str,
    ) -> Result<Option<RunRecord>, WithdrawRefusal> {
        let mut inner = self.lock();
        let Some(record) = inner.records.get(run_id) else {
            return Ok(None);
        };
        let owner_scope = record.owner_scope.as_deref().unwrap_or_default();
        if (owner_scope.is_empty() && !caller_scope.is_empty())
            || (!owner_scope.is_empty() && !scopes_match(owner_scope, caller_scope))
        {
            return Err(WithdrawRefusal::OwnerMismatch);
        }
        if record.status != RunState::Queued || inner.direct_dispatches.contains(run_id) {
            return Ok(None);
        }
        let session_id = record.session_id.clone();
        if let Some(cancel) = inner.cancels.get(run_id) {
            cancel.store(true, Ordering::Release);
        }
        let Some(record) = inner.records.get_mut(run_id) else {
            return Ok(None);
        };
        mark_withdrawn(record);
        let withdrawn = record.clone();
        Self::remove_queued(&mut inner, &session_id, run_id);
        drop(inner);
        self.turn_ready.notify_waiters();
        Ok(Some(withdrawn))
    }

    /// Return the run currently holding `session_id`, if the run surface
    /// owns it.
    ///
    /// The API-owned `BusyTurn` is returned only when the active run obtained
    /// exactly `generation`: a stale registry entry - a previous run still
    /// finishing while the turn controls already moved on - matches no
    /// generation and returns `None`, so its owner scope can never splice
    /// onto a turn it is not running.
    #[cfg(test)]
    pub(crate) fn active_turn(&self, session_id: &SessionId, generation: u64) -> Option<BusyTurn> {
        let inner = self.lock();
        active_turn_from_inner(&inner, session_id, generation)
    }

    /// Return whether another admitted run for this session is pending.
    pub(crate) fn has_pending_run(&self, session_id: &SessionId) -> bool {
        let inner = self.lock();
        has_pending_run_from_inner(&inner, session_id, None)
    }

    /// Whether this run is at the front of its session's deterministic queue.
    fn is_next_queued(&self, session_id: &SessionId, run_id: &str) -> bool {
        self.has_pending_run(session_id)
            && self
                .lock()
                .queues
                .get(session_id.as_str())
                .and_then(VecDeque::front)
                .is_some_and(|queued| queued == run_id)
    }

    fn clear_active(inner: &mut RunRegistryInner, session_id: &str, run_id: &str) {
        if inner
            .active
            .get(session_id)
            .is_some_and(|active| active.run_id == run_id)
        {
            inner.active.remove(session_id);
        }
    }

    fn remove_queued(inner: &mut RunRegistryInner, session_id: &str, run_id: &str) {
        let remove_queue = inner.queues.get_mut(session_id).is_some_and(|queue| {
            queue.retain(|queued| queued != run_id);
            queue.is_empty()
        });
        if remove_queue {
            inner.queues.remove(session_id);
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, RunRegistryInner> {
        match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

fn active_turn_from_inner(
    inner: &RunRegistryInner,
    session_id: &SessionId,
    generation: u64,
) -> Option<BusyTurn> {
    let active = inner.active.get(session_id.as_str())?;
    if active.generation != Some(generation) {
        return None;
    }
    let record = inner.records.get(&active.run_id)?;
    Some(BusyTurn {
        generation,
        run_id: record.run_id.clone(),
        owner_scope: record.owner_scope.clone().unwrap_or_default(),
        api_owned: true,
    })
}

fn has_pending_run_from_inner(
    inner: &RunRegistryInner,
    session_id: &SessionId,
    except: Option<&str>,
) -> bool {
    inner.records.values().any(|record| {
        record.session_id == session_id.as_str()
            && record.status.is_pending()
            && except != Some(record.run_id.as_str())
    })
}

fn cap_stored_text(mut text: String, max: usize) -> String {
    if text.len() > max {
        let mut boundary = max;
        while !text.is_char_boundary(boundary) {
            boundary -= 1;
        }
        text.truncate(boundary);
    }
    text
}

/// One run submission body.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RunRequest {
    /// Prompt text, or an object with a `text` string.
    #[serde(default)]
    input: Option<Value>,
    /// Alternative prompt field.
    #[serde(default)]
    prompt: Option<String>,
    /// Target session; the `x-hermes-session-id` header wins when both exist.
    #[serde(default)]
    session_id: Option<String>,
    /// Optional per-request busy policy.
    #[serde(default)]
    if_busy: Option<Value>,
    /// Opaque caller scope used to prove ownership of a running turn.
    #[serde(default)]
    run_owner_scope: Option<String>,
}

impl RunRequest {
    /// Extract and validate the prompt text.
    fn text(&self) -> Result<String, String> {
        let text = match (&self.input, &self.prompt) {
            (Some(Value::String(text)), _) => text.clone(),
            (Some(Value::Object(object)), _) => object
                .get("text")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .ok_or_else(|| "'input' object must carry a 'text' string".to_owned())?,
            (Some(_), _) => {
                return Err("'input' must be a string or an object with a 'text' string".to_owned());
            }
            (None, Some(prompt)) => prompt.clone(),
            (None, None) => return Err("'input' is required".to_owned()),
        };
        if text.trim().is_empty() {
            return Err("'input' must not be empty".to_owned());
        }
        if text.len() > MAX_RUN_INPUT_BYTES {
            return Err(format!(
                "'input' must be at most {MAX_RUN_INPUT_BYTES} bytes"
            ));
        }
        Ok(text)
    }

    /// Whether a live steer would carry every part of the submitted input.
    fn lossless(&self) -> bool {
        self.input.as_ref().is_none_or(|input| {
            input
                .as_object()
                .is_none_or(|object| object.len() == 1 && object.contains_key("text"))
        })
    }

    /// Extract and validate the optional owner scope.
    fn owner_scope(&self) -> Result<Option<String>, String> {
        match self.run_owner_scope.as_deref() {
            Some(scope) => validated_owner_scope(scope),
            None => Ok(None),
        }
    }
}

/// Validate one owner scope, mapping blank input to no scope.
fn validated_owner_scope(scope: &str) -> Result<Option<String>, String> {
    let scope = scope.trim();
    if scope.is_empty() {
        return Ok(None);
    }
    if scope.len() > MAX_OWNER_SCOPE_BYTES {
        return Err(format!(
            "'run_owner_scope' must be at most {MAX_OWNER_SCOPE_BYTES} bytes"
        ));
    }
    if scope.chars().any(char::is_control) {
        return Err("'run_owner_scope' must not contain control characters".to_owned());
    }
    Ok(Some(scope.to_owned()))
}

/// Holds one lifetime auto-session reservation until the outcome is known.
struct AutoSessionReservation {
    registry: Arc<RunRegistry>,
    active: bool,
}

impl AutoSessionReservation {
    fn acquire(registry: &Arc<RunRegistry>) -> Option<Self> {
        registry.try_reserve_auto_session().then(|| Self {
            registry: Arc::clone(registry),
            active: true,
        })
    }

    fn confirm(&mut self) {
        self.active = false;
    }
}

impl Drop for AutoSessionReservation {
    fn drop(&mut self) {
        if self.active {
            self.registry.release_auto_session();
        }
    }
}

/// Settles an admitted run if its HTTP future is dropped before delivery.
struct AdmittedRunGuard {
    state: Arc<RuntimeState>,
    run_id: String,
    armed: bool,
}

impl AdmittedRunGuard {
    fn new(state: &Arc<RuntimeState>, run_id: &str) -> Self {
        Self {
            state: Arc::clone(state),
            run_id: run_id.to_owned(),
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for AdmittedRunGuard {
    fn drop(&mut self) {
        if self.armed {
            // The caller's request was dropped, which is a user cancellation.
            self.state.runs.finish(
                &self.run_id,
                RunState::Cancelled,
                None,
                None,
                Some("user_cancelled"),
            );
        }
    }
}

async fn create_run(
    State(state): State<Arc<RuntimeState>>,
    headers: HeaderMap,
    payload: Bytes,
) -> Response {
    if let Err(refusal) = state.check_write_allowed() {
        return refusal.http_response();
    }
    if shutdown_requested(state.shutdown.as_ref()) {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "Gateway is shutting down");
    }
    if !state.config.enable_openai_api {
        return error_response(StatusCode::NOT_FOUND, "OpenAI API is disabled");
    }
    if !request_origin_allowed(&headers, &state) {
        return error_response(StatusCode::FORBIDDEN, "Forbidden origin");
    }
    if !has_json_content_type(&headers) {
        return error_response(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Content-Type must be application/json",
        );
    }
    let Ok(request) = serde_json::from_slice::<RunRequest>(&payload) else {
        return coded_error(StatusCode::BAD_REQUEST, "invalid_json", "invalid JSON body");
    };
    let Ok(policy) = IfBusy::parse(request.if_busy.as_ref()) else {
        return coded_error(
            StatusCode::BAD_REQUEST,
            "invalid_if_busy",
            &IfBusyError::message(),
        );
    };
    let (text, owner_scope) = match parse_run_body(&request) {
        Ok(parts) => parts,
        Err(response) => return response,
    };
    let selection = match run_session_selection(&headers, &request) {
        Ok(selection) => selection,
        Err(response) => return response,
    };
    let generated_session = selection.generated;
    let session_id = selection.id;
    // Admission is capped and reserved before anything heavy happens: an
    // over-cap request is answered with `429 too_many_runs` before it touches
    // session creation or blocking storage.
    let run_id = format!("run-{}", Uuid::new_v4().simple());
    let attempt = RunAttempt {
        text: text.clone(),
        owner_scope: owner_scope.clone().unwrap_or_default(),
        lossless: request.lossless(),
    };
    let record = RunRecord {
        run_id: run_id.clone(),
        session_id: session_id.to_string(),
        status: RunState::Queued,
        delivery: None,
        output: None,
        error: None,
        turn_outcome: None,
        end_reason: None,
        owner_scope,
    };
    let cancel = match state.runs.register(record) {
        Ok(cancel) => cancel,
        Err(refusal) => {
            return coded_error(
                RunAdmissionError::status(),
                RunAdmissionError::code(),
                &refusal.message(),
            );
        }
    };
    let mut admission_guard = AdmittedRunGuard::new(&state, &run_id);
    let mut auto_session = if generated_session {
        if let Some(reservation) = AutoSessionReservation::acquire(&state.runs) {
            Some(reservation)
        } else {
            // Refuse before any session backend or storage is touched, and
            // settle the admitted run so its pending slot frees at once.
            refuse_unstarted_run(&state, &run_id, "auto-created session limit reached");
            admission_guard.disarm();
            return coded_error(
                StatusCode::TOO_MANY_REQUESTS,
                "too_many_sessions",
                "the gateway has reached its auto-created session limit",
            );
        }
    } else {
        None
    };
    // A pre-existing row means this request did not create the session, so
    // return the reservation instead of counting it against the lifetime quota.
    if generated_session && session_exists(&state, &session_id).await {
        auto_session = None;
    }
    let model = state.agent.current_model();
    if let Err(error) = ensure_session_for_agent(&state, &session_id, "openai", &model).await {
        // The reserved pending slot and unused session quota free at once:
        // the run never started.
        drop(auto_session);
        let message = sanitize_hermes_error_message(&error);
        refuse_unstarted_run(&state, &run_id, &message);
        admission_guard.disarm();
        return hermes_error(&error, state.secrets());
    }
    if let Some(reservation) = auto_session.as_mut() {
        reservation.confirm();
    }
    // Session creation can yield for an arbitrary backend. Observe busy turns
    // and other pending runs only after it succeeds, excluding this reservation.
    let running = observe_busy_turn(&state, &session_id, &run_id);
    let outcome = policy.map(|policy| decide_if_busy(policy, running.as_ref(), &attempt));
    state
        .runs
        .set_delivery(&run_id, outcome.as_ref().map(|outcome| outcome.delivery));
    let approval_context = http_turn_approval_context(&state, &headers, false);

    let delivered = deliver_admitted_run(
        &state,
        &run_id,
        &session_id,
        text,
        approval_context,
        cancel,
        outcome,
        running.is_some(),
    );
    admission_guard.disarm();
    match delivered {
        Ok(status) => accepted_run(&run_id, &session_id, status, policy.is_some()),
        Err(response) => response,
    }
}

/// Settle a run that was admitted but could never start.
///
/// A refusal before the turn exists owns no claim, so the run reports a plain
/// failure with the refusal's own text rather than inventing a stop reason.
fn refuse_unstarted_run(state: &RuntimeState, run_id: &str, error: &str) {
    state
        .runs
        .finish(run_id, RunState::Failed, None, Some(error.to_owned()), None);
}

/// Whether the session already has a durable row.
async fn session_exists(state: &RuntimeState, session_id: &SessionId) -> bool {
    let store = Arc::clone(&state.store);
    let id = session_id.clone();
    run_blocking_storage(&state.storage_permits, move || store.get_session(&id))
        .await
        .is_ok_and(|session| session.is_some())
}

/// Parse and validate the prompt text and owner scope of one run submission.
fn parse_run_body(request: &RunRequest) -> Result<(String, Option<String>), Response> {
    let text = match request.text() {
        Ok(text) => text,
        Err(message) => {
            return Err(coded_error(
                StatusCode::BAD_REQUEST,
                "invalid_input",
                &message,
            ));
        }
    };
    let owner_scope = match request.owner_scope() {
        Ok(scope) => scope,
        Err(message) => {
            return Err(coded_error(
                StatusCode::BAD_REQUEST,
                "invalid_owner_scope",
                &message,
            ));
        }
    };
    Ok((text, owner_scope))
}

/// Observe what an admitted run contends with after session creation.
///
/// The registry lock makes the active-turn projection and pending-run check
/// one coherent registry snapshot. The admitted run excludes itself from the
/// pending check, while every older reservation still makes the session busy.
fn observe_busy_turn(
    state: &RuntimeState,
    session_id: &SessionId,
    admitted_run_id: &str,
) -> Option<BusyTurn> {
    let inner = state.runs.lock();
    match state.controls.running_generation(session_id) {
        Some(generation) => Some(
            active_turn_from_inner(&inner, session_id, generation).unwrap_or(BusyTurn {
                generation,
                run_id: String::new(),
                owner_scope: String::new(),
                api_owned: false,
            }),
        ),
        None if has_pending_run_from_inner(&inner, session_id, Some(admitted_run_id)) => {
            Some(BusyTurn {
                generation: 0,
                run_id: String::new(),
                owner_scope: String::new(),
                api_owned: false,
            })
        }
        None => None,
    }
}

/// Deliver the admitted run as its busy-policy outcome says.
///
/// `Ok` returns the status the 202 reports. `Err` answers the request
/// instead: a decided steer whose observed turn rotated before the handoff
/// reports `409 busy_turn_rotated` rather than joining a replacement turn the
/// caller may not own.
fn deliver_admitted_run(
    state: &Arc<RuntimeState>,
    run_id: &str,
    session_id: &SessionId,
    text: String,
    approval_context: TurnApprovalContext,
    cancel: Arc<AtomicBool>,
    outcome: Option<BusyOutcome>,
    session_busy: bool,
) -> Result<&'static str, Response> {
    match outcome {
        None => {
            let status = if session_busy { "queued" } else { "started" };
            spawn_run(state, run_id, session_id, text, approval_context, cancel);
            Ok(status)
        }
        Some(outcome) => match outcome.delivery {
            RunDelivery::Started => {
                state.runs.set_delivery(run_id, Some(RunDelivery::Started));
                spawn_run(state, run_id, session_id, text, approval_context, cancel);
                Ok("started")
            }
            RunDelivery::Queued => {
                state.runs.set_delivery(run_id, Some(RunDelivery::Queued));
                spawn_run(state, run_id, session_id, text, approval_context, cancel);
                Ok("queued")
            }
            RunDelivery::Steered => {
                state.runs.set_delivery(run_id, Some(RunDelivery::Steered));
                deliver_steered_run(
                    state,
                    run_id,
                    session_id,
                    text,
                    approval_context,
                    cancel,
                    outcome.head_generation.unwrap_or_default(),
                )
            }
            RunDelivery::Interrupted => {
                // The interrupt's side effect may begin only while the run is
                // still admitted: a withdrawal that won the race already
                // settled the run, and cancelling the busy turn would act
                // for a run that no longer exists.
                if !state.runs.begin_direct_dispatch(run_id) {
                    return Err(withdrawn_run_error("interrupt the busy turn"));
                }
                let cancelled = outcome.head_generation.is_some_and(|generation| {
                    state.controls.interrupt_generation(
                        session_id,
                        generation,
                        StopOrigin::UserCancelled,
                    )
                });
                if cancelled {
                    state
                        .runs
                        .set_delivery(run_id, Some(RunDelivery::Interrupted));
                    spawn_run(state, run_id, session_id, text, approval_context, cancel);
                    Ok("interrupted")
                } else {
                    // The head settled meanwhile: this run is next anyway.
                    state.runs.set_delivery(run_id, Some(RunDelivery::Queued));
                    spawn_run(state, run_id, session_id, text, approval_context, cancel);
                    Ok("queued")
                }
            }
        },
    }
}

/// Hand a decided steer to the exact turn the policy observed.
///
/// The handoff is bound to `expected_generation`: generations start at one,
/// so a missing observation never matches and the steer fails closed. When
/// the observed turn rotated before the handoff, the run is settled as
/// failed and `Err` carries the `409 busy_turn_rotated` response. The steer
/// begins only while the run is still admitted: a withdrawal that won the
/// race answers `409 run_cancelled` instead, without joining any turn.
fn deliver_steered_run(
    state: &Arc<RuntimeState>,
    run_id: &str,
    session_id: &SessionId,
    text: String,
    approval_context: TurnApprovalContext,
    cancel: Arc<AtomicBool>,
    expected_generation: u64,
) -> Result<&'static str, Response> {
    if !state.runs.begin_direct_dispatch(run_id) {
        return Err(withdrawn_run_error("join the busy turn"));
    }
    match queue_ws_steering_for_generation(state, session_id, &text, expected_generation) {
        Ok(SteerHandoff::Delivered) => {
            // The run settles with the turn it joined.
            state
                .runs
                .finish(run_id, RunState::Completed, None, None, None);
            Ok("steered")
        }
        Ok(SteerHandoff::Rotated) => {
            // The observed turn rotated in the gap: the text never joins a
            // replacement turn the caller may not own.
            state.runs.finish(
                run_id,
                RunState::Failed,
                None,
                Some("the busy turn rotated before the steer".to_owned()),
                None,
            );
            Err(coded_error(
                StatusCode::CONFLICT,
                "busy_turn_rotated",
                "the busy turn changed before the steer could join it",
            ))
        }
        Ok(SteerHandoff::NotRunning) | Err(_) => {
            // The handoff was refused or raced: keep the run in the queue so
            // the answer reflects where it actually is.
            state.runs.set_delivery(run_id, Some(RunDelivery::Queued));
            spawn_run(state, run_id, session_id, text, approval_context, cancel);
            Ok("queued")
        }
    }
}

fn spawn_run(
    state: &Arc<RuntimeState>,
    run_id: &str,
    session_id: &SessionId,
    prompt: String,
    approval_context: TurnApprovalContext,
    cancel: Arc<AtomicBool>,
) {
    state.runs.end_direct_dispatch(run_id);
    let state = Arc::clone(state);
    let run_id = run_id.to_owned();
    let session_id = session_id.clone();
    tokio::spawn(async move {
        execute_run(state, run_id, session_id, prompt, approval_context, cancel).await;
    });
}

/// Settles an executing run if its task is cancelled or unwinds unexpectedly.
struct ExecuteRunGuard {
    state: Arc<RuntimeState>,
    run_id: String,
    armed: bool,
}

impl ExecuteRunGuard {
    fn new(state: &Arc<RuntimeState>, run_id: &str) -> Self {
        Self {
            state: Arc::clone(state),
            run_id: run_id.to_owned(),
            armed: true,
        }
    }

    fn finish(
        &mut self,
        status: RunState,
        output: Option<String>,
        error: Option<String>,
        turn_exit_reason: Option<&str>,
    ) {
        self.state
            .runs
            .finish(&self.run_id, status, output, error, turn_exit_reason);
        self.armed = false;
    }
}

impl Drop for ExecuteRunGuard {
    fn drop(&mut self) {
        if self.armed {
            self.state.runs.finish(
                &self.run_id,
                RunState::Failed,
                None,
                Some("run execution ended unexpectedly".to_owned()),
                None,
            );
        }
    }
}

async fn wait_for_run_turn(state: &RuntimeState) {
    tokio::select! {
        () = state.runs.turn_ready.notified() => {}
        () = tokio::time::sleep(RUN_IDLE_POLL) => {}
    }
}

/// Signal the exact turn of a run that outlived its execution deadline.
///
/// The claim is the one this run obtained, so the Stop reaches that turn and
/// never one that replaced it. A captured claim is authoritative; the
/// generation is the fallback for a run that could not capture one.
fn signal_deadline_killed_turn(
    controls: &TurnControls,
    session_id: &SessionId,
    generation: u64,
    claim: Option<&InterruptClaim>,
) {
    if let Some(claim) = claim {
        controls.interrupt_claim(session_id, claim, StopOrigin::SystemAborted);
    } else {
        controls.cancel_generation(session_id, generation);
    }
}

/// Why a queued run left its wait loop before it could start its turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RunStartExit {
    /// The caller withdrew the run while it waited.
    Withdrawn,
    /// The gateway began shutting down.
    Shutdown,
    /// The run outlived its start deadline.
    Deadline,
}

/// Report the first condition that ends a queued run before it obtains a turn.
///
/// Checking all three in order keeps the reported reason the one that actually
/// happened, even when a withdrawal and a shutdown race.
fn run_start_exit(
    state: &RuntimeState,
    cancel: &AtomicBool,
    deadline: tokio::time::Instant,
) -> Option<RunStartExit> {
    if cancel.load(Ordering::Acquire) {
        return Some(RunStartExit::Withdrawn);
    }
    if shutdown_requested(state.shutdown.as_ref()) {
        return Some(RunStartExit::Shutdown);
    }
    (tokio::time::Instant::now() >= deadline).then_some(RunStartExit::Deadline)
}

/// Settle an executing run from the turn result it produced.
///
/// The result names how the turn left the loop and the run's own claim names
/// who stopped it, so a deadline-killed run reports a timeout and a system stop
/// reports a system abort instead of a plain failure or a user cancellation.
fn settle_executed_run(
    guard: &mut ExecuteRunGuard,
    result: Option<hermes_core::HermesResult<TurnOutput>>,
    claim: Option<&InterruptClaim>,
) {
    match result {
        Some(Ok(output)) => {
            guard.finish(RunState::Completed, Some(output.content), None, None);
        }
        Some(Err(HermesError::Cancelled(_))) => {
            let turn_exit_reason = stopped_run_exit_reason(claim);
            guard.finish(RunState::Cancelled, None, None, Some(turn_exit_reason));
        }
        Some(Err(error)) => {
            let error = sanitize_hermes_error_message(&error);
            guard.finish(RunState::Failed, None, Some(error), None);
        }
        None => {
            guard.finish(
                RunState::Failed,
                None,
                Some("run exceeded its execution deadline".to_owned()),
                Some(DEADLINE_RUN_EXIT_REASON),
            );
        }
    }
}

async fn execute_run(
    state: Arc<RuntimeState>,
    run_id: String,
    session_id: SessionId,
    prompt: String,
    approval_context: TurnApprovalContext,
    cancel: Arc<AtomicBool>,
) {
    let mut execution_guard = ExecuteRunGuard::new(&state, &run_id);
    let deadline = tokio::time::Instant::now() + RUN_START_TIMEOUT;
    loop {
        if let Some(exit) = run_start_exit(&state, &cancel, deadline) {
            match exit {
                RunStartExit::Withdrawn => execution_guard.finish(
                    RunState::Cancelled,
                    None,
                    None,
                    Some(USER_CANCEL_RUN_EXIT_REASON),
                ),
                RunStartExit::Shutdown => execution_guard.finish(
                    RunState::Cancelled,
                    None,
                    Some("gateway is shutting down".to_owned()),
                    Some(SHUTDOWN_RUN_EXIT_REASON),
                ),
                RunStartExit::Deadline => execution_guard.finish(
                    RunState::Failed,
                    None,
                    Some("run did not start before its deadline".to_owned()),
                    Some(START_DEADLINE_RUN_EXIT_REASON),
                ),
            }
            return;
        }
        if state.controls.has_active_turn(&session_id)
            || !state.runs.is_next_queued(&session_id, &run_id)
        {
            wait_for_run_turn(&state).await;
            continue;
        }
        let Ok(permit) = Arc::clone(&state.turn_permits).try_acquire_owned() else {
            wait_for_run_turn(&state).await;
            continue;
        };
        // Recheck priority while holding a permit: an interrupt admitted during
        // the permit wait must run before older queued work.
        if !state.runs.is_next_queued(&session_id, &run_id) {
            drop(permit);
            wait_for_run_turn(&state).await;
            continue;
        }
        // The session check and the reservation happen without yielding while
        // this permit is held. Another surface can still win the race across
        // threads, but it can no longer make this run fail: contention simply
        // releases the permit and retries the loop.
        let prebooked = match state.controls.try_begin_turn(session_id.clone()) {
            Ok(Some(prebooked)) => prebooked,
            Ok(None) => {
                drop(permit);
                wait_for_run_turn(&state).await;
                continue;
            }
            Err(HermesError::Cancelled(_)) => {
                drop(permit);
                execution_guard.finish(
                    RunState::Cancelled,
                    None,
                    None,
                    Some(SHUTDOWN_RUN_EXIT_REASON),
                );
                return;
            }
            Err(error) => {
                drop(permit);
                let error = sanitize_hermes_error_message(&error);
                execution_guard.finish(RunState::Failed, None, Some(error), None);
                return;
            }
        };
        // Withdraw and start are one compare-and-set: a run cancelled while it
        // was queued can never begin, even when cancellation landed after the
        // session was reserved. The generation recorded with the claim is the
        // turn the run obtained, so a stale registry entry can never pose as
        // a newer turn's owner.
        let turn_generation = prebooked.1.generation();
        if !state.runs.mark_running(&run_id, turn_generation) {
            drop(prebooked);
            drop(permit);
            execution_guard.finish(
                RunState::Cancelled,
                None,
                None,
                Some(USER_CANCEL_RUN_EXIT_REASON),
            );
            return;
        }
        // Capture the claim this run obtained before the turn future takes the
        // handle over: an execution stop must name this turn, never whatever
        // turn the session runs next.
        let turn_claim = prebooked.1.claim();
        let timeout_session = session_id.clone();
        let mut turn = Box::pin(run_controlled_turn_prebooked_with_broker_and_context(
            Arc::clone(&state.agent),
            Arc::clone(&state.controls),
            state.approval_broker.clone(),
            session_id,
            prompt,
            None,
            prebooked,
            approval_context,
        ));
        let execution_timeout = state.runs.execution_timeout();
        let result = tokio::select! {
            result = turn.as_mut() => Some(result),
            () = tokio::time::sleep(execution_timeout) => None,
        };
        if result.is_none() {
            // Signal the exact turn before dropping its future: the cancelled
            // provider/tool work then observes the same cancellation a caller
            // stop would deliver, and the session turn and permit free at once.
            // The claim is the one this run obtained, so a Stop latched here can
            // never reach a turn that replaced it.
            signal_deadline_killed_turn(
                &state.controls,
                &timeout_session,
                turn_generation,
                turn_claim.as_ref(),
            );
        }
        drop(turn);
        drop(permit);
        settle_executed_run(&mut execution_guard, result, turn_claim.as_ref());
        return;
    }
}

async fn cancel_run(
    State(state): State<Arc<RuntimeState>>,
    headers: HeaderMap,
    AxumPath(run_id): AxumPath<String>,
) -> Response {
    if let Err(refusal) = state.check_write_allowed() {
        return refusal.http_response();
    }
    if shutdown_requested(state.shutdown.as_ref()) {
        return error_response(StatusCode::SERVICE_UNAVAILABLE, "Gateway is shutting down");
    }
    if !state.config.enable_openai_api {
        return error_response(StatusCode::NOT_FOUND, "OpenAI API is disabled");
    }
    if !request_origin_allowed(&headers, &state) {
        return error_response(StatusCode::FORBIDDEN, "Forbidden origin");
    }
    if let Some(site) = headers.get("sec-fetch-site")
        && !matches!(site.to_str(), Ok("same-origin" | "same-site" | "none"))
    {
        return error_response(StatusCode::FORBIDDEN, "Forbidden Sec-Fetch-Site");
    }
    if !valid_run_id(&run_id) {
        return coded_error(
            StatusCode::BAD_REQUEST,
            "invalid_run_id",
            "run_id must be 1..=128 safe ASCII characters",
        );
    }
    let caller_scope = match header_owner_scope(&headers) {
        Ok(scope) => scope,
        Err(response) => return response,
    };
    match state
        .runs
        .withdraw(&run_id, caller_scope.as_deref().unwrap_or_default())
    {
        Err(WithdrawRefusal::OwnerMismatch) => coded_error(
            StatusCode::FORBIDDEN,
            "run_owner_mismatch",
            "run belongs to a different owner scope",
        ),
        Ok(Some(record)) => match serde_json::to_value(&record) {
            Ok(Value::Object(object)) => {
                // The withdrawal settles the turn interrupted, so prepare the
                // stored shape through the same owner every other surface uses.
                let mut result = Value::Object(object);
                let _ = prepare_turn_result(&mut result, ClassifiedTurnOutcome::Interrupted);
                match result {
                    Value::Object(mut object) => {
                        object.insert("reason".to_owned(), Value::String("withdrawn".to_owned()));
                        (StatusCode::OK, Json(Value::Object(object))).into_response()
                    }
                    other => (StatusCode::OK, Json(other)).into_response(),
                }
            }
            _ => (
                StatusCode::OK,
                Json(json!({
                    "run_id": run_id,
                    "status": "cancelled",
                    "reason": "withdrawn",
                })),
            )
                .into_response(),
        },
        Ok(None) => coded_error(
            StatusCode::CONFLICT,
            "run_not_cancellable",
            "run is not queued",
        ),
    }
}

/// Extract the caller's owner scope from the withdraw header.
///
/// The header is optional: without it a caller may withdraw only runs that
/// carry no owner scope of their own. A present but invalid header -
/// including one that is not valid UTF-8 - fails closed with `400
/// invalid_owner_scope` instead of silently dropping the scope it tried to
/// present.
fn header_owner_scope(headers: &HeaderMap) -> Result<Option<String>, Response> {
    if headers.get_all("x-hermes-run-owner-scope").iter().count() > 1 {
        return Err(coded_error(
            StatusCode::BAD_REQUEST,
            "invalid_owner_scope",
            "x-hermes-run-owner-scope must appear at most once",
        ));
    }
    let Some(raw) = headers.get("x-hermes-run-owner-scope") else {
        return Ok(None);
    };
    let Ok(raw) = raw.to_str() else {
        return Err(coded_error(
            StatusCode::BAD_REQUEST,
            "invalid_owner_scope",
            "x-hermes-run-owner-scope must be valid UTF-8 text",
        ));
    };
    match validated_owner_scope(raw) {
        Ok(scope) => Ok(scope),
        Err(message) => Err(coded_error(
            StatusCode::BAD_REQUEST,
            "invalid_owner_scope",
            &message,
        )),
    }
}

/// One resolved run target, noting whether the identifier was generated.
struct SessionSelection {
    id: SessionId,
    generated: bool,
}

/// Extract the run's session identifier without generating a replacement.
#[cfg(test)]
fn run_session_id(headers: &HeaderMap, request: &RunRequest) -> Result<SessionId, Response> {
    run_session_selection(headers, request).map(|selection| selection.id)
}

/// Resolve the run's target session and whether it needs auto-creation.
fn run_session_selection(
    headers: &HeaderMap,
    request: &RunRequest,
) -> Result<SessionSelection, Response> {
    if headers.get_all("x-hermes-session-id").iter().count() > 1 {
        return Err(coded_error(
            StatusCode::BAD_REQUEST,
            "invalid_session_id",
            "x-hermes-session-id must appear at most once",
        ));
    }
    if let Some(header) = headers.get("x-hermes-session-id") {
        // A present header must be valid: silently falling back to another
        // session would aim the run somewhere the caller did not verify.
        return match header.to_str() {
            Ok(value) if valid_session_id(value) => Ok(SessionSelection {
                id: SessionId(value.to_owned()),
                generated: false,
            }),
            Ok(_) | Err(_) => Err(coded_error(
                StatusCode::BAD_REQUEST,
                "invalid_session_id",
                "x-hermes-session-id must be a safe session identifier",
            )),
        };
    }
    let body = request.session_id.as_deref().map(str::trim);
    if body.is_some_and(str::is_empty) {
        return Err(coded_error(
            StatusCode::BAD_REQUEST,
            "invalid_session_id",
            "session_id must not be blank",
        ));
    }
    if let Some(value) = body
        && !valid_session_id(value)
    {
        return Err(coded_error(
            StatusCode::BAD_REQUEST,
            "invalid_session_id",
            "session_id must be a safe session identifier",
        ));
    }
    match body {
        Some(value) => Ok(SessionSelection {
            id: SessionId(value.to_owned()),
            generated: false,
        }),
        None => Ok(SessionSelection {
            id: SessionId::generate(),
            generated: true,
        }),
    }
}

fn accepted_run(
    run_id: &str,
    session_id: &SessionId,
    status: &str,
    with_delivery: bool,
) -> Response {
    let mut body = Map::new();
    body.insert("object".to_owned(), json!("hermes.run"));
    body.insert("run_id".to_owned(), json!(run_id));
    body.insert("session_id".to_owned(), json!(session_id));
    body.insert("status".to_owned(), json!(status));
    if with_delivery {
        body.insert("delivery".to_owned(), json!(status));
    }
    (StatusCode::ACCEPTED, Json(Value::Object(body))).into_response()
}

fn valid_run_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_RUN_ID_BYTES
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
}

fn coded_error(status: StatusCode, code: &'static str, message: &str) -> Response {
    (
        status,
        Json(json!({ "error": { "message": message, "code": code } })),
    )
        .into_response()
}

/// The `409` answering a busy-policy delivery whose run was withdrawn
/// before its side effects could begin.
fn withdrawn_run_error(action: &'static str) -> Response {
    coded_error(
        StatusCode::CONFLICT,
        "run_cancelled",
        &format!("the run was withdrawn before it could {action}"),
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::Mutex;

    use async_trait::async_trait;
    use axum::http::StatusCode;
    use hermes_agent::turn_policy::SteerEvidence;
    use hermes_agent::turn_retry_receipt::kept_answer_text;
    use hermes_core::{GatewayConfig, TokenUsage};
    use hermes_security::PairingGate;
    use hermes_storage::StateStore;
    use serde_json::{Value, json};
    use tokio::net::TcpListener;
    use tokio::sync::mpsc::UnboundedSender;
    use tokio::sync::watch;
    use tokio::task::JoinHandle;
    use zeroize::Zeroizing;

    use super::*;
    use crate::server::{
        EventSender, GatewayAgent, TestRouterOptions, TurnOutput,
        build_router_for_test_with_options, build_runtime_for_test_with_options, queue_ws_steering,
        run_controlled_turn,
    };

    struct MockRunAgent;

    #[async_trait]
    impl GatewayAgent for MockRunAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            prompt: &str,
            _events: Option<EventSender>,
            cancel: watch::Receiver<bool>,
        ) -> hermes_core::HermesResult<TurnOutput> {
            if *cancel.borrow() {
                return Err(HermesError::Cancelled("mock run cancelled".to_owned()));
            }
            Ok(TurnOutput {
                content: format!("run-reply:{prompt}"),
                usage: TokenUsage::default(),
                served_model: None,
            })
        }
    }

    struct GatedCreateAgent {
        started: UnboundedSender<String>,
        release: watch::Receiver<bool>,
    }

    #[async_trait]
    impl GatewayAgent for GatedCreateAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            prompt: &str,
            _events: Option<EventSender>,
            cancel: watch::Receiver<bool>,
        ) -> hermes_core::HermesResult<TurnOutput> {
            if *cancel.borrow() {
                return Err(HermesError::Cancelled("gated run cancelled".to_owned()));
            }
            Ok(TurnOutput {
                content: format!("reply:{prompt}"),
                usage: TokenUsage::default(),
                served_model: None,
            })
        }

        async fn create_session(
            &self,
            session_id: &SessionId,
            _platform: &str,
        ) -> hermes_core::HermesResult<()> {
            let _ = self.started.send(session_id.to_string());
            let mut release = self.release.clone();
            loop {
                if *release.borrow() {
                    return Ok(());
                }
                if release.changed().await.is_err() {
                    return Err(HermesError::Cancelled(
                        "session creation gate closed".to_owned(),
                    ));
                }
            }
        }
    }

    struct PanickingRunAgent;

    #[async_trait]
    impl GatewayAgent for PanickingRunAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> hermes_core::HermesResult<TurnOutput> {
            panic!("intentional run agent panic");
        }
    }

    struct StalledTurnAgent {
        started: UnboundedSender<()>,
        cancelled: UnboundedSender<()>,
    }

    #[async_trait]
    impl GatewayAgent for StalledTurnAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            cancel: watch::Receiver<bool>,
        ) -> hermes_core::HermesResult<TurnOutput> {
            let _ = self.started.send(());
            let cancelled = self.cancelled.clone();
            let mut cancel = cancel;
            tokio::spawn(async move {
                loop {
                    if *cancel.borrow() {
                        let _ = cancelled.send(());
                        return;
                    }
                    if cancel.changed().await.is_err() {
                        if *cancel.borrow() {
                            let _ = cancelled.send(());
                        }
                        return;
                    }
                }
            });
            std::future::pending::<hermes_core::HermesResult<TurnOutput>>().await
        }
    }

    /// An agent whose turn starts, waits for a Stop, and then returns the
    /// cancellation the gateway delivered it.
    struct CancelledOnStopAgent {
        started: UnboundedSender<()>,
    }

    #[async_trait]
    impl GatewayAgent for CancelledOnStopAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            cancel: watch::Receiver<bool>,
        ) -> hermes_core::HermesResult<TurnOutput> {
            let _ = self.started.send(());
            let mut cancel = cancel;
            loop {
                if *cancel.borrow() {
                    return Err(HermesError::Cancelled("stopped by control".to_owned()));
                }
                if cancel.changed().await.is_err() {
                    return Err(HermesError::Cancelled("stopped by control".to_owned()));
                }
            }
        }
    }

    fn gated_create_runtime(
        started: UnboundedSender<String>,
        release: watch::Receiver<bool>,
    ) -> Arc<RuntimeState> {
        build_runtime_for_test_with_options(
            Arc::new(GatedCreateAgent { started, release }),
            Arc::new(Mutex::new(
                PairingGate::new(b"gated-create-pairing").unwrap(),
            )),
            TestRouterOptions::default(),
        )
        .unwrap()
    }

    fn test_approval_context() -> TurnApprovalContext {
        TurnApprovalContext {
            principal: "test-principal".to_owned(),
            turn_id: String::new(),
            display_kind: None,
            committed_surface: None,
        }
    }

    struct RunsFixture {
        base: String,
        controls: Arc<crate::server::TurnControls>,
        server: JoinHandle<()>,
    }

    impl Drop for RunsFixture {
        fn drop(&mut self) {
            self.server.abort();
        }
    }

    fn test_client() -> reqwest::Client {
        reqwest::Client::builder().no_proxy().build().unwrap()
    }

    async fn runs_fixture() -> RunsFixture {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let (router, _, controls) = build_router_for_test_with_options(
            Arc::new(MockRunAgent),
            Arc::new(Mutex::new(PairingGate::new(b"runs-test-pairing").unwrap())),
            TestRouterOptions {
                bearer_token: Some(Zeroizing::new("runs-token".to_owned())),
                store: Some(store),
                config: GatewayConfig::default(),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        RunsFixture {
            base: format!("http://{address}"),
            controls,
            server,
        }
    }

    fn api_turn(generation: u64) -> BusyTurn {
        BusyTurn {
            generation,
            run_id: "run-head".to_owned(),
            owner_scope: "scope-1".to_owned(),
            api_owned: true,
        }
    }

    fn attempt(text: &str, scope: &str, lossless: bool) -> RunAttempt {
        RunAttempt {
            text: text.to_owned(),
            owner_scope: scope.to_owned(),
            lossless,
        }
    }

    #[test]
    fn if_busy_accepts_exact_values_and_rejects_everything_else() {
        assert_eq!(IfBusy::parse(None), Ok(None));
        assert_eq!(IfBusy::parse(Some(&Value::Null)), Ok(None));
        assert_eq!(
            IfBusy::parse(Some(&json!("queue"))),
            Ok(Some(IfBusy::Queue))
        );
        assert_eq!(
            IfBusy::parse(Some(&json!("steer"))),
            Ok(Some(IfBusy::Steer))
        );
        assert_eq!(
            IfBusy::parse(Some(&json!("interrupt"))),
            Ok(Some(IfBusy::Interrupt))
        );
        for rejected in [
            json!("Queue"),
            json!(" queue"),
            json!("steer "),
            json!("reject"),
            json!(""),
            json!(1),
            json!(true),
            json!({}),
            json!(["queue"]),
        ] {
            assert_eq!(
                IfBusy::parse(Some(&rejected)),
                Err(IfBusyError),
                "{rejected}"
            );
        }
        assert_eq!(
            IfBusyError::message(),
            "'if_busy' must be one of: queue, steer, interrupt"
        );
        for (policy, expected) in [
            (IfBusy::Queue, "queue"),
            (IfBusy::Steer, "steer"),
            (IfBusy::Interrupt, "interrupt"),
        ] {
            assert_eq!(policy.as_str(), expected);
        }
    }

    #[test]
    fn if_busy_decisions_match_the_running_turn_and_caller_scope() {
        let head = api_turn(9);
        let lossless = attempt("fold into the running turn", "scope-1", true);

        assert_eq!(
            decide_if_busy(IfBusy::Queue, Some(&head), &lossless).delivery,
            RunDelivery::Queued
        );
        let steered = decide_if_busy(IfBusy::Steer, Some(&head), &lossless);
        assert_eq!(steered.delivery, RunDelivery::Steered);
        assert_eq!(
            steered.steer_text.as_deref(),
            Some("fold into the running turn")
        );
        assert_eq!(steered.head_generation, Some(9));
        let interrupted = decide_if_busy(IfBusy::Interrupt, Some(&head), &lossless);
        assert_eq!(interrupted.delivery, RunDelivery::Interrupted);
        assert_eq!(interrupted.head_run_id.as_deref(), Some("run-head"));
        assert!(interrupted.steer_text.is_none());

        // Idle sessions start whatever policy was requested.
        for policy in [IfBusy::Queue, IfBusy::Steer, IfBusy::Interrupt] {
            assert_eq!(
                decide_if_busy(policy, None, &lossless).delivery,
                RunDelivery::Started
            );
        }

        // A different owner, a foreign turn, and an absent scope keep both
        // acting policies queued.
        for (running, candidate) in [
            (api_turn(3), attempt("text", "scope-2", true)),
            (
                BusyTurn {
                    api_owned: false,
                    ..api_turn(3)
                },
                attempt("text", "scope-1", true),
            ),
            (
                BusyTurn {
                    owner_scope: String::new(),
                    ..api_turn(3)
                },
                attempt("text", "", true),
            ),
        ] {
            assert_eq!(
                decide_if_busy(IfBusy::Steer, Some(&running), &candidate).delivery,
                RunDelivery::Queued
            );
            assert_eq!(
                decide_if_busy(IfBusy::Interrupt, Some(&running), &candidate).delivery,
                RunDelivery::Queued
            );
        }

        // A steer is only taken losslessly; an interrupt of the same turn is
        // unaffected by what the new run would have carried.
        let lossy = attempt("text", "scope-1", false);
        assert_eq!(
            decide_if_busy(IfBusy::Steer, Some(&head), &lossy).delivery,
            RunDelivery::Queued
        );
        assert_eq!(
            decide_if_busy(IfBusy::Interrupt, Some(&head), &lossy).delivery,
            RunDelivery::Interrupted
        );
        let empty = attempt("   ", "scope-1", true);
        assert_eq!(
            decide_if_busy(IfBusy::Steer, Some(&head), &empty).delivery,
            RunDelivery::Queued
        );
    }

    #[test]
    fn owner_scopes_compare_in_constant_time_without_empty_matches() {
        assert!(scopes_match("scope-1", "scope-1"));
        assert!(!scopes_match("scope-1", "scope-2"));
        assert!(!scopes_match("scope-1", "scope-11"));
        assert!(!scopes_match("", ""));
        assert!(!scopes_match("scope-1", ""));
        assert!(!scopes_match("é", "e"));
    }

    #[test]
    fn run_request_text_and_scope_validation_is_strict() {
        let string_input = RunRequest {
            input: Some(json!("hello")),
            prompt: None,
            session_id: None,
            if_busy: None,
            run_owner_scope: None,
        };
        assert_eq!(string_input.text().unwrap(), "hello");
        assert_eq!(string_input.owner_scope().unwrap(), None);

        let object_input = RunRequest {
            input: Some(json!({"text": "from object"})),
            prompt: None,
            session_id: None,
            if_busy: None,
            run_owner_scope: Some("  scope-1  ".to_owned()),
        };
        assert_eq!(object_input.text().unwrap(), "from object");
        assert_eq!(
            object_input.owner_scope().unwrap().as_deref(),
            Some("scope-1")
        );

        for invalid in [
            json!(42),
            json!({"text": 7}),
            json!({"prompt": "missing text"}),
            json!(["hello"]),
        ] {
            let request = RunRequest {
                input: Some(invalid.clone()),
                prompt: None,
                session_id: None,
                if_busy: None,
                run_owner_scope: None,
            };
            assert!(request.text().is_err(), "{invalid}");
        }
        for empty in [json!(""), json!("   "), json!({"text": ""})] {
            let request = RunRequest {
                input: Some(empty.clone()),
                prompt: None,
                session_id: None,
                if_busy: None,
                run_owner_scope: None,
            };
            assert!(request.text().is_err(), "{empty}");
        }
        let too_long = RunRequest {
            input: Some(json!("x".repeat(MAX_RUN_INPUT_BYTES + 1))),
            prompt: None,
            session_id: None,
            if_busy: None,
            run_owner_scope: None,
        };
        assert!(too_long.text().is_err());
        let control_scope = RunRequest {
            input: Some(json!("hello")),
            prompt: None,
            session_id: None,
            if_busy: None,
            run_owner_scope: Some("scope\n1".to_owned()),
        };
        assert!(control_scope.owner_scope().is_err());
    }

    #[test]
    fn registry_withdraws_only_still_queued_runs() {
        let registry = RunRegistry::default();
        let record = RunRecord {
            run_id: "run-1".to_owned(),
            session_id: "session-1".to_owned(),
            status: RunState::Queued,
            delivery: Some(RunDelivery::Queued),
            output: None,
            error: None,
            turn_outcome: None,
            end_reason: None,
            owner_scope: Some("scope-1".to_owned()),
        };
        let cancel = registry.register(record).unwrap();
        assert!(!cancel.load(Ordering::Acquire));
        let withdrawn = registry.withdraw("run-1", "scope-1").unwrap().unwrap();
        assert_eq!(withdrawn.status, RunState::Cancelled);
        assert!(cancel.load(Ordering::Acquire));
        assert!(registry.withdraw("run-1", "scope-1").unwrap().is_none());

        let running = RunRecord {
            run_id: "run-2".to_owned(),
            session_id: "session-2".to_owned(),
            status: RunState::Queued,
            delivery: None,
            output: None,
            error: None,
            turn_outcome: None,
            end_reason: None,
            owner_scope: None,
        };
        registry.register(running).unwrap();
        assert!(registry.mark_running("run-2", 1));
        assert!(registry.withdraw("run-2", "").unwrap().is_none());
        registry.finish(
            "run-2",
            RunState::Completed,
            Some("ok".to_owned()),
            None,
            None,
        );
        assert!(registry.withdraw("run-2", "").unwrap().is_none());
        assert!(registry.withdraw("missing", "").unwrap().is_none());
    }

    #[test]
    fn settled_runs_stamp_the_consolidated_turn_outcome() {
        let registry = RunRegistry::default();
        for (run_id, status, output, error, expected, expected_reason) in [
            (
                "run-complete",
                RunState::Completed,
                Some("answer".to_owned()),
                None,
                ClassifiedTurnOutcome::Complete,
                EndReason::Completed,
            ),
            (
                "run-cancelled",
                RunState::Cancelled,
                None,
                None,
                ClassifiedTurnOutcome::Interrupted,
                EndReason::UserCancelled,
            ),
            (
                "run-failed",
                RunState::Failed,
                None,
                Some("provider failed".to_owned()),
                ClassifiedTurnOutcome::Unfinished,
                EndReason::Failed,
            ),
        ] {
            registry
                .register(run_record(run_id, "session-outcomes"))
                .unwrap();
            registry.finish(run_id, status, output, error, None);
            let record = registry
                .lock()
                .records
                .get(run_id)
                .cloned()
                .expect("settled run remains tracked");
            assert_eq!(record.turn_outcome, Some(expected), "{run_id}");
            assert_eq!(record.end_reason, Some(expected_reason), "{run_id}");
        }

        registry
            .register(run_record("run-withdrawn", "session-outcomes"))
            .unwrap();
        let withdrawn = registry.withdraw("run-withdrawn", "").unwrap().unwrap();
        assert_eq!(
            withdrawn.turn_outcome,
            Some(ClassifiedTurnOutcome::Interrupted)
        );
        assert_eq!(withdrawn.end_reason, Some(EndReason::UserCancelled));
    }

    #[test]
    fn a_guardrail_halt_stop_notice_never_settles_as_kept_model_text() {
        let registry = RunRegistry::default();
        registry
            .register(run_record("run-notice", "session-notice"))
            .unwrap();
        registry.finish(
            "run-notice",
            RunState::Failed,
            Some("Hermes stopped this turn.".to_owned()),
            None,
            Some("guardrail_halt"),
        );
        let record = registry
            .lock()
            .records
            .get("run-notice")
            .cloned()
            .expect("settled run remains tracked");
        assert_eq!(record.output.as_deref(), Some("Hermes stopped this turn."));
        assert_eq!(record.turn_outcome, Some(ClassifiedTurnOutcome::Unfinished));
        assert_eq!(record.end_reason, Some(EndReason::GuardrailBlocked));

        // A guardrail-halt stop notice is never kept model text: the turn
        // result settles unfinished, stamps `answer_kept: false`, and never
        // gains a `partial` flag or kept-answer facts.
        let mut notice = json!({
            "final_response": "Hermes stopped this turn.",
            "completed": false,
            "turn_exit_reason": "guardrail_halt",
        });
        assert_eq!(
            prepare_turn_result(&mut notice, ClassifiedTurnOutcome::Complete),
            ClassifiedTurnOutcome::Unfinished
        );
        assert_eq!(notice["answer_kept"], json!(false));
        assert!(notice.get("partial").is_none());
        assert!(!kept_answer_text(&TurnOutcomeFacts::from_value(&notice)));

        // A budget-exhausted turn that stopped short keeps its real model
        // draft: the result settles unfinished, is marked `partial` without an
        // `answer_kept` stamp, and the facts report kept answer text.
        let mut real_draft = json!({
            "final_response": "Here is my partial draft.",
            "completed": false,
            "turn_exit_reason": "budget_exhausted",
        });
        assert_eq!(
            prepare_turn_result(&mut real_draft, ClassifiedTurnOutcome::Complete),
            ClassifiedTurnOutcome::Unfinished
        );
        assert_eq!(real_draft["partial"], json!(true));
        assert!(real_draft.get("answer_kept").is_none());
        assert!(kept_answer_text(&TurnOutcomeFacts::from_value(&real_draft)));
    }

    #[test]
    fn registry_tracks_turn_ownership_for_policy_rechecks() {
        let registry = RunRegistry::default();
        let session = SessionId("session-owned".to_owned());
        registry
            .register(RunRecord {
                run_id: "run-owned".to_owned(),
                session_id: session.to_string(),
                status: RunState::Queued,
                delivery: None,
                output: None,
                error: None,
                turn_outcome: None,
                end_reason: None,
                owner_scope: Some("scope-9".to_owned()),
            })
            .unwrap();
        assert!(registry.active_turn(&session, 4).is_none());
        assert!(registry.mark_running("run-owned", 4));
        let head = registry.active_turn(&session, 4).unwrap();
        assert_eq!(head.generation, 4);
        assert_eq!(head.owner_scope, "scope-9");
        assert!(head.api_owned);
        // A different generation never reports the run: the busy turn it
        // observes is not the one this run obtained.
        assert!(registry.active_turn(&session, 5).is_none());
        registry.finish("run-owned", RunState::Completed, None, None, None);
        assert!(registry.active_turn(&session, 4).is_none());
    }

    #[test]
    fn active_turn_never_splices_a_stale_run_onto_a_newer_generation() {
        let registry = RunRegistry::default();
        let session = SessionId("session-generation-splice".to_owned());
        let mut stale = run_record("run-stale", session.as_str());
        stale.owner_scope = Some("scope-stale".to_owned());
        registry.register(stale).unwrap();
        // The stale run obtained generation 1 and is still finishing while
        // the session's turn controls already moved to generation 2.
        assert!(registry.mark_running("run-stale", 1));

        // Generation 2 must not observe the stale run as its API-owned busy
        // turn: no owner scope of run A may ever splice onto turn B, so the
        // busy turn reports an unknown owner instead.
        assert!(registry.active_turn(&session, 2).is_none());
        // The generation the stale run did obtain still reports it.
        let head = registry.active_turn(&session, 1).unwrap();
        assert_eq!(head.generation, 1);
        assert_eq!(head.owner_scope, "scope-stale");

        // The replacement run obtains generation 2 and takes the binding.
        let mut replacement = run_record("run-next", session.as_str());
        replacement.owner_scope = Some("scope-next".to_owned());
        registry.register(replacement).unwrap();
        assert!(registry.mark_running("run-next", 2));
        let head = registry.active_turn(&session, 2).unwrap();
        assert_eq!(head.owner_scope, "scope-next");
        // The stale generation reports nothing once its run was replaced.
        assert!(registry.active_turn(&session, 1).is_none());

        registry.finish("run-next", RunState::Completed, None, None, None);
        assert!(registry.active_turn(&session, 2).is_none());
    }

    #[test]
    fn withdraw_blocks_the_queued_to_running_compare_and_set() {
        let registry = RunRegistry::default();
        let cancel = registry
            .register(run_record("run-cas", "session-cas"))
            .unwrap();
        assert_eq!(run_status(&registry, "run-cas"), Some(RunState::Queued));
        assert!(!cancel.load(Ordering::Acquire));
        let withdrawn = registry.withdraw("run-cas", "").unwrap().unwrap();
        assert_eq!(withdrawn.status, RunState::Cancelled);
        assert!(!registry.mark_running("run-cas", 1));
        assert_eq!(run_status(&registry, "run-cas"), Some(RunState::Cancelled));
        assert!(
            registry
                .active_turn(&SessionId("session-cas".to_owned()), 1)
                .is_none()
        );

        // A withdrawal flag observed while the record is still queued settles
        // it as cancelled instead of letting the run start.
        let flagged = registry
            .register(run_record("run-flagged", "session-flagged"))
            .unwrap();
        flagged.store(true, Ordering::Release);
        assert!(!registry.mark_running("run-flagged", 1));
        assert_eq!(
            run_status(&registry, "run-flagged"),
            Some(RunState::Cancelled)
        );

        // Only a still-queued record becomes running on its first claim; an
        // already-running record re-binds to the generation it finally obtained.
        registry
            .register(run_record("run-live", "session-live"))
            .unwrap();
        assert!(registry.mark_running("run-live", 3));
        assert_eq!(run_status(&registry, "run-live"), Some(RunState::Running));
        assert!(
            registry
                .active_turn(&SessionId("session-live".to_owned()), 3)
                .is_some()
        );
        assert!(registry.mark_running("run-live", 4));
        assert_eq!(run_status(&registry, "run-live"), Some(RunState::Running));
        assert!(
            registry
                .active_turn(&SessionId("session-live".to_owned()), 3)
                .is_none()
        );
        assert!(
            registry
                .active_turn(&SessionId("session-live".to_owned()), 4)
                .is_some()
        );
        assert!(!registry.mark_running("run-missing", 1));
    }

    #[test]
    fn registry_refuses_pending_runs_beyond_both_caps() {
        let registry = RunRegistry::default();
        for index in 0..MAX_PENDING_RUNS {
            let session = format!("session-{}", index % 4);
            registry
                .register(run_record(&format!("run-{index}"), &session))
                .unwrap();
        }
        assert_eq!(
            registry
                .register(run_record("run-global", "session-other"))
                .unwrap_err(),
            RunAdmissionError::TooManyPendingRuns
        );
        // A settled run frees its pending slot for the next admission.
        registry.finish("run-0", RunState::Completed, None, None, None);
        assert!(
            registry
                .register(run_record("run-room", "session-0"))
                .is_ok()
        );

        // The per-session cap holds on its own, with room elsewhere.
        let fresh = RunRegistry::default();
        for index in 0..MAX_PENDING_RUNS_PER_SESSION {
            fresh
                .register(run_record(
                    &format!("run-session-{index}"),
                    "session-capped",
                ))
                .unwrap();
        }
        assert_eq!(
            fresh
                .register(run_record("run-extra", "session-capped"))
                .unwrap_err(),
            RunAdmissionError::TooManyPendingRunsForSession
        );
        assert!(
            fresh
                .register(run_record("run-elsewhere", "session-elsewhere"))
                .is_ok()
        );
    }

    #[test]
    fn registry_never_evicts_pending_runs_for_settled_ones() {
        let registry = RunRegistry::default();
        for index in 0..8 {
            registry
                .register(run_record(&format!("run-pending-{index}"), "session-held"))
                .unwrap();
        }
        // A burst of settled runs overflows the tracked window; trimming must
        // drop the oldest settled records and skip the pending ones entirely.
        for index in 0..=MAX_TRACKED_RUNS {
            let mut settled = run_record(&format!("run-done-{index}"), "session-done");
            settled.status = RunState::Completed;
            registry.register(settled).unwrap();
        }
        for index in 0..8 {
            assert_eq!(
                run_status(&registry, &format!("run-pending-{index}")),
                Some(RunState::Queued),
                "run-pending-{index} must never be evicted"
            );
        }
        assert_eq!(run_status(&registry, "run-done-0"), None);
        assert_eq!(run_status(&registry, "run-done-8"), None);
        assert!(run_status(&registry, &format!("run-done-{MAX_TRACKED_RUNS}")).is_some());
        assert_eq!(
            registry.lock().order.len(),
            MAX_TRACKED_RUNS,
            "settled bursts may not push pending records out of the window"
        );
    }

    #[test]
    fn withdraw_requires_the_matching_owner_scope() {
        let registry = RunRegistry::default();
        let mut scoped = run_record("run-scoped", "session-scope");
        scoped.owner_scope = Some("scope-1".to_owned());
        registry.register(scoped).unwrap();

        // No scope, or a different one, may not withdraw a scoped run.
        assert_eq!(
            registry.withdraw("run-scoped", ""),
            Err(WithdrawRefusal::OwnerMismatch)
        );
        assert_eq!(
            registry.withdraw("run-scoped", "scope-2"),
            Err(WithdrawRefusal::OwnerMismatch)
        );
        // The refusal leaves the run untouched.
        assert_eq!(run_status(&registry, "run-scoped"), Some(RunState::Queued));
        let withdrawn = registry.withdraw("run-scoped", "scope-1").unwrap().unwrap();
        assert_eq!(withdrawn.status, RunState::Cancelled);
        assert!(
            registry
                .withdraw("run-scoped", "scope-1")
                .unwrap()
                .is_none()
        );

        // A scoped caller may not downgrade a scopeless record to its own scope.
        registry
            .register(run_record("run-open", "session-open"))
            .unwrap();
        assert_eq!(
            registry.withdraw("run-open", "scope-1"),
            Err(WithdrawRefusal::OwnerMismatch)
        );
        assert!(registry.withdraw("run-open", "").unwrap().is_some());

        let mut empty_scope = run_record("run-empty-scope", "session-empty-scope");
        empty_scope.owner_scope = Some(String::new());
        registry.register(empty_scope).unwrap();
        assert_eq!(
            registry.withdraw("run-empty-scope", "scope-1"),
            Err(WithdrawRefusal::OwnerMismatch)
        );
        assert!(registry.withdraw("run-empty-scope", "").unwrap().is_some());
    }

    #[test]
    fn direct_dispatch_claim_does_not_make_a_queued_run_running() {
        let registry = RunRegistry::default();
        registry
            .register(run_record("run-direct", "session-direct"))
            .unwrap();

        assert!(registry.begin_direct_dispatch("run-direct"));
        assert_eq!(run_status(&registry, "run-direct"), Some(RunState::Queued));
        assert!(!registry.begin_direct_dispatch("run-direct"));
        assert!(registry.withdraw("run-direct", "").unwrap().is_none());

        registry.end_direct_dispatch("run-direct");
        let withdrawn = registry.withdraw("run-direct", "").unwrap().unwrap();
        assert_eq!(withdrawn.status, RunState::Cancelled);
        assert!(!registry.mark_running("run-direct", 1));
    }

    #[test]
    fn mark_running_rechecks_cancellation_during_generation_rebind() {
        let registry = RunRegistry::default();
        let cancel = registry
            .register(run_record("run-rebind", "session-rebind"))
            .unwrap();
        assert!(registry.mark_running("run-rebind", 1));
        cancel.store(true, Ordering::Release);

        assert!(!registry.mark_running("run-rebind", 2));
        assert_eq!(
            run_status(&registry, "run-rebind"),
            Some(RunState::Cancelled)
        );
        assert!(
            registry
                .active_turn(&SessionId("session-rebind".to_owned()), 1)
                .is_none()
        );
    }

    #[test]
    fn stored_output_is_capped_on_a_utf8_boundary() {
        let registry = RunRegistry::default();
        registry
            .register(run_record("run-output", "session-output"))
            .unwrap();
        let prefix = "x".repeat(MAX_STORED_OUTPUT_BYTES - 1);
        registry.finish(
            "run-output",
            RunState::Completed,
            Some(format!("{prefix}é")),
            None,
            None,
        );

        let stored = registry
            .lock()
            .records
            .get("run-output")
            .and_then(|record| record.output.clone())
            .unwrap();
        assert!(stored.len() <= MAX_STORED_OUTPUT_BYTES);
        assert!(stored.is_char_boundary(stored.len()));
        assert_eq!(stored, prefix);
    }

    #[test]
    fn stored_error_is_capped_on_a_utf8_boundary() {
        let registry = RunRegistry::default();
        registry
            .register(run_record("run-error", "session-error"))
            .unwrap();
        let prefix = "x".repeat(MAX_STORED_ERROR_BYTES - 1);
        registry.finish(
            "run-error",
            RunState::Failed,
            None,
            Some(format!("{prefix}é")),
            None,
        );

        let stored = registry
            .lock()
            .records
            .get("run-error")
            .and_then(|record| record.error.clone())
            .unwrap();
        assert!(stored.len() <= MAX_STORED_ERROR_BYTES);
        assert!(stored.is_char_boundary(stored.len()));
        assert_eq!(stored, prefix);
    }

    #[test]
    fn steering_is_lossless_only_for_plain_text_input() {
        for body in [
            json!({"input": "plain text"}),
            json!({"prompt": "plain text"}),
            json!({"input": {"text": "plain text"}}),
        ] {
            let request: RunRequest = serde_json::from_value(body).unwrap();
            assert!(request.lossless());
        }
        for (field, input) in [
            (
                "media",
                json!({"text": "do not drop this", "media": {"kept": true}}),
            ),
            (
                "history",
                json!({"text": "do not drop this", "history": {"kept": true}}),
            ),
            (
                "attachments",
                json!({"text": "do not drop this", "attachments": {"kept": true}}),
            ),
            (
                "unexpected",
                json!({"text": "do not drop this", "unexpected": {"kept": true}}),
            ),
        ] {
            let request: RunRequest = serde_json::from_value(json!({"input": input})).unwrap();
            assert!(!request.lossless(), "{field} must disable live steering");
        }
        assert!(
            serde_json::from_value::<RunRequest>(json!({
                "input": "text",
                "unexpected": {"must_not": "be ignored"}
            }))
            .is_err()
        );
    }

    fn run_record(run_id: &str, session_id: &str) -> RunRecord {
        RunRecord {
            run_id: run_id.to_owned(),
            session_id: session_id.to_owned(),
            status: RunState::Queued,
            delivery: None,
            output: None,
            error: None,
            turn_outcome: None,
            end_reason: None,
            owner_scope: None,
        }
    }

    fn run_status(registry: &RunRegistry, run_id: &str) -> Option<RunState> {
        registry
            .lock()
            .records
            .get(run_id)
            .map(|record| record.status)
    }

    async fn wait_for_run_state(
        registry: &RunRegistry,
        run_id: &str,
        expected: RunState,
    ) -> RunRecord {
        let run_id = run_id.to_owned();
        tokio::time::timeout(Duration::from_secs(5), async move {
            loop {
                {
                    let inner = registry.lock();
                    if let Some(record) = inner.records.get(&run_id)
                        && record.status == expected
                    {
                        return record.clone();
                    }
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("run did not reach the expected state")
    }

    async fn receive<T>(receiver: &mut tokio::sync::mpsc::UnboundedReceiver<T>) -> T {
        tokio::time::timeout(Duration::from_secs(5), receiver.recv())
            .await
            .expect("message was not delivered in time")
            .expect("channel closed before the message arrived")
    }

    /// Assert a coded JSON error body and its HTTP status.
    async fn assert_coded(response: Response, status: StatusCode, code: &str) {
        assert_eq!(response.status(), status);
        let bytes = axum::body::to_bytes(response.into_body(), RUNS_BODY_LIMIT_BYTES)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["error"]["code"], code);
    }

    /// Start one observed turn on a probe runtime and wait for its prompt.
    ///
    /// The exact prompt equality proves no steering text was injected into
    /// the turn when it started.
    async fn observed_turn(
        runtime: &Arc<RuntimeState>,
        session: &SessionId,
        prompt_rx: &mut tokio::sync::mpsc::UnboundedReceiver<String>,
        prompt: &str,
    ) -> JoinHandle<hermes_core::HermesResult<TurnOutput>> {
        let turn = tokio::spawn(run_controlled_turn(
            Arc::clone(&runtime.agent),
            Arc::clone(&runtime.controls),
            session.clone(),
            prompt.to_owned(),
            None,
        ));
        assert_eq!(receive(prompt_rx).await, prompt);
        turn
    }

    struct SteerProbeAgent {
        prompts: UnboundedSender<String>,
        steers: UnboundedSender<String>,
        gate: watch::Receiver<bool>,
    }

    #[async_trait]
    impl GatewayAgent for SteerProbeAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            prompt: &str,
            _events: Option<EventSender>,
            mut cancel: watch::Receiver<bool>,
        ) -> hermes_core::HermesResult<TurnOutput> {
            let _ = self.prompts.send(prompt.to_owned());
            let mut gate = self.gate.clone();
            loop {
                let released = *gate.borrow();
                if released {
                    break;
                }
                tokio::select! {
                    changed = gate.changed() => {
                        if changed.is_err() {
                            break;
                        }
                    }
                    changed = cancel.changed() => {
                        if changed.is_err() || *cancel.borrow() {
                            return Err(HermesError::Cancelled(
                                "probe turn cancelled".to_owned(),
                            ));
                        }
                    }
                }
            }
            if *cancel.borrow() {
                return Err(HermesError::Cancelled("probe turn cancelled".to_owned()));
            }
            Ok(TurnOutput {
                content: format!("reply:{prompt}"),
                usage: TokenUsage::default(),
                served_model: None,
            })
        }

        fn steer(&self, _session_id: &SessionId, text: &str) -> hermes_core::HermesResult<()> {
            let _ = self.steers.send(text.to_owned());
            Ok(())
        }

        fn streams_events(&self) -> bool {
            true
        }
    }

    fn probe_runtime(
        prompt_tx: UnboundedSender<String>,
        steer_tx: UnboundedSender<String>,
        gate_rx: watch::Receiver<bool>,
        options: TestRouterOptions,
    ) -> Arc<RuntimeState> {
        build_runtime_for_test_with_options(
            Arc::new(SteerProbeAgent {
                prompts: prompt_tx,
                steers: steer_tx,
                gate: gate_rx,
            }),
            Arc::new(Mutex::new(PairingGate::new(b"runs-probe-pairing").unwrap())),
            options,
        )
        .unwrap()
    }

    fn run_headers() -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(
            axum::http::header::CONTENT_TYPE,
            axum::http::HeaderValue::from_static("application/json"),
        );
        headers
    }

    async fn post_run_direct(runtime: &Arc<RuntimeState>, body: Value) -> (StatusCode, Value) {
        let response = create_run(
            axum::extract::State(Arc::clone(runtime)),
            run_headers(),
            Bytes::from(body.to_string()),
        )
        .await;
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), RUNS_BODY_LIMIT_BYTES)
            .await
            .unwrap();
        (status, serde_json::from_slice(&bytes).unwrap())
    }

    #[tokio::test]
    async fn dropping_create_run_during_session_creation_releases_pending_slot() {
        let (started_tx, mut started_rx) = tokio::sync::mpsc::unbounded_channel();
        let (_release_tx, release_rx) = watch::channel(false);
        let runtime = gated_create_runtime(started_tx, release_rx);
        let session = SessionId("runs-drop-admission".to_owned());
        for index in 0..MAX_PENDING_RUNS_PER_SESSION - 1 {
            runtime
                .runs
                .register(run_record(&format!("held-{index}"), session.as_str()))
                .unwrap();
        }

        let request = tokio::spawn(create_run(
            axum::extract::State(Arc::clone(&runtime)),
            run_headers(),
            Bytes::from(
                json!({"input": "disconnect me", "session_id": session.as_str()}).to_string(),
            ),
        ));
        assert_eq!(receive(&mut started_rx).await, session.as_str());
        request.abort();
        let error = request.await.unwrap_err();
        assert!(error.is_cancelled());

        {
            let inner = runtime.runs.lock();
            let admitted = inner
                .records
                .values()
                .find(|record| record.run_id.starts_with("run-"))
                .unwrap();
            assert_eq!(admitted.status, RunState::Cancelled);
            assert!(
                !inner
                    .queues
                    .get(session.as_str())
                    .is_some_and(|queue| queue.iter().any(|run_id| run_id == &admitted.run_id))
            );
        }
        assert!(
            runtime
                .runs
                .register(run_record("run-after-disconnect", session.as_str()))
                .is_ok(),
            "the disconnected request must release the session's last pending slot"
        );
    }

    #[tokio::test]
    async fn panic_inside_execute_run_settles_failure_and_releases_slots() {
        let runtime = build_runtime_for_test_with_options(
            Arc::new(PanickingRunAgent),
            Arc::new(Mutex::new(
                PairingGate::new(b"panicking-run-pairing").unwrap(),
            )),
            TestRouterOptions::default(),
        )
        .unwrap();
        let session = SessionId("runs-panic".to_owned());
        let cancel = runtime
            .runs
            .register(run_record("run-panic", session.as_str()))
            .unwrap();
        let executing = tokio::spawn(execute_run(
            Arc::clone(&runtime),
            "run-panic".to_owned(),
            session.clone(),
            "panic".to_owned(),
            test_approval_context(),
            cancel,
        ));

        let error = executing.await.unwrap_err();
        assert!(error.is_panic());
        assert_eq!(
            run_status(&runtime.runs, "run-panic"),
            Some(RunState::Failed)
        );
        assert!(!runtime.runs.lock().active.contains_key(session.as_str()));
        for index in 0..MAX_PENDING_RUNS_PER_SESSION {
            assert!(
                runtime
                    .runs
                    .register(run_record(&format!("run-room-{index}"), session.as_str()))
                    .is_ok(),
                "the failed task must not retain a pending slot"
            );
        }
    }

    #[tokio::test]
    async fn execution_deadline_cancels_stalled_turn_and_releases_slots() {
        let (started_tx, mut started_rx) = tokio::sync::mpsc::unbounded_channel();
        let (cancelled_tx, mut cancelled_rx) = tokio::sync::mpsc::unbounded_channel();
        let runtime = build_runtime_for_test_with_options(
            Arc::new(StalledTurnAgent {
                started: started_tx,
                cancelled: cancelled_tx,
            }),
            Arc::new(Mutex::new(
                PairingGate::new(b"stalled-run-pairing").unwrap(),
            )),
            TestRouterOptions {
                max_concurrent_turns_global: 1,
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        runtime
            .runs
            .set_execution_timeout(Duration::from_millis(50));
        let session = SessionId("runs-execution-deadline".to_owned());
        let cancel = runtime
            .runs
            .register(run_record("run-deadline", session.as_str()))
            .unwrap();
        let executing = tokio::spawn(execute_run(
            Arc::clone(&runtime),
            "run-deadline".to_owned(),
            session.clone(),
            "stall".to_owned(),
            test_approval_context(),
            cancel,
        ));

        receive(&mut started_rx).await;
        let failed = wait_for_run_state(&runtime.runs, "run-deadline", RunState::Failed).await;
        assert_eq!(
            failed.error.as_deref(),
            Some("run exceeded its execution deadline")
        );
        // A deadline-killed run names its own death: the terminal state is a
        // timeout, not a plain failure.
        assert_eq!(failed.end_reason, Some(EndReason::TimedOut));
        executing.await.unwrap();
        assert!(!runtime.controls.has_active_turn(&session));
        assert!(!runtime.runs.lock().active.contains_key(session.as_str()));
        assert_eq!(
            runtime.turn_permits.available_permits(),
            1,
            "the execution deadline must release the global turn permit"
        );
        receive(&mut cancelled_rx).await;
        for index in 0..MAX_PENDING_RUNS_PER_SESSION {
            assert!(
                runtime
                    .runs
                    .register(run_record(&format!("run-room-{index}"), session.as_str()))
                    .is_ok(),
                "the timed-out run must not retain a pending slot"
            );
        }
    }

    #[tokio::test]
    async fn a_system_stop_stamps_a_system_abort_end_reason() {
        let (started_tx, mut started_rx) = tokio::sync::mpsc::unbounded_channel();
        let runtime = build_runtime_for_test_with_options(
            Arc::new(CancelledOnStopAgent {
                started: started_tx,
            }),
            Arc::new(Mutex::new(
                PairingGate::new(b"system-stop-run-pairing").unwrap(),
            )),
            TestRouterOptions {
                max_concurrent_turns_global: 1,
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let session = SessionId("runs-system-stop".to_owned());
        let cancel = runtime
            .runs
            .register(run_record("run-system-stop", session.as_str()))
            .unwrap();
        let executing = tokio::spawn(execute_run(
            Arc::clone(&runtime),
            "run-system-stop".to_owned(),
            session.clone(),
            "stop me".to_owned(),
            test_approval_context(),
            cancel,
        ));

        receive(&mut started_rx).await;
        // The gateway, not the caller, stopped the turn.
        assert!(runtime.controls.cancel_system(&session));
        let cancelled =
            wait_for_run_state(&runtime.runs, "run-system-stop", RunState::Cancelled).await;
        assert_eq!(cancelled.end_reason, Some(EndReason::SystemAborted));
        assert_eq!(
            cancelled.turn_outcome,
            Some(ClassifiedTurnOutcome::Interrupted)
        );
        executing.await.unwrap();
        assert!(!runtime.controls.has_active_turn(&session));
        assert_eq!(runtime.turn_permits.available_permits(), 1);
    }

    #[tokio::test]
    async fn create_run_rechecks_a_turn_that_starts_during_session_creation() {
        let (started_tx, mut started_rx) = tokio::sync::mpsc::unbounded_channel();
        let (release_tx, release_rx) = watch::channel(false);
        let runtime = gated_create_runtime(started_tx, release_rx);
        let session = SessionId("runs-recheck-after-create".to_owned());
        let request = tokio::spawn(create_run(
            axum::extract::State(Arc::clone(&runtime)),
            run_headers(),
            Bytes::from(
                json!({"input": "wait for me", "session_id": session.as_str()}).to_string(),
            ),
        ));
        assert_eq!(receive(&mut started_rx).await, session.as_str());

        let (_cancel, active) = runtime.controls.begin(session.clone()).unwrap();
        release_tx.send(true).unwrap();
        let response = request.await.unwrap();
        assert_eq!(response.status(), StatusCode::ACCEPTED);
        let bytes = axum::body::to_bytes(response.into_body(), RUNS_BODY_LIMIT_BYTES)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["status"], "queued");
        drop(active);
    }

    #[tokio::test]
    async fn input_with_extra_fields_falls_back_from_steer_to_queue() {
        let (prompt_tx, mut prompt_rx) = tokio::sync::mpsc::unbounded_channel();
        let (steer_tx, mut steer_rx) = tokio::sync::mpsc::unbounded_channel();
        let (gate_tx, gate_rx) = watch::channel(false);
        let runtime = probe_runtime(prompt_tx, steer_tx, gate_rx, TestRouterOptions::default());
        let session = SessionId("runs-lossy-steer".to_owned());
        let (status, first) = post_run_direct(
            &runtime,
            json!({
                "input": "head turn",
                "session_id": session.as_str(),
                "run_owner_scope": "scope-steer"
            }),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED);
        let first_run = first["run_id"].as_str().unwrap().to_owned();
        assert_eq!(receive(&mut prompt_rx).await, "head turn");

        let (status, queued) = post_run_direct(
            &runtime,
            json!({
                "input": {
                    "text": "payload must survive",
                    "media": [{"kind": "image", "id": "media-1"}]
                },
                "session_id": session.as_str(),
                "if_busy": "steer",
                "run_owner_scope": "scope-steer"
            }),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED);
        assert_eq!(queued["status"], "queued");
        assert_eq!(queued["delivery"], "queued");
        assert!(steer_rx.try_recv().is_err());
        let queued_run = queued["run_id"].as_str().unwrap().to_owned();

        gate_tx.send(true).unwrap();
        wait_for_run_state(&runtime.runs, &first_run, RunState::Completed).await;
        assert_eq!(receive(&mut prompt_rx).await, "payload must survive");
        let completed = wait_for_run_state(&runtime.runs, &queued_run, RunState::Completed).await;
        assert_eq!(
            completed.output.as_deref(),
            Some("reply:payload must survive")
        );
    }

    #[tokio::test]
    async fn if_busy_steer_delivers_live_text_once_and_never_reinjects_it() {
        let (prompt_tx, mut prompt_rx) = tokio::sync::mpsc::unbounded_channel();
        let (steer_tx, mut steer_rx) = tokio::sync::mpsc::unbounded_channel();
        let (gate_tx, gate_rx) = watch::channel(false);
        let runtime = probe_runtime(prompt_tx, steer_tx, gate_rx, TestRouterOptions::default());
        let session = SessionId("runs-steer-once".to_owned());

        let (status, first) = post_run_direct(
            &runtime,
            json!({
                "input": "first turn",
                "session_id": session.as_str(),
                "run_owner_scope": "scope-steer",
            }),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED);
        assert_eq!(first["status"], "started");
        let first_run = first["run_id"].as_str().unwrap().to_owned();
        assert_eq!(receive(&mut prompt_rx).await, "first turn");

        let (status, steered) = post_run_direct(
            &runtime,
            json!({
                "input": "steer me",
                "session_id": session.as_str(),
                "if_busy": "steer",
                "run_owner_scope": "scope-steer",
            }),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED);
        assert_eq!(steered["status"], "steered");
        assert_eq!(steered["delivery"], "steered");
        assert_eq!(receive(&mut steer_rx).await, "steer me");
        assert!(steer_rx.try_recv().is_err());
        let steered_run = steered["run_id"].as_str().unwrap().to_owned();
        wait_for_run_state(&runtime.runs, &steered_run, RunState::Completed).await;

        gate_tx.send(true).unwrap();
        wait_for_run_state(&runtime.runs, &first_run, RunState::Completed).await;
        // The live handoff is recorded as read, not as still pending.
        let evidence = runtime.controls.last_steer_evidence(&session);
        assert_eq!(evidence.len(), 1);
        assert!(
            evidence
                .values()
                .all(|state| *state == SteerEvidence::Consumed)
        );

        let (status, second) = post_run_direct(
            &runtime,
            json!({
                "input": "second turn",
                "session_id": session.as_str(),
                "run_owner_scope": "scope-steer",
            }),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED);
        assert_eq!(second["status"], "started");
        let second_run = second["run_id"].as_str().unwrap().to_owned();
        let second_prompt = receive(&mut prompt_rx).await;
        assert_eq!(second_prompt, "second turn");
        assert!(!second_prompt.contains("Additional user steering"));
        assert!(!second_prompt.contains("steer me"));
        assert!(steer_rx.try_recv().is_err());
        wait_for_run_state(&runtime.runs, &second_run, RunState::Completed).await;
    }

    #[tokio::test]
    async fn live_steer_handoff_never_reenters_the_next_turn() {
        let (prompt_tx, mut prompt_rx) = tokio::sync::mpsc::unbounded_channel();
        let (steer_tx, mut steer_rx) = tokio::sync::mpsc::unbounded_channel();
        let (gate_tx, gate_rx) = watch::channel(false);
        let runtime = probe_runtime(prompt_tx, steer_tx, gate_rx, TestRouterOptions::default());
        let session = SessionId("live-steer-next-turn".to_owned());

        let first = tokio::spawn(run_controlled_turn(
            Arc::clone(&runtime.agent),
            Arc::clone(&runtime.controls),
            session.clone(),
            "first turn".to_owned(),
            None,
        ));
        assert_eq!(receive(&mut prompt_rx).await, "first turn");
        assert!(queue_ws_steering(&runtime, &session, "ws steer").unwrap());
        assert_eq!(receive(&mut steer_rx).await, "ws steer");
        assert!(steer_rx.try_recv().is_err());

        gate_tx.send(true).unwrap();
        let completed = first.await.unwrap().unwrap();
        assert_eq!(completed.content, "reply:first turn");
        let evidence = runtime.controls.last_steer_evidence(&session);
        assert_eq!(evidence.len(), 1);
        assert!(
            evidence
                .values()
                .all(|state| *state == SteerEvidence::Consumed)
        );

        let second = tokio::spawn(run_controlled_turn(
            Arc::clone(&runtime.agent),
            Arc::clone(&runtime.controls),
            session.clone(),
            "second turn".to_owned(),
            None,
        ));
        let second_prompt = receive(&mut prompt_rx).await;
        assert_eq!(second_prompt, "second turn");
        assert!(!second_prompt.contains("Additional user steering"));
        assert!(!second_prompt.contains("ws steer"));
        assert!(steer_rx.try_recv().is_err());
        assert_eq!(second.await.unwrap().unwrap().content, "reply:second turn");
    }

    #[tokio::test]
    async fn generation_bound_steer_never_injects_into_a_replacement_turn() {
        let (prompt_tx, mut prompt_rx) = tokio::sync::mpsc::unbounded_channel();
        let (steer_tx, mut steer_rx) = tokio::sync::mpsc::unbounded_channel();
        let (gate_tx, gate_rx) = watch::channel(false);
        let runtime = probe_runtime(prompt_tx, steer_tx, gate_rx, TestRouterOptions::default());
        let session = SessionId("runs-steer-generation".to_owned());

        let first = observed_turn(&runtime, &session, &mut prompt_rx, "first turn").await;
        let first_generation = runtime.controls.running_generation(&session).unwrap();

        // The exact observed generation takes the text.
        assert_eq!(
            queue_ws_steering_for_generation(
                &runtime,
                &session,
                "steer the observed turn",
                first_generation
            )
            .unwrap(),
            SteerHandoff::Delivered
        );
        assert_eq!(receive(&mut steer_rx).await, "steer the observed turn");

        gate_tx.send(true).unwrap();
        first.await.unwrap().unwrap();
        gate_tx.send(false).unwrap();
        let second = observed_turn(&runtime, &session, &mut prompt_rx, "second turn").await;
        let second_generation = runtime.controls.running_generation(&session).unwrap();
        assert_ne!(first_generation, second_generation);

        // The stale generation is refused instead of steering the replacement.
        assert_eq!(
            queue_ws_steering_for_generation(&runtime, &session, "stale steer", first_generation)
                .unwrap(),
            SteerHandoff::Rotated
        );
        assert!(steer_rx.try_recv().is_err());

        // The refused admission never reaches a later turn either.
        gate_tx.send(true).unwrap();
        second.await.unwrap().unwrap();
        gate_tx.send(false).unwrap();
        let third = observed_turn(&runtime, &session, &mut prompt_rx, "third turn").await;
        gate_tx.send(true).unwrap();
        third.await.unwrap().unwrap();
        gate_tx.send(false).unwrap();
        assert!(steer_rx.try_recv().is_err());

        // With no turn running, the handoff reports it and withdraws.
        assert_eq!(
            queue_ws_steering_for_generation(&runtime, &session, "nobody home", second_generation)
                .unwrap(),
            SteerHandoff::NotRunning
        );
        let fourth = observed_turn(&runtime, &session, &mut prompt_rx, "fourth turn").await;
        gate_tx.send(true).unwrap();
        fourth.await.unwrap().unwrap();
        assert!(steer_rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn steered_run_reports_rotation_instead_of_joining_a_replacement_turn() {
        let (prompt_tx, mut prompt_rx) = tokio::sync::mpsc::unbounded_channel();
        let (steer_tx, mut steer_rx) = tokio::sync::mpsc::unbounded_channel();
        let (gate_tx, gate_rx) = watch::channel(false);
        let runtime = probe_runtime(prompt_tx, steer_tx, gate_rx, TestRouterOptions::default());
        let session = SessionId("runs-rotation-409".to_owned());

        let first = observed_turn(&runtime, &session, &mut prompt_rx, "first turn").await;
        let first_generation = runtime.controls.running_generation(&session).unwrap();
        let first_run = format!("run-{first_generation}-observed");
        // Register the record the way `create_run` would, then settle the
        // observed turn before the steer is delivered: the replacement turn
        // belongs to another caller, so the run must fail closed with 409.
        let cancel = runtime
            .runs
            .register(run_record(&first_run, session.as_str()))
            .unwrap();
        gate_tx.send(true).unwrap();
        first.await.unwrap().unwrap();
        gate_tx.send(false).unwrap();
        let replacement = observed_turn(&runtime, &session, &mut prompt_rx, "second turn").await;
        assert_ne!(
            runtime.controls.running_generation(&session).unwrap(),
            first_generation
        );

        let response = deliver_steered_run(
            &runtime,
            &first_run,
            &session,
            "late steer".to_owned(),
            TurnApprovalContext {
                principal: "test-principal".to_owned(),
                turn_id: String::new(),
                display_kind: None,
                committed_surface: None,
            },
            cancel,
            first_generation,
        )
        .unwrap_err();
        assert_coded(response, StatusCode::CONFLICT, "busy_turn_rotated").await;
        assert_eq!(
            run_status(&runtime.runs, &first_run),
            Some(RunState::Failed)
        );
        assert!(steer_rx.try_recv().is_err());
        gate_tx.send(true).unwrap();
        replacement.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn a_withdrawn_run_never_performs_side_effects_or_rewrites_cancellation() {
        let (prompt_tx, mut prompt_rx) = tokio::sync::mpsc::unbounded_channel();
        let (steer_tx, mut steer_rx) = tokio::sync::mpsc::unbounded_channel();
        let (gate_tx, gate_rx) = watch::channel(false);
        let runtime = probe_runtime(prompt_tx, steer_tx, gate_rx, TestRouterOptions::default());
        let session = SessionId("runs-withdrawn-side-effects".to_owned());

        // A running head turn the withdrawn runs would have steered or
        // interrupted.
        let head = observed_turn(&runtime, &session, &mut prompt_rx, "head turn").await;
        let head_generation = runtime.controls.running_generation(&session).unwrap();

        // The steer delivery of a withdrawn run joins no turn at all.
        let steer_run = "run-withdrawn-steer".to_owned();
        let steer_cancel = runtime
            .runs
            .register(run_record(&steer_run, session.as_str()))
            .unwrap();
        let withdrawn = runtime.runs.withdraw(&steer_run, "").unwrap().unwrap();
        assert_eq!(withdrawn.status, RunState::Cancelled);
        let response = deliver_steered_run(
            &runtime,
            &steer_run,
            &session,
            "never delivered".to_owned(),
            TurnApprovalContext {
                principal: "test-principal".to_owned(),
                turn_id: String::new(),
                display_kind: None,
                committed_surface: None,
            },
            steer_cancel,
            head_generation,
        )
        .unwrap_err();
        assert_coded(response, StatusCode::CONFLICT, "run_cancelled").await;
        assert!(steer_rx.try_recv().is_err());
        assert_eq!(
            runtime.controls.running_generation(&session),
            Some(head_generation)
        );
        // A late completion can never rewrite the withdrawal.
        runtime.runs.finish(
            &steer_run,
            RunState::Completed,
            Some("late".to_owned()),
            None,
            None,
        );
        assert_eq!(
            run_status(&runtime.runs, &steer_run),
            Some(RunState::Cancelled)
        );

        // The interrupt delivery of a withdrawn run stops no turn and
        // spawns nothing.
        let interrupt_run = "run-withdrawn-interrupt".to_owned();
        let interrupt_cancel = runtime
            .runs
            .register(run_record(&interrupt_run, session.as_str()))
            .unwrap();
        runtime.runs.withdraw(&interrupt_run, "").unwrap().unwrap();
        let response = deliver_admitted_run(
            &runtime,
            &interrupt_run,
            &session,
            "never run".to_owned(),
            TurnApprovalContext {
                principal: "test-principal".to_owned(),
                turn_id: String::new(),
                display_kind: None,
                committed_surface: None,
            },
            interrupt_cancel,
            Some(BusyOutcome {
                delivery: RunDelivery::Interrupted,
                steer_text: None,
                head_generation: Some(head_generation),
                head_run_id: Some("run-head".to_owned()),
            }),
            true,
        )
        .unwrap_err();
        assert_coded(response, StatusCode::CONFLICT, "run_cancelled").await;
        assert_eq!(
            runtime.controls.running_generation(&session),
            Some(head_generation),
            "the head turn was never interrupted for a withdrawn run"
        );
        assert!(prompt_rx.try_recv().is_err());
        assert_eq!(
            run_status(&runtime.runs, &interrupt_run),
            Some(RunState::Cancelled)
        );

        // The head turn finishes untouched, exactly where it started.
        gate_tx.send(true).unwrap();
        head.await.unwrap().unwrap();
        assert!(steer_rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn cancel_run_withdraws_interrupted_and_fallback_runs_while_queued() {
        let (prompt_tx, mut prompt_rx) = tokio::sync::mpsc::unbounded_channel();
        let (steer_tx, _steer_rx) = tokio::sync::mpsc::unbounded_channel();
        let (_gate_tx, gate_rx) = watch::channel(false);
        let runtime = probe_runtime(prompt_tx, steer_tx, gate_rx, TestRouterOptions::default());
        let session = SessionId("runs-cancel-after-dispatch".to_owned());
        let (_head_cancel, active) = runtime.controls.begin(session.clone()).unwrap();
        let generation = runtime.controls.running_generation(&session).unwrap();

        for (run_id, expected_generation, expected_status) in [
            ("run-cancel-interrupted", generation, "interrupted"),
            (
                "run-cancel-fallback",
                generation.saturating_add(1),
                "queued",
            ),
        ] {
            let mut record = run_record(run_id, session.as_str());
            record.delivery = Some(RunDelivery::Queued);
            let cancel = runtime.runs.register(record).unwrap();
            let delivery = deliver_admitted_run(
                &runtime,
                run_id,
                &session,
                "cancel after dispatch".to_owned(),
                test_approval_context(),
                cancel,
                Some(BusyOutcome {
                    delivery: RunDelivery::Interrupted,
                    steer_text: None,
                    head_generation: Some(expected_generation),
                    head_run_id: Some("head-run".to_owned()),
                }),
                true,
            )
            .unwrap();
            assert_eq!(delivery, expected_status);
            assert_eq!(run_status(&runtime.runs, run_id), Some(RunState::Queued));
            assert!(!runtime.runs.lock().direct_dispatches.contains(run_id));

            let response = cancel_run(
                axum::extract::State(Arc::clone(&runtime)),
                run_headers(),
                AxumPath(run_id.to_owned()),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(run_status(&runtime.runs, run_id), Some(RunState::Cancelled));
        }

        drop(active);
        tokio::time::sleep(RUN_IDLE_POLL * 2).await;
        assert!(prompt_rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn interrupted_run_starts_before_previously_queued_runs() {
        let (prompt_tx, mut prompt_rx) = tokio::sync::mpsc::unbounded_channel();
        let (steer_tx, _steer_rx) = tokio::sync::mpsc::unbounded_channel();
        let (gate_tx, gate_rx) = watch::channel(false);
        let runtime = probe_runtime(prompt_tx, steer_tx, gate_rx, TestRouterOptions::default());
        let session = SessionId("runs-interrupt-priority".to_owned());
        let (_head_cancel, active) = runtime.controls.begin(session.clone()).unwrap();
        let generation = runtime.controls.running_generation(&session).unwrap();

        for (run_id, prompt) in [
            ("run-fifo-1", "first queued"),
            ("run-fifo-2", "second queued"),
        ] {
            let mut record = run_record(run_id, session.as_str());
            record.delivery = Some(RunDelivery::Queued);
            let cancel = runtime.runs.register(record).unwrap();
            spawn_run(
                &runtime,
                run_id,
                &session,
                prompt.to_owned(),
                test_approval_context(),
                cancel,
            );
        }
        tokio::task::yield_now().await;

        let interrupt_id = "run-interrupt-next";
        let mut interrupt = run_record(interrupt_id, session.as_str());
        interrupt.delivery = Some(RunDelivery::Interrupted);
        let cancel = runtime.runs.register(interrupt).unwrap();
        let delivery = deliver_admitted_run(
            &runtime,
            interrupt_id,
            &session,
            "interrupt next".to_owned(),
            test_approval_context(),
            cancel,
            Some(BusyOutcome {
                delivery: RunDelivery::Interrupted,
                steer_text: None,
                head_generation: Some(generation),
                head_run_id: Some("head-run".to_owned()),
            }),
            true,
        )
        .unwrap();
        assert_eq!(delivery, "interrupted");
        {
            let inner = runtime.runs.lock();
            let ordered = inner
                .queues
                .get(session.as_str())
                .unwrap()
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>();
            assert_eq!(ordered, vec![interrupt_id, "run-fifo-1", "run-fifo-2"]);
        }

        drop(active);
        assert_eq!(receive(&mut prompt_rx).await, "interrupt next");
        assert!(prompt_rx.try_recv().is_err());
        gate_tx.send(true).unwrap();
        assert_eq!(receive(&mut prompt_rx).await, "first queued");
        assert_eq!(receive(&mut prompt_rx).await, "second queued");
        for run_id in [interrupt_id, "run-fifo-1", "run-fifo-2"] {
            wait_for_run_state(&runtime.runs, run_id, RunState::Completed).await;
        }
    }

    #[tokio::test]
    async fn queued_run_waits_across_an_intervening_turn_and_starts() {
        let (prompt_tx, mut prompt_rx) = tokio::sync::mpsc::unbounded_channel();
        let (steer_tx, _steer_rx) = tokio::sync::mpsc::unbounded_channel();
        let (gate_tx, gate_rx) = watch::channel(false);
        let runtime = probe_runtime(
            prompt_tx,
            steer_tx,
            gate_rx,
            TestRouterOptions {
                max_concurrent_turns_global: 1,
                ..TestRouterOptions::default()
            },
        );
        let session = SessionId("runs-contention".to_owned());

        // Another surface holds the session first.
        let intervening = tokio::spawn(run_controlled_turn(
            Arc::clone(&runtime.agent),
            Arc::clone(&runtime.controls),
            session.clone(),
            "intervening turn".to_owned(),
            None,
        ));
        assert_eq!(receive(&mut prompt_rx).await, "intervening turn");

        // Hold the only global turn permit so the queued run cannot start even
        // after the session's first turn ends.
        let held_permit = Arc::clone(&runtime.turn_permits)
            .acquire_owned()
            .await
            .unwrap();
        let cancel = runtime
            .runs
            .register(run_record("run-queued", session.as_str()))
            .unwrap();
        let queued = tokio::spawn(execute_run(
            Arc::clone(&runtime),
            "run-queued".to_owned(),
            session.clone(),
            "queued turn".to_owned(),
            TurnApprovalContext {
                principal: "test-principal".to_owned(),
                turn_id: String::new(),
                display_kind: None,
                committed_surface: None,
            },
            cancel,
        ));

        gate_tx.send(true).unwrap();
        intervening.await.unwrap().unwrap();
        assert!(!runtime.controls.has_active_turn(&session));

        // Let the queued run observe the now-idle session and reach its
        // permit wait before another turn takes the session. Without this
        // ordering the run would still be asleep on the session check and
        // would never exercise the start race.
        tokio::time::sleep(RUN_IDLE_POLL * 2).await;

        // While the queued run waits for the permit, a second turn takes the
        // session. The queued run must wait for it instead of failing.
        let (second_cancel, second_turn) = runtime.controls.begin(session.clone()).unwrap();
        drop(second_cancel);
        drop(held_permit);

        let mut premature = None;
        for _ in 0..25 {
            tokio::time::sleep(Duration::from_millis(10)).await;
            let status = run_status(&runtime.runs, "run-queued");
            if status != Some(RunState::Queued) {
                premature = status;
                break;
            }
        }
        assert_eq!(
            premature, None,
            "a queued run must keep waiting while another turn owns the session"
        );
        assert!(prompt_rx.try_recv().is_err());

        drop(second_turn);
        assert_eq!(receive(&mut prompt_rx).await, "queued turn");
        queued.await.unwrap();
        let completed = wait_for_run_state(&runtime.runs, "run-queued", RunState::Completed).await;
        assert_eq!(completed.output.as_deref(), Some("reply:queued turn"));
    }

    async fn post_run(fixture: &RunsFixture, body: Value) -> reqwest::Response {
        test_client()
            .post(format!("{}/v1/runs", fixture.base))
            .bearer_auth("runs-token")
            .json(&body)
            .send()
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn http_rejects_unknown_or_non_string_if_busy_before_admission() {
        let fixture = runs_fixture().await;
        for invalid in [
            json!("reject"),
            json!("Queue"),
            json!(3),
            json!({"policy": "queue"}),
        ] {
            let response = post_run(&fixture, json!({"input": "hello", "if_busy": invalid})).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{invalid}");
            let body: Value = response.json().await.unwrap();
            assert_eq!(body["error"]["code"], "invalid_if_busy");
            assert_eq!(
                body["error"]["message"],
                "'if_busy' must be one of: queue, steer, interrupt"
            );
        }
        // Nothing was admitted by the rejected requests.
        let response = post_run(&fixture, json!({"input": "", "if_busy": "queue"})).await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["error"]["code"], "invalid_input");

        // The run submission body must be JSON.
        let response = test_client()
            .post(format!("{}/v1/runs", fixture.base))
            .bearer_auth("runs-token")
            .body("{\"input\":\"plain text body\"}")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
    }

    #[tokio::test]
    async fn http_accepts_a_run_and_reports_started_or_queued_delivery() {
        let fixture = runs_fixture().await;
        let response = post_run(&fixture, json!({"input": "first run"})).await;
        assert_eq!(response.status(), StatusCode::ACCEPTED);
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["object"], "hermes.run");
        assert_eq!(body["status"], "started");
        assert!(body.get("delivery").is_none());

        // A held turn makes the next run wait; `if_busy: queue` says so.
        let held_session = SessionId("runs-held".to_owned());
        let (_cancel, active) = fixture.controls.begin(held_session.clone()).unwrap();
        let response = post_run(
            &fixture,
            json!({
                "input": "second run",
                "session_id": held_session.as_str(),
                "if_busy": "queue"
            }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::ACCEPTED);
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["status"], "queued");
        assert_eq!(body["delivery"], "queued");

        // A steer from a caller that does not own the running turn stays queued.
        let response = post_run(
            &fixture,
            json!({
                "input": "foreign steer",
                "session_id": held_session.as_str(),
                "if_busy": "steer",
                "run_owner_scope": "scope-foreign"
            }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::ACCEPTED);
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["delivery"], "queued");

        drop(active);
    }

    #[tokio::test]
    async fn http_run_admission_maps_pending_caps_to_429() {
        let (prompt_tx, _prompt_rx) = tokio::sync::mpsc::unbounded_channel();
        let (steer_tx, _steer_rx) = tokio::sync::mpsc::unbounded_channel();
        let (_gate_tx, gate_rx) = watch::channel(false);
        let runtime = probe_runtime(prompt_tx, steer_tx, gate_rx, TestRouterOptions::default());
        let session = SessionId("runs-cap-session".to_owned());

        // The per-session cap refuses before anything is spawned for the run.
        for index in 0..MAX_PENDING_RUNS_PER_SESSION {
            runtime
                .runs
                .register(run_record(&format!("run-capped-{index}"), session.as_str()))
                .unwrap();
        }
        let (status, body) = post_run_direct(
            &runtime,
            json!({
                "input": "over the session cap",
                "session_id": session.as_str(),
            }),
        )
        .await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(body["error"]["code"], "too_many_runs");

        // The gateway-wide cap refuses for a session of its own, too.
        for index in MAX_PENDING_RUNS_PER_SESSION..MAX_PENDING_RUNS {
            let spread = format!("session-fill-{}", index % 4);
            runtime
                .runs
                .register(run_record(&format!("run-fill-{index}"), &spread))
                .unwrap();
        }
        let (status, body) = post_run_direct(
            &runtime,
            json!({
                "input": "over the gateway cap",
                "session_id": "runs-cap-global",
            }),
        )
        .await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(body["error"]["code"], "too_many_runs");
        assert_eq!(
            run_status(&runtime.runs, "run-capped-0"),
            Some(RunState::Queued),
            "a refused request must not disturb the pending runs it caps"
        );
    }

    #[tokio::test]
    async fn auto_created_sessions_are_capped_without_durable_rows() {
        let runtime = build_runtime_for_test_with_options(
            Arc::new(MockRunAgent),
            Arc::new(Mutex::new(
                PairingGate::new(b"auto-session-quota-pairing").unwrap(),
            )),
            TestRouterOptions::default(),
        )
        .unwrap();
        runtime.runs.set_auto_session_limit(2);

        for prompt in ["first auto session", "second auto session"] {
            let (status, body) = post_run_direct(&runtime, json!({ "input": prompt })).await;
            assert_eq!(status, StatusCode::ACCEPTED, "{body}");
        }
        let durable_before = runtime.store.list_sessions(100, 0).unwrap().len();
        assert_eq!(durable_before, 2);
        assert_eq!(runtime.runs.auto_session_count(), 2);

        let (status, body) =
            post_run_direct(&runtime, json!({ "input": "over the session quota" })).await;
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(body["error"]["code"], "too_many_sessions");
        assert_eq!(
            runtime.runs.auto_session_count(),
            2,
            "a refused request must not consume or leak a reservation"
        );
        assert_eq!(
            runtime.store.list_sessions(100, 0).unwrap().len(),
            durable_before,
            "a refused auto-created session must not reach storage"
        );
        let failed_session = {
            let inner = runtime.runs.lock();
            inner
                .records
                .values()
                .find(|record| record.status == RunState::Failed)
                .map(|record| record.session_id.clone())
                .unwrap()
        };
        assert!(
            runtime
                .store
                .get_session(&SessionId(failed_session))
                .unwrap()
                .is_none(),
            "the refused generated session must not have a durable row"
        );

        // Explicit sessions do not consume the auto-created quota and keep
        // working after that quota is exhausted.
        let explicit = SessionId("explicit-session".to_owned());
        let (status, body) = post_run_direct(
            &runtime,
            json!({ "input": "explicit session", "session_id": explicit.as_str() }),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED, "{body}");
        assert!(runtime.store.get_session(&explicit).unwrap().is_some());
        assert_eq!(runtime.runs.auto_session_count(), 2);
        let durable_after_explicit = runtime.store.list_sessions(100, 0).unwrap().len();
        assert_eq!(durable_after_explicit, durable_before + 1);

        let (status, body) = post_run_direct(
            &runtime,
            json!({ "input": "explicit session again", "session_id": explicit.as_str() }),
        )
        .await;
        assert_eq!(status, StatusCode::ACCEPTED, "{body}");
        assert_eq!(runtime.runs.auto_session_count(), 2);
        assert_eq!(
            runtime.store.list_sessions(100, 0).unwrap().len(),
            durable_after_explicit,
            "an existing explicit session creates no additional row"
        );
    }

    #[tokio::test]
    async fn run_session_id_fails_closed_on_an_invalid_header() {
        let request = |session_id: Option<&str>| RunRequest {
            input: Some(json!("hello")),
            prompt: None,
            session_id: session_id.map(str::to_owned),
            if_busy: None,
            run_owner_scope: None,
        };

        // A present header must be valid; it never silently falls back.
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-hermes-session-id",
            axum::http::HeaderValue::from_static("bad session!"),
        );
        let refusal = run_session_id(&headers, &request(None)).unwrap_err();
        assert_coded(refusal, StatusCode::BAD_REQUEST, "invalid_session_id").await;

        let mut headers = HeaderMap::new();
        headers.insert(
            "x-hermes-session-id",
            axum::http::HeaderValue::from_static("current"),
        );
        let refusal = run_session_id(&headers, &request(None)).unwrap_err();
        assert_coded(refusal, StatusCode::BAD_REQUEST, "invalid_session_id").await;

        // Non-UTF-8 header values are rejected the same way.
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-hermes-session-id",
            axum::http::HeaderValue::from_bytes(&[0xff]).unwrap(),
        );
        let refusal = run_session_id(&headers, &request(None)).unwrap_err();
        assert_coded(refusal, StatusCode::BAD_REQUEST, "invalid_session_id").await;

        // A valid header still wins over the body, and body-only requests
        // and generated identifiers behave as before.
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-hermes-session-id",
            axum::http::HeaderValue::from_static("session-header"),
        );
        let session = run_session_id(&headers, &request(Some("session-body"))).unwrap();
        assert_eq!(session.as_str(), "session-header");
        let session = run_session_id(&HeaderMap::new(), &request(Some(" session-body "))).unwrap();
        assert_eq!(session.as_str(), "session-body");
        let session = run_session_id(&HeaderMap::new(), &request(None)).unwrap();
        assert!(valid_session_id(session.as_str()));
        let refusal = run_session_id(&HeaderMap::new(), &request(Some("bad id!"))).unwrap_err();
        assert_coded(refusal, StatusCode::BAD_REQUEST, "invalid_session_id").await;
    }

    #[tokio::test]
    async fn blank_sessions_and_duplicate_identity_headers_are_rejected() {
        let request = |session_id: Option<&str>| RunRequest {
            input: Some(json!("hello")),
            prompt: None,
            session_id: session_id.map(str::to_owned),
            if_busy: None,
            run_owner_scope: None,
        };
        for blank in ["", " ", " \t\n"] {
            let refusal = run_session_id(&HeaderMap::new(), &request(Some(blank))).unwrap_err();
            assert_coded(refusal, StatusCode::BAD_REQUEST, "invalid_session_id").await;
        }

        let mut session_headers = HeaderMap::new();
        session_headers.append(
            "x-hermes-session-id",
            axum::http::HeaderValue::from_static("session-a"),
        );
        session_headers.append(
            "x-hermes-session-id",
            axum::http::HeaderValue::from_static("session-b"),
        );
        let refusal = run_session_id(&session_headers, &request(None)).unwrap_err();
        assert_coded(refusal, StatusCode::BAD_REQUEST, "invalid_session_id").await;

        let mut scope_headers = HeaderMap::new();
        scope_headers.append(
            "x-hermes-run-owner-scope",
            axum::http::HeaderValue::from_static("scope-a"),
        );
        scope_headers.append(
            "x-hermes-run-owner-scope",
            axum::http::HeaderValue::from_static("scope-b"),
        );
        let refusal = header_owner_scope(&scope_headers).unwrap_err();
        assert_coded(refusal, StatusCode::BAD_REQUEST, "invalid_owner_scope").await;
    }

    #[tokio::test]
    async fn unknown_top_level_run_fields_are_rejected_before_admission() {
        let (prompt_tx, _prompt_rx) = tokio::sync::mpsc::unbounded_channel();
        let (steer_tx, _steer_rx) = tokio::sync::mpsc::unbounded_channel();
        let (_gate_tx, gate_rx) = watch::channel(false);
        let runtime = probe_runtime(prompt_tx, steer_tx, gate_rx, TestRouterOptions::default());
        let (status, body) = post_run_direct(
            &runtime,
            json!({"input": "hello", "attachments": [{"id": "must-not-be-ignored"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["code"], "invalid_json");
        assert!(runtime.runs.lock().records.is_empty());
    }

    #[tokio::test]
    async fn owner_scope_header_fails_closed_on_non_utf8_bytes() {
        // A present header that is not valid UTF-8 is a scope the caller
        // tried to present, not an absent one: it fails closed instead of
        // silently downgrading the caller to no scope.
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-hermes-run-owner-scope",
            axum::http::HeaderValue::from_bytes(&[0xff]).unwrap(),
        );
        let refusal = header_owner_scope(&headers).unwrap_err();
        assert_coded(refusal, StatusCode::BAD_REQUEST, "invalid_owner_scope").await;

        // An absent header stays absent, and a valid one is honored.
        assert_eq!(header_owner_scope(&HeaderMap::new()).unwrap(), None);
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-hermes-run-owner-scope",
            axum::http::HeaderValue::from_static("scope-1"),
        );
        assert_eq!(
            header_owner_scope(&headers).unwrap().as_deref(),
            Some("scope-1")
        );
    }

    #[tokio::test]
    async fn cancel_run_refuses_writes_while_the_gateway_shuts_down() {
        let (_shutdown_tx, shutdown) = watch::channel(true);
        let (prompt_tx, _prompt_rx) = tokio::sync::mpsc::unbounded_channel();
        let (steer_tx, _steer_rx) = tokio::sync::mpsc::unbounded_channel();
        let (_gate_tx, gate_rx) = watch::channel(false);
        let runtime = probe_runtime(
            prompt_tx,
            steer_tx,
            gate_rx,
            TestRouterOptions {
                shutdown: Some(shutdown),
                ..TestRouterOptions::default()
            },
        );
        let response = cancel_run(
            axum::extract::State(Arc::clone(&runtime)),
            run_headers(),
            AxumPath("run-shutdown".to_owned()),
        )
        .await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn cancel_run_rejects_cross_site_fetch_metadata() {
        let (prompt_tx, _prompt_rx) = tokio::sync::mpsc::unbounded_channel();
        let (steer_tx, _steer_rx) = tokio::sync::mpsc::unbounded_channel();
        let (_gate_tx, gate_rx) = watch::channel(false);
        let runtime = probe_runtime(prompt_tx, steer_tx, gate_rx, TestRouterOptions::default());
        runtime
            .runs
            .register(run_record("run-csrf", "session-csrf"))
            .unwrap();
        let mut headers = run_headers();
        headers.insert(
            "sec-fetch-site",
            axum::http::HeaderValue::from_static("cross-site"),
        );

        let response = cancel_run(
            axum::extract::State(Arc::clone(&runtime)),
            headers.clone(),
            AxumPath("run-csrf".to_owned()),
        )
        .await;
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
        assert_eq!(
            run_status(&runtime.runs, "run-csrf"),
            Some(RunState::Queued)
        );

        headers.insert(
            "sec-fetch-site",
            axum::http::HeaderValue::from_static("same-origin"),
        );
        let response = cancel_run(
            axum::extract::State(Arc::clone(&runtime)),
            headers,
            AxumPath("run-csrf".to_owned()),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            run_status(&runtime.runs, "run-csrf"),
            Some(RunState::Cancelled)
        );
    }

    #[tokio::test]
    async fn http_cancel_withdraws_a_queued_run_and_refuses_others() {
        let fixture = runs_fixture().await;
        let held_session = SessionId("runs-cancel".to_owned());
        let (_cancel, active) = fixture.controls.begin(held_session.clone()).unwrap();
        let response = post_run(
            &fixture,
            json!({
                "input": "queued run",
                "session_id": held_session.as_str(),
                "if_busy": "queue"
            }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::ACCEPTED);
        let body: Value = response.json().await.unwrap();
        let run_id = body["run_id"].as_str().unwrap().to_owned();

        let response = test_client()
            .post(format!("{}/v1/runs/{run_id}/cancel", fixture.base))
            .bearer_auth("runs-token")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["status"], "cancelled");
        assert_eq!(body["reason"], "withdrawn");

        // Withdrawn runs cannot be withdrawn twice.
        let response = test_client()
            .post(format!("{}/v1/runs/{run_id}/cancel", fixture.base))
            .bearer_auth("runs-token")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::CONFLICT);
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["error"]["code"], "run_not_cancellable");

        drop(active);
        // An unknown run is not cancellable either.
        let response = test_client()
            .post(format!("{}/v1/runs/run-missing/cancel", fixture.base))
            .bearer_auth("runs-token")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::CONFLICT);
    }

    #[tokio::test]
    async fn http_cancel_requires_the_matching_owner_scope() {
        let fixture = runs_fixture().await;
        let held_session = SessionId("runs-cancel-scope".to_owned());
        let (_cancel, active) = fixture.controls.begin(held_session.clone()).unwrap();
        let response = post_run(
            &fixture,
            json!({
                "input": "scoped queued run",
                "session_id": held_session.as_str(),
                "if_busy": "queue",
                "run_owner_scope": "scope-owner"
            }),
        )
        .await;
        assert_eq!(response.status(), StatusCode::ACCEPTED);
        let body: Value = response.json().await.unwrap();
        let run_id = body["run_id"].as_str().unwrap().to_owned();

        // An invalid scope header fails closed instead of being ignored.
        let response = test_client()
            .post(format!("{}/v1/runs/{run_id}/cancel", fixture.base))
            .bearer_auth("runs-token")
            .header(
                "x-hermes-run-owner-scope",
                "x".repeat(MAX_OWNER_SCOPE_BYTES + 1),
            )
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["error"]["code"], "invalid_owner_scope");

        // Without the scope, or with the wrong one, the withdraw is refused.
        for scope in [None, Some("scope-other"), Some(" ")] {
            let mut request = test_client()
                .post(format!("{}/v1/runs/{run_id}/cancel", fixture.base))
                .bearer_auth("runs-token");
            if let Some(scope) = scope {
                request = request.header("x-hermes-run-owner-scope", scope);
            }
            let response = request.send().await.unwrap();
            assert_eq!(response.status(), StatusCode::FORBIDDEN);
            let body: Value = response.json().await.unwrap();
            assert_eq!(body["error"]["code"], "run_owner_mismatch");
        }

        // The matching scope withdraws the queued run.
        let response = test_client()
            .post(format!("{}/v1/runs/{run_id}/cancel", fixture.base))
            .bearer_auth("runs-token")
            .header("x-hermes-run-owner-scope", "scope-owner")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["status"], "cancelled");
        assert_eq!(body["reason"], "withdrawn");

        drop(active);
    }

    #[tokio::test]
    async fn http_capabilities_advertise_the_run_surface() {
        let fixture = runs_fixture().await;
        let body: Value = test_client()
            .get(format!("{}/v1/capabilities", fixture.base))
            .bearer_auth("runs-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let endpoints = body["endpoints"].as_array().unwrap();
        assert!(endpoints.iter().any(|item| item == "/v1/runs"));
        assert!(
            endpoints
                .iter()
                .any(|item| item == "/v1/runs/{run_id}/cancel")
        );
        assert_eq!(body["features"]["run_if_busy"], true);
        assert_eq!(body["features"]["run_cancel"], true);
    }

    #[tokio::test]
    async fn http_requires_authentication_on_the_run_surface() {
        let fixture = runs_fixture().await;
        let response = test_client()
            .post(format!("{}/v1/runs", fixture.base))
            .json(&json!({"input": "unauthenticated"}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }
}
