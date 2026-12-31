//! In-process `AIAgent` adapter for the terminal UI driver.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt::Write as _;
use std::future::Future;
use std::io::Write as _;
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use hermes_agent::{AIAgent, ApprovalHandler, ApprovalRequest, RetryTakebackGuard};
use hermes_core::{
    AgentEvent, ApprovalChoice, ApprovalMode, HermesError, HermesResult, SecretScope, SessionId,
    SessionMetadata, TokenUsage, steer_refusal_error,
};
use hermes_security::approval::PreapprovedRegistry;
use hermes_security::{Redactor, RiskLevel};
use hermes_skills::{RequiredEnvEntry, SECRET_PROMPT_TIMEOUT_S, SecretPromptRun};
use hermes_storage::StateStore;
use hermes_tui::{
    ApprovalsCommand, CANONICAL_REASONING_EFFORTS, DriverFuture, StreamOutput, TuiDriver,
    TuiEventReceiver, WorkerId,
};
use tokio::sync::{Mutex as AsyncMutex, RwLock as AsyncRwLock, broadcast, mpsc, oneshot, watch};
use tokio::task::JoinHandle;

use crate::app::{
    GatewayCronSessionFrame, GatewayCronSessionViewer, scope_turn_reasoning_effort,
    shared_gateway_cron_session_authority, status_event,
};

const EVENT_CAPACITY: usize = 256;

/// Maximum characters of the redacted command preview in approval prompts.
const APPROVAL_PREVIEW_MAX_CHARS: usize = 2048;

/// Maximum characters reserved for approval metadata inside the command preview.
const APPROVAL_METADATA_MAX_CHARS: usize = 512;

/// Maximum serialized bytes kept intact before switching to head+tail bounds.
const APPROVAL_SERIALIZE_FULL_MAX_BYTES: usize = 256 * 1024;

/// Serialized head and tail byte budgets retained once the full-buffer cap is
/// exceeded.
const APPROVAL_SERIALIZE_HEAD_BYTES: usize = 16 * 1024;
const APPROVAL_SERIALIZE_TAIL_BYTES: usize = 16 * 1024;

/// Separator placed between the arguments preview and approval metadata.
const APPROVAL_METADATA_SEPARATOR: &str = " | approval: ";

/// Inline marker used when truncating a single-line field; it contains spaces
/// and ASCII punctuation only so truncation never reintroduces control
/// characters or newlines.
const INLINE_TRUNCATION_MARKER: &str = " [... truncated ...] ";

/// Maximum characters kept for the tool name in approval prompts.
const APPROVAL_TOOL_MAX_CHARS: usize = 128;

/// Maximum characters retained by the two-pass inline redaction pipeline for
/// ordinary status and error strings.
const MAX_SCRUB_INPUT_CHARS: usize = 4096;

/// Default time to wait for a human approval decision before failing closed.
const APPROVAL_RESPONSE_TIMEOUT: Duration = Duration::from_secs(300);

/// Maximum time a control method waits for event delivery or turn preparation
/// when the TUI event channel is full.
const EVENT_DELIVERY_TIMEOUT: Duration = Duration::from_millis(250);

/// Maximum Unicode scalar values accepted for an optional `/fork` label.
const MAX_FORK_LABEL_CHARS: usize = 120;

/// Maximum scheduled jobs rendered inline in [`AgentTuiDriver::cron_summary`].
const MAX_CRON_SUMMARY_JOBS: usize = 5;
/// Maximum live child rows rendered inline by `/agents`.
const MAX_AGENTS_SUMMARY_ROWS: usize = 8;

/// Maximum characters shown per job name in [`AgentTuiDriver::cron_summary`].
const MAX_CRON_NAME_CHARS: usize = 32;

/// Maximum characters shown per cron schedule expression in [`AgentTuiDriver::cron_summary`].
const MAX_CRON_SCHEDULE_CHARS: usize = 48;

/// Maximum characters preserved in a scrubbed error message returned to the TUI.
const MAX_ERROR_MESSAGE_CHARS: usize = 256;

type PendingApproval = (String, oneshot::Sender<ApprovalChoice>);

/// One interactive skill-secret question waiting for a person's answer.
struct PendingSecret {
    name: String,
    sender: std::sync::mpsc::Sender<String>,
}

/// Human approval broker shared by [`AIAgent`] and [`AgentTuiDriver`].
///
/// Concurrent prompts are serialized so a second gated tool call waits for the
/// active prompt instead of overwriting it. Prompts reach the driver over a
/// lossless MPSC path and the observer broadcast; dropped, cancelled, or timed
/// out prompts fail closed to [`ApprovalChoice::Deny`].
pub struct InteractiveApprovalHandler {
    pending: Arc<Mutex<Option<PendingApproval>>>,
    prompt_gate: AsyncMutex<()>,
    events: broadcast::Sender<AgentEvent>,
    driver_events: Arc<Mutex<Option<mpsc::UnboundedSender<AgentEvent>>>>,
    secrets: Arc<SecretScope>,
    next_call_id: AtomicU64,
    response_timeout: Duration,
    /// One skill-secret question currently waiting for the person.
    pending_secret: Arc<Mutex<Option<PendingSecret>>>,
    /// Answers supplied before the matching skill load asked for them.
    ///
    /// Values are zeroized when removed or when the broker drops, so a queued
    /// answer does not remain in ordinary heap memory after use.
    secret_answers: Arc<Mutex<HashMap<String, zeroize::Zeroizing<String>>>>,
    /// How long a skill-secret question waits for the person.
    secret_response_timeout: Duration,
    /// Per-session YOLO overrides (`/yolo [on|off]`), bounded like the
    /// gateway's runtime map.
    session_yolo: Mutex<BTreeMap<String, bool>>,
}

/// Maximum sessions carrying a live YOLO override at once.
const MAX_SESSION_YOLO_OVERRIDES: usize = 4_096;

/// Refusal for a session-YOLO disable while the active profile launches with
/// process-wide YOLO approvals.
const YOLO_DISABLE_REFUSED_WHILE_BYPASSED: &str = "Cannot disable session YOLO while the active profile runs process-wide YOLO approvals; restart with a non-YOLO profile to enforce approvals.";

impl InteractiveApprovalHandler {
    /// Create a broker that redacts approval previews with `secrets`.
    pub fn new(secrets: Arc<SecretScope>) -> Self {
        Self::with_response_timeout(secrets, APPROVAL_RESPONSE_TIMEOUT)
    }

    pub(crate) fn with_response_timeout(
        secrets: Arc<SecretScope>,
        response_timeout: Duration,
    ) -> Self {
        let (events, _) = broadcast::channel(EVENT_CAPACITY);
        Self {
            pending: Arc::new(Mutex::new(None)),
            prompt_gate: AsyncMutex::new(()),
            events,
            driver_events: Arc::new(Mutex::new(None)),
            secrets,
            next_call_id: AtomicU64::new(1),
            response_timeout,
            pending_secret: Arc::new(Mutex::new(None)),
            secret_answers: Arc::new(Mutex::new(HashMap::new())),
            secret_response_timeout: Duration::from_secs(SECRET_PROMPT_TIMEOUT_S),
            session_yolo: Mutex::new(BTreeMap::new()),
        }
    }

    /// Toggle or explicitly set one session's YOLO override.
    ///
    /// `None` flips the session's current mode; `Some(_)` sets it. Returns
    /// `None` only when a new session would exceed the override bound, mirroring
    /// the gateway's runtime semantics.
    pub(crate) fn set_session_yolo(
        &self,
        session_id: &SessionId,
        requested: Option<bool>,
    ) -> Option<bool> {
        let mut states = self
            .session_yolo
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let current = states.get(session_id.as_str()).copied().unwrap_or(false);
        let next = requested.unwrap_or(!current);
        if !states.contains_key(session_id.as_str()) && states.len() >= MAX_SESSION_YOLO_OVERRIDES {
            return None;
        }
        states.insert(session_id.as_str().to_owned(), next);
        Some(next)
    }

    /// Whether one session's next gated call skips the prompt entirely.
    ///
    /// A live session-YOLO override is the authority: the broker decides, so
    /// `/yolo` enforces what it reports without a slash-worker copy.
    fn session_yolo_approves(&self, session_id: &SessionId) -> bool {
        self.session_yolo
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(session_id.as_str())
            .copied()
            .unwrap_or(false)
    }

    /// Subscribe to [`AgentEvent::ApprovalRequested`] observer broadcasts.
    #[cfg(test)]
    pub fn subscribe(&self) -> broadcast::Receiver<AgentEvent> {
        self.events.subscribe()
    }

    pub(crate) fn subscribe_driver(&self) -> mpsc::UnboundedReceiver<AgentEvent> {
        let (sender, receiver) = mpsc::unbounded_channel();
        *self
            .driver_events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(sender);
        receiver
    }

    /// Build the callback bound into interactive agent turns.
    ///
    /// The callback first serves an answer queued before the prompt, then
    /// publishes one pending question as a status event naming the variable and
    /// its sanitized prompt, and waits for [`Self::respond_secret_prompt`].
    /// The value is returned to the tool, which stores it in the shared secret
    /// scope; this broker never logs it.
    pub(crate) fn secret_capture_callback(&self) -> hermes_tools::trait_def::SecretCaptureCallback {
        let pending = Arc::clone(&self.pending_secret);
        let answers = Arc::clone(&self.secret_answers);
        let driver_events = Arc::clone(&self.driver_events);
        let broadcast_events = self.events.clone();
        let secrets = Arc::clone(&self.secrets);
        let timeout = self.secret_response_timeout;
        Arc::new(move |entry: &RequiredEnvEntry| {
            let name = entry.name.clone();
            if let Some(value) = answers
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&name)
                && !value.trim().is_empty()
            {
                return Some(value.as_str().to_owned());
            }
            let (sender, receiver) = std::sync::mpsc::channel();
            {
                let mut slot = pending
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(previous) = slot.take() {
                    let _ = previous.sender.send(String::new());
                }
                *slot = Some(PendingSecret {
                    name: name.clone(),
                    sender,
                });
            }
            // Present the question on the live TUI stream before parking for
            // the answer. The variable name and the skill-authored prompt are
            // safe to show; the answer itself never enters this event.
            let display_name =
                truncate_inline_head_tail(&sanitize_inline(&name), APPROVAL_TOOL_MAX_CHARS);
            let prompt =
                scrub_inline_text(&entry.prompt, secrets.as_ref(), MAX_ERROR_MESSAGE_CHARS);
            let notice = if prompt.is_empty() {
                format!("Secret required for {display_name}.")
            } else {
                format!("Secret required for {display_name}: {prompt}")
            };
            let event = status_event("info", &notice);
            let driver_sender = driver_events
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            if let Some(sender) = driver_sender {
                let _ = sender.send(event.clone());
            }
            let _ = broadcast_events.send(event);
            match receiver.recv_timeout(timeout) {
                Ok(value) if !value.trim().is_empty() => Some(value),
                _ => {
                    let mut slot = pending
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if slot.as_ref().is_some_and(|waiting| waiting.name == name) {
                        slot.take();
                    }
                    None
                }
            }
        })
    }

    /// Answer the pending skill-secret question with the person's value.
    ///
    /// When no question is pending yet, the answer is queued by variable name
    /// for the next matching prompt. An empty value cancels the question.
    pub(crate) fn respond_secret_prompt(&self, name: &str, value: &str) -> bool {
        let pending = {
            let mut slot = self
                .pending_secret
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if slot.as_ref().is_some_and(|waiting| waiting.name == name) {
                slot.take()
            } else {
                None
            }
        };
        if let Some(pending) = pending {
            return pending.sender.send(value.to_owned()).is_ok();
        }
        if value.trim().is_empty() {
            return false;
        }
        self.secret_answers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(name.to_owned(), zeroize::Zeroizing::new(value.to_owned()));
        true
    }

    /// Name of the skill-secret question currently waiting for an answer.
    pub(crate) fn pending_secret_name(&self) -> Option<String> {
        self.pending_secret
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map(|waiting| waiting.name.clone())
    }

    /// Park until the terminal answers `request`; concurrent callers serialize
    /// on `prompt_gate` and dropped or timed-out prompts deny.
    ///
    /// A session whose live YOLO override is on skips the prompt entirely: the
    /// broker decides, so `/yolo` enforces what it reports. Hard safety
    /// refusals never reach this handler; the approval engine settles them
    /// before raising a prompt.
    async fn prompt(&self, request: ApprovalRequest) -> HermesResult<ApprovalChoice> {
        if self.session_yolo_approves(&request.session_id) {
            return Ok(ApprovalChoice::ApproveOnce);
        }
        let _serialized = self.prompt_gate.lock().await;
        let (sender, receiver) = oneshot::channel();
        let next_id = self.next_call_id.fetch_add(1, Ordering::Relaxed);
        let call_id = format!("approval-{next_id}");
        {
            let mut guard = self
                .pending
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // The gate makes an active occupant unreachable; a closed sender is
            // a cancelled prompt and may be replaced. Fail closed otherwise.
            if guard
                .as_ref()
                .is_some_and(|(_, pending)| !pending.is_closed())
            {
                return Ok(ApprovalChoice::Deny);
            }
            *guard = Some((call_id.clone(), sender));
        }

        let scrub = |text: &str, max| scrub_approval_text(text, self.secrets.as_ref(), max);
        let command_preview = format_approval_preview(&request, self.secrets.as_ref());
        let tool = scrub(&request.tool_name, APPROVAL_TOOL_MAX_CHARS);
        let reason = scrub(&request.reason, MAX_ERROR_MESSAGE_CHARS);
        let event = AgentEvent::ApprovalRequested {
            call_id: call_id.clone(),
            tool,
            command_preview,
            risk: risk_label(request.risk).to_owned(),
            reason,
            optional: request.optional,
        };
        let driver_sender = self
            .driver_events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(sender) = driver_sender {
            let _ = sender.send(event.clone());
        }
        let _ = self.events.send(event);

        match tokio::time::timeout(self.response_timeout, receiver).await {
            Ok(Ok(choice)) => Ok(choice),
            Ok(Err(_dropped)) => Ok(ApprovalChoice::Deny),
            Err(_elapsed) => {
                tracing::warn!(%call_id, "interactive approval prompt timed out; denying");
                Ok(ApprovalChoice::Deny)
            }
        }
    }

    fn take_pending(&self) -> Option<oneshot::Sender<ApprovalChoice>> {
        self.pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
            .map(|(_, sender)| sender)
    }

    /// Resolve the single serialized pending prompt with `choice`.
    pub(crate) fn resolve_pending(&self, choice: ApprovalChoice) -> bool {
        self.take_pending()
            .is_some_and(|sender| sender.send(choice).is_ok())
    }

    /// Resolve the pending prompt only when its `call_id` matches.
    pub(crate) fn resolve_pending_for_call(&self, call_id: &str, choice: ApprovalChoice) -> bool {
        let sender = {
            let mut guard = self
                .pending
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard
                .as_ref()
                .is_some_and(|(pending_id, _)| pending_id == call_id)
            {
                guard.take().map(|(_, sender)| sender)
            } else {
                None
            }
        };
        sender.is_some_and(|sender| sender.send(choice).is_ok())
    }

    /// Fail closed any parked prompt so a cancelled turn unblocks immediately.
    pub(crate) fn deny_all_pending(&self) -> bool {
        self.take_pending()
            .is_some_and(|sender| sender.send(ApprovalChoice::Deny).is_ok())
    }
}

// The binary does not depend on `async-trait`, so the `ApprovalHandler` methods
// are written directly in the boxed shape `#[async_trait]` generates for the
// trait.  Both entry points park on the same pending prompt.
impl ApprovalHandler for InteractiveApprovalHandler {
    fn answers_secret_prompts(&self) -> bool {
        true
    }

    fn secret_capture_callback(&self) -> Option<hermes_tools::trait_def::SecretCaptureCallback> {
        Some(InteractiveApprovalHandler::secret_capture_callback(self))
    }

    fn request_approval<'life0, 'async_trait>(
        &'life0 self,
        request: ApprovalRequest,
    ) -> Pin<Box<dyn Future<Output = HermesResult<ApprovalChoice>> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
    {
        Box::pin(self.prompt(request))
    }

    fn approve<'life0, 'async_trait>(
        &'life0 self,
        request: ApprovalRequest,
    ) -> Pin<Box<dyn Future<Output = HermesResult<ApprovalChoice>> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
    {
        Box::pin(self.prompt(request))
    }
}

#[derive(Clone)]
struct TurnWorker {
    worker: WorkerId,
    session_id: SessionId,
    turn: Option<usize>,
}

struct PendingTurn {
    worker: WorkerId,
    session_id: SessionId,
    allow_turn_reuse: bool,
}

#[derive(Default)]
struct TurnPreparationStatus {
    accepted: bool,
    cancelled: bool,
}

struct TurnPreparation {
    worker: WorkerId,
    session_id: SessionId,
    allow_turn_reuse: bool,
    acknowledged: oneshot::Sender<HermesResult<()>>,
    status: Arc<Mutex<TurnPreparationStatus>>,
}

#[derive(Default)]
struct TurnWorkers {
    active: Option<TurnWorker>,
    pending: Option<PendingTurn>,
    sealed: VecDeque<TurnWorker>,
}

impl TurnWorkers {
    fn begin(&mut self, worker: WorkerId, session_id: SessionId, allow_turn_reuse: bool) {
        self.pending = Some(PendingTurn {
            worker,
            session_id,
            allow_turn_reuse,
        });
    }

    fn for_event(&mut self, event: &AgentEvent) -> Option<WorkerId> {
        match event {
            AgentEvent::TurnStarted { session_id, turn } => {
                self.for_turn_started(session_id, *turn)
            }
            AgentEvent::TurnFailed { session_id, .. } => self
                .pending
                .as_ref()
                .filter(|pending| pending.session_id == *session_id)
                .map_or_else(|| self.current_worker(), |pending| Some(pending.worker)),
            _ => self.current_worker(),
        }
    }

    fn for_turn_started(&mut self, session_id: &SessionId, turn: usize) -> Option<WorkerId> {
        let promote = self.pending.as_ref().is_some_and(|pending| {
            pending.session_id == *session_id && self.pending_accepts(pending, session_id, turn)
        });
        if promote {
            let pending = self.pending.take()?;
            self.active = Some(TurnWorker {
                worker: pending.worker,
                session_id: session_id.clone(),
                turn: Some(turn),
            });
            return Some(pending.worker);
        }
        if let Some(sealed) = self
            .sealed
            .iter()
            .rev()
            .find(|sealed| sealed.session_id == *session_id && sealed.turn == Some(turn))
        {
            return Some(sealed.worker);
        }
        self.current_worker()
    }

    fn pending_accepts(&self, pending: &PendingTurn, session_id: &SessionId, turn: usize) -> bool {
        let Some(active) = self
            .active
            .as_ref()
            .filter(|active| active.session_id == *session_id)
        else {
            return true;
        };
        active.turn.is_none_or(|active_turn| {
            turn > active_turn || (pending.allow_turn_reuse && turn == active_turn)
        })
    }

    fn current_worker(&self) -> Option<WorkerId> {
        self.active
            .as_ref()
            .map(|active| active.worker)
            .or(self.pending.as_ref().map(|pending| pending.worker))
    }

    fn seal_target(&mut self) -> Option<WorkerId> {
        let target = self
            .pending
            .take()
            .map(|pending| TurnWorker {
                worker: pending.worker,
                session_id: pending.session_id,
                turn: None,
            })
            .or_else(|| self.active.clone())?;
        if !self
            .sealed
            .iter()
            .any(|sealed| sealed.worker == target.worker)
        {
            self.sealed.push_back(target.clone());
            while self.sealed.len() > hermes_tui::MAX_SEALED_WORKERS {
                let _ = self.sealed.pop_front();
            }
        }
        self.active = Some(target.clone());
        Some(target.worker)
    }
}

struct CronViewerSubscription {
    session_id: SessionId,
    task: JoinHandle<()>,
}

impl CronViewerSubscription {
    fn attach(
        session_id: &SessionId,
        event_tx: &mpsc::Sender<AgentEvent>,
        active_viewer: Arc<Mutex<u64>>,
        viewer_token: u64,
    ) -> Option<Self> {
        if !session_id.as_str().starts_with("cron-job-") {
            return None;
        }
        let authority = shared_gateway_cron_session_authority();
        let GatewayCronSessionViewer {
            replay,
            mut frames,
            generation,
        } = authority.open_viewer(session_id.as_str())?;
        let latest_status = if replay.is_empty() {
            generation
                .and_then(|generation| authority.latest_status(session_id.as_str(), generation))
        } else {
            None
        };
        let session_id = session_id.clone();
        let task_session_id = session_id.clone();
        let event_tx = event_tx.clone();
        let task = tokio::spawn(async move {
            let mut forwarder = CronViewerForwarder {
                event_tx,
                active_viewer,
                viewer_token,
                session_id: task_session_id,
                generation: None,
                next_segment: 1,
                last_sequence: None,
            };
            if let Some((level, message)) = latest_status
                && !forwarder.send(AgentEvent::Status { level, message }).await
            {
                return;
            }
            for frame in replay {
                if !forwarder.forward(frame).await {
                    return;
                }
            }
            loop {
                match frames.recv().await {
                    Ok(frame) => {
                        if !forwarder.forward(frame).await {
                            return;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => {
                        if !forwarder
                            .send(status_event(
                                "warn",
                                "Some scheduled session updates were dropped.",
                            ))
                            .await
                        {
                            return;
                        }
                        let (missed, still_executing) = authority
                            .replay_after(forwarder.session_id.as_str(), forwarder.last_sequence);
                        for frame in missed {
                            if !forwarder.forward(frame).await {
                                return;
                            }
                        }
                        if !still_executing && forwarder.generation.is_some() {
                            let session_id = forwarder.session_id.clone();
                            if !forwarder
                                .send(AgentEvent::TurnCompleted {
                                    session_id,
                                    final_response: String::new(),
                                    usage: TokenUsage::default(),
                                })
                                .await
                            {
                                return;
                            }
                            forwarder.generation = None;
                        }
                    }
                    Err(broadcast::error::RecvError::Closed) => return,
                }
            }
        });
        Some(Self { session_id, task })
    }
}

impl Drop for CronViewerSubscription {
    fn drop(&mut self) {
        self.task.abort();
        shared_gateway_cron_session_authority().close_viewer(self.session_id.as_str());
    }
}

struct CronViewerForwarder {
    event_tx: mpsc::Sender<AgentEvent>,
    active_viewer: Arc<Mutex<u64>>,
    viewer_token: u64,
    session_id: SessionId,
    generation: Option<i64>,
    next_segment: u64,
    last_sequence: Option<u64>,
}

impl CronViewerForwarder {
    async fn send(&self, event: AgentEvent) -> bool {
        send_cron_viewer_event(
            &self.event_tx,
            &self.active_viewer,
            self.viewer_token,
            event,
        )
        .await
    }

    async fn forward(&mut self, frame: GatewayCronSessionFrame) -> bool {
        let sequence = frame.sequence();
        if self.last_sequence.is_some_and(|last| sequence <= last) {
            return true;
        }
        let events = cron_frame_events(
            frame,
            &self.session_id,
            &mut self.generation,
            &mut self.next_segment,
        );
        for event in events {
            if !self.send(event).await {
                return false;
            }
        }
        self.last_sequence = Some(sequence);
        true
    }
}

async fn send_cron_viewer_event(
    event_tx: &mpsc::Sender<AgentEvent>,
    active_viewer: &Arc<Mutex<u64>>,
    viewer_token: u64,
    event: AgentEvent,
) -> bool {
    if *active_viewer
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        != viewer_token
    {
        return false;
    }
    let Ok(permit) = event_tx.reserve().await else {
        return false;
    };
    let active = active_viewer
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if *active != viewer_token {
        return false;
    }
    permit.send(event);
    true
}

fn cron_frame_events(
    frame: GatewayCronSessionFrame,
    session_id: &SessionId,
    current_generation: &mut Option<i64>,
    next_segment: &mut u64,
) -> Vec<AgentEvent> {
    use hermes_cron::SessionEventKind;

    let mut events = Vec::new();
    let (generation, kind, payload) = match frame {
        GatewayCronSessionFrame::Execution {
            generation,
            kind,
            payload,
            ..
        } => (generation, kind, payload),
        GatewayCronSessionFrame::Status {
            generation,
            level,
            message,
            ..
        } => {
            if current_generation.is_some_and(|current| current != generation) {
                return events;
            }
            events.push(AgentEvent::Status { level, message });
            return events;
        }
    };
    if *current_generation != Some(generation) {
        *current_generation = Some(generation);
        events.push(AgentEvent::TurnStarted {
            session_id: session_id.clone(),
            turn: usize::try_from(generation).unwrap_or(1),
        });
    }
    let event = match kind {
        SessionEventKind::MessageDelta => payload
            .get("text")
            .and_then(serde_json::Value::as_str)
            .map_or_else(
                || {
                    let segment = *next_segment;
                    *next_segment = next_segment.saturating_add(1);
                    AgentEvent::ReplySegmentSealed {
                        session_id: session_id.clone(),
                        next_segment: segment,
                    }
                },
                |text| AgentEvent::TextDelta {
                    delta: text.to_owned(),
                },
            ),
        SessionEventKind::MessageInterim => {
            let text = payload
                .get("text")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default()
                .to_owned();
            *current_generation = None;
            AgentEvent::TurnCompleted {
                session_id: session_id.clone(),
                final_response: text,
                usage: TokenUsage::default(),
            }
        }
        SessionEventKind::ToolGenerating => {
            let name = payload
                .get("name")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("tool");
            status_event("info", &format!("Preparing {name}."))
        }
        SessionEventKind::ToolStart => AgentEvent::ToolStarted {
            call_id: cron_payload_string(&payload, "tool_id"),
            name: cron_payload_string(&payload, "name"),
            summary: payload
                .pointer("/arguments/summary")
                .and_then(serde_json::Value::as_str)
                .map_or_else(|| payload["arguments"].to_string(), str::to_owned),
        },
        SessionEventKind::ToolComplete => {
            let result = payload
                .get("result")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let ok = payload["ok"]
                .as_bool()
                .unwrap_or(!result.starts_with("failed: "));
            AgentEvent::ToolCompleted {
                call_id: cron_payload_string(&payload, "tool_id"),
                name: cron_payload_string(&payload, "name"),
                ok,
                duration_ms: 0,
                preview: result,
            }
        }
        SessionEventKind::ReasoningDelta => AgentEvent::ReasoningDelta {
            delta: cron_payload_string(&payload, "text"),
        },
        SessionEventKind::TurnFailed => {
            *current_generation = None;
            AgentEvent::TurnFailed {
                session_id: session_id.clone(),
                error: cron_payload_string(&payload, "error"),
            }
        }
    };
    events.push(event);
    events
}

fn cron_payload_string(payload: &serde_json::Value, key: &str) -> String {
    payload
        .get(key)
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_owned()
}

/// Object-safe TUI driver backed by an in-process [`AIAgent`].
///
/// The driver owns the active session, cooperative cancellation, and the bridge
/// from the agent's broadcast stream to the TUI's bounded MPSC receiver.
pub struct AgentTuiDriver {
    agent: Arc<AIAgent>,
    store: Arc<StateStore>,
    approval: Arc<InteractiveApprovalHandler>,
    secrets: Arc<SecretScope>,
    active_session: AsyncRwLock<SessionId>,
    active_model: AsyncRwLock<String>,
    cancel_tx: watch::Sender<bool>,
    event_rx: AsyncRwLock<Option<mpsc::Receiver<AgentEvent>>>,
    event_tx: mpsc::Sender<AgentEvent>,
    event_bridge: JoinHandle<()>,
    approval_bridge: JoinHandle<()>,
    running: Arc<AtomicBool>,
    stream_output: Arc<StreamOutput>,
    turn_workers: Arc<Mutex<TurnWorkers>>,
    turn_preparation_tx: mpsc::UnboundedSender<TurnPreparation>,
    /// Latched once a running turn's durable stop has been dispatched, so
    /// `Esc` followed by `Quit` (or any repeated or concurrent `cancel`) stops
    /// the session exactly once per turn.
    stop_dispatched_for_turn: Arc<AtomicBool>,
    /// The reasoning-effort pick each live session runs under (`/reasoning`),
    /// bounded like the gateway's runtime map.
    session_reasoning: Mutex<BTreeMap<String, String>>,
    cron_viewer: Mutex<Option<CronViewerSubscription>>,
    cron_viewer_token: Arc<Mutex<u64>>,
}

/// Maximum sessions carrying a live reasoning-effort pick at once.
const MAX_SESSION_REASONING_OVERRIDES: usize = 4_096;

impl AgentTuiDriver {
    /// Wrap an agent and immediately begin forwarding its live event stream.
    ///
    /// `approval` must be the same broker handed to [`AIAgent::new`] so that
    /// approval prompts raised mid-turn reach this driver's event stream and
    /// [`AgentTuiDriver::respond_approval`] can answer them.
    pub fn new(
        agent: Arc<AIAgent>,
        store: Arc<StateStore>,
        approval: Arc<InteractiveApprovalHandler>,
        secrets: Arc<SecretScope>,
        active_session: impl std::borrow::Borrow<SessionId>,
    ) -> Self {
        let active_session = active_session.borrow().clone();
        // Interactive turns own the person's terminal input: bind the broker's
        // secret callback and classify the run as Interactive so a missing
        // skill variable asks here rather than returning the finite hint.
        agent.set_secret_prompt_run(SecretPromptRun::Interactive);
        agent.set_secret_capture_callback(InteractiveApprovalHandler::secret_capture_callback(
            approval.as_ref(),
        ));
        let (event_tx, event_rx) = mpsc::channel(EVENT_CAPACITY);
        let (turn_preparation_tx, mut turn_preparation_rx) = mpsc::unbounded_channel();
        let stream_output = StreamOutput::new();
        let turn_workers = Arc::new(Mutex::new(TurnWorkers::default()));
        let mut broadcast_rx = agent.subscribe();
        let bridge_tx = event_tx.clone();
        let bridge_output = Arc::clone(&stream_output);
        let bridge_workers = Arc::clone(&turn_workers);
        let event_bridge = tokio::spawn(async move {
            // `approval_bridge` below is the single authoritative emitter of
            // `ApprovalRequested` for interactive TUI sessions so prompts are
            // never delivered twice.
            forward_events(
                &mut broadcast_rx,
                &mut turn_preparation_rx,
                &bridge_tx,
                bridge_output,
                bridge_workers,
            )
            .await;
        });
        let mut approval_rx = approval.subscribe_driver();
        let approval_tx = event_tx.clone();
        let approval_bridge = tokio::spawn(async move {
            forward_approval_events(&mut approval_rx, &approval_tx).await;
        });
        let (cancel_tx, _cancel_rx) = watch::channel(false);
        let active_model = agent.current_model();
        let driver = Self {
            agent,
            store,
            approval,
            secrets,
            active_session: AsyncRwLock::new(active_session.clone()),
            active_model: AsyncRwLock::new(active_model),
            cancel_tx,
            event_rx: AsyncRwLock::new(Some(event_rx)),
            event_tx,
            event_bridge,
            approval_bridge,
            running: Arc::new(AtomicBool::new(false)),
            stream_output,
            turn_workers,
            turn_preparation_tx,
            stop_dispatched_for_turn: Arc::new(AtomicBool::new(false)),
            session_reasoning: Mutex::new(BTreeMap::new()),
            cron_viewer: Mutex::new(None),
            cron_viewer_token: Arc::new(Mutex::new(0)),
        };
        driver.refresh_cron_viewer(&active_session);
        driver
    }

    fn refresh_cron_viewer(&self, session_id: &SessionId) {
        let viewer_token = *self
            .cron_viewer_token
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let next = CronViewerSubscription::attach(
            session_id,
            &self.event_tx,
            Arc::clone(&self.cron_viewer_token),
            viewer_token,
        );
        *self
            .cron_viewer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = next;
    }

    fn invalidate_cron_viewer(&self) {
        let mut viewer_token = self
            .cron_viewer_token
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *viewer_token = viewer_token.wrapping_add(1);
        drop(viewer_token);
        drop(
            self.cron_viewer
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take(),
        );
    }

    /// Record the reasoning-effort pick one live session runs under.
    ///
    /// Returns `false` only when a new session would exceed the override
    /// bound, mirroring the gateway's runtime semantics.
    fn set_session_reasoning(&self, session_id: &SessionId, effort: &str) -> bool {
        let mut states = self
            .session_reasoning
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !states.contains_key(session_id.as_str())
            && states.len() >= MAX_SESSION_REASONING_OVERRIDES
        {
            return false;
        }
        states.insert(session_id.as_str().to_owned(), effort.to_owned());
        true
    }

    /// The reasoning-effort pick one live session runs under, when recorded.
    fn session_reasoning(&self, session_id: &SessionId) -> Option<String> {
        self.session_reasoning
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(session_id.as_str())
            .cloned()
    }

    async fn prepare_turn_worker(
        &self,
        session_id: &SessionId,
        allow_turn_reuse: bool,
    ) -> HermesResult<()> {
        let (acknowledged, acknowledgment) = oneshot::channel();
        let status = Arc::new(Mutex::new(TurnPreparationStatus::default()));
        self.turn_preparation_tx
            .send(TurnPreparation {
                worker: WorkerId::fresh(),
                session_id: session_id.clone(),
                allow_turn_reuse,
                acknowledged,
                status: Arc::clone(&status),
            })
            .map_err(|_| HermesError::Protocol("the agent event bridge is closed".to_owned()))?;
        match tokio::time::timeout(EVENT_DELIVERY_TIMEOUT, acknowledgment).await {
            Ok(Ok(result)) => result,
            Ok(Err(_closed)) => Err(HermesError::Protocol(
                "the agent event bridge is closed".to_owned(),
            )),
            Err(_elapsed) => {
                let mut status = status
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if status.accepted {
                    Ok(())
                } else {
                    status.cancelled = true;
                    Err(HermesError::Protocol(
                        "timed out preparing the agent event bridge".to_owned(),
                    ))
                }
            }
        }
    }

    fn seal_turn_output(&self) -> bool {
        seal_turn_worker(&self.stream_output, &self.turn_workers, &self.event_tx)
    }

    /// Deliver a best-effort status notice without waiting on a slow TUI.
    fn emit_status(&self, level: &str, message: &str) {
        let _ = self.event_tx.try_send(status_event(level, message));
    }

    /// Answer the pending skill-secret question with the person's value.
    ///
    /// The value travels only to the broker and the shared secret scope; it is
    /// never echoed as status text or transcript content.
    pub(crate) fn respond_secret_prompt(&self, name: &str, value: &str) -> bool {
        self.approval.respond_secret_prompt(name, value)
    }

    /// Deliver a state-synchronizing event with a bounded wait.
    async fn deliver_event(&self, event: AgentEvent) -> HermesResult<()> {
        let event = match self.event_tx.try_send(event) {
            Ok(()) => return Ok(()),
            Err(mpsc::error::TrySendError::Closed(_)) => {
                return Err(HermesError::Protocol(
                    "the TUI event stream is closed".to_owned(),
                ));
            }
            Err(mpsc::error::TrySendError::Full(event)) => event,
        };
        tokio::time::timeout(EVENT_DELIVERY_TIMEOUT, self.event_tx.send(event))
            .await
            .map_err(|_| {
                HermesError::Protocol("timed out delivering a driver event to the TUI".to_owned())
            })?
            .map_err(|_| HermesError::Protocol("the TUI event stream is closed".to_owned()))
    }

    /// Announce a newly active session so the TUI state resynchronizes.
    async fn announce_session_switch(
        &self,
        session_id: SessionId,
        title: String,
        usage: TokenUsage,
        notice: String,
    ) -> HermesResult<()> {
        self.emit_status("info", &notice);
        self.deliver_event(AgentEvent::SessionSwitched {
            session_id,
            title,
            usage,
        })
        .await
    }

    /// Apply a validated session switch while the caller still holds the idle
    /// [`RunningGuard`]. If `SessionSwitched` cannot be delivered, the previous
    /// session id and model are restored before the guard is released.
    async fn commit_session_switch(
        &self,
        session: SessionMetadata,
        notice: String,
    ) -> HermesResult<()> {
        let previous_session = self.active_session.read().await.clone();
        let previous_model = self.active_model.read().await.clone();
        let SessionMetadata {
            id,
            title,
            usage,
            model,
            ..
        } = session;
        let title = self.scrub_inline(&title);
        self.invalidate_cron_viewer();
        *self.active_model.write().await = model;
        *self.active_session.write().await = id.clone();
        self.cancel_tx.send_replace(false);
        if let Err(error) = self
            .announce_session_switch(id.clone(), title, usage, notice)
            .await
        {
            *self.active_session.write().await = previous_session.clone();
            *self.active_model.write().await = previous_model;
            self.refresh_cron_viewer(&previous_session);
            return Err(self.redact_error(error));
        }
        self.refresh_cron_viewer(&id);
        Ok(())
    }

    fn acquire_idle(&self, reason: &'static str) -> HermesResult<RunningGuard> {
        self.running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| {
                // A fresh turn must be able to dispatch its own durable stop;
                // clear any latch left by a cancellation that raced the
                // previous turn's teardown.
                self.stop_dispatched_for_turn
                    .store(false, Ordering::Release);
                RunningGuard {
                    running: Arc::clone(&self.running),
                    stop_dispatched: Arc::clone(&self.stop_dispatched_for_turn),
                }
            })
            .map_err(|_| HermesError::Validation(reason.to_owned()))
    }

    fn scrub_inline(&self, text: &str) -> String {
        scrub_inline_text(text, self.secrets.as_ref(), MAX_SCRUB_INPUT_CHARS)
    }

    fn scrub_error_text(&self, text: &str) -> String {
        scrub_inline_text(text, self.secrets.as_ref(), MAX_ERROR_MESSAGE_CHARS)
    }

    fn redact_error(&self, error: HermesError) -> HermesError {
        match error {
            HermesError::Config(msg) => HermesError::Config(self.scrub_error_text(&msg)),
            HermesError::Io(err) => HermesError::Io(std::io::Error::new(
                err.kind(),
                self.scrub_error_text(&err.to_string()),
            )),
            HermesError::Serialization(msg) => {
                HermesError::Serialization(self.scrub_error_text(&msg))
            }
            HermesError::NotFound(msg) => HermesError::NotFound(self.scrub_error_text(&msg)),
            HermesError::Security(msg) => HermesError::Security(self.scrub_error_text(&msg)),
            HermesError::Provider(msg) => HermesError::Provider(self.scrub_error_text(&msg)),
            HermesError::Tool(msg) => HermesError::Tool(self.scrub_error_text(&msg)),
            HermesError::Storage(msg) => HermesError::Storage(self.scrub_error_text(&msg)),
            HermesError::Conflict(msg) => HermesError::Conflict(self.scrub_error_text(&msg)),
            HermesError::Protocol(msg) => HermesError::Protocol(self.scrub_error_text(&msg)),
            HermesError::Validation(msg) => HermesError::Validation(self.scrub_error_text(&msg)),
            HermesError::Cancelled(msg) => HermesError::Cancelled(self.scrub_error_text(&msg)),
            HermesError::Timeout(msg) => HermesError::Timeout(self.scrub_error_text(&msg)),
        }
    }

    fn redact_checkpoint_error(&self, error: HermesError) -> HermesError {
        let redacted = self.redact_error(error);
        match redacted {
            HermesError::Tool(_) => {
                tracing::warn!(error = %redacted, "checkpoint operation failed");
                HermesError::Tool("Checkpoint operation failed.".to_owned())
            }
            HermesError::Io(ref err) => {
                let kind = err.kind();
                tracing::warn!(error = %redacted, "checkpoint operation failed");
                HermesError::Io(std::io::Error::new(kind, "Checkpoint operation failed."))
            }
            other => other,
        }
    }
}

/// Clears the turn-in-progress flag and the per-turn stop latch when the
/// spawned turn task ends, including on panic or task abort.
struct RunningGuard {
    running: Arc<AtomicBool>,
    stop_dispatched: Arc<AtomicBool>,
}

impl Drop for RunningGuard {
    fn drop(&mut self) {
        self.running.store(false, Ordering::Release);
        self.stop_dispatched.store(false, Ordering::Release);
    }
}

/// Fold attached image references into the prompt text the turn receives.
///
/// A TUI attachment is a reference (a workspace path or a `data:` URI the
/// composer staged), and the turn input is text, so each reference rides
/// with the prompt inside the same `[Image attached at: <path>]` hint the
/// agent's own image tools write, where the model can read the file back
/// through its file tools. A reference keeps its printable characters only,
/// so a hostile paste cannot smuggle control characters into the transcript.
#[must_use]
fn prompt_with_attached_images(prompt: &str, images: &[String]) -> String {
    if images.is_empty() {
        return prompt.to_owned();
    }
    let mut combined = String::from(prompt);
    for image in images {
        combined.push_str("\n\n[Image attached at: ");
        combined.extend(image.chars().filter(|ch| !ch.is_control()));
        combined.push(']');
    }
    combined
}

fn persist_global_reasoning_effort(config_path: &Path, effort: &str) -> HermesResult<()> {
    if let Some(parent) = config_path.parent()
        && !parent.as_os_str().is_empty()
    {
        hermes_core::ensure_private_dir(parent)?;
    }
    let process_lock = hermes_core::config::config_file_lock(config_path);
    let _process_guard = process_lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _os_guard = hermes_core::config::config_file_os_lock(config_path)?;
    let raw = match std::fs::symlink_metadata(config_path) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            return Err(HermesError::Security(
                "refusing symlink configuration for global reasoning effort".to_owned(),
            ));
        }
        Ok(metadata) if !metadata.is_file() => {
            return Err(HermesError::Security(
                "global reasoning configuration is not a regular file".to_owned(),
            ));
        }
        Ok(_) => std::fs::read_to_string(config_path)?,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(error) => return Err(error.into()),
    };
    let wire = crate::app::canonical_reasoning_wire_effort(effort);
    let updated = update_global_reasoning_yaml(&raw, wire);
    write_reasoning_config_atomic(config_path, &updated)
}

fn update_global_reasoning_yaml(raw: &str, wire: Option<&str>) -> String {
    let mut updated = String::with_capacity(raw.len().saturating_add(32));
    let mut found = false;
    let mut replaced = false;
    for line in raw.split_inclusive('\n') {
        let (body, ending) = line
            .strip_suffix('\n')
            .map_or((line, ""), |body| (body, "\n"));
        let (body, carriage) = body
            .strip_suffix('\r')
            .map_or((body, ""), |body| (body, "\r"));
        if !is_top_level_reasoning_line(body) {
            updated.push_str(line);
            continue;
        }
        found = true;
        if let Some(wire) = wire
            && !replaced
        {
            replaced = true;
            let comment = yaml_inline_comment(body)
                .map_or("", |index| &body[body[..index].trim_end().len()..]);
            updated.push_str("reasoning_effort: ");
            updated.push_str(wire);
            updated.push_str(comment);
            updated.push_str(carriage);
            updated.push_str(ending);
        } else if let Some(comment) = yaml_inline_comment(body) {
            updated.push_str(&body[comment..]);
            updated.push_str(carriage);
            updated.push_str(ending);
        }
    }
    if !found && wire.is_some() && !raw.is_empty() && !raw.ends_with('\n') {
        updated.push('\n');
    }
    if !found && let Some(wire) = wire {
        updated.push_str("reasoning_effort: ");
        updated.push_str(wire);
        updated.push('\n');
    }
    updated
}

fn is_top_level_reasoning_line(line: &str) -> bool {
    line.strip_prefix("reasoning_effort")
        .is_some_and(|suffix| suffix.trim_start().starts_with(':'))
}

fn yaml_inline_comment(line: &str) -> Option<usize> {
    let mut single_quoted = false;
    let mut double_quoted = false;
    let mut escaped = false;
    for (index, character) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if character == '\\' && double_quoted {
            escaped = true;
            continue;
        }
        match character {
            '\'' if !double_quoted => single_quoted = !single_quoted,
            '"' if !single_quoted => double_quoted = !double_quoted,
            '#' if !single_quoted && !double_quoted => return Some(index),
            _ => {}
        }
    }
    None
}

fn write_reasoning_config_atomic(path: &Path, contents: &str) -> HermesResult<()> {
    let temporary = path.with_extension(format!("yaml.tmp.{}", SessionId::generate()));
    let result = (|| {
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        let mut file = options.open(&temporary)?;
        file.write_all(contents.as_bytes())?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&temporary, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result
}

impl TuiDriver for AgentTuiDriver {
    fn submit_prompt(&self, prompt: String) -> DriverFuture<'_, ()> {
        Box::pin(async move {
            if prompt.trim().is_empty() {
                return Err(HermesError::Validation(
                    "prompt must not be empty".to_owned(),
                ));
            }
            // Reserve the turn before reading the active session so a
            // concurrent `switch_session` or `fork_session` cannot move the
            // target session between the check and the spawned turn.
            let running_guard =
                self.acquire_idle("a turn is already running; steer or cancel it")?;
            let session_id = self.active_session.read().await.clone();
            self.cancel_tx.send_replace(false);
            let cancel_rx = self.cancel_tx.subscribe();

            self.prepare_turn_worker(&session_id, false).await?;
            let effort = self.session_reasoning(&session_id);
            let agent = Arc::clone(&self.agent);
            tokio::spawn(async move {
                let _running_guard = running_guard;
                // `AIAgent::run_turn` emits a single redacted `TurnFailed` event
                // on error, so the driver avoids duplicating it here.
                let _ = scope_turn_reasoning_effort(
                    effort,
                    agent.run_turn(&session_id, &prompt, cancel_rx),
                )
                .await;
            });
            Ok(())
        })
    }

    fn submit_prompt_with_images(
        &self,
        prompt: String,
        images: Vec<String>,
    ) -> DriverFuture<'_, ()> {
        let prompt = prompt_with_attached_images(&prompt, &images);
        self.submit_prompt(prompt)
    }

    fn steer_with_images(&self, prompt: String, images: Vec<String>) -> DriverFuture<'_, ()> {
        let prompt = prompt_with_attached_images(&prompt, &images);
        self.steer(prompt)
    }

    fn steer(&self, prompt: String) -> DriverFuture<'_, ()> {
        Box::pin(async move {
            if let Some(name) = self.approval.pending_secret_name()
                && self.respond_secret_prompt(&name, prompt.trim())
            {
                let notice = format!("Received secret for {name}.");
                self.emit_status("info", &notice);
                return Ok(());
            }
            if prompt.trim().is_empty() {
                return Err(HermesError::Validation(
                    "steering instructions must not be empty".to_owned(),
                ));
            }
            let session_id = self.active_session.read().await.clone();
            if self.running.load(Ordering::Acquire)
                && let Some(detail) = self.agent.steer_refusal(&session_id)
            {
                return Err(steer_refusal_error(detail));
            }
            self.agent
                .try_steer_session(&session_id, prompt)
                .map_err(|error| self.redact_error(error))?;
            let notice = format!(
                "Steering instruction queued for session {}.",
                self.scrub_inline(session_id.as_str())
            );
            self.emit_status("info", &notice);
            Ok(())
        })
    }

    fn cancel(&self) -> DriverFuture<'_, ()> {
        Box::pin(async move {
            // Quitting a chat that never ran a turn must not write a durable
            // stop marker for a session this process does not own a turn on.
            // A real running turn is stopped exactly once: the per-turn latch
            // makes `Esc` followed immediately by `Quit` (or any repeated or
            // concurrent cancel while the turn is still running) dispatch
            // `stop_session` a single time.  An idle cancel only releases
            // parked approvals and signals the (already idle) watch.
            let sealed_turn = self.seal_turn_output();
            if self.running.load(Ordering::Acquire)
                && !self.stop_dispatched_for_turn.swap(true, Ordering::AcqRel)
            {
                let session_id = self.active_session.read().await.clone();
                if let Err(error) = self
                    .agent
                    .stop_session(&session_id, "session stop requested")
                {
                    let error = self.redact_error(error);
                    tracing::warn!(%error, "session stop could not be made durable");
                }
            }
            self.cancel_tx.send_replace(true);
            let _ = self.approval.deny_all_pending();
            if let Some(name) = self.approval.pending_secret_name() {
                let _ = self.respond_secret_prompt(&name, "");
            }
            if !sealed_turn {
                self.emit_status("info", "Cancellation requested.");
            }
            Ok(())
        })
    }

    fn new_session(&self) -> DriverFuture<'_, ()> {
        Box::pin(async move {
            // Keep `_idle` held across `announce_session_switch` so no turn can start
            // before `SessionSwitched` is queued on the TUI event stream.
            let _idle = self.acquire_idle("cancel the active turn before creating a session")?;
            let session = self
                .agent
                .new_session("TUI session", "tui")
                .map_err(|err| self.redact_error(err))?;
            // A new session pins the folder the process launched in, so a
            // later config or `.env` reload cannot move the terminal away.
            hermes_core::config::claim_session_cwd(&self.agent.agent_config().workspace_root);
            let notice = format!(
                "Started session {}.",
                self.scrub_inline(session.id.as_str())
            );
            self.commit_session_switch(session, notice).await
        })
    }

    fn switch_session(&self, session_id: String) -> DriverFuture<'_, ()> {
        Box::pin(async move {
            // Keep `_idle` held across `announce_session_switch` so no turn can start
            // before `SessionSwitched` is queued on the TUI event stream.
            let _idle = self.acquire_idle("cancel the active turn before switching sessions")?;
            let id = SessionId(session_id);
            let stored = self
                .store
                .get_session(&id)
                .map_err(|err| self.redact_error(err))?;
            let session = if let Some(session) = stored {
                session
            } else {
                // A scheduled job's watched session does not exist before its
                // first fire. When the job does exist, open it on demand so a
                // viewer can attach to `cron-job-<job_id>` ahead of the run.
                let job = match id.as_str().strip_prefix("cron-job-") {
                    Some(job_id) => self
                        .store
                        .get_cron_job(job_id)
                        .map_err(|err| self.redact_error(err))?,
                    None => None,
                };
                let Some(job) = job else {
                    return Err(HermesError::NotFound(format!(
                        "session {}",
                        self.scrub_inline(id.as_str())
                    )));
                };
                crate::app::ensure_session(
                    &self.agent,
                    &self.store,
                    Some(id.as_str()),
                    Some(&job.name),
                    "cron",
                    false,
                )
                .map_err(|err| self.redact_error(err))?
            };
            // A mid-chat session switch follows the folder the session chose.
            crate::app::claim_session_folder(&session);
            let notice = format!(
                "Switched to session {} ({} messages).",
                self.scrub_inline(id.as_str()),
                session.message_count
            );
            self.commit_session_switch(session, notice).await
        })
    }

    fn respond_approval(&self, choice: ApprovalChoice) -> DriverFuture<'_, ()> {
        Box::pin(async move {
            if self.approval.resolve_pending(choice) {
                return Ok(());
            }
            // Nothing to answer: report a clean notice instead of crashing the
            // interface with a spurious approval response.
            self.emit_status("warn", "No approval prompt is pending.");
            Ok(())
        })
    }

    fn respond_approval_for_call(
        &self,
        call_id: &str,
        choice: ApprovalChoice,
    ) -> DriverFuture<'_, ()> {
        let call_id = call_id.to_owned();
        Box::pin(async move {
            if self.approval.resolve_pending_for_call(&call_id, choice) {
                return Ok(());
            }
            // A stale denial for a superseded call is expected; leave any newer
            // prompt untouched without spamming a warning banner.
            if choice != ApprovalChoice::Deny {
                self.emit_status("warn", "No matching approval prompt is pending.");
            }
            Ok(())
        })
    }

    fn set_model(&self, model: String) -> DriverFuture<'_, ()> {
        Box::pin(async move {
            let model = model.trim().to_owned();
            if model.is_empty() {
                return Err(HermesError::Validation(
                    "model identifier must not be empty".to_owned(),
                ));
            }
            let _idle = self.acquire_idle("cancel the active turn before changing the model")?;
            self.agent
                .set_model(model.clone())
                .map_err(|err| self.redact_error(err))?;
            (*self.active_model.write().await).clone_from(&model);
            let message = format!("Active model set to {}.", self.scrub_inline(&model));
            self.emit_status("info", &message);
            Ok(())
        })
    }

    fn subscribe_events(&self) -> DriverFuture<'_, TuiEventReceiver> {
        Box::pin(async move {
            self.event_rx.write().await.take().ok_or_else(|| {
                HermesError::Protocol("the TUI event stream is already subscribed".to_owned())
            })
        })
    }

    fn undo(&self) -> DriverFuture<'_, Option<String>> {
        Box::pin(async move {
            let _idle =
                self.acquire_idle("cancel the active turn before rolling back a checkpoint")?;
            let session_id = self.active_session.read().await.clone();
            let Some(checkpoints) = self.agent.checkpoints() else {
                return Ok(Some(
                    "Checkpoints are not configured for this workspace.".to_owned(),
                ));
            };
            let workspace = &self.agent.agent_config().workspace_root;
            let latest = checkpoints
                .list(workspace, session_id.as_str())
                .await
                .map_err(|err| self.redact_checkpoint_error(err))?
                .into_iter()
                .max_by(|left, right| {
                    left.turn
                        .cmp(&right.turn)
                        .then_with(|| left.created_at_epoch_secs.cmp(&right.created_at_epoch_secs))
                        .then_with(|| left.id.cmp(&right.id))
                });
            let Some(latest) = latest else {
                return Ok(Some("No checkpoints available to roll back.".to_owned()));
            };
            let restored = self
                .agent
                .rollback_checkpoint(&session_id, &latest.id)
                .await
                .map_err(|err| self.redact_checkpoint_error(err))?;
            Ok(Some(format!(
                "Rolled back workspace to checkpoint for turn {}.",
                restored.turn
            )))
        })
    }

    fn retry(&self) -> DriverFuture<'_, Option<String>> {
        Box::pin(async move {
            // Reserve the turn before taking the exchange back so a concurrent
            // `switch_session` or `submit_prompt` cannot move the target
            // session underneath the respawned prompt.
            let running_guard =
                self.acquire_idle("a turn is already running; steer or cancel it")?;
            let session_id = self.active_session.read().await.clone();
            // Take back the newest user exchange in one transaction; the
            // returned prompt runs again as a fresh turn.
            let Some(takeback) = self
                .agent
                .take_back_last_user_turn(&session_id)
                .map_err(|err| self.redact_error(err))?
            else {
                return Ok(Some("No user exchange is available to retry.".to_owned()));
            };
            // Armed the moment the takeback commits: if this re-run fails,
            // is cancelled, or its task is aborted mid-turn, the guard
            // restores the exact exchange and rolls the retry's tombstones
            // back, so the prior exchange is never destroyed.
            hermes_gateway::reset_read_tracking(&self.store, session_id.as_str());
            let retry_guard = RetryTakebackGuard::arm(&self.agent, &session_id, takeback);
            self.cancel_tx.send_replace(false);
            let cancel_rx = self.cancel_tx.subscribe();
            let prompt = retry_guard.prompt().to_owned();
            let removed_rows = retry_guard.removed_rows();
            self.prepare_turn_worker(&session_id, true).await?;
            let effort = self.session_reasoning(&session_id);
            let agent = Arc::clone(&self.agent);
            tokio::spawn(async move {
                let _running_guard = running_guard;
                let mut retry_guard = retry_guard;
                // `AIAgent::run_turn` emits a single redacted `TurnFailed`
                // event on error, so the driver avoids duplicating it here.
                // A failed or cancelled re-run is failure-atomic: the guard
                // restores the exchange the retry took back exactly, and an
                // aborted task restores it from `Drop` as well.
                let outcome = scope_turn_reasoning_effort(
                    effort,
                    agent.run_turn(&session_id, &prompt, cancel_rx),
                )
                .await;
                if let Err(error) = outcome {
                    tracing::warn!(
                        %error,
                        "retry re-run failed; the takeback guard restores the removed exchange"
                    );
                } else {
                    retry_guard.disarm();
                }
            });
            Ok(Some(format!(
                "Retrying the last exchange ({removed_rows} messages removed)."
            )))
        })
    }

    fn fork_session(&self, label: Option<String>) -> DriverFuture<'_, Option<String>> {
        Box::pin(async move {
            // Keep `_idle` held across `announce_session_switch` so no turn can start
            // before `SessionSwitched` is queued on the TUI event stream.
            let _idle = self.acquire_idle("cancel the active turn before forking the session")?;
            let title = validate_fork_label(label)?;
            let source_id = self.active_session.read().await.clone();
            let session = self
                .agent
                .fork_session(&source_id, title.as_deref())
                .map_err(|err| self.redact_error(err))?;
            // Match the gateway fork contract: the child inherits the
            // preapproved-only overlay and its skipped report so the source
            // stops skipping new approval requests once the fork is active.
            self.agent.transfer_preapproved(&source_id, &session.id);
            let child_id = session.id.clone();
            let notice = format!(
                "Forked session {} ({} messages).",
                self.scrub_inline(child_id.as_str()),
                session.message_count
            );
            if let Err(error) = self.commit_session_switch(session, notice).await {
                // Keep driver and TUI synchronized: undo the overlay move when
                // the fork could not be announced.
                self.agent.transfer_preapproved(&child_id, &source_id);
                return Err(error);
            }
            // `announce_session_switch` already emitted the status notice.
            Ok(None)
        })
    }

    fn status_summary(&self) -> DriverFuture<'_, Option<String>> {
        Box::pin(async move {
            let session_id = self.active_session.read().await.clone();
            let model = self.active_model.read().await.clone();
            let state = if self.running.load(Ordering::Acquire) {
                "running"
            } else {
                "idle"
            };
            let count = self
                .store
                .get_session(&session_id)
                .map_err(|err| self.redact_error(err))?
                .map_or_else(
                    || "unknown".to_owned(),
                    |session| session.message_count.to_string(),
                );
            let checkpoints = match self.agent.checkpoints() {
                None => "off".to_owned(),
                Some(manager) => match manager
                    .list(
                        &self.agent.agent_config().workspace_root,
                        session_id.as_str(),
                    )
                    .await
                {
                    Ok(entries) => entries.len().to_string(),
                    Err(_) => "unavailable".to_owned(),
                },
            };
            let mode = if self.agent.plan_mode_enabled() {
                "plan"
            } else {
                "standard"
            };
            let session_display = self.scrub_inline(session_id.as_str());
            let model_display = self.scrub_inline(&model);
            // The live session's own effort pick, when `/reasoning` set one.
            let effort = match self.session_reasoning(&session_id) {
                Some(effort) => format!(" | effort: {}", self.scrub_inline(&effort)),
                None => String::new(),
            };
            Ok(Some(format!(
                "Session {session_display} | model: {model_display} | state: {state} | \
                 messages: {count} | checkpoints: {checkpoints} | mode: {mode}{effort}"
            )))
        })
    }

    fn cron_summary(&self) -> DriverFuture<'_, Option<String>> {
        Box::pin(async move {
            let jobs = self
                .store
                .list_cron_jobs()
                .map_err(|err| self.redact_error(err))?;
            if jobs.is_empty() {
                return Ok(Some("Cron: no scheduled jobs.".to_owned()));
            }
            let total = jobs.len();
            let enabled = jobs.iter().filter(|job| job.enabled).count();
            let paused = total.saturating_sub(enabled);
            let mut previews = Vec::with_capacity(total.min(MAX_CRON_SUMMARY_JOBS));
            for job in jobs.iter().take(MAX_CRON_SUMMARY_JOBS) {
                // Intentionally omit `job.prompt`, which may contain sensitive instructions.
                let scrubbed_name = self.scrub_inline(&job.name);
                let trimmed_name =
                    truncate_inline_chars(&scrubbed_name, MAX_CRON_NAME_CHARS).trim();
                let name = if trimmed_name.is_empty() {
                    "unnamed"
                } else {
                    trimmed_name
                };
                let scrubbed_schedule = self.scrub_inline(&job.schedule);
                let schedule =
                    truncate_inline_chars(&scrubbed_schedule, MAX_CRON_SCHEDULE_CHARS).trim();
                let status = if job.enabled { "enabled" } else { "paused" };
                previews.push(format!("{name} ({schedule}, {status})"));
            }
            let noun = if total == 1 { "job" } else { "jobs" };
            let mut summary = format!(
                "Cron: {total} {noun} ({enabled} enabled, {paused} paused): {}",
                previews.join("; ")
            );
            if total > MAX_CRON_SUMMARY_JOBS {
                let _ = write!(summary, " (+{} more)", total - MAX_CRON_SUMMARY_JOBS);
            }
            Ok(Some(summary))
        })
    }

    fn compact(&self) -> DriverFuture<'_, Option<String>> {
        Box::pin(async move {
            let _idle =
                self.acquire_idle("cancel the active turn before compacting the session")?;
            let session_id = self.active_session.read().await.clone();
            self.cancel_tx.send_replace(false);
            let cancel = self.cancel_tx.subscribe();
            let outcome = self
                .agent
                .compact_session(&session_id, cancel)
                .await
                .map_err(|err| self.redact_error(err))?;
            let summary = if outcome.compressed {
                format!(
                    "Compacted session: {} -> {} messages.",
                    outcome.before_messages, outcome.after_messages
                )
            } else {
                format!(
                    "Session did not require compaction ({} messages).",
                    outcome.before_messages
                )
            };
            Ok(Some(summary))
        })
    }

    fn set_plan_mode(&self, enabled: bool) -> DriverFuture<'_, Option<String>> {
        Box::pin(async move {
            let _idle = self.acquire_idle("cancel the active turn before toggling plan mode")?;
            self.agent
                .set_plan_mode_enabled(enabled)
                .map_err(|err| self.redact_error(err))?;
            let notice = if enabled {
                "Plan mode enabled (read-only tools only)."
            } else {
                "Plan mode disabled (standard mode)."
            };
            Ok(Some(notice.to_owned()))
        })
    }

    fn approvals(&self, command: ApprovalsCommand) -> DriverFuture<'_, Option<String>> {
        Box::pin(async move {
            let session_id = self.active_session.read().await.clone();
            match command {
                ApprovalsCommand::Preapproved => {
                    // Session-scoped overlay only: the config file is never
                    // written; the persisted approval mode is consulted solely
                    // to refuse activation under a live bypass.
                    let bypass_live = self.agent.config().approval.mode == ApprovalMode::Yolo;
                    let outcome = self.agent.enable_preapproved(&session_id, bypass_live);
                    let message = if outcome.refused {
                        "Preapproved-only was not enabled because the current profile \
                         uses YOLO approvals. Choose a non-bypass profile first; no \
                         configuration was changed."
                    } else if outcome.changed {
                        "Preapproved-only enabled for this session. Existing explicit \
                         approvals remain allowed; new approval requests will be \
                         skipped. No configuration was changed."
                    } else if self.agent.is_preapproved_active(&session_id) {
                        "Preapproved-only is already active for this session. No \
                         configuration was changed."
                    } else {
                        "Preapproved-only could not be enabled for this session. No \
                         configuration was changed."
                    };
                    Ok(Some(self.scrub_inline(message)))
                }
                ApprovalsCommand::Off | ApprovalsCommand::ProfileMode => {
                    let was_active = self.agent.is_preapproved_active(&session_id);
                    let report = self.agent.disable_preapproved(&session_id);
                    let mut message = if was_active {
                        "Preapproved-only disabled for this session.".to_owned()
                    } else {
                        "Preapproved-only was not active for this session.".to_owned()
                    };
                    if matches!(command, ApprovalsCommand::ProfileMode) {
                        message.push_str(" The requested profile mode was not applied.");
                    }
                    message
                        .push_str(" The profile approval mode and config.yaml were not changed.");
                    if let Some(report) = report.filter(|report| report.total > 0) {
                        message.push_str("\n\n");
                        message.push_str(&PreapprovedRegistry::format_human_report(&report));
                    }
                    Ok(Some(self.scrub_inline(&message)))
                }
            }
        })
    }

    fn session_reasoning_effort(&self, session_id: &SessionId) -> Option<String> {
        self.session_reasoning(session_id)
            .or_else(|| self.agent.config().reasoning_effort.clone())
    }

    fn set_reasoning_effort(
        &self,
        effort: String,
        global: bool,
    ) -> DriverFuture<'_, Option<String>> {
        Box::pin(async move {
            let effort = effort.trim().to_ascii_lowercase();
            // The interface validated the level; the live route re-validates so
            // nothing uncanonical ever reaches the session record.
            if !CANONICAL_REASONING_EFFORTS.contains(&effort.as_str()) {
                return Err(HermesError::Validation(format!(
                    "unknown reasoning effort '{effort}'"
                )));
            }
            if global {
                // Persist only the top-level scalar so comments and structured
                // model configuration survive the global pick unchanged.
                let config_path = self.agent.agent_config().home.config_file();
                persist_global_reasoning_effort(&config_path, &effort)?;
                return Ok(Some(format!(
                    "Reasoning effort set to {effort} (global; applies on restart)."
                )));
            }
            let session_id = self.active_session.read().await.clone();
            if !self.set_session_reasoning(&session_id, &effort) {
                return Err(HermesError::Conflict(
                    "Too many session reasoning overrides".to_owned(),
                ));
            }
            Ok(Some(format!("Reasoning effort set to {effort}.")))
        })
    }

    fn set_session_yolo(&self, enabled: Option<bool>) -> DriverFuture<'_, Option<String>> {
        Box::pin(async move {
            let session_id = self.active_session.read().await.clone();
            // A process-wide YOLO launch owns every session's approval policy:
            // the engine bypasses prompts before this broker is reached, so a
            // per-session disable would claim enforcement that never happens.
            if enabled != Some(true) && self.agent.config().approval.mode == ApprovalMode::Yolo {
                return Err(HermesError::Validation(
                    YOLO_DISABLE_REFUSED_WHILE_BYPASSED.to_owned(),
                ));
            }
            let next = self
                .approval
                .set_session_yolo(&session_id, enabled)
                .ok_or_else(|| {
                    HermesError::Conflict("Too many session YOLO overrides".to_owned())
                })?;
            Ok(Some(if next {
                "Session YOLO ON.".to_owned()
            } else {
                "Session YOLO OFF.".to_owned()
            }))
        })
    }

    fn hooks_summary(&self) -> DriverFuture<'_, Option<String>> {
        Box::pin(async move {
            let total = self.agent.interceptor_count();
            let has_plan = self.agent.plan_mode().is_some();
            let plan_active = self.agent.plan_mode_enabled();
            let custom = total.saturating_sub(usize::from(has_plan));
            let plan_state = if !has_plan {
                "unconfigured"
            } else if plan_active {
                "enabled"
            } else {
                "disabled"
            };
            Ok(Some(format!(
                "Tool interceptors: {total} total ({custom} custom) | plan gate: {plan_state}"
            )))
        })
    }

    fn agents_summary(&self) -> DriverFuture<'_, Option<String>> {
        Box::pin(async move {
            let snapshot = self.agent.delegation_status_snapshot();
            let session_id = self.active_session.read().await.clone();
            // The conversation's stored ids (its compression lineage): the
            // live roster and the durable failures both stay scoped to the
            // active session's conversation, so another session's fan-out
            // never appears here. A failed lineage walk still keeps the
            // session's own id in scope.
            let lineage = self
                .store
                .session_compression_lineage(session_id.as_str())
                .unwrap_or_else(|_| vec![session_id.as_str().to_owned()]);
            let rows = crate::commands_extra::filter_agent_rows_to_lineage(
                snapshot
                    .get("delegations")
                    .and_then(serde_json::Value::as_array)
                    .cloned()
                    .unwrap_or_default(),
                &lineage,
            );
            // The durable failures of this conversation, read across the same
            // stored ids, so a task that never started or failed after a
            // reload still says why here.
            let failures = self
                .store
                .delegation_outcomes_for_session(
                    &hermes_storage::DelegationSelectors::for_parent(session_id.as_str())
                        .with_lineage(lineage),
                    None,
                )
                .ok()
                .map_or_default(|page| page.failed);
            let summary =
                crate::commands_extra::agents_summary(&rows, &failures, MAX_AGENTS_SUMMARY_ROWS);
            Ok(Some(self.scrub_inline(&summary)))
        })
    }
}

impl Drop for AgentTuiDriver {
    fn drop(&mut self) {
        self.event_bridge.abort();
        self.approval_bridge.abort();
    }
}

fn seal_turn_worker(
    stream_output: &StreamOutput,
    turn_workers: &Mutex<TurnWorkers>,
    destination: &mpsc::Sender<AgentEvent>,
) -> bool {
    let turn_worker = turn_workers
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .seal_target();
    let Some(turn_worker) = turn_worker else {
        return false;
    };
    let settlement = destination.clone();
    let outcome = stream_output.seal(turn_worker, move || {
        let _ = settlement.try_send(status_event("info", "Cancellation requested."));
    });
    let ordering_unregistered = !outcome.flushed_immediately && !outcome.ordering_registered;
    if let Some(refused_flush) = outcome.refused_flush {
        refused_flush();
    }
    if ordering_unregistered {
        tracing::warn!(
            worker_id = turn_worker.value(),
            "stream output ordering registration was refused; deferred paints may be unordered"
        );
    }
    true
}

fn reject_turn_preparation(preparation: TurnPreparation) {
    let TurnPreparation {
        acknowledged,
        status,
        ..
    } = preparation;
    let mut status = status
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if status.cancelled || status.accepted {
        return;
    }
    status.cancelled = true;
    drop(status);
    let _ = acknowledged.send(Err(HermesError::Protocol(
        "the agent event bridge is waiting for TUI event capacity".to_owned(),
    )));
}

fn accept_turn_preparation(preparation: TurnPreparation, turn_workers: &Mutex<TurnWorkers>) {
    let TurnPreparation {
        worker,
        session_id,
        allow_turn_reuse,
        acknowledged,
        status,
    } = preparation;
    let mut status = status
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if status.cancelled || acknowledged.is_closed() {
        return;
    }
    turn_workers
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .begin(worker, session_id, allow_turn_reuse);
    status.accepted = true;
    drop(status);
    let _ = acknowledged.send(Ok(()));
}

async fn reserve_destination<'a>(
    destination: &'a mpsc::Sender<AgentEvent>,
    preparations: &mut mpsc::UnboundedReceiver<TurnPreparation>,
) -> Option<mpsc::Permit<'a, AgentEvent>> {
    loop {
        tokio::select! {
            permit = destination.reserve() => {
                return permit.ok();
            }
            preparation = preparations.recv() => {
                let preparation = preparation?;
                reject_turn_preparation(preparation);
            }
        }
    }
}

async fn forward_turn_event(
    event: AgentEvent,
    destination: &mpsc::Sender<AgentEvent>,
    preparations: &mut mpsc::UnboundedReceiver<TurnPreparation>,
    stream_output: &StreamOutput,
    turn_workers: &Mutex<TurnWorkers>,
) -> bool {
    let turn_worker = turn_workers
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .for_event(&event);
    if turn_worker.is_some_and(|worker| stream_output.is_sealed(worker)) {
        return true;
    }
    let Some(permit) = reserve_destination(destination, preparations).await else {
        return false;
    };
    if let Some(turn_worker) = turn_worker {
        stream_output
            .with_admitted(turn_worker, move || permit.send(event))
            .is_some()
    } else {
        permit.send(event);
        true
    }
}

async fn forward_lagged(
    skipped: u64,
    destination: &mpsc::Sender<AgentEvent>,
    preparations: &mut mpsc::UnboundedReceiver<TurnPreparation>,
) -> bool {
    tracing::warn!(skipped, "TUI event bridge lagged");
    let event = status_event(
        "warn",
        &format!("Skipped {skipped} agent events while recovering the display."),
    );
    let Some(permit) = reserve_destination(destination, preparations).await else {
        return false;
    };
    permit.send(event);
    true
}

async fn drain_broadcast_backlog(
    source: &mut broadcast::Receiver<AgentEvent>,
    destination: &mpsc::Sender<AgentEvent>,
    preparations: &mut mpsc::UnboundedReceiver<TurnPreparation>,
    stream_output: &StreamOutput,
    turn_workers: &Mutex<TurnWorkers>,
) -> bool {
    loop {
        match source.try_recv() {
            Ok(AgentEvent::ApprovalRequested { .. }) => {}
            Ok(event) => {
                if !forward_turn_event(
                    event,
                    destination,
                    preparations,
                    stream_output,
                    turn_workers,
                )
                .await
                {
                    return false;
                }
            }
            Err(broadcast::error::TryRecvError::Empty) => return true,
            Err(broadcast::error::TryRecvError::Lagged(skipped)) => {
                if !forward_lagged(skipped, destination, preparations).await {
                    return false;
                }
            }
            Err(broadcast::error::TryRecvError::Closed) => return false,
        }
    }
}

async fn forward_events(
    source: &mut broadcast::Receiver<AgentEvent>,
    preparations: &mut mpsc::UnboundedReceiver<TurnPreparation>,
    destination: &mpsc::Sender<AgentEvent>,
    stream_output: Arc<StreamOutput>,
    turn_workers: Arc<Mutex<TurnWorkers>>,
) {
    loop {
        tokio::select! {
            preparation = preparations.recv() => {
                let Some(preparation) = preparation else {
                    break;
                };
                if !drain_broadcast_backlog(
                    source,
                    destination,
                    preparations,
                    &stream_output,
                    &turn_workers,
                ).await {
                    break;
                }
                accept_turn_preparation(preparation, &turn_workers);
            }
            received = source.recv() => {
                match received {
                    Ok(AgentEvent::ApprovalRequested { .. }) => {}
                    Ok(event) => {
                        if !forward_turn_event(
                            event,
                            destination,
                            preparations,
                            &stream_output,
                            &turn_workers,
                        ).await {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(skipped)) => {
                        if !forward_lagged(skipped, destination, preparations).await {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
        }
    }
}

async fn forward_approval_events(
    source: &mut mpsc::UnboundedReceiver<AgentEvent>,
    destination: &mpsc::Sender<AgentEvent>,
) {
    while let Some(event) = source.recv().await {
        if destination.send(event).await.is_err() {
            break;
        }
    }
}

/// Lower-case wire label for a risk tier, matching
/// [`AgentEvent::ApprovalRequested`].
fn risk_label(risk: RiskLevel) -> &'static str {
    match risk {
        RiskLevel::Low => "low",
        RiskLevel::Medium => "medium",
        RiskLevel::High => "high",
        RiskLevel::Critical => "critical",
    }
}

/// Redact and sanitize inline text in two passes around control/format
/// stripping, so invisible characters that split a credential cannot hide it.
///
/// Inputs up to the 256 KiB cap are redacted in full before the final inline
/// head/tail truncation, so a credential crossing a truncation seam cannot leak
/// a partial prefix or suffix. Larger inputs are first reduced to a bounded
/// head+tail window whose partial seam tokens are dropped before redaction.
fn scrub_inline_text(text: &str, secrets: &SecretScope, max_chars: usize) -> String {
    let bounded = bounded_redaction_input(text);
    let bounded_str: &str = &bounded;
    let redacted = Redactor::redact_text(bounded_str, Some(secrets));
    let sanitized = sanitize_inline(&redacted);
    let fully_redacted = Redactor::redact_text(&sanitized, Some(secrets));
    truncate_inline_head_tail(&fully_redacted, max_chars)
}

/// Scrub an approval prompt field, redacting before the final inline
/// head/tail truncation to `max_chars`.
fn scrub_approval_text(text: &str, secrets: &SecretScope, max_chars: usize) -> String {
    scrub_inline_text(text, secrets, max_chars)
}

/// Streaming JSON writer that keeps the full serialized payload up to the
/// 256 KiB cap and otherwise retains a bounded head and rolling tail ring.
///
/// Each tail slot records whether the following byte is escaped so the finish
/// pass can trim a partial JSON string/scalar right at the cut seams without
/// letting secret fragments cross a seam.
struct BoundedHeadTailWriter {
    full: Vec<u8>,
    head: Vec<u8>,
    tail: VecDeque<(u8, bool)>,
    total_bytes: usize,
    overflowed: bool,
    stream_escaped_next: bool,
    tail_starts_escaped: bool,
}

impl BoundedHeadTailWriter {
    fn new() -> Self {
        Self {
            full: Vec::new(),
            head: Vec::with_capacity(APPROVAL_SERIALIZE_HEAD_BYTES),
            tail: VecDeque::with_capacity(APPROVAL_SERIALIZE_TAIL_BYTES),
            total_bytes: 0,
            overflowed: false,
            stream_escaped_next: false,
            tail_starts_escaped: false,
        }
    }

    fn push_tail(&mut self, byte: u8, escaped_next: bool) {
        if self.tail.len() == APPROVAL_SERIALIZE_TAIL_BYTES
            && let Some((_, popped_escaped_next)) = self.tail.pop_front()
        {
            self.tail_starts_escaped = popped_escaped_next;
        }
        self.tail.push_back((byte, escaped_next));
    }

    fn transition_to_overflow(&mut self, incoming: &[u8]) {
        self.overflowed = true;
        let from_full = self.full.len().min(APPROVAL_SERIALIZE_HEAD_BYTES);
        self.head.extend_from_slice(&self.full[..from_full]);
        let remaining_head = APPROVAL_SERIALIZE_HEAD_BYTES.saturating_sub(from_full);
        if remaining_head > 0 {
            let from_incoming = incoming.len().min(remaining_head);
            self.head.extend_from_slice(&incoming[..from_incoming]);
        }
        let tail_start = self
            .full
            .len()
            .saturating_sub(APPROVAL_SERIALIZE_TAIL_BYTES);
        let mut escaped_next = escaped_state_before(&self.full, tail_start);
        let tail_window = self.full[tail_start..].to_vec();
        for byte in tail_window {
            let next = !escaped_next && byte == b'\\';
            self.push_tail(byte, next);
            escaped_next = next;
        }
        for &byte in incoming {
            let next = !escaped_next && byte == b'\\';
            self.push_tail(byte, next);
            escaped_next = next;
        }
        self.stream_escaped_next = escaped_next;
        self.total_bytes = self.total_bytes.saturating_add(incoming.len());
        self.full.clear();
        self.full.shrink_to_fit();
    }

    fn finish(self) -> String {
        if !self.overflowed {
            return String::from_utf8_lossy(&self.full).into_owned();
        }
        let head = trim_serialized_head(utf8_prefix(&self.head)).to_owned();
        let tail_bytes: Vec<u8> = self.tail.iter().map(|&(byte, _)| byte).collect();
        let tail = trim_serialized_tail(&tail_bytes, self.tail_starts_escaped).to_owned();
        let omitted = self
            .total_bytes
            .saturating_sub(head.len().saturating_add(tail.len()));
        format!("{head} [... truncated {omitted} bytes ...] {tail}")
    }
}

impl std::io::Write for BoundedHeadTailWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if !self.overflowed {
            let new_total = self.total_bytes.saturating_add(buf.len());
            if new_total <= APPROVAL_SERIALIZE_FULL_MAX_BYTES {
                self.full.extend_from_slice(buf);
                self.total_bytes = new_total;
                return Ok(buf.len());
            }
            self.transition_to_overflow(buf);
            return Ok(buf.len());
        }
        for &byte in buf {
            let next = !self.stream_escaped_next && byte == b'\\';
            self.push_tail(byte, next);
            self.stream_escaped_next = next;
        }
        self.total_bytes = self.total_bytes.saturating_add(buf.len());
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn utf8_prefix(bytes: &[u8]) -> &str {
    match std::str::from_utf8(bytes) {
        Ok(text) => text,
        Err(error) => std::str::from_utf8(&bytes[..error.valid_up_to()]).unwrap_or_default(),
    }
}

fn utf8_suffix(bytes: &[u8]) -> &str {
    let mut start = 0;
    while start < bytes.len() {
        match std::str::from_utf8(&bytes[start..]) {
            Ok(text) => return text,
            Err(error) => {
                start = start.saturating_add(error.valid_up_to()).saturating_add(1);
            }
        }
    }
    ""
}

/// Whether the byte at `end` is escaped by an odd run of preceding backslashes.
fn escaped_state_before(bytes: &[u8], end: usize) -> bool {
    let mut count = 0_usize;
    let mut index = end.min(bytes.len());
    while index > 0 && bytes[index - 1] == b'\\' {
        count += 1;
        index -= 1;
    }
    !count.is_multiple_of(2)
}

/// Trim a serialized prefix back to the last complete JSON token boundary so a
/// partial string or scalar at the head seam cannot leak a secret fragment.
fn trim_serialized_head(head: &str) -> &str {
    let mut in_string = false;
    let mut escaped = false;
    let mut safe = 0_usize;
    for (idx, byte) in head.bytes().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
                safe = idx + 1;
            }
        } else if byte == b'"' {
            in_string = true;
        } else if byte.is_ascii_whitespace()
            || matches!(byte, b'{' | b'}' | b'[' | b']' | b',' | b':')
        {
            safe = idx + 1;
        }
    }
    &head[..safe]
}

/// Drop a leading partial JSON string or non-whitespace token at the tail seam.
fn trim_serialized_tail(bytes: &[u8], starts_escaped: bool) -> &str {
    let mut start = 0_usize;
    while start < bytes.len() {
        if let Ok(text) = std::str::from_utf8(&bytes[start..]) {
            let mut escaped = starts_escaped && start == 0;
            for (idx, ch) in text.char_indices() {
                if !escaped && (ch == '"' || ch.is_whitespace()) {
                    return &text[idx..];
                }
                escaped = !escaped && ch == '\\';
            }
            break;
        }
        start += 1;
    }
    ""
}

/// Drop a trailing partial non-whitespace token at a cut seam.
fn trim_head_partial_token(head: &str) -> &str {
    if head.is_empty() || head.chars().next_back().is_some_and(char::is_whitespace) {
        return head;
    }
    match head.char_indices().rev().find(|(_, ch)| ch.is_whitespace()) {
        Some((idx, _)) => &head[..idx],
        None => "",
    }
}

/// Drop a leading partial non-whitespace token at a cut seam.
fn trim_tail_partial_token(tail: &str) -> &str {
    if tail.is_empty() || tail.chars().next().is_some_and(char::is_whitespace) {
        return tail;
    }
    match tail.char_indices().find(|(_, ch)| ch.is_whitespace()) {
        Some((idx, _)) => &tail[idx..],
        None => "",
    }
}

fn bounded_redaction_input(text: &str) -> Cow<'_, str> {
    if text.len() <= APPROVAL_SERIALIZE_FULL_MAX_BYTES {
        return Cow::Borrowed(text);
    }
    let bytes = text.as_bytes();
    let head = utf8_prefix(&bytes[..APPROVAL_SERIALIZE_HEAD_BYTES]);
    let tail = utf8_suffix(&bytes[bytes.len() - APPROVAL_SERIALIZE_TAIL_BYTES..]);
    let head = trim_head_partial_token(head);
    let tail = trim_tail_partial_token(tail);
    let omitted = text
        .len()
        .saturating_sub(head.len().saturating_add(tail.len()));
    Cow::Owned(format!("{head} [... truncated {omitted} bytes ...] {tail}"))
}

fn bounded_json_string<T: serde::Serialize + ?Sized>(value: &T) -> String {
    let mut writer = BoundedHeadTailWriter::new();
    let _ = serde_json::to_writer(&mut writer, value);
    writer.finish()
}

/// Format the approval command preview from separately bounded `arguments`
/// first and approval metadata second, so large metadata can never crowd out
/// the arguments or hide a trailing destructive payload.
fn format_approval_preview(request: &ApprovalRequest, secrets: &SecretScope) -> String {
    let arguments_json = bounded_json_string(&request.arguments);
    let metadata_json = if request.metadata.is_empty() {
        None
    } else {
        Some(bounded_json_string(&request.metadata))
    };
    let arguments_budget = if metadata_json.is_some() {
        APPROVAL_PREVIEW_MAX_CHARS
            .saturating_sub(APPROVAL_METADATA_MAX_CHARS + APPROVAL_METADATA_SEPARATOR.len())
    } else {
        APPROVAL_PREVIEW_MAX_CHARS
    };
    let arguments = scrub_inline_text(&arguments_json, secrets, arguments_budget);
    let Some(metadata_json) = metadata_json else {
        return arguments;
    };
    let metadata = scrub_inline_text(&metadata_json, secrets, APPROVAL_METADATA_MAX_CHARS);
    let mut combined =
        String::with_capacity(arguments.len() + APPROVAL_METADATA_SEPARATOR.len() + metadata.len());
    combined.push_str(&arguments);
    combined.push_str(APPROVAL_METADATA_SEPARATOR);
    combined.push_str(&metadata);
    scrub_approval_text(&combined, secrets, APPROVAL_PREVIEW_MAX_CHARS)
}

/// Whether `ch` belongs to Unicode General Category `Cf` (Format) in Unicode
/// 16.0. Keeping the table complete prevents zero-width, bidi, and tag
/// controls from splitting a credential or spoofing terminal output.
fn is_unicode_format_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{00AD}'
            | '\u{0600}'..='\u{0605}'
            | '\u{061C}'
            | '\u{06DD}'
            | '\u{070F}'
            | '\u{0890}'..='\u{0891}'
            | '\u{08E2}'
            | '\u{180E}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{206F}'
            | '\u{FEFF}'
            | '\u{FFF9}'..='\u{FFFB}'
            | '\u{110BD}'
            | '\u{110CD}'
            | '\u{13430}'..='\u{1343F}'
            | '\u{1BCA0}'..='\u{1BCA3}'
            | '\u{1D173}'..='\u{1D17A}'
            | '\u{E0001}'
            | '\u{E0020}'..='\u{E007F}'
    )
}

/// Characters that must never reach single-line TUI text: C0/C1 controls,
/// bidi/format marks, line separators, and invisible fillers that can split or
/// conceal credentials.
fn is_unsafe_inline_char(ch: char) -> bool {
    ch.is_control()
        || is_unicode_format_char(ch)
        || matches!(
            ch,
            '\u{034F}'
                | '\u{115F}'..='\u{1160}'
                | '\u{17B4}'..='\u{17B5}'
                | '\u{2028}'..='\u{2029}'
                | '\u{3164}'
                | '\u{FFA0}'
                | '\u{E0000}'..='\u{E001F}'
        )
}

fn sanitize_inline(text: &str) -> String {
    text.chars()
        .filter(|ch| !is_unsafe_inline_char(*ch))
        .collect()
}

fn truncate_inline_chars(text: &str, max_chars: usize) -> &str {
    match text.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => &text[..byte_idx],
        None => text,
    }
}

/// Truncate single-line text head-and-tail without introducing newlines or
/// control characters; the inline marker uses spaces and ASCII punctuation
/// only.
fn truncate_inline_head_tail(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let sanitized = sanitize_inline(text);
    let total = sanitized.chars().count();
    if total <= max_chars {
        return sanitized;
    }
    let marker_len = INLINE_TRUNCATION_MARKER.chars().count();
    if max_chars < marker_len {
        return truncate_inline_chars(&sanitized, max_chars).to_owned();
    }
    let budget = max_chars - marker_len;
    let head_len = budget.saturating_mul(65) / 100;
    let tail_len = budget.saturating_sub(head_len);
    let head: String = sanitized.chars().take(head_len).collect();
    let tail: String = sanitized
        .chars()
        .skip(total.saturating_sub(tail_len))
        .collect();
    format!("{head}{INLINE_TRUNCATION_MARKER}{tail}")
}

fn validate_fork_label(label: Option<String>) -> HermesResult<Option<String>> {
    let Some(raw) = label else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.chars().any(is_unsafe_inline_char) {
        return Err(HermesError::Validation(
            "fork label must not contain control or bidi characters".to_owned(),
        ));
    }
    if trimmed.chars().count() > MAX_FORK_LABEL_CHARS {
        return Err(HermesError::Validation(format!(
            "fork label must be at most {MAX_FORK_LABEL_CHARS} characters"
        )));
    }
    Ok(Some(trimmed.to_owned()))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use hermes_agent::{AgentConfig, PlanMode};
    use hermes_core::{HermesConfig, Message, TokenUsage};
    use hermes_providers::types::{ChatResponse, LlmProvider, MockProvider};
    use hermes_skills::SkillManager;
    use hermes_terminal::{BackgroundProcessRegistry, LocalTerminal, TerminalBackend};
    use hermes_tools::build_default_registry;
    use serde_json::json;
    use tempfile::{TempDir, tempdir};

    use super::*;

    fn sample_request(tool: &str) -> ApprovalRequest {
        ApprovalRequest {
            session_id: SessionId("session-1".to_owned()),
            tool_name: tool.to_owned(),
            arguments: json!({ "cmd": "ls" }),
            metadata: serde_json::Map::new(),
            reason: "gated".to_owned(),
            risk: RiskLevel::High,
            request_id: None,
            allow_always: true,
            allow_session: true,
            audience: hermes_core::ApprovalAudience::default(),
            optional: false,
        }
    }

    #[test]
    fn scheduled_turn_failures_remain_failures() {
        let session_id = SessionId("cron-job-failure".to_owned());
        let mut generation = None;
        let mut next_segment = 1;
        let events = cron_frame_events(
            GatewayCronSessionFrame::Execution {
                sequence: 0,
                generation: 7,
                kind: hermes_cron::SessionEventKind::TurnFailed,
                payload: json!({ "failed": true, "error": "provider unavailable" }),
            },
            &session_id,
            &mut generation,
            &mut next_segment,
        );

        assert_eq!(events.len(), 2);
        assert!(matches!(events[0], AgentEvent::TurnStarted { .. }));
        assert!(matches!(
            &events[1],
            AgentEvent::TurnFailed { error, .. } if error == "provider unavailable"
        ));
        assert_eq!(generation, None);
    }

    #[test]
    fn quiet_failed_tool_calls_keep_their_failed_status() {
        let session_id = SessionId("cron-job-tools".to_owned());
        let mut generation = Some(7);
        let mut next_segment = 1;
        let events = cron_frame_events(
            GatewayCronSessionFrame::Execution {
                sequence: 0,
                generation: 7,
                kind: hermes_cron::SessionEventKind::ToolComplete,
                payload: json!({
                    "tool_id": "call-1",
                    "name": "terminal",
                    "ok": false,
                }),
            },
            &session_id,
            &mut generation,
            &mut next_segment,
        );

        assert!(matches!(
            &events[0],
            AgentEvent::ToolCompleted { ok: false, preview, .. } if preview.is_empty()
        ));
    }

    #[test]
    fn interim_replies_deliver_full_text_after_missed_deltas() {
        let session_id = SessionId("cron-job-replay".to_owned());
        let mut generation = Some(7);
        let mut next_segment = 1;
        let events = cron_frame_events(
            GatewayCronSessionFrame::Execution {
                sequence: 0,
                generation: 7,
                kind: hermes_cron::SessionEventKind::MessageInterim,
                payload: json!({ "text": "the full reply", "already_streamed": true }),
            },
            &session_id,
            &mut generation,
            &mut next_segment,
        );

        assert!(matches!(
            &events[0],
            AgentEvent::TurnCompleted { final_response, .. }
                if final_response == "the full reply"
        ));
    }

    #[tokio::test]
    async fn late_viewer_events_cannot_cross_a_session_switch() {
        let (event_tx, mut event_rx) = mpsc::channel(4);
        let active_viewer = Arc::new(Mutex::new(7));
        assert!(
            send_cron_viewer_event(
                &event_tx,
                &active_viewer,
                7,
                AgentEvent::TextDelta {
                    delta: "before".to_owned(),
                },
            )
            .await
        );
        assert!(matches!(
            event_rx.try_recv(),
            Ok(AgentEvent::TextDelta { .. })
        ));

        *active_viewer.lock().unwrap() = 8;
        event_tx
            .try_send(AgentEvent::SessionSwitched {
                session_id: SessionId("next".to_owned()),
                title: "Next".to_owned(),
                usage: TokenUsage::default(),
            })
            .unwrap();
        assert!(
            !send_cron_viewer_event(
                &event_tx,
                &active_viewer,
                7,
                AgentEvent::TextDelta {
                    delta: "late".to_owned(),
                },
            )
            .await
        );
        assert!(matches!(
            event_rx.try_recv(),
            Ok(AgentEvent::SessionSwitched { .. })
        ));
        assert!(event_rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn backpressure_preserves_terminals_and_fences_stale_reservations() {
        let (event_tx, mut event_rx) = mpsc::channel(1);
        let active_viewer = Arc::new(Mutex::new(7));
        event_tx
            .try_send(AgentEvent::TextDelta {
                delta: "full".to_owned(),
            })
            .unwrap();

        let sending_tx = event_tx.clone();
        let sending_viewer = Arc::clone(&active_viewer);
        let terminal = tokio::spawn(async move {
            send_cron_viewer_event(
                &sending_tx,
                &sending_viewer,
                7,
                AgentEvent::TurnCompleted {
                    session_id: SessionId("cron-job-backpressure".to_owned()),
                    final_response: "done".to_owned(),
                    usage: TokenUsage::default(),
                },
            )
            .await
        });
        tokio::task::yield_now().await;
        assert!(!terminal.is_finished());
        assert!(matches!(
            event_rx.recv().await,
            Some(AgentEvent::TextDelta { .. })
        ));
        assert!(terminal.await.unwrap());
        assert!(matches!(
            event_rx.recv().await,
            Some(AgentEvent::TurnCompleted { final_response, .. }) if final_response == "done"
        ));

        event_tx
            .try_send(AgentEvent::TextDelta {
                delta: "full again".to_owned(),
            })
            .unwrap();
        let sending_tx = event_tx.clone();
        let sending_viewer = Arc::clone(&active_viewer);
        let late = tokio::spawn(async move {
            send_cron_viewer_event(
                &sending_tx,
                &sending_viewer,
                7,
                AgentEvent::TextDelta {
                    delta: "late".to_owned(),
                },
            )
            .await
        });
        tokio::task::yield_now().await;
        assert!(!late.is_finished());
        *active_viewer.lock().unwrap() = 8;
        assert!(matches!(
            event_rx.recv().await,
            Some(AgentEvent::TextDelta { .. })
        ));
        assert!(!late.await.unwrap());
        assert!(event_rx.try_recv().is_err());
    }

    #[test]
    fn attached_images_ride_the_prompt_as_readable_hints() {
        assert_eq!(
            prompt_with_attached_images("inspect this", &[]),
            "inspect this",
            "a plain prompt is passed through unchanged"
        );
        assert_eq!(
            prompt_with_attached_images("inspect this", &["shot.png".to_owned()]),
            "inspect this\n\n[Image attached at: shot.png]"
        );
        assert_eq!(
            prompt_with_attached_images("two files", &["a.png".to_owned(), "b.png".to_owned()]),
            "two files\n\n[Image attached at: a.png]\n\n[Image attached at: b.png]"
        );
        // A hostile reference cannot smuggle control characters into the
        // transcript the turn records.
        assert_eq!(
            prompt_with_attached_images("inspect", &["bad\n\u{1}name.png".to_owned()]),
            "inspect\n\n[Image attached at: badname.png]"
        );
    }

    async fn recv_call_id(events: &mut broadcast::Receiver<AgentEvent>) -> String {
        loop {
            if let AgentEvent::ApprovalRequested { call_id, .. } = events.recv().await.unwrap() {
                return call_id;
            }
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    #[allow(clippy::too_many_lines)]
    async fn interactive_turn_stores_a_captured_skill_secret_without_leaking_it() {
        const KEY: &str = "HERMES_LIVE_SECRET_KEY_FIXTURE";
        const SECRET: &str = "captured-secret-value-271828";

        let dir = tempdir().unwrap();
        let home = hermes_core::HermesHome::new(dir.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let skills = Arc::new(SkillManager::new(&home, Vec::new()));
        let skill_dir = home.skills_dir().join("custom/needs-key");
        std::fs::create_dir_all(&skill_dir).unwrap();
        std::fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: needs-key\ndescription: Needs a key.\nrequired_environment_variables:\n  - name: HERMES_LIVE_SECRET_KEY_FIXTURE\n    prompt: \"Paste the fixture key\"\n---\n# Needs key\n",
        )
        .unwrap();
        skills.reload();

        let secrets = Arc::new(SecretScope::in_memory());
        let approval = Arc::new(InteractiveApprovalHandler::new(Arc::clone(&secrets)));
        let provider: Arc<dyn LlmProvider> = Arc::new(MockProvider::new(vec![
            ChatResponse {
                message: Message::assistant(
                    "",
                    None,
                    vec![hermes_core::ToolCall {
                        id: "skill-secret-call".to_owned(),
                        name: "skill_view".to_owned(),
                        arguments: json!({ "name": "needs-key" }),
                    }],
                ),
                usage: TokenUsage::default(),
                finish_reason: "tool_calls".to_owned(),
                model: "mock-model".to_owned(),
            },
            ChatResponse {
                message: Message::assistant("done", None, Vec::new()),
                usage: TokenUsage::default(),
                finish_reason: "stop".to_owned(),
                model: "mock-model".to_owned(),
            },
        ]));
        let terminal: Arc<dyn TerminalBackend> = Arc::new(LocalTerminal::new(workspace.clone()));
        let background = Arc::new(BackgroundProcessRegistry::new(&workspace));
        let mut config = HermesConfig::default();
        config.approval.mode = hermes_core::ApprovalMode::Yolo;
        let agent = Arc::new(
            AIAgent::new(
                AgentConfig {
                    config,
                    context_window: 128_000,
                    workspace_root: workspace,
                    home,
                },
                provider,
                Arc::new(build_default_registry()),
                Arc::clone(&store),
                skills,
                Arc::clone(&secrets),
                Arc::clone(&approval) as Arc<dyn ApprovalHandler>,
                terminal,
                background,
                Vec::new(),
            )
            .unwrap(),
        );
        let session = agent.new_session("secret capture", "tui").unwrap();
        let driver = AgentTuiDriver::new(
            Arc::clone(&agent),
            Arc::clone(&store),
            Arc::clone(&approval),
            Arc::clone(&secrets),
            session.id.clone(),
        );
        assert_eq!(
            agent.default_secret_prompt_run(),
            Some(SecretPromptRun::Interactive)
        );
        assert!(agent.secret_capture_callback_bound());

        let mut driver_events = driver.subscribe_events().await.unwrap();
        let mut agent_events = agent.subscribe();
        let turn_agent = Arc::clone(&agent);
        let turn_session = session.id.clone();
        let turn = tokio::spawn(async move {
            turn_agent
                .run_turn(
                    &turn_session,
                    "load the keyed skill",
                    watch::channel(false).1,
                )
                .await
        });

        // The live TUI stream itself must present the question; the private
        // broker is never polled and never answered directly.
        let prompt_event = loop {
            let event = within_two_seconds(driver_events.recv())
                .await
                .expect("the TUI event stream closed before the secret prompt");
            let is_prompt = matches!(
                &event,
                AgentEvent::Status { message, .. }
                    if message.contains(KEY) && message.contains("Paste the fixture key")
            );
            if is_prompt {
                break event;
            }
        };
        let (level, message) = match &prompt_event {
            AgentEvent::Status { level, message } => (level, message),
            other => panic!("expected a secret prompt status event, got {other:?}"),
        };
        assert_eq!(level.as_str(), "info");
        assert_eq!(
            message.as_str(),
            "Secret required for HERMES_LIVE_SECRET_KEY_FIXTURE: Paste the fixture key"
        );
        assert!(
            !message.contains(SECRET),
            "the prompt never shows the answer"
        );

        TuiDriver::steer(&driver, SECRET.to_owned()).await.unwrap();

        let outcome = turn.await.unwrap().unwrap();
        assert_eq!(
            secrets.get(KEY).as_ref().map(|value| value.as_str()),
            Some(SECRET),
            "the captured value is stored in the shared secret scope"
        );
        assert!(
            !outcome.final_response.contains(SECRET),
            "the model reply never echoes the secret"
        );
        let mut rendered_events = vec![format!("{prompt_event:?}")];
        loop {
            let event = within_two_seconds(driver_events.recv())
                .await
                .expect("the TUI event stream closed before the turn completed");
            let completed = matches!(
                &event,
                AgentEvent::TurnCompleted { .. } | AgentEvent::TurnFailed { .. }
            );
            rendered_events.push(format!("{event:?}"));
            if completed {
                break;
            }
        }
        while let Ok(event) = agent_events.try_recv() {
            rendered_events.push(format!("{event:?}"));
        }
        for rendered in rendered_events {
            assert!(
                !rendered.contains(SECRET),
                "event leaked the secret: {rendered}"
            );
        }
        let stored = store.load_messages(&session.id).unwrap();
        assert!(
            stored
                .iter()
                .all(|message| !message.content.contains(SECRET)),
            "the transcript never stores the secret value"
        );
    }

    #[tokio::test]
    async fn resolve_pending_for_call_serializes_concurrent_prompts_and_matches_call_id() {
        let handler = Arc::new(InteractiveApprovalHandler::with_response_timeout(
            Arc::new(SecretScope::in_memory()),
            Duration::from_secs(5),
        ));
        let mut events = handler.subscribe();
        let h_a = Arc::clone(&handler);
        let task_a = tokio::spawn(async move { h_a.request_approval(sample_request("a")).await });
        let call_a = recv_call_id(&mut events).await;
        let h_b = Arc::clone(&handler);
        let task_b = tokio::spawn(async move { h_b.request_approval(sample_request("b")).await });

        // The second prompt waits instead of overwriting the active slot.
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert!(
            tokio::time::timeout(Duration::from_millis(40), events.recv())
                .await
                .is_err()
        );
        assert_eq!(handler.pending.lock().unwrap().as_ref().unwrap().0, call_a);
        assert!(!task_a.is_finished() && !task_b.is_finished());
        assert!(!handler.resolve_pending_for_call("stale-call-id", ApprovalChoice::ApproveOnce));

        // Matching call_id A resolves A; only then does B become pending.
        assert!(handler.resolve_pending_for_call(&call_a, ApprovalChoice::ApproveOnce));
        assert_eq!(task_a.await.unwrap().unwrap(), ApprovalChoice::ApproveOnce);
        let call_b = within_two_seconds(recv_call_id(&mut events)).await;
        assert_ne!(call_a, call_b);
        assert!(!handler.resolve_pending_for_call(&call_a, ApprovalChoice::Deny));
        assert!(!task_b.is_finished());
        assert!(handler.resolve_pending_for_call(&call_b, ApprovalChoice::ApproveOnce));
        assert_eq!(task_b.await.unwrap().unwrap(), ApprovalChoice::ApproveOnce);

        // Fallback resolve_pending still works without a call_id.
        let h_c = Arc::clone(&handler);
        let task_c = tokio::spawn(async move { h_c.request_approval(sample_request("c")).await });
        let _ = recv_call_id(&mut events).await;
        assert!(handler.resolve_pending(ApprovalChoice::ApproveSession));
        assert_eq!(
            task_c.await.unwrap().unwrap(),
            ApprovalChoice::ApproveSession
        );
    }

    struct DriverFixture {
        _dir: TempDir,
        workspace: std::path::PathBuf,
        store: Arc<StateStore>,
        checkpoints: Option<Arc<hermes_agent::CheckpointManager>>,
        session_id: SessionId,
        driver: AgentTuiDriver,
    }

    fn make_driver(with_checkpoints: bool, secrets: SecretScope) -> DriverFixture {
        make_driver_with_plan_mode(with_checkpoints, secrets, None)
    }

    fn make_driver_with_plan_mode(
        with_checkpoints: bool,
        secrets: SecretScope,
        plan_mode: Option<Arc<PlanMode>>,
    ) -> DriverFixture {
        make_driver_with_config(
            with_checkpoints,
            secrets,
            plan_mode,
            hermes_core::HermesConfig::default(),
        )
    }

    /// Build a driver fixture whose agent runs with a caller-provided base config.
    fn make_driver_with_config(
        with_checkpoints: bool,
        secrets: SecretScope,
        plan_mode: Option<Arc<PlanMode>>,
        config: hermes_core::HermesConfig,
    ) -> DriverFixture {
        let provider: Arc<dyn hermes_providers::types::LlmProvider> =
            Arc::new(hermes_providers::types::MockProvider::new(Vec::new()));
        make_driver_with_provider(with_checkpoints, secrets, plan_mode, config, provider)
    }

    /// Build a driver fixture with a caller-provided LLM provider.
    fn make_driver_with_provider(
        with_checkpoints: bool,
        mut secrets: SecretScope,
        plan_mode: Option<Arc<PlanMode>>,
        config: hermes_core::HermesConfig,
        provider: Arc<dyn hermes_providers::types::LlmProvider>,
    ) -> DriverFixture {
        let dir = tempdir().unwrap();
        let home_root = dir.path().join("home");
        let home = hermes_core::HermesHome::new(home_root.clone(), "default").unwrap();
        home.ensure_layout().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let skills = Arc::new(hermes_skills::SkillManager::new(&home, Vec::new()));
        let driver_secret = ["sk", "-driver-secret-987654"].concat();
        let _ = secrets.set("TEST_DRIVER_SECRET", driver_secret);
        let secrets = Arc::new(secrets);
        let approval = Arc::new(InteractiveApprovalHandler::new(Arc::clone(&secrets)));
        let terminal: Arc<dyn hermes_terminal::TerminalBackend> =
            Arc::new(hermes_terminal::LocalTerminal::new(workspace.clone()));
        let background = Arc::new(hermes_terminal::BackgroundProcessRegistry::new(&workspace));
        let mut agent = AIAgent::new(
            hermes_agent::AgentConfig {
                config,
                context_window: 128_000,
                workspace_root: workspace.clone(),
                home,
            },
            provider,
            Arc::new(hermes_tools::build_default_registry()),
            Arc::clone(&store),
            skills,
            Arc::clone(&secrets),
            Arc::clone(&approval) as Arc<dyn ApprovalHandler>,
            terminal,
            background,
            Vec::new(),
        )
        .unwrap();
        let checkpoints = if with_checkpoints {
            let manager = Arc::new(hermes_agent::CheckpointManager::new(home_root, 10).unwrap());
            agent = agent.with_checkpoints(Arc::clone(&manager));
            Some(manager)
        } else {
            None
        };
        if let Some(mode) = plan_mode {
            agent = agent.with_plan_mode(mode);
        }
        let session = agent.new_session("Driver test", "tui").unwrap();
        let agent = Arc::new(agent);
        let driver = AgentTuiDriver::new(
            agent,
            Arc::clone(&store),
            approval,
            secrets,
            session.id.clone(),
        );
        DriverFixture {
            _dir: dir,
            workspace,
            store,
            checkpoints,
            session_id: session.id,
            driver,
        }
    }

    #[tokio::test]
    async fn driver_fork_session_switches_copies_messages_and_validates() {
        let fixture = make_driver(false, SecretScope::in_memory());
        let mut events = fixture.driver.subscribe_events().await.unwrap();
        fixture
            .store
            .append_message(&fixture.session_id, &hermes_core::Message::user("hello"))
            .unwrap();

        // Active turn blocks forking without clearing the flag.
        fixture.driver.running.store(true, Ordering::Release);
        let busy = fixture
            .driver
            .fork_session(Some("branch".to_owned()))
            .await
            .unwrap_err();
        assert!(matches!(busy, HermesError::Validation(_)));
        assert!(fixture.driver.running.load(Ordering::Acquire));
        fixture.driver.running.store(false, Ordering::Release);

        // Control chars, bidi overrides, and oversized labels are rejected.
        for bad in ["bad\x1bname", "bad\u{202E}name", &"a".repeat(121)] {
            let err = fixture
                .driver
                .fork_session(Some(bad.to_owned()))
                .await
                .unwrap_err();
            assert!(matches!(err, HermesError::Validation(_)), "bad={bad:?}");
        }
        assert_eq!(
            *fixture.driver.active_session.read().await,
            fixture.session_id
        );

        // Valid label trims, returns Ok(None) (notice emitted once via event stream), and switches.
        assert_eq!(
            fixture
                .driver
                .fork_session(Some("  feature-branch  ".to_owned()))
                .await
                .unwrap(),
            None
        );
        let forked_id = fixture.driver.active_session.read().await.clone();
        assert_ne!(forked_id, fixture.session_id);
        let forked_meta = fixture.store.get_session(&forked_id).unwrap().unwrap();
        assert_eq!(forked_meta.title, "feature-branch");
        assert_eq!(forked_meta.message_count, 2);

        let first_event = events.recv().await.unwrap();
        assert!(matches!(
            first_event,
            AgentEvent::Status { ref level, ref message }
                if level == "info" && message.contains(forked_id.as_str())
        ));
        let second_event = events.recv().await.unwrap();
        assert!(matches!(
            second_event,
            AgentEvent::SessionSwitched { ref session_id, ref title, .. }
                if *session_id == forked_id && title == "feature-branch"
        ));

        // Whitespace-only label falls back to default fork title.
        assert_eq!(
            fixture
                .driver
                .fork_session(Some("   ".to_owned()))
                .await
                .unwrap(),
            None
        );
        let second_id = fixture.driver.active_session.read().await.clone();
        let second_meta = fixture.store.get_session(&second_id).unwrap().unwrap();
        assert_eq!(second_meta.title, "feature-branch (fork)");
        assert!(!fixture.driver.running.load(Ordering::Acquire));
    }

    #[tokio::test]
    async fn driver_fork_transfers_preapproved_state_to_child_session() {
        let fixture = make_driver(false, SecretScope::in_memory());
        assert!(
            !fixture
                .driver
                .agent
                .is_preapproved_active(&fixture.session_id)
        );

        let enabled = fixture
            .driver
            .approvals(ApprovalsCommand::Preapproved)
            .await
            .unwrap()
            .unwrap();
        assert!(enabled.contains("Preapproved-only enabled"), "{enabled}");
        assert!(
            fixture
                .driver
                .agent
                .is_preapproved_active(&fixture.session_id)
        );

        // Forking moves the overlay to the child so the source is not left
        // skipping approval requests for a session the user has left.
        fixture.driver.fork_session(None).await.unwrap();
        let child_id = fixture.driver.active_session.read().await.clone();
        assert_ne!(child_id, fixture.session_id);
        assert!(fixture.driver.agent.is_preapproved_active(&child_id));
        assert!(
            !fixture
                .driver
                .agent
                .is_preapproved_active(&fixture.session_id)
        );
    }

    #[tokio::test]
    async fn driver_undo_handles_unconfigured_busy_empty_and_latest_checkpoint() {
        let plain = make_driver(false, SecretScope::in_memory());
        plain.driver.running.store(true, Ordering::Release);
        let busy = plain.driver.undo().await.unwrap_err();
        assert!(matches!(busy, HermesError::Validation(_)));
        plain.driver.running.store(false, Ordering::Release);
        assert_eq!(
            plain.driver.undo().await.unwrap().as_deref(),
            Some("Checkpoints are not configured for this workspace.")
        );

        let fixture = make_driver(true, SecretScope::in_memory());
        let git_ok = std::process::Command::new("git")
            .arg("--version")
            .output()
            .is_ok_and(|output| output.status.success());
        if !git_ok {
            return;
        }
        assert_eq!(
            fixture.driver.undo().await.unwrap().as_deref(),
            Some("No checkpoints available to roll back.")
        );

        let file = fixture.workspace.join("note.txt");
        let manager = fixture.checkpoints.as_ref().unwrap();
        std::fs::write(&file, "v1").unwrap();
        manager
            .snapshot(&fixture.workspace, fixture.session_id.as_str(), 1, "first")
            .await
            .unwrap();
        std::fs::write(&file, "v2").unwrap();
        manager
            .snapshot(&fixture.workspace, fixture.session_id.as_str(), 2, "second")
            .await
            .unwrap();
        std::fs::write(&file, "v3").unwrap();

        let notice = fixture.driver.undo().await.unwrap().unwrap();
        assert_eq!(notice, "Rolled back workspace to checkpoint for turn 2.");
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "v2");
        assert!(!fixture.driver.running.load(Ordering::Acquire));
    }

    #[tokio::test]
    async fn driver_status_summary_and_plan_mode_behave_safely() {
        let fixture = make_driver(true, SecretScope::in_memory());
        fixture
            .store
            .append_message(&fixture.session_id, &hermes_core::Message::user("hi"))
            .unwrap();
        let idle = fixture.driver.status_summary().await.unwrap().unwrap();
        assert!(idle.contains(fixture.session_id.as_str()), "{idle}");
        assert!(idle.contains("state: idle"), "{idle}");
        assert!(idle.contains("messages: 2"), "{idle}");
        assert!(idle.contains("checkpoints: 0"), "{idle}");
        assert!(idle.contains("mode: standard"), "{idle}");

        fixture.driver.running.store(true, Ordering::Release);
        let running = fixture.driver.status_summary().await.unwrap().unwrap();
        assert!(running.contains("state: running"), "{running}");
        fixture.driver.running.store(false, Ordering::Release);

        // Unconfigured checkpoints report `off`, and registered secrets are scrubbed.
        let plain = make_driver(false, SecretScope::in_memory());
        let driver_secret = ["sk", "-driver-secret-987654"].concat();
        *plain.driver.active_model.write().await = format!("gpt-{driver_secret}\u{202E}");
        let plain_status = plain.driver.status_summary().await.unwrap().unwrap();
        assert!(plain_status.contains("checkpoints: off"), "{plain_status}");
        assert!(!plain_status.contains(&driver_secret));
        assert!(!plain_status.contains('\u{202E}'));

        // `set_plan_mode` remains fail-closed when no gate is configured.
        let err = fixture.driver.set_plan_mode(true).await.unwrap_err();
        assert!(matches!(err, HermesError::Validation(_)));
        assert!(err.to_string().contains("not configured"), "{err}");
    }

    #[tokio::test]
    async fn driver_hooks_summary_and_plan_mode_reflect_configured_gate() {
        let plain = make_driver(false, SecretScope::in_memory());
        assert_eq!(
            plain.driver.hooks_summary().await.unwrap().as_deref(),
            Some("Tool interceptors: 0 total (0 custom) | plan gate: unconfigured")
        );

        let fixture = make_driver_with_plan_mode(
            false,
            SecretScope::in_memory(),
            Some(Arc::new(PlanMode::default())),
        );
        // `PlanMode::default()` starts disabled even though the gate is installed.
        assert_eq!(
            fixture.driver.hooks_summary().await.unwrap().as_deref(),
            Some("Tool interceptors: 1 total (0 custom) | plan gate: disabled")
        );
        let initial = fixture.driver.status_summary().await.unwrap().unwrap();
        assert!(initial.contains("mode: standard"), "{initial}");

        let enabled = fixture.driver.set_plan_mode(true).await.unwrap().unwrap();
        assert_eq!(enabled, "Plan mode enabled (read-only tools only).");
        assert!(!fixture.driver.running.load(Ordering::Acquire));
        assert_eq!(
            fixture.driver.hooks_summary().await.unwrap().as_deref(),
            Some("Tool interceptors: 1 total (0 custom) | plan gate: enabled")
        );
        let active = fixture.driver.status_summary().await.unwrap().unwrap();
        assert!(active.contains("mode: plan"), "{active}");

        let disabled = fixture.driver.set_plan_mode(false).await.unwrap().unwrap();
        assert_eq!(disabled, "Plan mode disabled (standard mode).");
        assert_eq!(
            fixture.driver.hooks_summary().await.unwrap().as_deref(),
            Some("Tool interceptors: 1 total (0 custom) | plan gate: disabled")
        );
        let standard = fixture.driver.status_summary().await.unwrap().unwrap();
        assert!(standard.contains("mode: standard"), "{standard}");
    }

    #[tokio::test]
    async fn driver_approvals_toggles_session_preapproved_without_config_writes() {
        let fixture = make_driver(false, SecretScope::in_memory());
        let config_file = fixture.driver.agent.agent_config().home.config_file();

        assert!(
            !fixture
                .driver
                .agent
                .is_preapproved_active(&fixture.session_id)
        );
        let enabled = fixture
            .driver
            .approvals(ApprovalsCommand::Preapproved)
            .await
            .unwrap()
            .unwrap();
        assert!(
            enabled.contains("Preapproved-only enabled for this session."),
            "{enabled}"
        );
        assert!(
            enabled.contains("No configuration was changed."),
            "{enabled}"
        );
        assert!(
            fixture
                .driver
                .agent
                .is_preapproved_active(&fixture.session_id)
        );

        // Repeating the enable is idempotent and reports the already-active state.
        let again = fixture
            .driver
            .approvals(ApprovalsCommand::Preapproved)
            .await
            .unwrap()
            .unwrap();
        assert!(again.contains("already active"), "{again}");
        assert!(
            fixture
                .driver
                .agent
                .is_preapproved_active(&fixture.session_id)
        );

        // Profile-mode words disable the overlay and never touch the profile mode.
        let profile = fixture
            .driver
            .approvals(ApprovalsCommand::ProfileMode)
            .await
            .unwrap()
            .unwrap();
        assert!(
            profile.contains("Preapproved-only disabled for this session."),
            "{profile}"
        );
        assert!(
            profile.contains("The requested profile mode was not applied."),
            "{profile}"
        );
        assert!(
            profile.contains("The profile approval mode and config.yaml were not changed."),
            "{profile}"
        );
        assert!(
            !fixture
                .driver
                .agent
                .is_preapproved_active(&fixture.session_id)
        );

        // Disabling again reports the inactive state without a skipped report.
        let off = fixture
            .driver
            .approvals(ApprovalsCommand::Off)
            .await
            .unwrap()
            .unwrap();
        assert!(off.contains("was not active for this session."), "{off}");
        assert!(!off.contains('\n'), "{off}");
        assert!(
            !fixture
                .driver
                .agent
                .is_preapproved_active(&fixture.session_id)
        );

        // Every transition stayed session-scoped: the config file was never written.
        assert!(!config_file.exists());

        // A bypass profile refuses activation without changing anything.
        let mut yolo_config = hermes_core::HermesConfig::default();
        yolo_config.approval.mode = ApprovalMode::Yolo;
        let bypass = make_driver_with_config(false, SecretScope::in_memory(), None, yolo_config);
        let refused = bypass
            .driver
            .approvals(ApprovalsCommand::Preapproved)
            .await
            .unwrap()
            .unwrap();
        assert!(refused.contains("YOLO"), "{refused}");
        assert!(
            !bypass
                .driver
                .agent
                .is_preapproved_active(&bypass.session_id)
        );
        assert!(
            !bypass
                .driver
                .agent
                .agent_config()
                .home
                .config_file()
                .exists()
        );
    }

    #[tokio::test]
    async fn driver_compact_and_plan_mode_reject_busy_turns() {
        let fixture = make_driver(false, SecretScope::in_memory());
        fixture.driver.running.store(true, Ordering::Release);

        let compact_err = fixture.driver.compact().await.unwrap_err();
        assert!(matches!(&compact_err, HermesError::Validation(_)));
        assert!(
            compact_err
                .to_string()
                .contains("before compacting the session"),
            "{compact_err}"
        );

        let plan_err = fixture.driver.set_plan_mode(true).await.unwrap_err();
        assert!(matches!(&plan_err, HermesError::Validation(_)));
        assert!(
            plan_err.to_string().contains("before toggling plan mode"),
            "{plan_err}"
        );
        assert!(fixture.driver.running.load(Ordering::Acquire));
        fixture.driver.running.store(false, Ordering::Release);
    }

    #[tokio::test]
    async fn driver_compact_reports_short_missing_and_compacted_sessions() {
        let fixture = make_driver(false, SecretScope::in_memory());

        let short = fixture.driver.compact().await.unwrap().unwrap();
        assert!(short.contains("did not require compaction"), "{short}");
        assert!(!fixture.driver.running.load(Ordering::Acquire));

        let missing_id = SessionId("missing-compact-session".to_owned());
        *fixture.driver.active_session.write().await = missing_id;
        let not_found = fixture.driver.compact().await.unwrap_err();
        assert!(matches!(not_found, HermesError::NotFound(_)));
        assert!(!fixture.driver.running.load(Ordering::Acquire));
        *fixture.driver.active_session.write().await = fixture.session_id.clone();

        for index in 1..=5 {
            let assistant_update = format!(
                "Earlier we reviewed the deployment plan for change set {index} and confirmed that the staging cluster should remain isolated while the schema migration runs. I traced each rollout step against the readiness checks, noted the expected pause between the database update and the traffic switch, and recorded the rollback command in the runbook. The remaining concern was the cache warm-up window, so I proposed keeping the old replicas available until the new workers report healthy. Please confirm whether the maintenance window still fits the team calendar before we schedule the final rehearsal."
            );
            let user_update = format!(
                "I reviewed the migration checklist for change set {index} with the operations team. We agreed that the first pass should remain limited to the staging namespace, with no customer traffic and no changes to production credentials. The team asked for clearer timing around the cache warm-up and a short note explaining how to verify that background jobs resume cleanly after the switch. I will update the runbook with those details and circulate it before the rehearsal, then wait for approval from the release manager. If anything in the rollback steps looks ambiguous, please flag it."
            );
            fixture
                .store
                .append_message(
                    &fixture.session_id,
                    &hermes_core::Message::assistant(assistant_update, None, Vec::new()),
                )
                .unwrap();
            fixture
                .store
                .append_message(
                    &fixture.session_id,
                    &hermes_core::Message::user(user_update),
                )
                .unwrap();
        }
        let before = fixture.store.load_messages(&fixture.session_id).unwrap();
        assert_eq!(before.len(), 11);
        let compacted = fixture.driver.compact().await.unwrap().unwrap();
        assert!(compacted.starts_with("Compacted session: "), "{compacted}");
        assert!(compacted.contains(" -> "), "{compacted}");
        let after = fixture.store.load_messages(&fixture.session_id).unwrap();
        assert!(after.len() < before.len());
        assert!(!fixture.driver.running.load(Ordering::Acquire));
    }

    #[tokio::test]
    async fn driver_retry_takes_back_the_exchange_and_runs_the_prompt_again() {
        let provider: Arc<dyn hermes_providers::types::LlmProvider> =
            Arc::new(hermes_providers::types::MockProvider::new(vec![
                ChatResponse {
                    message: hermes_core::Message::assistant("retried answer", None, Vec::new()),
                    usage: hermes_core::TokenUsage::default(),
                    finish_reason: "stop".to_owned(),
                    model: "mock-model".to_owned(),
                },
            ]));
        let fixture = make_driver_with_provider(
            false,
            SecretScope::in_memory(),
            None,
            hermes_core::HermesConfig::default(),
            provider,
        );
        let mut events = fixture.driver.subscribe_events().await.unwrap();

        // A session with no user exchange reports there is nothing to retry.
        let empty = fixture.driver.retry().await.unwrap().unwrap();
        assert!(empty.contains("No user exchange"), "{empty}");
        assert!(!fixture.driver.running.load(Ordering::Acquire));

        // An active turn blocks the takeback.
        fixture.driver.running.store(true, Ordering::Release);
        let busy = fixture.driver.retry().await.unwrap_err();
        assert!(matches!(busy, HermesError::Validation(_)));
        fixture.driver.running.store(false, Ordering::Release);

        fixture
            .store
            .append_message(
                &fixture.session_id,
                &hermes_core::Message::user("please answer this"),
            )
            .unwrap();
        fixture
            .store
            .append_message(
                &fixture.session_id,
                &hermes_core::Message::assistant("first answer", None, Vec::new()),
            )
            .unwrap();

        let notice = fixture.driver.retry().await.unwrap().unwrap();
        assert!(
            notice.contains("Retrying the last exchange") && notice.contains("2 messages"),
            "{notice}"
        );
        loop {
            if matches!(
                within_two_seconds(events.recv()).await.unwrap(),
                AgentEvent::TurnCompleted { .. } | AgentEvent::TurnFailed { .. }
            ) {
                break;
            }
        }
        while fixture.driver.running.load(Ordering::Acquire) {
            tokio::task::yield_now().await;
        }

        // The exchange was taken back and the prompt ran again as a fresh
        // turn with a new durable identity.
        let stored = fixture.store.load_messages(&fixture.session_id).unwrap();
        let contents: Vec<&str> = stored
            .iter()
            .map(|message| message.content.as_str())
            .collect();
        assert!(
            contents.contains(&"please answer this"),
            "the taken-back prompt runs again: {contents:?}"
        );
        assert!(
            contents.contains(&"retried answer"),
            "the fresh turn answered: {contents:?}"
        );
        assert!(
            !contents.contains(&"first answer"),
            "the taken-back answer is gone: {contents:?}"
        );
        assert_eq!(
            contents
                .iter()
                .filter(|content| **content == "please answer this")
                .count(),
            1,
            "the prompt appears exactly once after the retry"
        );
    }

    #[tokio::test]
    async fn driver_cron_summary_formats_counts_caps_entries_and_hides_prompts() {
        let fixture = make_driver(false, SecretScope::in_memory());
        assert_eq!(
            fixture.driver.cron_summary().await.unwrap().as_deref(),
            Some("Cron: no scheduled jobs.")
        );

        let now = time::OffsetDateTime::now_utc();
        for index in 0..7 {
            let name = if index == 0 {
                format!("alpha\u{009B}\u{202E}-{}", "x".repeat(40))
            } else {
                format!("job-name-{index}")
            };
            fixture
                .store
                .upsert_cron_job(&hermes_storage::CronJobRecord {
                    id: format!("job-{index}"),
                    name,
                    schedule: format!("0 {index} * * *"),
                    prompt: "TOP_SECRET_OPERATOR_PROMPT_XYZ".to_owned(),
                    platform: "cron".to_owned(),
                    target: None,
                    enabled: index < 4,
                    next_run_at: None,
                    last_run_at: None,
                    last_status: None,
                    created_at: now,
                })
                .unwrap();
        }

        let summary = fixture.driver.cron_summary().await.unwrap().unwrap();
        assert!(
            summary.starts_with("Cron: 7 jobs (4 enabled, 3 paused): "),
            "{summary}"
        );
        assert!(summary.contains("(+2 more)"), "{summary}");
        assert!(summary.contains("alpha-xxxxxxxxxxxxxxxxxxxxxxxxxx (0 0 * * *, enabled)"));
        assert!(!summary.contains("xxxxxxxxxxxxxxxxxxxxxxxxxxx"));
        assert!(summary.contains("job-name-4 (0 4 * * *, paused)"));
        assert!(!summary.contains("job-name-5"));
        assert!(!summary.contains("job-name-6"));
        assert!(!summary.contains("TOP_SECRET_OPERATOR_PROMPT_XYZ"));
        assert!(!summary.contains('\u{009B}'));
        assert!(!summary.contains('\u{202E}'));
    }

    #[tokio::test]
    async fn driver_redact_error_scrubs_opaque_secrets_and_fork_title() {
        let mut secrets = SecretScope::in_memory();
        let opaque = "opaque-driver-secret-xyz";
        secrets.set("OPAQUE_TEST_TOKEN", opaque).unwrap();
        let fixture = make_driver(true, secrets);
        let mut events = fixture.driver.subscribe_events().await.unwrap();

        // Direct `redact_error` replaces opaque secrets, strips controls/bidi, and caps at 256.
        let boundary = format!("{} {opaque} tail", "a".repeat(250));
        let HermesError::Storage(msg) = fixture.driver.redact_error(HermesError::Storage(boundary))
        else {
            panic!("expected Storage variant");
        };
        assert_eq!(msg.chars().count(), MAX_ERROR_MESSAGE_CHARS);
        assert!(msg.contains("[RED"), "{msg}");
        assert!(!msg.contains("opaque"), "{msg}");

        let HermesError::Io(io_err) =
            fixture
                .driver
                .redact_error(HermesError::Io(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    format!("denied {opaque}\u{009B}\u{202E}"),
                )))
        else {
            panic!("expected Io variant");
        };
        assert_eq!(io_err.kind(), std::io::ErrorKind::PermissionDenied);
        assert_eq!(io_err.to_string(), "denied [REDACTED]");

        // Checkpoint `Tool`/`Io` errors collapse to a static safe message; `Conflict` is preserved.
        let HermesError::Tool(tool_msg) = fixture
            .driver
            .redact_checkpoint_error(HermesError::Tool(format!("git failed: /srv/{opaque}")))
        else {
            panic!("expected Tool variant");
        };
        assert_eq!(tool_msg, "Checkpoint operation failed.");

        let HermesError::Io(cp_io) =
            fixture
                .driver
                .redact_checkpoint_error(HermesError::Io(std::io::Error::other(format!(
                    "/srv/{opaque}"
                ))))
        else {
            panic!("expected Io variant");
        };
        assert_eq!(cp_io.to_string(), "Checkpoint operation failed.");

        let HermesError::Conflict(conflict_msg) = fixture
            .driver
            .redact_checkpoint_error(HermesError::Conflict(format!("busy {opaque}")))
        else {
            panic!("expected Conflict variant");
        };
        assert_eq!(conflict_msg, "busy [REDACTED]");

        // Inherited session titles are scrubbed before emission in `SessionSwitched`.
        fixture
            .store
            .rename_session(&fixture.session_id, &format!("work {opaque}\u{009B}"))
            .unwrap();
        fixture.driver.fork_session(None).await.unwrap();
        let _ = events.recv().await.unwrap();
        let switched = events.recv().await.unwrap();
        assert!(
            matches!(
                switched,
                AgentEvent::SessionSwitched { ref title, .. }
                    if title.contains("[REDACTED]")
                        && !title.contains(opaque)
                        && !title.contains('\u{009B}')
            ),
            "{switched:?}"
        );

        // `fork_session` and `undo` error paths redact opaque secrets.
        *fixture.driver.active_session.write().await =
            SessionId(format!("missing-{opaque}\u{202E}"));
        let fork_err = fixture.driver.fork_session(None).await.unwrap_err();
        assert!(fork_err.to_string().contains("[REDACTED]"), "{fork_err}");
        assert!(!fork_err.to_string().contains(opaque), "{fork_err}");
        assert!(!fork_err.to_string().contains('\u{202E}'), "{fork_err}");

        // Removing the workspace makes `undo` preserve `NotFound` without leaking path or secret.
        *fixture.driver.active_session.write().await = SessionId(format!("missing-{opaque}"));
        std::fs::remove_dir_all(&fixture.workspace).unwrap();
        let undo_err = fixture.driver.undo().await.unwrap_err();
        let undo_text = undo_err.to_string();
        assert!(matches!(undo_err, HermesError::NotFound(_)), "{undo_text}");
        assert!(!undo_text.contains(opaque), "{undo_text}");
        assert!(
            !undo_text.contains(&fixture.workspace.display().to_string()),
            "{undo_text}"
        );
    }

    #[tokio::test]
    async fn driver_new_switch_and_model_commands_reject_busy_and_scrub_displayed_text() {
        let mut secrets = SecretScope::in_memory();
        let opaque = "opaque-driver-command-secret-4b1c";
        secrets.set("OPAQUE_COMMAND_TOKEN", opaque).unwrap();
        let fixture = make_driver(false, secrets);
        let mut events = fixture.driver.subscribe_events().await.unwrap();

        // Busy turns are rejected by every command without clearing the flag.
        fixture.driver.running.store(true, Ordering::Release);
        for error in [
            fixture.driver.new_session().await.unwrap_err(),
            fixture
                .driver
                .switch_session(fixture.session_id.0.clone())
                .await
                .unwrap_err(),
            fixture
                .driver
                .set_model("unused-model".to_owned())
                .await
                .unwrap_err(),
        ] {
            assert!(matches!(&error, HermesError::Validation(_)), "{error}");
        }
        assert!(fixture.driver.running.load(Ordering::Acquire));
        fixture.driver.running.store(false, Ordering::Release);

        // Stored titles carrying the secret plus control and bidi characters
        // are scrubbed before the switch is announced to the TUI.
        fixture
            .store
            .rename_session(
                &fixture.session_id,
                &format!("work {opaque}\u{009B}\u{202E}"),
            )
            .unwrap();
        fixture
            .driver
            .switch_session(fixture.session_id.0.clone())
            .await
            .unwrap();
        let notice = events.recv().await.unwrap();
        assert!(
            matches!(
                &notice,
                AgentEvent::Status { message, .. }
                    if !message.contains(opaque) && !message.contains('\u{202E}')
            ),
            "{notice:?}"
        );
        let switched = events.recv().await.unwrap();
        assert!(
            matches!(
                &switched,
                AgentEvent::SessionSwitched { title, .. }
                    if title.contains("[REDACTED]") && !title.contains(opaque)
                        && !title.contains('\u{009B}') && !title.contains('\u{202E}')
            ),
            "{switched:?}"
        );

        // Unknown session ids carrying the secret are scrubbed in the error.
        let missing = format!("missing-{opaque}\u{202E}");
        let switch_err = fixture.driver.switch_session(missing).await.unwrap_err();
        let switch_text = switch_err.to_string();
        assert!(
            matches!(switch_err, HermesError::NotFound(_)),
            "{switch_text}"
        );
        assert!(switch_text.contains("[REDACTED]"), "{switch_text}");
        assert!(!switch_text.contains(opaque), "{switch_text}");
        assert!(!switch_text.contains('\u{202E}'), "{switch_text}");

        // The model notice is scrubbed even though the raw identifier is kept
        // for subsequent agent requests.
        fixture
            .driver
            .set_model(format!("gpt-{opaque}\u{202E}"))
            .await
            .unwrap();
        let model_notice = events.recv().await.unwrap();
        assert!(
            matches!(
                &model_notice,
                AgentEvent::Status { message, .. }
                    if message.contains("[REDACTED]") && !message.contains(opaque)
                        && !message.contains('\u{202E}')
            ),
            "{model_notice:?}"
        );

        // A fresh session is announced with its title and id notice intact.
        fixture.driver.new_session().await.unwrap();
        let new_notice = events.recv().await.unwrap();
        let new_id = fixture.driver.active_session.read().await.clone();
        assert!(
            matches!(
                &new_notice,
                AgentEvent::Status { message, .. } if message.contains(new_id.as_str())
            ),
            "{new_notice:?}"
        );
        let new_switched = events.recv().await.unwrap();
        assert!(
            matches!(
                &new_switched,
                AgentEvent::SessionSwitched { title, .. } if title == "TUI session"
            ),
            "{new_switched:?}"
        );
        assert!(!fixture.driver.running.load(Ordering::Acquire));
    }

    #[tokio::test]
    async fn scrub_inline_redacts_secret_reassembled_by_bidi_stripping() {
        let secret = ["tok", "en_", "9f8e7d6c5b4a"].concat();
        let mut secrets = SecretScope::in_memory();
        secrets.set("SPLIT_TEST_TOKEN", &secret).unwrap();
        let fixture = make_driver(false, secrets);

        // The bidi control character splits the registered secret so the first
        // redaction pass cannot match; sanitizing removes it and reassembles
        // the value, which the second redaction pass must catch.
        let input = format!("prefix {}\u{202E}{} suffix", &secret[..3], &secret[3..]);
        let scrubbed = fixture.driver.scrub_inline(&input);

        assert!(!scrubbed.contains(&secret), "{scrubbed}");
        assert!(!scrubbed.contains('\u{202E}'), "{scrubbed}");
        assert!(scrubbed.contains("[REDACTED]"), "{scrubbed}");
    }

    async fn within_two_seconds<T>(future: impl std::future::Future<Output = T>) -> T {
        tokio::time::timeout(Duration::from_secs(2), future)
            .await
            .unwrap()
    }

    async fn prepare_worker_for_test(
        preparations: &mpsc::UnboundedSender<TurnPreparation>,
        worker: WorkerId,
        session_id: &SessionId,
        allow_turn_reuse: bool,
    ) {
        let (acknowledged, acknowledgment) = oneshot::channel();
        preparations
            .send(TurnPreparation {
                worker,
                session_id: session_id.clone(),
                allow_turn_reuse,
                acknowledged,
                status: Arc::new(Mutex::new(TurnPreparationStatus::default())),
            })
            .unwrap();
        within_two_seconds(acknowledgment).await.unwrap().unwrap();
    }

    struct EventBridgeFixture {
        output: Arc<StreamOutput>,
        workers: Arc<Mutex<TurnWorkers>>,
        source_tx: broadcast::Sender<AgentEvent>,
        preparation_tx: mpsc::UnboundedSender<TurnPreparation>,
        destination: mpsc::Sender<AgentEvent>,
        events: mpsc::Receiver<AgentEvent>,
        bridge: JoinHandle<()>,
    }

    impl EventBridgeFixture {
        fn new() -> Self {
            let output =
                StreamOutput::with_registry(Arc::new(hermes_tui::StreamOutputRegistry::new()));
            let workers = Arc::new(Mutex::new(TurnWorkers::default()));
            let (source_tx, mut source_rx) = broadcast::channel(32);
            let (preparation_tx, mut preparation_rx) = mpsc::unbounded_channel();
            let (destination, events) = mpsc::channel(32);
            let bridge_destination = destination.clone();
            let bridge_output = Arc::clone(&output);
            let bridge_workers = Arc::clone(&workers);
            let bridge = tokio::spawn(async move {
                forward_events(
                    &mut source_rx,
                    &mut preparation_rx,
                    &bridge_destination,
                    bridge_output,
                    bridge_workers,
                )
                .await;
            });
            Self {
                output,
                workers,
                source_tx,
                preparation_tx,
                destination,
                events,
                bridge,
            }
        }

        async fn prepare(&self, worker: WorkerId, session_id: &SessionId, allow_reuse: bool) {
            prepare_worker_for_test(&self.preparation_tx, worker, session_id, allow_reuse).await;
        }

        fn send(&self, event: AgentEvent) {
            self.source_tx.send(event).unwrap();
        }

        async fn next(&mut self) -> AgentEvent {
            within_two_seconds(self.events.recv()).await.unwrap()
        }

        fn seal(&self) -> bool {
            seal_turn_worker(&self.output, &self.workers, &self.destination)
        }

        async fn finish(mut self) {
            drop(self.source_tx);
            drop(self.preparation_tx);
            within_two_seconds(self.bridge).await.unwrap();
            assert!(self.events.try_recv().is_err());
        }
    }

    fn send_abandoned_events(bridge: &EventBridgeFixture, session_id: &SessionId) {
        for event in [
            AgentEvent::TextDelta {
                delta: "late text".to_owned(),
            },
            AgentEvent::ReasoningDelta {
                delta: "late reasoning".to_owned(),
            },
            AgentEvent::ToolStarted {
                call_id: "late-call".to_owned(),
                name: "terminal".to_owned(),
                summary: "late tool".to_owned(),
            },
            AgentEvent::ToolCompleted {
                call_id: "late-call".to_owned(),
                name: "terminal".to_owned(),
                ok: true,
                duration_ms: 1,
                preview: "late result".to_owned(),
            },
            AgentEvent::Status {
                level: "info".to_owned(),
                message: "late status".to_owned(),
            },
            AgentEvent::TurnCompleted {
                session_id: session_id.clone(),
                final_response: "late response".to_owned(),
                usage: TokenUsage::default(),
            },
            AgentEvent::TurnFailed {
                session_id: session_id.clone(),
                error: "late failure".to_owned(),
            },
        ] {
            bridge.send(event);
        }
    }

    fn send_fresh_turn_events(bridge: &EventBridgeFixture, session_id: &SessionId) {
        for event in [
            AgentEvent::TurnStarted {
                session_id: session_id.clone(),
                turn: 1,
            },
            AgentEvent::TextDelta {
                delta: "text after a stale start".to_owned(),
            },
            AgentEvent::TurnStarted {
                session_id: session_id.clone(),
                turn: 2,
            },
            AgentEvent::TextDelta {
                delta: "fresh text".to_owned(),
            },
            AgentEvent::TurnCompleted {
                session_id: session_id.clone(),
                final_response: "fresh response".to_owned(),
                usage: TokenUsage::default(),
            },
            AgentEvent::TurnStarted {
                session_id: session_id.clone(),
                turn: 1,
            },
            AgentEvent::Status {
                level: "info".to_owned(),
                message: "fresh turn sentinel".to_owned(),
            },
        ] {
            bridge.send(event);
        }
    }

    async fn assert_fresh_turn_events(bridge: &mut EventBridgeFixture) {
        assert!(matches!(
            bridge.next().await,
            AgentEvent::TurnStarted { turn: 2, .. }
        ));
        assert!(matches!(
            bridge.next().await,
            AgentEvent::TextDelta { ref delta } if delta == "fresh text"
        ));
        assert!(matches!(
            bridge.next().await,
            AgentEvent::TurnCompleted { ref final_response, .. }
                if final_response == "fresh response"
        ));
        assert!(matches!(
            bridge.next().await,
            AgentEvent::Status { ref message, .. } if message == "fresh turn sentinel"
        ));
    }

    #[tokio::test]
    async fn abandoned_turn_events_are_sealed_before_the_next_turn() {
        let mut bridge = EventBridgeFixture::new();
        let abandoned = WorkerId::fresh();
        let session_id = SessionId("sealed-turn".to_owned());
        bridge.prepare(abandoned, &session_id, false).await;
        bridge.send(AgentEvent::TurnStarted {
            session_id: session_id.clone(),
            turn: 1,
        });
        bridge.send(AgentEvent::TextDelta {
            delta: "before cancel".to_owned(),
        });
        assert!(matches!(
            bridge.next().await,
            AgentEvent::TurnStarted { turn: 1, .. }
        ));
        assert!(matches!(
            bridge.next().await,
            AgentEvent::TextDelta { ref delta } if delta == "before cancel"
        ));
        assert!(bridge.seal());
        assert!(matches!(
            bridge.next().await,
            AgentEvent::Status { ref message, .. } if message == "Cancellation requested."
        ));

        send_abandoned_events(&bridge, &session_id);
        let fresh = WorkerId::fresh();
        bridge.prepare(fresh, &session_id, false).await;
        send_fresh_turn_events(&bridge, &session_id);
        assert_fresh_turn_events(&mut bridge).await;
        assert!(bridge.output.is_sealed(abandoned));
        assert!(!bridge.output.is_sealed(fresh));
        bridge.finish().await;
    }

    #[tokio::test]
    async fn retry_reuse_promotes_and_unknown_turn_start_remains_sealed() {
        let mut bridge = EventBridgeFixture::new();
        let session_id = SessionId("retry-reuse".to_owned());
        let initial = WorkerId::fresh();
        let retry = WorkerId::fresh();
        bridge.prepare(initial, &session_id, false).await;
        bridge.send(AgentEvent::TurnStarted {
            session_id: session_id.clone(),
            turn: 4,
        });
        assert!(matches!(
            bridge.next().await,
            AgentEvent::TurnStarted { turn: 4, .. }
        ));
        bridge.prepare(retry, &session_id, true).await;
        bridge.send(AgentEvent::TurnStarted {
            session_id: session_id.clone(),
            turn: 4,
        });
        assert!(matches!(
            bridge.next().await,
            AgentEvent::TurnStarted { turn: 4, .. }
        ));
        {
            let workers = bridge.workers.lock().unwrap();
            assert_eq!(
                workers.active.as_ref().map(|active| active.worker),
                Some(retry)
            );
            assert!(workers.pending.is_none());
        }

        let unknown_session = SessionId("unknown-turn".to_owned());
        let unknown = WorkerId::fresh();
        bridge.prepare(unknown, &unknown_session, false).await;
        assert!(bridge.seal());
        assert!(matches!(
            bridge.next().await,
            AgentEvent::Status { ref message, .. } if message == "Cancellation requested."
        ));
        bridge.send(AgentEvent::TurnStarted {
            session_id: unknown_session.clone(),
            turn: 9,
        });
        bridge.send(AgentEvent::TextDelta {
            delta: "late unknown-turn text".to_owned(),
        });

        let fresh = WorkerId::fresh();
        bridge.prepare(fresh, &unknown_session, false).await;
        bridge.send(AgentEvent::TurnStarted {
            session_id: unknown_session,
            turn: 10,
        });
        bridge.send(AgentEvent::TextDelta {
            delta: "fresh unknown-turn text".to_owned(),
        });
        assert!(matches!(
            bridge.next().await,
            AgentEvent::TurnStarted { turn: 10, .. }
        ));
        assert!(matches!(
            bridge.next().await,
            AgentEvent::TextDelta { ref delta } if delta == "fresh unknown-turn text"
        ));
        assert!(bridge.output.is_sealed(unknown));
        assert!(!bridge.output.is_sealed(fresh));
        bridge.finish().await;
    }

    #[tokio::test]
    async fn submit_prompt_fails_closed_when_saturated_bridge_is_blocked() {
        let fixture = make_driver(false, SecretScope::in_memory());
        let mut events = fixture.driver.subscribe_events().await.unwrap();
        fixture
            .driver
            .prepare_turn_worker(&fixture.session_id, false)
            .await
            .unwrap();
        assert_eq!(fill_event_channel(&fixture.driver), EVENT_CAPACITY);

        let agent = Arc::clone(&fixture.driver.agent);
        let session_id = fixture.session_id.clone();
        let cancel_rx = fixture.driver.cancel_tx.subscribe();
        let turn = tokio::spawn(async move {
            agent
                .run_turn(&session_id, "block the event bridge", cancel_rx)
                .await
        });
        let _ = within_two_seconds(turn).await.unwrap();
        within_two_seconds(async {
            loop {
                let started = fixture.driver.turn_workers.lock().unwrap().active.is_some();
                if started {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await;

        let submitted =
            within_two_seconds(fixture.driver.submit_prompt("must not deadlock".to_owned())).await;
        assert!(matches!(submitted, Err(HermesError::Protocol(_))));
        assert!(!fixture.driver.running.load(Ordering::Acquire));
        within_two_seconds(events.recv()).await.unwrap();
    }

    #[tokio::test]
    async fn cancel_settles_state_and_preserves_fresh_notices_and_early_failure() {
        let fixture = make_driver(false, SecretScope::in_memory());
        let mut events = fixture.driver.subscribe_events().await.unwrap();
        let (_preparation_tx, mut preparation_rx) = mpsc::unbounded_channel();
        let mut state = hermes_tui::AppState::new(
            "default",
            "openai",
            "gpt-4o",
            hermes_core::ThemeName::Dark,
            false,
            fixture.session_id.clone(),
        );
        fixture
            .driver
            .prepare_turn_worker(&fixture.session_id, false)
            .await
            .unwrap();
        for event in [
            AgentEvent::TurnStarted {
                session_id: fixture.session_id.clone(),
                turn: 1,
            },
            AgentEvent::ToolStarted {
                call_id: "running-call".to_owned(),
                name: "terminal".to_owned(),
                summary: "sleep".to_owned(),
            },
            AgentEvent::SubagentUpdated {
                child_id: SessionId("running-child".to_owned()),
                label: "worker".to_owned(),
                state: "running".to_owned(),
                delegation_id: None,
            },
        ] {
            assert!(
                forward_turn_event(
                    event,
                    &fixture.driver.event_tx,
                    &mut preparation_rx,
                    &fixture.driver.stream_output,
                    &fixture.driver.turn_workers,
                )
                .await
            );
            state.apply_agent_event(within_two_seconds(events.recv()).await.unwrap());
        }

        assert_eq!(state.cancel_turn(), hermes_tui::UiAction::CancelTurn);
        fixture.driver.cancel().await.unwrap();
        state.apply_agent_event(within_two_seconds(events.recv()).await.unwrap());
        let card = state
            .transcript
            .iter()
            .find_map(|entry| match entry {
                hermes_tui::TranscriptEntry::Tool(card) => Some(card),
                _ => None,
            })
            .unwrap();
        assert!(!card.running);
        assert_eq!(card.ok, Some(false));
        assert_eq!(card.preview, "Cancelled before completion.");
        assert!(
            state
                .subagents
                .iter()
                .all(|agent| agent.state == "cancelled")
        );

        assert!(
            forward_turn_event(
                AgentEvent::Status {
                    level: "info".to_owned(),
                    message: "late agent status".to_owned(),
                },
                &fixture.driver.event_tx,
                &mut preparation_rx,
                &fixture.driver.stream_output,
                &fixture.driver.turn_workers,
            )
            .await
        );
        fixture
            .driver
            .emit_status("info", "post-cancel driver status");
        state.apply_agent_event(within_two_seconds(events.recv()).await.unwrap());
        assert_eq!(
            state.status_banner,
            Some(("info".to_owned(), "post-cancel driver status".to_owned()))
        );

        assert!(
            forward_turn_event(
                AgentEvent::TurnFailed {
                    session_id: fixture.session_id.clone(),
                    error: "late old failure".to_owned(),
                },
                &fixture.driver.event_tx,
                &mut preparation_rx,
                &fixture.driver.stream_output,
                &fixture.driver.turn_workers,
            )
            .await
        );
        fixture
            .driver
            .prepare_turn_worker(&fixture.session_id, false)
            .await
            .unwrap();
        state.is_busy = true;
        assert!(
            forward_turn_event(
                AgentEvent::TurnFailed {
                    session_id: fixture.session_id.clone(),
                    error: "fresh early failure".to_owned(),
                },
                &fixture.driver.event_tx,
                &mut preparation_rx,
                &fixture.driver.stream_output,
                &fixture.driver.turn_workers,
            )
            .await
        );
        state.apply_agent_event(within_two_seconds(events.recv()).await.unwrap());
        assert!(!state.is_busy);
        assert!(state.transcript.iter().any(|entry| matches!(
            entry,
            hermes_tui::TranscriptEntry::SystemNotice { level, message }
                if level == "error" && message == "fresh early failure"
        )));
    }

    fn unsafe_inline_count(text: &str) -> usize {
        text.chars().filter(|ch| is_unsafe_inline_char(*ch)).count()
    }

    fn assert_inline_safe(text: &str) {
        assert!(
            text.chars().all(|ch| !is_unsafe_inline_char(ch)),
            "unsafe inline character in {text:?}"
        );
    }

    fn assert_no_secret_fragments(output: &str, secret: &str) {
        assert!(!output.contains(secret), "{output}");
        for window in secret.as_bytes().windows(8) {
            let fragment = std::str::from_utf8(window).unwrap();
            assert!(
                !output.contains(fragment),
                "secret fragment {fragment:?} leaked in {output}"
            );
        }
    }

    fn inline_truncation_bounds(max_chars: usize) -> (usize, usize) {
        let budget = max_chars - INLINE_TRUNCATION_MARKER.chars().count();
        let head_len = budget * 65 / 100;
        (head_len, budget - head_len)
    }

    fn fill_event_channel(driver: &AgentTuiDriver) -> usize {
        let mut sent = 0;
        while driver
            .event_tx
            .try_send(status_event("info", "fill"))
            .is_ok()
        {
            sent += 1;
        }
        sent
    }

    fn approval_fields(event: AgentEvent) -> (String, String, String, String) {
        let AgentEvent::ApprovalRequested {
            call_id,
            tool,
            command_preview,
            reason,
            ..
        } = event
        else {
            panic!("expected ApprovalRequested");
        };
        (call_id, tool, command_preview, reason)
    }

    fn spawn_approval(
        handler: &Arc<InteractiveApprovalHandler>,
        request: ApprovalRequest,
    ) -> tokio::task::JoinHandle<HermesResult<ApprovalChoice>> {
        let handler = Arc::clone(handler);
        tokio::spawn(async move { handler.request_approval(request).await })
    }

    #[tokio::test]
    async fn zero_width_and_format_characters_are_stripped_and_redacted() {
        let unsafe_chars = concat!(
            "\u{00AD}\u{034F}\u{061C}\u{180E}\u{200B}\u{200C}\u{200D}\u{200E}\u{200F}",
            "\u{2028}\u{2029}\u{202A}\u{202B}\u{202C}\u{202D}\u{202E}",
            "\u{2060}\u{2061}\u{2066}\u{2069}\u{206F}\u{FEFF}\u{FFF9}\u{FFFB}",
            "\u{E0000}\u{E007F}"
        );
        assert_eq!(sanitize_inline(unsafe_chars), "");
        for ch in unsafe_chars.chars() {
            let label = format!("branch{ch}name");
            assert!(matches!(
                validate_fork_label(Some(label)),
                Err(HermesError::Validation(_))
            ));
        }
        let secret = ["zero", "_width_", "secret_4471"].concat();
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("ZERO_WIDTH_TEST_TOKEN", secret.as_str())
            .unwrap();
        let fixture = make_driver(false, secrets);
        for splitter in ['\u{200B}', '\u{00AD}', '\u{FEFF}', '\u{2060}', '\u{E0000}'] {
            let input = format!("prefix {}{splitter}{} suffix", &secret[..4], &secret[4..]);
            let scrubbed = fixture.driver.scrub_inline(&input);
            assert!(!scrubbed.contains(&secret), "{scrubbed}");
            assert!(scrubbed.contains("[REDACTED]"), "{scrubbed}");
            assert_eq!(unsafe_inline_count(&scrubbed), 0, "{scrubbed}");
        }
    }

    #[tokio::test]
    async fn approval_prompt_two_pass_scrubs_and_bounds_all_fields() {
        let secret = ["opaque", "_approval_", "token_8821"].concat();
        let mut secrets = SecretScope::in_memory();
        secrets.set("APPROVAL_TEST_TOKEN", secret.as_str()).unwrap();
        let handler = Arc::new(InteractiveApprovalHandler::with_response_timeout(
            Arc::new(secrets),
            Duration::from_secs(2),
        ));
        let mut events = handler.subscribe();
        let split = |at: usize, sep: char| format!("{}{sep}{}", &secret[..at], &secret[at..]);

        let mut request = sample_request("unused");
        request.tool_name = format!("tool-{}", split(3, '\u{200B}'));
        request.arguments = json!({ "cmd": format!("echo {}", split(5, '\u{202E}')) });
        request.reason = format!("because {}", split(2, '\u{200B}'));
        let task = spawn_approval(&handler, request);
        let (call_id, tool, command_preview, reason) =
            approval_fields(within_two_seconds(events.recv()).await.unwrap());
        assert_eq!(tool, "tool-[REDACTED]");
        assert!(command_preview.contains("[REDACTED]"), "{command_preview}");
        assert!(reason.contains("[REDACTED]"), "{reason}");
        for field in [&tool, &command_preview, &reason] {
            assert!(!field.contains(&secret), "{field}");
            assert_eq!(unsafe_inline_count(field), 0, "{field}");
        }
        assert!(handler.resolve_pending_for_call(&call_id, ApprovalChoice::Deny));
        assert_eq!(task.await.unwrap().unwrap(), ApprovalChoice::Deny);

        let mut oversized = sample_request("second");
        oversized.arguments = json!({
            "cmd": format!("echo {}", split(4, '\u{200B}')),
            "padding": "x".repeat(60_000),
        });
        oversized
            .metadata
            .insert("note".to_owned(), json!(split(6, '\u{2060}')));
        oversized.tool_name = format!("tool-{}{}", split(3, '\u{200B}'), "t".repeat(200));
        oversized.reason = format!("reason {} {}", split(2, '\u{200B}'), "r".repeat(400));
        let task = spawn_approval(&handler, oversized);
        let (call_id, tool, command_preview, reason) =
            approval_fields(within_two_seconds(events.recv()).await.unwrap());
        assert!(
            tool.chars().count() <= APPROVAL_TOOL_MAX_CHARS
                && tool.contains("[REDACTED]")
                && !tool.contains(&secret),
            "{tool}"
        );
        assert!(
            command_preview.chars().count() <= APPROVAL_PREVIEW_MAX_CHARS
                && command_preview.contains("[REDACTED]")
                && !command_preview.contains(&secret)
                && !command_preview.contains('\u{200B}')
                && !command_preview.contains('\u{2060}'),
            "{command_preview}"
        );
        assert!(
            reason.chars().count() <= MAX_ERROR_MESSAGE_CHARS
                && reason.contains("[REDACTED]")
                && !reason.contains(&secret)
                && !reason.contains('\u{200B}'),
            "{reason}"
        );
        assert_inline_safe(&tool);
        assert_inline_safe(&command_preview);
        assert_inline_safe(&reason);
        assert!(!command_preview.contains("\n\n"), "{command_preview:?}");
        assert!(handler.resolve_pending_for_call(&call_id, ApprovalChoice::Deny));
        assert_eq!(task.await.unwrap().unwrap(), ApprovalChoice::Deny);
    }

    #[tokio::test]
    async fn approval_prompt_times_out_fail_closed_and_releases_gate() {
        let handler = Arc::new(InteractiveApprovalHandler::with_response_timeout(
            Arc::new(SecretScope::in_memory()),
            Duration::from_millis(150),
        ));
        let mut events = handler.subscribe();
        let first = spawn_approval(&handler, sample_request("a"));
        let _ = recv_call_id(&mut events).await;
        let decision = within_two_seconds(first).await.unwrap().unwrap();
        assert_eq!(decision, ApprovalChoice::Deny);
        assert!(!handler.resolve_pending(ApprovalChoice::ApproveOnce));

        let second = spawn_approval(&handler, sample_request("b"));
        let call_b = recv_call_id(&mut events).await;
        assert!(handler.resolve_pending_for_call(&call_b, ApprovalChoice::ApproveOnce));
        assert_eq!(second.await.unwrap().unwrap(), ApprovalChoice::ApproveOnce);
    }

    #[tokio::test]
    async fn driver_control_paths_cancel_and_backpressure_fail_closed_without_blocking() {
        let fixture = make_driver(false, SecretScope::in_memory());
        let mut events = fixture.driver.subscribe_events().await.unwrap();
        let approval_task = spawn_approval(&fixture.driver.approval, sample_request("cancel"));
        assert!(matches!(
            within_two_seconds(events.recv()).await.unwrap(),
            AgentEvent::ApprovalRequested { .. }
        ));
        fixture.driver.cancel().await.unwrap();
        let decision = within_two_seconds(approval_task).await.unwrap().unwrap();
        assert_eq!(decision, ApprovalChoice::Deny);
        assert!(matches!(
            within_two_seconds(events.recv()).await.unwrap(),
            AgentEvent::Status { ref level, ref message }
                if level == "info" && message == "Cancellation requested."
        ));

        let mut sent = 0_usize;
        while fixture
            .driver
            .event_tx
            .try_send(status_event("info", "fill"))
            .is_ok()
        {
            sent += 1;
        }
        assert_eq!(sent, EVENT_CAPACITY);
        let new_session = tokio::time::timeout(Duration::from_secs(1), async {
            fixture.driver.cancel().await.unwrap();
            fixture
                .driver
                .respond_approval(ApprovalChoice::Deny)
                .await
                .unwrap();
            fixture
                .driver
                .respond_approval_for_call("missing-call", ApprovalChoice::ApproveOnce)
                .await
                .unwrap();
            fixture
                .driver
                .set_model("bounded-model".to_owned())
                .await
                .unwrap();
            fixture.driver.new_session().await
        })
        .await
        .unwrap();
        assert!(
            matches!(new_session, Err(HermesError::Protocol(_))),
            "{new_session:?}"
        );

        // `submit_prompt` reserves the turn before reading `active_session`.
        let driver = Arc::new(fixture.driver);
        let write_guard = driver.active_session.write().await;
        let submit_driver = Arc::clone(&driver);
        let submit =
            tokio::spawn(async move { submit_driver.submit_prompt("hello".to_owned()).await });
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(driver.running.load(Ordering::Acquire));
        drop(write_guard);
        submit.await.unwrap().unwrap();
        while driver.running.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(!driver.running.load(Ordering::Acquire));
    }

    #[tokio::test]
    async fn driver_notices_and_approvals_report_scrub_reassembled_secrets() {
        let secret = ["opaque", "_report_", "secret_5529"].concat();
        let mut secrets = SecretScope::in_memory();
        secrets.set("REPORT_TEST_TOKEN", secret.as_str()).unwrap();
        let split = |at: usize, sep: char| format!("{}{sep}{}", &secret[..at], &secret[at..]);
        let provider: Arc<dyn hermes_providers::types::LlmProvider> =
            Arc::new(hermes_providers::types::MockProvider::new(vec![
                ChatResponse {
                    message: hermes_core::Message::assistant(
                        "",
                        None,
                        vec![hermes_core::ToolCall {
                            id: "gated-report-call".to_owned(),
                            name: "terminal".to_owned(),
                            arguments: json!({
                                "command": format!("sudo rm -rf /tmp/{}", split(4, '\u{200B}')),
                            }),
                        }],
                    ),
                    usage: hermes_core::TokenUsage::default(),
                    finish_reason: "tool_calls".to_owned(),
                    model: "mock-model".to_owned(),
                },
            ]));
        let fixture = make_driver_with_provider(
            false,
            secrets,
            None,
            hermes_core::HermesConfig::default(),
            provider,
        );
        let mut events = fixture.driver.subscribe_events().await.unwrap();
        let enabled = fixture
            .driver
            .approvals(ApprovalsCommand::Preapproved)
            .await
            .unwrap()
            .unwrap();
        assert!(enabled.contains("Preapproved-only enabled"), "{enabled}");
        fixture
            .driver
            .submit_prompt("run the gated command".to_owned())
            .await
            .unwrap();
        loop {
            if matches!(
                within_two_seconds(events.recv()).await.unwrap(),
                AgentEvent::TurnCompleted { .. } | AgentEvent::TurnFailed { .. }
            ) {
                break;
            }
        }
        while fixture.driver.running.load(Ordering::Acquire) {
            tokio::task::yield_now().await;
        }
        let skipped = fixture
            .driver
            .agent
            .preapproved_skipped_report(&fixture.session_id)
            .expect("skipped report must exist");
        assert!(skipped.total >= 1, "expected at least one skipped action");
        let message = fixture
            .driver
            .approvals(ApprovalsCommand::Off)
            .await
            .unwrap()
            .unwrap();
        assert!(
            message.contains("Skipped while preapproved-only") && message.contains("[REDACTED]"),
            "{message}"
        );
        assert!(
            !message.contains(&secret) && !message.contains('\u{200B}'),
            "{message}"
        );
        assert_eq!(unsafe_inline_count(&message), 0, "{message}");

        // `steer` and `fork_session` notices scrub ids and inherited titles.
        *fixture.driver.active_session.write().await =
            SessionId(format!("session-{}", split(3, '\u{200B}')));
        fixture
            .driver
            .steer("focus on verification".to_owned())
            .await
            .unwrap();
        let AgentEvent::Status { message, .. } = within_two_seconds(events.recv()).await.unwrap()
        else {
            panic!("expected steer status notice");
        };
        assert!(message.contains("[REDACTED]"), "{message}");
        assert!(
            !message.contains(&secret) && !message.contains('\u{200B}'),
            "{message}"
        );

        *fixture.driver.active_session.write().await = fixture.session_id.clone();
        fixture
            .driver
            .fork_session(Some(format!("branch-{secret}")))
            .await
            .unwrap();
        let child_id = fixture.driver.active_session.read().await.clone();
        let AgentEvent::Status { message, .. } = within_two_seconds(events.recv()).await.unwrap()
        else {
            panic!("expected fork status notice");
        };
        assert!(message.contains(child_id.as_str()), "{message}");
        assert_eq!(unsafe_inline_count(&message), 0, "{message}");
        let AgentEvent::SessionSwitched { title, .. } =
            within_two_seconds(events.recv()).await.unwrap()
        else {
            panic!("expected SessionSwitched");
        };
        assert!(title.contains("[REDACTED]"), "{title}");
        assert!(
            !title.contains(&secret) && !title.contains('\u{200B}'),
            "{title}"
        );
    }

    #[test]
    fn unicode_format_and_invisible_characters_are_stripped_and_redacted() {
        let format_chars = [
            '\u{00AD}',
            '\u{0600}',
            '\u{0605}',
            '\u{061C}',
            '\u{06DD}',
            '\u{070F}',
            '\u{0890}',
            '\u{0891}',
            '\u{08E2}',
            '\u{180E}',
            '\u{200B}',
            '\u{200F}',
            '\u{202A}',
            '\u{202E}',
            '\u{2060}',
            '\u{2064}',
            '\u{2066}',
            '\u{206F}',
            '\u{FEFF}',
            '\u{FFF9}',
            '\u{FFFB}',
            '\u{110BD}',
            '\u{110CD}',
            '\u{13430}',
            '\u{1343F}',
            '\u{1BCA0}',
            '\u{1BCA3}',
            '\u{1D173}',
            '\u{1D17A}',
            '\u{E0001}',
            '\u{E0020}',
            '\u{E007F}',
        ];
        let all_formats: String = format_chars.iter().copied().collect();
        assert_eq!(sanitize_inline(&all_formats), "");
        for ch in format_chars {
            assert!(is_unicode_format_char(ch), "U+{:04X}", ch as u32);
            assert!(is_unsafe_inline_char(ch), "U+{:04X}", ch as u32);
        }

        let invisible_extras = [
            '\u{034F}',
            '\u{115F}',
            '\u{1160}',
            '\u{17B4}',
            '\u{17B5}',
            '\u{2028}',
            '\u{2029}',
            '\u{3164}',
            '\u{FFA0}',
            '\u{E0000}',
        ];
        let all_extras: String = invisible_extras.iter().copied().collect();
        assert_eq!(sanitize_inline(&all_extras), "");
        for ch in invisible_extras {
            assert!(!is_unicode_format_char(ch), "U+{:04X}", ch as u32);
            assert!(is_unsafe_inline_char(ch), "U+{:04X}", ch as u32);
        }
        assert!(!is_unicode_format_char('A'));
        assert!(!is_unicode_format_char(' '));

        let secret = ["format", "_split_", "secret_7319"].concat();
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("FORMAT_SPLIT_TEST_TOKEN", secret.as_str())
            .unwrap();
        for splitter in [
            '\u{0600}',
            '\u{06DD}',
            '\u{070F}',
            '\u{17B4}',
            '\u{1D173}',
            '\u{E0020}',
        ] {
            let input = format!("prefix {}{splitter}{} suffix", &secret[..4], &secret[4..]);
            let scrubbed = scrub_inline_text(&input, &secrets, MAX_SCRUB_INPUT_CHARS);
            assert!(!scrubbed.contains(&secret), "{scrubbed}");
            assert!(scrubbed.contains("[REDACTED]"), "{scrubbed}");
            assert_eq!(unsafe_inline_count(&scrubbed), 0, "{scrubbed}");
        }
    }

    #[test]
    fn oversized_approval_preview_keeps_tail_payload_and_isolates_metadata() {
        let mut secrets = SecretScope::in_memory();
        let secret = "opaque-oversized-secret-9911";
        secrets.set("OVERSIZED_TEST_TOKEN", secret).unwrap();
        let payload = "rm -rf /srv/critical-data";
        let padding = "x".repeat(300_000);
        let mut request = sample_request("terminal");
        request.arguments = json!({
            "cmd": format!("echo {padding} && {payload}"),
        });
        request.metadata.insert(
            "note".to_owned(),
            json!(format!("{} {secret}", "m".repeat(300_000))),
        );

        let preview = format_approval_preview(&request, &secrets);
        assert!(
            preview.chars().count() <= APPROVAL_PREVIEW_MAX_CHARS,
            "{preview}"
        );
        assert!(preview.contains(payload), "{preview}");
        assert!(preview.contains("truncated"), "{preview}");
        assert!(preview.contains("approval:"), "{preview}");
        assert!(!preview.contains(secret), "{preview}");
        assert!(!preview.contains("\n\n"), "{preview:?}");
        assert_inline_safe(&preview);
    }

    #[test]
    fn inline_head_tail_truncation_uses_safe_marker() {
        let input = format!("head\n\n{}\n\ntail", "x".repeat(200));
        let truncated = truncate_inline_head_tail(&input, 96);
        assert!(truncated.chars().count() <= 96, "{truncated:?}");
        assert!(!truncated.contains('\n'), "{truncated:?}");
        assert!(!truncated.contains("\n\n"), "{truncated:?}");
        assert_inline_safe(&truncated);

        let head_tail =
            truncate_inline_head_tail(&format!("{} {}", "a".repeat(200), "b".repeat(200)), 64);
        assert!(head_tail.contains(INLINE_TRUNCATION_MARKER), "{head_tail}");
        assert_inline_safe(&head_tail);
    }

    #[tokio::test]
    async fn redaction_runs_before_inline_truncation_at_head_and_tail_boundaries() {
        let secret = "boundary_secret_abcdefghijklmnopqrstuvwxyz_0123456789";
        let mut secrets = SecretScope::in_memory();
        secrets.set("BOUNDARY_TEST_TOKEN", secret).unwrap();
        let fixture = make_driver(false, secrets);
        let secret_len = secret.chars().count();
        let placeholder_len = "[REDACTED]".chars().count();

        let (head_len, tail_len) = inline_truncation_bounds(MAX_SCRUB_INPUT_CHARS);

        // Head seam of `scrub_inline`: the raw secret spans the head cut while
        // its redacted placeholder fits inside the retained head.
        let head_prefix = "a".repeat(head_len - placeholder_len);
        let head_input = format!("{head_prefix}{secret}{}", "b".repeat(tail_len + 128));
        assert!(head_input.chars().count() > MAX_SCRUB_INPUT_CHARS);
        let scrubbed = fixture.driver.scrub_inline(&head_input);
        assert!(scrubbed.chars().count() <= MAX_SCRUB_INPUT_CHARS);
        assert!(scrubbed.contains("[REDACTED]"), "{scrubbed}");
        assert_no_secret_fragments(&scrubbed, secret);
        assert_inline_safe(&scrubbed);

        // Tail seam of `scrub_inline`: the raw tail cut starts inside the secret.
        let tail_input = format!(
            "{}{secret}{}",
            "c".repeat(3000),
            "d".repeat(tail_len - secret_len + 5)
        );
        assert!(tail_input.chars().count() > MAX_SCRUB_INPUT_CHARS);
        let scrubbed = fixture.driver.scrub_inline(&tail_input);
        assert!(scrubbed.chars().count() <= MAX_SCRUB_INPUT_CHARS);
        assert!(scrubbed.contains("[REDACTED]"), "{scrubbed}");
        assert_no_secret_fragments(&scrubbed, secret);
        assert_inline_safe(&scrubbed);

        let (preview_head_len, preview_tail_len) =
            inline_truncation_bounds(APPROVAL_PREVIEW_MAX_CHARS);
        let mut request = sample_request("terminal");

        let head_arguments = format!(
            "{}{secret}{}",
            "a".repeat(preview_head_len - placeholder_len - 1),
            "b".repeat(4000)
        );
        request.arguments = json!(head_arguments);
        let preview = format_approval_preview(&request, fixture.driver.secrets.as_ref());
        assert!(preview.chars().count() <= APPROVAL_PREVIEW_MAX_CHARS);
        assert!(preview.contains("[REDACTED]"), "{preview}");
        assert_no_secret_fragments(&preview, secret);
        assert_inline_safe(&preview);

        let tail_arguments = format!(
            "{}{secret}{}",
            "c".repeat(2000),
            "d".repeat(preview_tail_len - secret_len + 4)
        );
        request.arguments = json!(tail_arguments);
        let preview = format_approval_preview(&request, fixture.driver.secrets.as_ref());
        assert!(preview.chars().count() <= APPROVAL_PREVIEW_MAX_CHARS);
        assert!(preview.contains("[REDACTED]"), "{preview}");
        assert_no_secret_fragments(&preview, secret);
        assert_inline_safe(&preview);
    }

    #[test]
    fn oversized_inputs_trim_partial_secret_tokens_before_redaction() {
        let secret = "seam_secret_abcdefghijklmnopqrstuvwxyz_0123456789";
        let mut secrets = SecretScope::in_memory();
        secrets.set("SEAM_TEST_TOKEN", secret).unwrap();
        let payload = "rm -rf /srv/oversized-seam";

        let head_prefix_len = APPROVAL_SERIALIZE_HEAD_BYTES.saturating_sub(11);
        let oversized = format!(
            "echo {}{}{} {payload}",
            "a".repeat(head_prefix_len),
            secret,
            "b".repeat(APPROVAL_SERIALIZE_FULL_MAX_BYTES),
        );
        let scrubbed = scrub_inline_text(&oversized, &secrets, MAX_SCRUB_INPUT_CHARS);
        assert!(scrubbed.chars().count() <= MAX_SCRUB_INPUT_CHARS);
        assert!(scrubbed.contains(payload), "{scrubbed}");
        assert_no_secret_fragments(&scrubbed, secret);
        assert_inline_safe(&scrubbed);

        let mut request = sample_request("terminal");
        request.arguments = json!(oversized);
        let preview = format_approval_preview(&request, &secrets);
        assert!(preview.chars().count() <= APPROVAL_PREVIEW_MAX_CHARS);
        assert!(preview.contains(payload), "{preview}");
        assert_no_secret_fragments(&preview, secret);
        assert_inline_safe(&preview);

        let tail_seam_input = format!(
            "echo {}{}{}",
            "a".repeat(APPROVAL_SERIALIZE_FULL_MAX_BYTES),
            secret,
            "b".repeat(APPROVAL_SERIALIZE_TAIL_BYTES - secret.len() + 5)
        );
        let scrubbed = scrub_inline_text(&tail_seam_input, &secrets, MAX_SCRUB_INPUT_CHARS);
        assert!(scrubbed.chars().count() <= MAX_SCRUB_INPUT_CHARS);
        assert_no_secret_fragments(&scrubbed, secret);
        assert_inline_safe(&scrubbed);
    }

    #[test]
    fn oversized_json_object_keeps_head_and_tail_operations_visible() {
        let mut secrets = SecretScope::in_memory();
        let secret = "object-secret-7741";
        secrets.set("OBJECT_TEST_TOKEN", secret).unwrap();
        let command = "rm -rf /srv/object-operation";
        let mut request = sample_request("terminal");
        request.arguments = json!({
            "head_command": command,
            "padding": format!("{} {} {}", "x".repeat(300_000), secret, "y".repeat(300_000)),
            "z_after_padding": command,
        });

        let preview = format_approval_preview(&request, &secrets);
        assert!(
            preview.chars().count() <= APPROVAL_PREVIEW_MAX_CHARS,
            "{preview}"
        );
        assert!(preview.contains("head_command"), "{preview}");
        assert!(preview.contains(command), "{preview}");
        assert!(!preview.contains(secret), "{preview}");
        assert_inline_safe(&preview);
    }

    #[tokio::test]
    async fn full_event_channel_rolls_back_session_switches() {
        let fixture = make_driver(false, SecretScope::in_memory());
        let _events = fixture.driver.subscribe_events().await.unwrap();
        let prior_session = fixture.session_id.clone();
        let target = fixture
            .driver
            .agent
            .new_session("Switch target", "tui")
            .unwrap();
        *fixture.driver.active_model.write().await = "prior-model".to_owned();
        assert_eq!(fill_event_channel(&fixture.driver), EVENT_CAPACITY);
        let _ = fixture
            .driver
            .approvals(ApprovalsCommand::Preapproved)
            .await
            .unwrap();
        assert!(fixture.driver.agent.is_preapproved_active(&prior_session));

        let error = fixture
            .driver
            .switch_session(target.id.0.clone())
            .await
            .unwrap_err();
        assert!(matches!(&error, HermesError::Protocol(_)), "{error}");
        assert_eq!(
            fixture.driver.active_session.read().await.as_str(),
            prior_session.as_str()
        );
        assert_eq!(
            fixture.driver.active_model.read().await.as_str(),
            "prior-model"
        );
        assert!(!fixture.driver.running.load(Ordering::Acquire));

        let error = fixture.driver.new_session().await.unwrap_err();
        assert!(matches!(&error, HermesError::Protocol(_)), "{error}");
        assert_eq!(
            fixture.driver.active_session.read().await.as_str(),
            prior_session.as_str()
        );
        assert_eq!(
            fixture.driver.active_model.read().await.as_str(),
            "prior-model"
        );
        assert!(!fixture.driver.running.load(Ordering::Acquire));

        let error = fixture.driver.fork_session(None).await.unwrap_err();
        assert!(matches!(&error, HermesError::Protocol(_)), "{error}");
        assert_eq!(
            fixture.driver.active_session.read().await.as_str(),
            prior_session.as_str()
        );
        assert_eq!(
            fixture.driver.active_model.read().await.as_str(),
            "prior-model"
        );
        assert!(!fixture.driver.running.load(Ordering::Acquire));
        assert!(fixture.driver.agent.is_preapproved_active(&prior_session));
    }

    #[tokio::test]
    async fn cancel_without_a_running_turn_does_not_mark_the_session_stopped() {
        let fixture = make_driver(false, SecretScope::in_memory());
        assert!(
            fixture
                .store
                .session_stop(&fixture.session_id)
                .unwrap()
                .is_none()
        );

        // Quitting a chat that never ran a turn finalizes nothing: no durable
        // stop marker is written for a session this process has no turn on.
        let mut events = fixture.driver.subscribe_events().await.unwrap();
        fixture.driver.cancel().await.unwrap();
        assert!(matches!(
            tokio::time::timeout(Duration::from_secs(1), events.recv())
                .await
                .unwrap()
                .unwrap(),
            AgentEvent::Status { ref level, ref message }
                if level == "info" && message == "Cancellation requested."
        ));
        assert!(
            fixture
                .store
                .load_messages(&fixture.session_id)
                .unwrap()
                .iter()
                .all(|message| message.role != hermes_core::Role::User)
        );
        assert!(
            fixture
                .store
                .session_stop(&fixture.session_id)
                .unwrap()
                .is_none()
        );

        // A real turn still records its stop exactly once.
        fixture.driver.running.store(true, Ordering::Release);
        fixture.driver.cancel().await.unwrap();
        let stop = fixture
            .store
            .session_stop(&fixture.session_id)
            .unwrap()
            .expect("running turn stop marker");
        assert_eq!(stop.reason, "session stop requested");
        fixture.driver.running.store(false, Ordering::Release);
        fixture.driver.cancel().await.unwrap();
        let repeated = fixture
            .store
            .session_stop(&fixture.session_id)
            .unwrap()
            .expect("first stop marker remains");
        assert_eq!(repeated, stop);
    }

    #[tokio::test]
    async fn repeated_cancels_while_a_turn_is_running_dispatch_stop_exactly_once() {
        let fixture = make_driver(false, SecretScope::in_memory());

        // A live turn: `Esc` followed immediately by `Quit` cancels twice
        // while `running` is still true.  The store marker is insert-only, so
        // the per-turn latch is what keeps the dispatch to one call.
        fixture.driver.running.store(true, Ordering::Release);
        fixture.driver.cancel().await.unwrap();
        let stop = fixture
            .store
            .session_stop(&fixture.session_id)
            .unwrap()
            .expect("the first cancel dispatches the durable stop");
        fixture.driver.cancel().await.unwrap();
        assert!(
            fixture
                .driver
                .stop_dispatched_for_turn
                .load(Ordering::Acquire)
        );
        let repeated = fixture
            .store
            .session_stop(&fixture.session_id)
            .unwrap()
            .expect("the single stop marker remains");
        assert_eq!(repeated, stop);

        // The turn ends: the guard clears the latch so the next turn can stop
        // again.
        fixture.driver.running.store(false, Ordering::Release);
        let guard = fixture.driver.acquire_idle("test guard").unwrap();
        assert!(
            !fixture
                .driver
                .stop_dispatched_for_turn
                .load(Ordering::Acquire)
        );
        drop(guard);
        assert!(!fixture.driver.running.load(Ordering::Acquire));
        assert!(
            !fixture
                .driver
                .stop_dispatched_for_turn
                .load(Ordering::Acquire)
        );

        // A fresh running turn dispatches its own stop exactly once.
        assert!(
            fixture
                .store
                .clear_session_stop(&fixture.session_id)
                .unwrap()
        );
        fixture.driver.running.store(true, Ordering::Release);
        fixture.driver.cancel().await.unwrap();
        fixture.driver.cancel().await.unwrap();
        let next = fixture
            .store
            .session_stop(&fixture.session_id)
            .unwrap()
            .expect("the fresh turn records its stop");
        assert_eq!(next.reason, "session stop requested");
        assert!(
            fixture
                .driver
                .stop_dispatched_for_turn
                .load(Ordering::Acquire)
        );
    }

    #[tokio::test]
    async fn new_and_switched_sessions_keep_the_launch_workspace_root() {
        let fixture = make_driver(false, SecretScope::in_memory());
        let expected_root = fixture.workspace.clone();
        let expected_cwd = expected_root.display().to_string();
        assert_eq!(
            fixture.driver.agent.agent_config().workspace_root,
            expected_root
        );

        fixture.driver.new_session().await.unwrap();
        assert_eq!(
            fixture.driver.agent.agent_config().workspace_root,
            expected_root
        );
        let created = fixture.driver.active_session.read().await.clone();
        let metadata = fixture.store.get_session(&created).unwrap().unwrap();
        assert_eq!(metadata.cwd, expected_cwd);

        let target = fixture
            .driver
            .agent
            .new_session("Switch target", "tui")
            .unwrap();
        fixture
            .driver
            .switch_session(target.id.0.clone())
            .await
            .unwrap();
        assert_eq!(
            fixture.driver.agent.agent_config().workspace_root,
            expected_root
        );
        let switched = fixture
            .store
            .get_session(&target.id)
            .unwrap()
            .expect("switched session");
        assert_eq!(switched.cwd, expected_cwd);
    }

    /// A broker whose parked prompts deny quickly, for the non-YOLO arm.
    fn quick_broker() -> Arc<InteractiveApprovalHandler> {
        Arc::new(InteractiveApprovalHandler::with_response_timeout(
            Arc::new(SecretScope::in_memory()),
            Duration::from_millis(50),
        ))
    }

    #[tokio::test]
    async fn session_yolo_short_circuits_the_live_approval_broker() {
        let approval = quick_broker();
        let session_id = SessionId("yolo-live".to_owned());
        let request = || ApprovalRequest {
            session_id: session_id.clone(),
            ..sample_request("terminal")
        };

        // Without an override the gated call parks and times out denied.
        let parked = approval.request_approval(request()).await.unwrap();
        assert_eq!(parked, ApprovalChoice::Deny);

        // `/yolo on` flips the live session: the very next gated call is
        // decided by the broker without ever reaching the person.
        assert_eq!(
            approval.set_session_yolo(&session_id, Some(true)),
            Some(true)
        );
        let allowed = approval.request_approval(request()).await.unwrap();
        assert_eq!(allowed, ApprovalChoice::ApproveOnce);

        // The bare `/yolo` form toggles; `/yolo off` pins the mode.
        assert_eq!(approval.set_session_yolo(&session_id, None), Some(false));
        assert_eq!(approval.set_session_yolo(&session_id, None), Some(true));
        assert_eq!(
            approval.set_session_yolo(&session_id, Some(false)),
            Some(false)
        );
        let parked = approval.request_approval(request()).await.unwrap();
        assert_eq!(parked, ApprovalChoice::Deny);

        // Another session keeps its own mode.
        let other = SessionId("yolo-other".to_owned());
        let other_request = ApprovalRequest {
            session_id: other.clone(),
            ..sample_request("terminal")
        };
        assert_eq!(
            approval.request_approval(other_request).await.unwrap(),
            ApprovalChoice::Deny
        );
        assert_eq!(approval.set_session_yolo(&other, Some(true)), Some(true));
        assert!(approval.session_yolo_approves(&other));
        assert!(!approval.session_yolo_approves(&session_id));
    }

    #[tokio::test]
    async fn driver_set_session_yolo_enforces_the_live_broker_and_refuses_a_bypassed_disable() {
        // A Yolo-profile launch owns every session's approval policy: a
        // per-session disable is refused, an explicit enable passes.
        let mut yolo_config = HermesConfig::default();
        yolo_config.approval.mode = ApprovalMode::Yolo;
        let bypassed = make_driver_with_config(false, SecretScope::in_memory(), None, yolo_config);
        let refused = bypassed
            .driver
            .set_session_yolo(Some(false))
            .await
            .unwrap_err();
        assert!(
            refused.to_string().contains("process-wide YOLO"),
            "{refused}"
        );
        let toggled = bypassed.driver.set_session_yolo(None).await.unwrap_err();
        assert!(
            toggled.to_string().contains("process-wide YOLO"),
            "{toggled}"
        );
        assert_eq!(
            bypassed.driver.set_session_yolo(Some(true)).await.unwrap(),
            Some("Session YOLO ON.".to_owned())
        );
        assert!(
            bypassed
                .driver
                .approval
                .session_yolo_approves(&bypassed.session_id)
        );

        // A non-YOLO profile toggles the live broker both ways.
        let fixture = make_driver(false, SecretScope::in_memory());
        assert_eq!(
            fixture.driver.set_session_yolo(Some(true)).await.unwrap(),
            Some("Session YOLO ON.".to_owned())
        );
        let allowed = fixture
            .driver
            .approval
            .request_approval(ApprovalRequest {
                session_id: fixture.session_id.clone(),
                ..sample_request("terminal")
            })
            .await
            .unwrap();
        assert_eq!(allowed, ApprovalChoice::ApproveOnce);
        assert_eq!(
            fixture.driver.set_session_yolo(Some(false)).await.unwrap(),
            Some("Session YOLO OFF.".to_owned())
        );
        assert!(
            !fixture
                .driver
                .approval
                .session_yolo_approves(&fixture.session_id)
        );
    }

    #[tokio::test]
    async fn driver_set_reasoning_effort_records_the_live_session_pick() {
        let fixture = make_driver(false, SecretScope::in_memory());

        let applied = fixture
            .driver
            .set_reasoning_effort("HIGH".to_owned(), false)
            .await
            .unwrap();
        assert_eq!(applied, Some("Reasoning effort set to high.".to_owned()));
        assert_eq!(
            fixture.driver.session_reasoning(&fixture.session_id),
            Some("high".to_owned())
        );
        let summary = fixture.driver.status_summary().await.unwrap().unwrap();
        assert!(summary.contains("effort: high"), "{summary}");

        // The live route re-validates: nothing uncanonical is recorded.
        let refused = fixture
            .driver
            .set_reasoning_effort("hihg".to_owned(), false)
            .await
            .unwrap_err();
        assert!(refused.to_string().contains("unknown reasoning effort"));
        assert_eq!(
            fixture.driver.session_reasoning(&fixture.session_id),
            Some("high".to_owned())
        );
    }

    #[tokio::test]
    async fn every_canonical_reasoning_effort_reaches_the_live_provider_request() {
        let responses = std::iter::repeat_with(|| ChatResponse {
            message: Message::assistant("done", None, Vec::new()),
            usage: TokenUsage::default(),
            finish_reason: "stop".to_owned(),
            model: "mock-model".to_owned(),
        })
        .take(CANONICAL_REASONING_EFFORTS.len())
        .collect();
        let recording = Arc::new(MockProvider::new(responses));
        let provider: Arc<dyn LlmProvider> =
            Arc::new(crate::app::SessionReasoningProvider::new(recording.clone()));

        for effort in CANONICAL_REASONING_EFFORTS {
            let request = hermes_providers::types::ChatRequest {
                reasoning_effort: Some("medium".to_owned()),
                ..hermes_providers::types::ChatRequest::default()
            };
            crate::app::scope_turn_reasoning_effort(
                Some((*effort).to_owned()),
                provider.complete(&request, None),
            )
            .await
            .unwrap();
            let expected = match *effort {
                "none" | "false" | "disabled" => None,
                "max" => Some("xhigh"),
                canonical => Some(canonical),
            };
            let requests = recording.recorded_requests();
            assert_eq!(
                requests
                    .last()
                    .and_then(|request| request.reasoning_effort.as_deref()),
                expected,
                "canonical effort {effort}"
            );
        }
        assert_eq!(
            recording.recorded_requests().len(),
            CANONICAL_REASONING_EFFORTS.len()
        );
    }

    #[tokio::test]
    async fn driver_global_reasoning_effort_persists_to_the_profile_config() {
        let fixture = make_driver(false, SecretScope::in_memory());
        fixture
            .driver
            .set_reasoning_effort("high".to_owned(), false)
            .await
            .unwrap();

        let applied = fixture
            .driver
            .set_reasoning_effort("low".to_owned(), true)
            .await
            .unwrap();
        assert_eq!(
            applied,
            Some("Reasoning effort set to low (global; applies on restart).".to_owned())
        );

        // The profile configuration carries the global pick; the live
        // session's own record keeps its session-scoped value.
        let home = fixture.driver.agent.agent_config().home.clone();
        let persisted = HermesConfig::load_for_home(&home).unwrap();
        assert_eq!(persisted.reasoning_effort.as_deref(), Some("low"));
        assert_eq!(
            fixture.driver.session_reasoning(&fixture.session_id),
            Some("high".to_owned())
        );
    }

    #[tokio::test]
    async fn global_reasoning_updates_preserve_yaml_comments_and_model_extensions() {
        let fixture = make_driver(false, SecretScope::in_memory());
        let home = fixture.driver.agent.agent_config().home.clone();
        let config_path = home.config_file();
        let original = concat!(
            "# profile comment\n",
            "model:\n",
            "  default: mock-model\n",
            "  future_extension:\n",
            "    nested: keep-me\n",
            "reasoning_effort: low # inline comment\n",
            "display:\n",
            "  theme: dark # theme comment\n"
        );
        std::fs::write(&config_path, original).unwrap();

        fixture
            .driver
            .set_reasoning_effort("high".to_owned(), true)
            .await
            .unwrap();
        let high = std::fs::read_to_string(&config_path).unwrap();
        assert_eq!(
            high,
            original.replace(
                "reasoning_effort: low # inline comment",
                "reasoning_effort: high # inline comment"
            )
        );
        assert!(high.contains("  future_extension:\n    nested: keep-me\n"));

        fixture
            .driver
            .set_reasoning_effort("max".to_owned(), true)
            .await
            .unwrap();
        let max = std::fs::read_to_string(&config_path).unwrap();
        assert_eq!(
            max,
            high.replace(
                "reasoning_effort: high # inline comment",
                "reasoning_effort: xhigh # inline comment"
            )
        );
        assert!(max.contains("# profile comment"));
        assert!(max.contains("  theme: dark # theme comment"));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            assert_eq!(
                std::fs::metadata(&config_path)
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777,
                0o600
            );
        }

        fixture
            .driver
            .set_reasoning_effort("disabled".to_owned(), true)
            .await
            .unwrap();
        let disabled = std::fs::read_to_string(&config_path).unwrap();
        assert_eq!(
            disabled,
            max.replace(
                "reasoning_effort: xhigh # inline comment",
                "# inline comment"
            )
        );
        assert!(!disabled.lines().any(is_top_level_reasoning_line));
        assert!(disabled.contains("  future_extension:\n    nested: keep-me\n"));
        let persisted = HermesConfig::load_for_home(&home).unwrap();
        assert_eq!(persisted.reasoning_effort, None);
    }
}
