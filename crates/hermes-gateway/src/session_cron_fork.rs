//! Reply fork for a scheduled job's chat.
//!
//! A scheduled job's chat runs only its own fire. A reply a person types into
//! that chat continues in a fresh local chat, seeded with the job chat's
//! transcript, when the submitting client advertises that it can follow the
//! new chat. A client that cannot follow keeps the structured read-only
//! refusal, and a Stop accepted while the fork copies the transcript or opens
//! the new chat leaves the reply unrunnable.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::{Arc, Mutex as StdMutex};

use axum::extract::ws::Message as WsMessage;
use hermes_agent::turn_policy::FAILED_TURN_DISPLAY_KIND;
use hermes_core::{
    HermesError, HermesResult, I18nCatalog, INTERNAL_NOTIFICATION_DISPLAY_KIND, Message, SessionId,
    SessionMetadata, TokenUsage,
};
use hermes_storage::StateStore;
use serde_json::{Map, Value, json};
use time::OffsetDateTime;
use tokio::sync::mpsc;
use tokio::task::JoinSet;

use crate::server::{
    ActiveTurn, ForkTurnLaunchOutcome, RuntimeState, TurnClaimOutcome, TurnControls,
    run_blocking_storage, send_bounded, send_upstream_ws_event,
    spawn_ws_prompt_submit_turn_with_handoff, ws_rpc_error, ws_rpc_result, ws_text,
};
use crate::settled_outcome_and_cooldown_parity::StopOrigin;

/// Platform label of a scheduled job's own chat session.
pub(crate) const SCHEDULED_JOB_SESSION_PLATFORM: &str = "cron";

/// Creation label of a forked continuation chat.
pub(crate) const CONTINUED_CHAT_SOURCE: &str = "gui";

/// Client capability announcing that the client can follow a forked reply.
pub(crate) const FOLLOW_CRON_REPLY_FORK_CAPABILITY: &str = "follow_cron_reply_fork";

/// Alternate capability spelling accepted for clients that advertise the action.
const CRON_REPLY_FORK_CAPABILITY_ALIAS: &str = "cron_reply_fork";

/// Error-surface code of the scheduled-job read-only refusal card.
pub(crate) const CRON_SESSION_READ_ONLY_CODE: &str = "cron_session_read_only";

/// Locale key of the scheduled-job read-only refusal copy.
pub(crate) const CRON_SESSION_READ_ONLY_KEY: &str = "gateway.errors.cron_session_read_only";

/// Locale key of the continued-elsewhere notice.
pub(crate) const CRON_SESSION_CONTINUED_KEY: &str = "gateway.errors.cron_session_continued";

/// English fallback copy for the read-only refusal when no catalog loads.
pub(crate) const CRON_SESSION_READ_ONLY_FALLBACK: &str = "⚠️ This chat belongs to a scheduled job and only runs that job, so your message was not run. Start a new chat to send it.";

/// English fallback copy for the continued-elsewhere notice.
pub(crate) const CRON_SESSION_CONTINUED_FALLBACK: &str = "↪️ Continuing in a new chat, with this job's output carried over - your message is running there.";

/// Event type announcing the new chat on the submitting client.
pub(crate) const CONTINUED_ELSEWHERE_EVENT: &str = "session.continued_elsewhere";

/// The profile-root folder used when a job chat's folder is not inherited.
pub(crate) const PROFILE_ROOT_CWD: &str = "/";

/// Maximum Unicode scalar values in a forked chat title.
const MAX_FORK_TITLE_CHARS: usize = 200;

/// `prompt.submit` keys a plain reply may carry into a fork.
const PLAIN_REPLY_KEYS: &[&str] = &[
    "session_id",
    "profile",
    "text",
    "input_id",
    "surface",
    "title_preview",
    "reply_to",
    "display_kind",
    "confirm_truncate",
    "confirm_empty_truncate",
    "confirm_deep_truncate",
];

/// `prompt.submit` keys that must be absent or null for a fork.
const NULL_ONLY_REPLY_KEYS: &[&str] = &[
    "truncate_before_user_ordinal",
    "truncate_before_row_id",
    "truncate_before_message_id",
    "rebind_survivor_row_ids",
    "goal_resume",
    "voice_context",
    "voice_turn",
    "voice_aside",
    "interrupted",
    "queued",
];

/// The active profile's locale catalog when its home is available.
pub(crate) fn locale_for_state(state: &RuntimeState) -> Option<I18nCatalog> {
    let language = state
        .agent
        .hermes_config()
        .map_or("en", |config| config.display.language.as_str());
    let home = state.agent.hermes_home()?;
    let bundled = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../locales");
    I18nCatalog::load(home, Some(&bundled), language).ok()
}

/// Whether `platform` labels a scheduled job's own chat session.
pub(crate) fn is_scheduled_job_session(platform: &str) -> bool {
    platform
        .trim()
        .eq_ignore_ascii_case(SCHEDULED_JOB_SESSION_PLATFORM)
}

/// Whether the submitting client advertises that it can follow a forked chat.
///
/// Terminal surfaces (`cli`, `tui`) cannot switch chats even when they carry
/// the capability, so they always keep the read-only card.
pub(crate) fn can_follow_cron_reply_fork(
    capabilities: &BTreeSet<String>,
    surface: Option<&str>,
) -> bool {
    if matches!(surface, Some("cli" | "tui")) {
        return false;
    }
    capabilities.iter().any(|capability| {
        capability == FOLLOW_CRON_REPLY_FORK_CAPABILITY
            || capability == CRON_REPLY_FORK_CAPABILITY_ALIAS
    })
}

/// The text a plain person's reply carries into the fork, or `None` when the
/// row is producer or machine input that must keep the read-only refusal.
pub(crate) fn reply_payload(text: &str, display_kind: Option<&str>) -> Option<String> {
    if display_kind.is_some() || text.trim().is_empty() {
        return None;
    }
    Some(text.to_owned())
}

/// Whether raw `prompt.submit` params carry only a plain person's reply
/// fields that may continue in a fork.
///
/// Truncation, goal resume, voice envelopes, queued interruptions, and any
/// other operation belong to the job chat's own turn, so they keep the
/// read-only card. The caller also rejects parsed truncation operations.
pub(crate) fn plain_reply_params(params: &Value) -> bool {
    let Some(object) = params.as_object() else {
        return false;
    };
    object.iter().all(|(key, value)| {
        if PLAIN_REPLY_KEYS.contains(&key.as_str()) {
            true
        } else if NULL_ONLY_REPLY_KEYS.contains(&key.as_str()) {
            value.is_null()
        } else {
            false
        }
    })
}

/// Decide whether one scheduled-job chat reply forks or keeps the card.
///
/// Returns the reply text to run in the new chat, or `None` when the client
/// cannot follow the fork or the row is not a plain person's prompt.
pub(crate) fn scheduled_reply_decision(
    capabilities: &BTreeSet<String>,
    surface: Option<&str>,
    text: &str,
    display_kind: Option<&str>,
) -> Option<String> {
    if !can_follow_cron_reply_fork(capabilities, surface) {
        return None;
    }
    reply_payload(text, display_kind)
}

/// Structured read-only refusal for a scheduled job chat reply.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ScheduledReplyRefusal {
    /// Localized copy shown in the refusal card.
    pub(crate) text: String,
    /// Structured error surface carried on the wire.
    pub(crate) surface: Value,
}

impl ScheduledReplyRefusal {
    /// Wire data for the JSON-RPC error response.
    pub(crate) fn data(&self) -> Value {
        json!({
            "reason": CRON_SESSION_READ_ONLY_CODE,
            "field": "session_source",
            "detail": self.text,
            "error_surface": self.surface,
        })
    }
}

/// Build the structured read-only refusal for the active locale.
pub(crate) fn refusal_for_locale(locale: Option<&I18nCatalog>) -> ScheduledReplyRefusal {
    let text = locale
        .and_then(|catalog| catalog.get(CRON_SESSION_READ_ONLY_KEY))
        .map_or_else(|| CRON_SESSION_READ_ONLY_FALLBACK.to_owned(), str::to_owned);
    ScheduledReplyRefusal {
        text,
        surface: json!({
            "layer": "gateway",
            "code": CRON_SESSION_READ_ONLY_CODE,
            "retryable": false,
        }),
    }
}

/// The continued-elsewhere copy for the active locale.
pub(crate) fn continued_message(locale: Option<&I18nCatalog>) -> String {
    locale
        .and_then(|catalog| catalog.get(CRON_SESSION_CONTINUED_KEY))
        .map_or_else(|| CRON_SESSION_CONTINUED_FALLBACK.to_owned(), str::to_owned)
}

/// The folder a fork inherits from its job chat.
///
/// A relative job folder resolves against `home` (the profile root) instead of
/// the process folder. The folder is inherited only while it is an existing
/// directory; a deleted, non-directory, relative-without-home, or blank folder
/// resolves to `None`, never to another project folder.
pub(crate) fn fork_cwd(job_cwd: &str, home: Option<&Path>) -> Option<String> {
    let cwd = job_cwd.trim();
    if cwd.is_empty() {
        return None;
    }
    let raw = Path::new(cwd);
    let candidate = if raw.is_absolute() {
        raw.to_path_buf()
    } else {
        let home = home?;
        home.join(raw)
    };
    if candidate.is_dir() {
        Some(candidate.to_string_lossy().into_owned())
    } else {
        None
    }
}

/// Whether a job chat row describes an earlier reply's continuation pointer or
/// read-only card, which is not part of the brief a later reply answers.
pub(crate) fn about_a_reply(message: &Message) -> bool {
    let Some(metadata) = message.display_metadata.as_ref() else {
        return false;
    };
    if metadata.contains_key("continued_session_id") {
        return true;
    }
    metadata
        .get("error_surface")
        .and_then(Value::as_object)
        .and_then(|surface| surface.get("code"))
        .and_then(Value::as_str)
        == Some(CRON_SESSION_READ_ONLY_CODE)
}

/// Copy the job chat transcript into a fork, keeping each row's role, content,
/// `display_kind`, and `display_metadata`.
pub(crate) fn transcript_for_fork(history: &[Message]) -> Vec<Message> {
    history
        .iter()
        .filter(|message| !about_a_reply(message))
        .map(|message| {
            let mut copied = message.clone();
            copied.uid = None;
            let _ = copied.ensure_uid();
            copied
        })
        .collect()
}

fn fork_title(job_title: &str) -> String {
    let title = job_title.trim();
    if title.is_empty() {
        return "Continued chat".to_owned();
    }
    let suffix = " (continued)";
    let budget = MAX_FORK_TITLE_CHARS.saturating_sub(suffix.chars().count());
    let trimmed: String = title.chars().take(budget).collect();
    format!("{}{suffix}", trimmed.trim_end())
}

/// Build the new local continuation session's metadata from its job chat.
///
/// The fork is always a fresh root local chat. A job chat that names a folder
/// inherits it only while that folder is still an existing directory; a named
/// folder that is gone refuses the fork so the reply never runs in another
/// project folder. A job chat that names no folder uses `default_cwd`.
///
/// # Errors
///
/// Returns a validation error when the job chat names a folder that no longer
/// exists or is not a directory.
pub(crate) fn build_fork_session_metadata(
    job: &SessionMetadata,
    forked_id: &SessionId,
    now: OffsetDateTime,
    home: Option<&Path>,
    default_cwd: &str,
) -> HermesResult<SessionMetadata> {
    let cwd = if job.cwd.trim().is_empty() {
        default_cwd.to_owned()
    } else {
        fork_cwd(&job.cwd, home).ok_or_else(|| {
            HermesError::Validation("scheduled job chat folder is no longer available".to_owned())
        })?
    };
    Ok(SessionMetadata {
        id: forked_id.clone(),
        title: fork_title(&job.title),
        platform: CONTINUED_CHAT_SOURCE.to_owned(),
        provider: job.provider.clone(),
        model: job.model.clone(),
        cwd,
        parent_session_id: None,
        usage: TokenUsage::default(),
        message_count: 0,
        created_at: now,
        updated_at: now,
        turn_started_at: None,
    })
}

/// Create the continuation session row and copy the job chat's transcript.
///
/// Returns the stored session metadata after the copied rows were appended.
///
/// # Errors
///
/// Returns the folder validation error before creating any row when the job
/// chat's named folder is gone, and storage errors when the copy fails.
pub(crate) fn create_forked_session(
    store: &StateStore,
    job: &SessionMetadata,
    forked_id: &SessionId,
    now: OffsetDateTime,
    home: Option<&Path>,
    default_cwd: &str,
) -> HermesResult<SessionMetadata> {
    let metadata = build_fork_session_metadata(job, forked_id, now, home, default_cwd)?;
    let history = store.load_messages(&job.id)?;
    let copied = transcript_for_fork(&history);
    store.ensure_session_atomic(&metadata, None)?;
    if let Err(error) = store.append_imported_messages(forked_id, &copied, now) {
        let _ = store.delete_session(forked_id);
        return Err(error);
    }
    store
        .get_session(forked_id)?
        .ok_or_else(|| HermesError::NotFound(format!("session {forked_id}")))
}

/// Append the job chat's pointer row that names the continuation chat.
pub(crate) fn note_continued_pointer(
    store: &StateStore,
    job_session_id: &SessionId,
    text: &str,
    forked_session_id: &SessionId,
) -> HermesResult<()> {
    let mut metadata = Map::new();
    metadata.insert(
        "continued_session_id".to_owned(),
        Value::String(forked_session_id.as_str().to_owned()),
    );
    let mut row = Message::user(text);
    row.display_kind = Some(INTERNAL_NOTIFICATION_DISPLAY_KIND.to_owned());
    row.display_metadata = Some(metadata);
    let _ = store.append_message(job_session_id, &row)?;
    Ok(())
}

/// Append the read-only card left by a refused job chat reply.
pub(crate) fn record_refusal_card(
    store: &StateStore,
    job_session_id: &SessionId,
    text: &str,
    surface: &Value,
) -> HermesResult<()> {
    let mut metadata = Map::new();
    metadata.insert("error".to_owned(), Value::String(text.to_owned()));
    metadata.insert("error_surface".to_owned(), surface.clone());
    let mut row = Message::assistant(text, None, Vec::new());
    row.display_kind = Some(FAILED_TURN_DISPLAY_KIND.to_owned());
    row.display_metadata = Some(metadata);
    let _ = store.append_message(job_session_id, &row)?;
    Ok(())
}

/// Load the stored session and return it when it is a scheduled job's chat.
pub(crate) fn scheduled_job_session(
    state: &RuntimeState,
    session_id: &SessionId,
) -> Result<Option<SessionMetadata>, (i64, String)> {
    let metadata = state
        .store
        .get_session_snapshot(session_id)
        .map_err(|error| crate::ws_rpc::internal_error(&error))?;
    Ok(metadata.filter(|metadata| is_scheduled_job_session(&metadata.platform)))
}

/// Record the read-only card for a refused reply off the async worker.
pub(crate) async fn record_refusal_card_async(
    state: Arc<RuntimeState>,
    job_session_id: SessionId,
    text: String,
    surface: Value,
) {
    let store = Arc::clone(&state.store);
    let permits = Arc::clone(&state.storage_permits);
    let result = run_blocking_storage(&permits, move || {
        record_refusal_card(&store, &job_session_id, &text, &surface)
    })
    .await;
    if let Err(error) = result {
        tracing::warn!(
            error = %crate::server::sanitize_hermes_error_message(&error),
            "scheduled job refusal card not written"
        );
    }
}

/// Event payload announcing that the reply continues in the new chat.
pub(crate) fn continued_elsewhere_payload(
    job_session_id: &SessionId,
    forked: &SessionMetadata,
    text: &str,
) -> Value {
    json!({
        "session_id": forked.id.as_str(),
        "continued_session_id": forked.id.as_str(),
        "from_session_id": job_session_id.as_str(),
        "text": text,
        "metadata": forked,
    })
}

/// Completion payload telling the job chat where its reply went.
pub(crate) fn continued_completion_payload(text: &str, forked_session_id: &SessionId) -> Value {
    json!({
        "text": text,
        "content": text,
        "status": "complete",
        "outcome": "completed",
        "continued_session_id": forked_session_id.as_str(),
    })
}

/// Completion payload for a reply a Stop interrupted before it ran.
pub(crate) fn interrupted_completion_payload() -> Value {
    json!({
        "text": "",
        "content": "",
        "status": "interrupted",
        "outcome": "cancelled",
    })
}

/// Outcome of the ordered fork pipeline.
#[derive(Debug)]
pub(crate) enum CronReplyForkOutcome {
    /// The reply was forked into the continuation chat and its turn admitted.
    Forked,
    /// A Stop was accepted before the reply could run.
    Stopped,
    /// A Stop was carried into the forked turn after its admission; the job
    /// chat reports an interrupted turn and keeps no continuation pointer.
    CarriedStop,
    /// A Stop or pre-admission cancel stopped the forked turn before it ran;
    /// carries the response frame for the original submission.
    PreCancelled(Value),
    /// The forked turn could not be admitted; carries the error response.
    Failed(Value),
    /// The continuation chat could not be minted; keep the read-only card.
    Refused(Box<HermesError>),
}

type BoxedResultFuture = Pin<Box<dyn Future<Output = HermesResult<SessionMetadata>> + Send>>;
type BoxedUnitFuture = Pin<Box<dyn Future<Output = ()> + Send>>;
type BoxedRunFuture = Pin<Box<dyn Future<Output = CronReplyForkOutcome> + Send>>;

/// Run the fork in order: copy the transcript, open the new chat on the
/// submitting client, then start the reply there.
///
/// A Stop is honored before the copy, during the copy, while the new chat
/// opens, and at the handoff before the reply is submitted; a stopped fork
/// never executes the reply. `run` reports whether the forked turn was
/// admitted or stopped before launch.
pub(crate) async fn fork_scheduled_reply<C, O, R>(
    stop_requested: impl Fn() -> bool,
    copy: C,
    open: O,
    run: R,
) -> CronReplyForkOutcome
where
    C: FnOnce() -> BoxedResultFuture,
    O: FnOnce(SessionMetadata) -> BoxedUnitFuture,
    R: FnOnce(SessionMetadata) -> BoxedRunFuture,
{
    if stop_requested() {
        return CronReplyForkOutcome::Stopped;
    }
    let forked = match copy().await {
        Ok(forked) => forked,
        Err(error) => return CronReplyForkOutcome::Refused(Box::new(error)),
    };
    if stop_requested() {
        return CronReplyForkOutcome::Stopped;
    }
    open(forked.clone()).await;
    if stop_requested() {
        return CronReplyForkOutcome::Stopped;
    }
    run(forked).await
}

fn settle_unstarted_turn(active_turn: &ActiveTurn, outcome: TurnClaimOutcome) {
    let _ = active_turn.release_unstarted();
    let _ = active_turn.settle_claim(outcome);
}

fn settle_turn_slot(active_slot: &StdMutex<Option<ActiveTurn>>, outcome: TurnClaimOutcome) {
    let taken = match active_slot.lock() {
        Ok(mut guard) => guard.take(),
        Err(poisoned) => poisoned.into_inner().take(),
    };
    if let Some(turn) = taken {
        settle_unstarted_turn(&turn, outcome);
    }
}

/// Release one job-chat turn reservation whose turn never ran.
pub(crate) fn release_unstarted_active_turn(active_turn: ActiveTurn) {
    settle_unstarted_turn(&active_turn, TurnClaimOutcome::Unstarted);
    drop(active_turn);
}

/// Drop a forked chat's live viewer and release its WebSocket owner.
///
/// A reply that stopped, failed to start, or lost its window before it ran
/// must not leave a notification tab or connection ownership behind.
fn hand_back_viewer(state: &RuntimeState, forked_session_id: &SessionId, conn_id: u64) {
    state
        .notifications
        .close_session(forked_session_id.as_str());
    state.release_ws_session_owner(forked_session_id, conn_id);
}

/// Peek whether the job chat's turn already carries a Stop, without taking it.
///
/// The claim stays installed until the forked turn is admitted so a Stop
/// landing during admission can still be carried into the new chat. A missing
/// or poisoned slot fails closed as an accepted Stop.
fn source_stop_origin(active_slot: &StdMutex<Option<ActiveTurn>>) -> Option<StopOrigin> {
    let Ok(guard) = active_slot.lock() else {
        return Some(StopOrigin::UserCancelled);
    };
    let Some(turn) = guard.as_ref() else {
        return Some(StopOrigin::UserCancelled);
    };
    let Some(claim) = turn.claim() else {
        return Some(StopOrigin::UserCancelled);
    };
    claim
        .stop_requested()
        .then(|| claim.stop_origin().unwrap_or_default())
}

/// Close the job chat's handoff claim after the forked turn is admitted.
///
/// Returns `true` when a Stop accepted during admission was carried into the
/// forked turn by generation. A refusal to carry keeps the continuation
/// pointer, as the reply may still be running in the new chat.
fn finish_admitted_handoff(
    controls: &TurnControls,
    active_slot: &StdMutex<Option<ActiveTurn>>,
    forked_session_id: &SessionId,
    forked_generation: Option<u64>,
) -> bool {
    let stop = match active_slot.lock() {
        Ok(mut guard) => guard
            .take()
            .and_then(|turn| turn.close_unstarted_for_handoff()),
        Err(_) => Some(StopOrigin::UserCancelled),
    };
    let Some(origin) = stop else {
        return false;
    };
    forked_generation.is_some_and(|generation| {
        controls.interrupt_generation(forked_session_id, generation, origin)
    })
}

/// Open the forked chat's live viewer and announce it on the submitting client.
///
/// Returns `false` after handing the viewer back when the submitting window
/// closed before or while the announcement was sent.
#[allow(clippy::too_many_arguments)]
async fn open_fork_viewer(
    state: &Arc<RuntimeState>,
    outgoing: &crate::server::SharedSender,
    job_session_id: &SessionId,
    forked: &SessionMetadata,
    text: &str,
    shutdown: &mut Option<tokio::sync::watch::Receiver<bool>>,
    conn_id: u64,
) -> bool {
    let route = crate::session_commands::SessionSource::local_route(&forked.id);
    let _ = state.local_sessions.register_source(&route);
    state
        .notifications
        .open_session(crate::session_notifications::LiveSession::new(
            forked.id.as_str(),
            crate::session_notifications::GATEWAY_STORE_PROFILE,
            forked.id.as_str(),
        ));
    let payload = continued_elsewhere_payload(job_session_id, forked, text);
    let _ = send_upstream_ws_event(
        outgoing,
        job_session_id,
        CONTINUED_ELSEWHERE_EVENT,
        payload,
        shutdown,
        state.stream_send_timeout(),
    )
    .await;
    if outgoing.is_closed() {
        hand_back_viewer(state, &forked.id, conn_id);
        return false;
    }
    true
}

/// Live context for forking one scheduled-job chat reply.
pub(crate) struct CronReplyForkTask {
    /// Gateway runtime that owns the job chat and the new local route.
    pub(crate) state: Arc<RuntimeState>,
    /// The submitting connection's outgoing frame channel.
    pub(crate) outgoing: mpsc::Sender<WsMessage>,
    /// Per-connection concurrent turn permits.
    pub(crate) conn_turn_permits: Arc<tokio::sync::Semaphore>,
    /// Per-connection concurrent control permits.
    pub(crate) conn_control_permits: Arc<tokio::sync::Semaphore>,
    /// Connection identity that owns the forked chat.
    pub(crate) conn_id: u64,
    /// The scheduled job chat session the reply was typed into.
    pub(crate) job_session: SessionMetadata,
    /// The fresh local continuation session to create.
    pub(crate) forked_session_id: SessionId,
    /// The person's reply text to run in the continuation chat.
    pub(crate) text: String,
    /// Original submission identity, carried to the forked turn.
    pub(crate) input_id: Option<String>,
    /// Producer notice classification, absent for a person's reply.
    pub(crate) display_kind: Option<String>,
    /// JSON-RPC request id of the original `prompt.submit`.
    pub(crate) response_id: Value,
    /// Pre-booked job-chat turn reservation a Stop latches against.
    pub(crate) active_turn: ActiveTurn,
}

/// Spawn the live fork task for one scheduled job chat reply.
pub(crate) fn spawn_scheduled_reply_fork(tasks: &mut JoinSet<()>, task: CronReplyForkTask) {
    tasks.spawn(async move {
        run_scheduled_reply_fork(task).await;
    });
}

#[allow(clippy::too_many_lines, clippy::cognitive_complexity)]
async fn run_scheduled_reply_fork(task: CronReplyForkTask) {
    let CronReplyForkTask {
        state,
        outgoing,
        conn_turn_permits,
        conn_control_permits,
        conn_id,
        job_session,
        forked_session_id,
        text,
        input_id,
        display_kind,
        response_id,
        active_turn,
    } = task;
    let locale = locale_for_state(&state);
    let continued_text = continued_message(locale.as_ref());
    let active_slot = Arc::new(StdMutex::new(Some(active_turn)));

    let stop_slot = Arc::clone(&active_slot);
    let stop_requested = move || match stop_slot.lock() {
        Ok(guard) => guard.as_ref().is_none_or(ActiveTurn::stop_requested),
        Err(_) => true,
    };

    let home_root = state
        .agent
        .hermes_home()
        .map(|home| home.root().to_path_buf());
    let default_cwd = state
        .agent
        .workspace_root()
        .map(|root| root.to_string_lossy().into_owned())
        .or_else(|| {
            home_root
                .as_ref()
                .map(|home| home.to_string_lossy().into_owned())
        })
        .unwrap_or_else(|| PROFILE_ROOT_CWD.to_owned());
    let copy_state = Arc::clone(&state);
    let copy_job = job_session.clone();
    let copy_forked = forked_session_id.clone();
    let copy_home = home_root;
    let copy_default = default_cwd;
    let copy = move || -> BoxedResultFuture {
        Box::pin(async move {
            let store = Arc::clone(&copy_state.store);
            let permits = Arc::clone(&copy_state.storage_permits);
            run_blocking_storage(&permits, move || {
                create_forked_session(
                    &store,
                    &copy_job,
                    &copy_forked,
                    OffsetDateTime::now_utc(),
                    copy_home.as_deref(),
                    &copy_default,
                )
            })
            .await
        })
    };

    let open_state = Arc::clone(&state);
    let open_outgoing = outgoing.clone();
    let open_job_id = job_session.id.clone();
    let open_text = continued_text.clone();
    let open_conn_id = conn_id;
    let open = move |forked: SessionMetadata| -> BoxedUnitFuture {
        Box::pin(async move {
            let mut shutdown = open_state.shutdown.clone();
            let _ = open_fork_viewer(
                &open_state,
                &open_outgoing,
                &open_job_id,
                &forked,
                &open_text,
                &mut shutdown,
                open_conn_id,
            )
            .await;
        })
    };

    let run_state = Arc::clone(&state);
    let run_outgoing = outgoing.clone();
    let run_turn_permits = conn_turn_permits;
    let run_control_permits = conn_control_permits;
    let run_job_id = job_session.id.clone();
    let run_active = Arc::clone(&active_slot);
    let run_text = text;
    let run_input_id = input_id;
    let run_display_kind = display_kind;
    let run_response_id = response_id.clone();
    let run_continued_text = continued_text;
    let run_forked_generation = Arc::new(StdMutex::new(None::<u64>));
    let handoff_generation = Arc::clone(&run_forked_generation);
    let handoff_active = Arc::clone(&run_active);
    let run = move |forked: SessionMetadata| -> BoxedRunFuture {
        Box::pin(async move {
            let stopped = match run_active.lock() {
                Ok(guard) => guard.as_ref().is_none_or(ActiveTurn::stop_requested),
                Err(_) => true,
            };
            if stopped {
                return CronReplyForkOutcome::Stopped;
            }
            // Keep the job chat's claim installed through admission so a Stop
            // that lands while the forked turn is being admitted can still be
            // carried into the new chat by generation.
            let handoff = move |generation: u64| {
                match handoff_generation.lock() {
                    Ok(mut guard) => *guard = Some(generation),
                    Err(poisoned) => *poisoned.into_inner() = Some(generation),
                }
                source_stop_origin(&handoff_active)
            };
            let mut subscriber_tasks = JoinSet::new();
            let launched = spawn_ws_prompt_submit_turn_with_handoff(
                &run_state,
                &run_outgoing,
                &run_turn_permits,
                &run_control_permits,
                &mut subscriber_tasks,
                forked.id.clone(),
                run_text,
                run_response_id,
                conn_id,
                run_input_id,
                run_display_kind,
                &handoff,
            )
            .await;
            if !subscriber_tasks.is_empty() {
                tokio::spawn(async move { while subscriber_tasks.join_next().await.is_some() {} });
            }
            match launched {
                ForkTurnLaunchOutcome::Admitted => {
                    let forked_generation = match run_forked_generation.lock() {
                        Ok(guard) => *guard,
                        Err(poisoned) => *poisoned.into_inner(),
                    };
                    if finish_admitted_handoff(
                        run_state.controls.as_ref(),
                        &run_active,
                        &forked.id,
                        forked_generation,
                    ) {
                        hand_back_viewer(&run_state, &forked.id, conn_id);
                        return CronReplyForkOutcome::CarriedStop;
                    }
                    // The message already runs in the fork; the pointer is
                    // history only, so losing it never fails the turn.
                    let mut shutdown = run_state.shutdown.clone();
                    let store = Arc::clone(&run_state.store);
                    let permits = Arc::clone(&run_state.storage_permits);
                    let pointer_job = run_job_id.clone();
                    let pointer_forked = forked.id.clone();
                    let pointer_text = run_continued_text.clone();
                    let pointer_result = run_blocking_storage(&permits, move || {
                        note_continued_pointer(&store, &pointer_job, &pointer_text, &pointer_forked)
                    })
                    .await;
                    if let Err(error) = pointer_result {
                        tracing::warn!(
                            error = %crate::server::sanitize_hermes_error_message(&error),
                            "scheduled job continuation pointer not written"
                        );
                    }
                    let completion = continued_completion_payload(&run_continued_text, &forked.id);
                    let _ = send_upstream_ws_event(
                        &run_outgoing,
                        &run_job_id,
                        "message.complete",
                        completion,
                        &mut shutdown,
                        run_state.stream_send_timeout(),
                    )
                    .await;
                    CronReplyForkOutcome::Forked
                }
                ForkTurnLaunchOutcome::PreCancelled(response) => {
                    CronReplyForkOutcome::PreCancelled(response)
                }
                ForkTurnLaunchOutcome::Failed(response) => CronReplyForkOutcome::Failed(response),
            }
        })
    };

    match fork_scheduled_reply(stop_requested, copy, open, run).await {
        CronReplyForkOutcome::Forked => {}
        CronReplyForkOutcome::Stopped => {
            settle_turn_slot(&active_slot, TurnClaimOutcome::Interrupted);
            hand_back_viewer(&state, &forked_session_id, conn_id);
            let mut shutdown = state.shutdown.clone();
            let acknowledgement = ws_rpc_result(response_id, json!({ "status": "streaming" }));
            if send_bounded(
                &outgoing,
                ws_text(&acknowledgement),
                &mut shutdown,
                state.stream_send_timeout(),
            )
            .await
            {
                let _ = send_upstream_ws_event(
                    &outgoing,
                    &job_session.id,
                    "message.complete",
                    interrupted_completion_payload(),
                    &mut shutdown,
                    state.stream_send_timeout(),
                )
                .await;
            }
        }
        CronReplyForkOutcome::CarriedStop => {
            settle_turn_slot(&active_slot, TurnClaimOutcome::Interrupted);
            hand_back_viewer(&state, &forked_session_id, conn_id);
            let mut shutdown = state.shutdown.clone();
            // Admission already acknowledged the original submission; report
            // the interrupted turn without sending a second response frame.
            let _ = send_upstream_ws_event(
                &outgoing,
                &job_session.id,
                "message.complete",
                interrupted_completion_payload(),
                &mut shutdown,
                state.stream_send_timeout(),
            )
            .await;
        }
        CronReplyForkOutcome::PreCancelled(response) => {
            settle_turn_slot(&active_slot, TurnClaimOutcome::Interrupted);
            hand_back_viewer(&state, &forked_session_id, conn_id);
            let mut shutdown = state.shutdown.clone();
            if send_bounded(
                &outgoing,
                ws_text(&response),
                &mut shutdown,
                state.stream_send_timeout(),
            )
            .await
            {
                let _ = send_upstream_ws_event(
                    &outgoing,
                    &job_session.id,
                    "message.complete",
                    interrupted_completion_payload(),
                    &mut shutdown,
                    state.stream_send_timeout(),
                )
                .await;
            }
        }
        CronReplyForkOutcome::Failed(response) => {
            settle_turn_slot(&active_slot, TurnClaimOutcome::Unstarted);
            hand_back_viewer(&state, &forked_session_id, conn_id);
            let mut shutdown = state.shutdown.clone();
            let _ = send_bounded(
                &outgoing,
                ws_text(&response),
                &mut shutdown,
                state.stream_send_timeout(),
            )
            .await;
        }
        CronReplyForkOutcome::Refused(error) => {
            settle_turn_slot(&active_slot, TurnClaimOutcome::Unstarted);
            hand_back_viewer(&state, &forked_session_id, conn_id);
            let refusal = refusal_for_locale(locale.as_ref());
            record_refusal_card_async(
                Arc::clone(&state),
                job_session.id.clone(),
                refusal.text.clone(),
                refusal.surface.clone(),
            )
            .await;
            tracing::warn!(
                error = %crate::server::sanitize_hermes_error_message(&error),
                "scheduled job reply fork failed; keeping the read-only card"
            );
            let mut shutdown = state.shutdown.clone();
            let response = ws_rpc_error(
                response_id,
                -32601,
                &refusal.text,
                Some(refusal.data()),
                state.secrets(),
            );
            let _ = send_bounded(
                &outgoing,
                ws_text(&response),
                &mut shutdown,
                state.stream_send_timeout(),
            )
            .await;
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::assert_is_empty,
    clippy::cognitive_complexity,
    clippy::too_many_lines
)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use async_trait::async_trait;
    use hermes_core::Role;
    use hermes_security::PairingGate;
    use tempfile::tempdir;
    use tokio::sync::watch;

    use crate::server::{
        WsConnectionState, spawn_ws_prompt_submit_turn, ws_session_owned_by_connection,
    };

    use super::*;

    struct RecordingAgent {
        ran: Arc<AtomicBool>,
    }

    #[async_trait]
    impl crate::server::GatewayAgent for RecordingAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<crate::server::EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<crate::server::TurnOutput> {
            self.ran.store(true, Ordering::SeqCst);
            Ok(crate::server::TurnOutput {
                content: "continued".to_owned(),
                usage: TokenUsage::default(),
                served_model: None,
            })
        }
    }

    fn session_row(id: &str, platform: &str, cwd: &str, title: &str) -> SessionMetadata {
        let stamp = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        SessionMetadata {
            id: SessionId(id.to_owned()),
            title: title.to_owned(),
            platform: platform.to_owned(),
            provider: "fixture".to_owned(),
            model: "fixture-model".to_owned(),
            cwd: cwd.to_owned(),
            parent_session_id: None,
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: stamp,
            updated_at: stamp,
            turn_started_at: None,
        }
    }

    fn sample_job(cwd: &str) -> SessionMetadata {
        session_row(
            "cron-job-chat",
            SCHEDULED_JOB_SESSION_PLATFORM,
            cwd,
            "Nightly report",
        )
    }

    fn seed_job_chat(store: &StateStore, job: &SessionMetadata) {
        let plain_user = Message::user("summarize the inbox");
        let plain_assistant =
            Message::assistant("Inbox summary: nothing urgent.", None, Vec::new());
        let mut hidden = Message::user("scaffold");
        hidden.display_kind = Some("hidden".to_owned());
        let mut notice = Message::user("a background job finished");
        notice.display_kind = Some("internal_notification".to_owned());
        let mut failed = Message::assistant("The run failed.", None, Vec::new());
        failed.display_kind = Some("failed_turn".to_owned());
        let mut failed_metadata = Map::new();
        failed_metadata.insert(
            "error".to_owned(),
            Value::String("provider down".to_owned()),
        );
        failed_metadata.insert(
            "error_surface".to_owned(),
            json!({"layer": "provider", "code": "provider_error"}),
        );
        failed.display_metadata = Some(failed_metadata);
        let mut pointer = Message::user("Continuing in a new chat");
        pointer.display_kind = Some(INTERNAL_NOTIFICATION_DISPLAY_KIND.to_owned());
        let mut pointer_metadata = Map::new();
        pointer_metadata.insert(
            "continued_session_id".to_owned(),
            Value::String("earlier-continued".to_owned()),
        );
        pointer.display_metadata = Some(pointer_metadata);
        let mut card = Message::assistant("This chat belongs to a scheduled job", None, Vec::new());
        card.display_kind = Some(FAILED_TURN_DISPLAY_KIND.to_owned());
        let mut card_metadata = Map::new();
        card_metadata.insert(
            "error_surface".to_owned(),
            json!({"layer": "gateway", "code": CRON_SESSION_READ_ONLY_CODE}),
        );
        card.display_metadata = Some(card_metadata);
        store.create_session(job).unwrap();
        for message in [
            plain_user,
            plain_assistant,
            hidden,
            notice,
            failed,
            pointer,
            card,
        ] {
            store.append_message(&job.id, &message).unwrap();
        }
    }

    fn test_runtime(agent: Arc<dyn crate::server::GatewayAgent>) -> Arc<RuntimeState> {
        crate::server::build_runtime_for_test_with_options(
            agent,
            Arc::new(Mutex::new(
                PairingGate::new(b"scheduled-reply-fork-test").unwrap(),
            )),
            crate::server::TestRouterOptions::default(),
        )
        .unwrap()
    }

    fn submitted_capability() -> Vec<String> {
        vec![FOLLOW_CRON_REPLY_FORK_CAPABILITY.to_owned()]
    }

    struct HandoffBlockingAgent {
        ran: Arc<AtomicBool>,
        create_started: Arc<tokio::sync::Notify>,
        release_create: Arc<tokio::sync::Notify>,
    }

    #[async_trait]
    impl crate::server::GatewayAgent for HandoffBlockingAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<crate::server::EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<crate::server::TurnOutput> {
            self.ran.store(true, Ordering::SeqCst);
            Ok(crate::server::TurnOutput {
                content: "continued".to_owned(),
                usage: TokenUsage::default(),
                served_model: None,
            })
        }

        async fn create_session(
            &self,
            _session_id: &SessionId,
            _platform: &str,
        ) -> HermesResult<()> {
            self.create_started.notify_one();
            self.release_create.notified().await;
            Ok(())
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fork_task_for(
        runtime: &Arc<RuntimeState>,
        job: &SessionMetadata,
        outgoing: mpsc::Sender<WsMessage>,
        conn_turn_permits: Arc<tokio::sync::Semaphore>,
        conn_control_permits: Arc<tokio::sync::Semaphore>,
        forked_session_id: SessionId,
        response_id: i64,
        input_id: Option<String>,
        active_turn: ActiveTurn,
    ) -> CronReplyForkTask {
        CronReplyForkTask {
            state: Arc::clone(runtime),
            outgoing,
            conn_turn_permits,
            conn_control_permits,
            conn_id: 7,
            job_session: job.clone(),
            forked_session_id,
            text: "why did it fail?".to_owned(),
            input_id,
            display_kind: None,
            response_id: json!(response_id),
            active_turn,
        }
    }

    async fn collect_frames(receiver: &mut mpsc::Receiver<WsMessage>) -> Vec<Value> {
        let mut frames = Vec::new();
        loop {
            match tokio::time::timeout(Duration::from_secs(5), receiver.recv()).await {
                Ok(Some(WsMessage::Text(text))) => {
                    frames.push(serde_json::from_str::<Value>(text.as_str()).unwrap());
                }
                Ok(Some(_)) => {}
                Ok(None) | Err(_) => break,
            }
        }
        frames
    }

    #[test]
    fn non_following_client_is_refused_with_the_structured_card() {
        let none = BTreeSet::new();
        assert!(!can_follow_cron_reply_fork(&none, None));
        assert_eq!(
            scheduled_reply_decision(&none, Some("desktop"), "approve item 2", None),
            None
        );

        let refusal = refusal_for_locale(None);
        assert_eq!(refusal.text, CRON_SESSION_READ_ONLY_FALLBACK);
        assert_eq!(refusal.surface["layer"], json!("gateway"));
        assert_eq!(refusal.surface["code"], json!(CRON_SESSION_READ_ONLY_CODE));
        assert_eq!(refusal.surface["retryable"], json!(false));
        let data = refusal.data();
        assert_eq!(data["reason"], json!(CRON_SESSION_READ_ONLY_CODE));
        assert_eq!(data["field"], json!("session_source"));
        assert_eq!(data["error_surface"], refusal.surface);

        let mut advertised = BTreeSet::new();
        advertised.insert(FOLLOW_CRON_REPLY_FORK_CAPABILITY.to_owned());
        assert!(!can_follow_cron_reply_fork(&advertised, Some("cli")));
        assert!(!can_follow_cron_reply_fork(&advertised, Some("tui")));
        assert!(can_follow_cron_reply_fork(&advertised, Some("desktop")));
        assert!(can_follow_cron_reply_fork(&advertised, None));
        assert_eq!(reply_payload("approve", Some("process_complete")), None);
        assert_eq!(reply_payload("   ", None), None);
        assert_eq!(
            scheduled_reply_decision(&advertised, Some("desktop"), "approve", None).as_deref(),
            Some("approve")
        );
    }

    #[test]
    fn following_client_forks_and_copies_display_kind() {
        let directory = tempdir().unwrap();
        let job_folder = directory.path().join("job-folder");
        std::fs::create_dir_all(&job_folder).unwrap();
        let job = sample_job(job_folder.to_str().unwrap());
        let store = StateStore::open_in_memory().unwrap();
        seed_job_chat(&store, &job);

        let mut advertised = BTreeSet::new();
        advertised.insert(FOLLOW_CRON_REPLY_FORK_CAPABILITY.to_owned());
        let payload =
            scheduled_reply_decision(&advertised, Some("desktop"), "why did it fail?", None);
        assert_eq!(payload.as_deref(), Some("why did it fail?"));

        let forked_id = SessionId("forked-chat".to_owned());
        let forked = create_forked_session(
            &store,
            &job,
            &forked_id,
            OffsetDateTime::from_unix_timestamp(1_700_000_100).unwrap(),
            Some(directory.path()),
            PROFILE_ROOT_CWD,
        )
        .unwrap();
        assert_eq!(forked.id, forked_id);
        assert_eq!(forked.platform, CONTINUED_CHAT_SOURCE);
        assert_eq!(forked.cwd, job_folder.to_str().unwrap());
        assert_eq!(forked.parent_session_id, None);
        assert_eq!(forked.message_count, 5);

        let copied = store.load_messages(&forked_id).unwrap();
        assert_eq!(
            copied
                .iter()
                .map(|message| message.content.as_str())
                .collect::<Vec<_>>(),
            vec![
                "summarize the inbox",
                "Inbox summary: nothing urgent.",
                "scaffold",
                "a background job finished",
                "The run failed.",
            ]
        );
        assert_eq!(copied[0].role, Role::User);
        assert_eq!(copied[1].role, Role::Assistant);
        assert_eq!(copied[0].display_kind, None);
        assert_eq!(copied[2].display_kind.as_deref(), Some("hidden"));
        assert_eq!(
            copied[3].display_kind.as_deref(),
            Some(INTERNAL_NOTIFICATION_DISPLAY_KIND)
        );
        assert_eq!(
            copied[4].display_kind.as_deref(),
            Some(FAILED_TURN_DISPLAY_KIND)
        );
        assert_eq!(
            copied[4]
                .display_metadata
                .as_ref()
                .unwrap()
                .get("error_surface")
                .and_then(|surface| surface.get("code")),
            Some(&json!("provider_error"))
        );
        assert_eq!(
            copied
                .iter()
                .filter(|message| message.uid.is_none())
                .count(),
            0
        );
        // The earlier continuation pointer and read-only card are about the
        // job chat, never part of the next reply's brief.
        assert_eq!(
            copied
                .iter()
                .filter(|message| message.content == "Continuing in a new chat")
                .count(),
            0
        );
        assert_eq!(
            copied
                .iter()
                .filter(|message| message.content == "This chat belongs to a scheduled job")
                .count(),
            0
        );

        let pointer_text = "Continuing in a new chat";
        note_continued_pointer(&store, &job.id, pointer_text, &forked_id).unwrap();
        let job_rows = store.load_messages(&job.id).unwrap();
        let pointer_row = job_rows.last().unwrap();
        assert_eq!(pointer_row.role, Role::User);
        assert_eq!(
            pointer_row.display_kind.as_deref(),
            Some("internal_notification")
        );
        assert_eq!(
            pointer_row
                .display_metadata
                .as_ref()
                .and_then(|metadata| metadata.get("continued_session_id")),
            Some(&json!("forked-chat"))
        );
        assert!(about_a_reply(pointer_row));
    }

    #[test]
    fn deleted_job_folder_falls_back_to_none_instead_of_another_folder() {
        let directory = tempdir().unwrap();
        let home = directory.path();
        let job_folder = home.join("job-folder");
        let other_folder = home.join("other-folder");
        std::fs::create_dir_all(&job_folder).unwrap();
        std::fs::create_dir_all(&other_folder).unwrap();
        let job_cwd = job_folder.to_str().unwrap().to_owned();
        assert_eq!(fork_cwd(&job_cwd, Some(home)), Some(job_cwd.clone()));

        // A relative job folder resolves against the profile root, never the
        // process folder.
        let relative_folder = home.join("relative-folder");
        std::fs::create_dir_all(&relative_folder).unwrap();
        assert_eq!(
            fork_cwd("relative-folder", Some(home)),
            Some(relative_folder.to_string_lossy().into_owned())
        );
        assert_eq!(fork_cwd("relative-folder", None), None);
        assert_eq!(fork_cwd("missing-folder", Some(home)), None);

        std::fs::remove_dir_all(&job_folder).unwrap();
        assert_eq!(fork_cwd(&job_cwd, Some(home)), None);
        let file_path = other_folder.join("not-a-folder");
        std::fs::write(&file_path, "fixture").unwrap();
        assert_eq!(fork_cwd(file_path.to_str().unwrap(), Some(home)), None);
        assert_eq!(fork_cwd("", Some(home)), None);

        let job = sample_job(&job_cwd);
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_100).unwrap();
        // A named folder that is gone refuses the fork instead of putting the
        // reply in another project folder.
        assert!(
            build_fork_session_metadata(
                &job,
                &SessionId("forked-root".to_owned()),
                now,
                Some(home),
                other_folder.to_str().unwrap(),
            )
            .is_err()
        );
        let store = StateStore::open_in_memory().unwrap();
        store.create_session(&job).unwrap();
        assert!(
            create_forked_session(
                &store,
                &job,
                &SessionId("forked-missing-folder".to_owned()),
                now,
                Some(home),
                other_folder.to_str().unwrap(),
            )
            .is_err()
        );
        assert_eq!(store.list_sessions_snapshot(16, 0).unwrap().len(), 1);

        // A job chat that names no folder uses the profile default folder.
        let blank_job = session_row(
            "cron-blank-folder",
            SCHEDULED_JOB_SESSION_PLATFORM,
            "",
            "Nightly report",
        );
        let forked_default = build_fork_session_metadata(
            &blank_job,
            &SessionId("forked-default".to_owned()),
            now,
            Some(home),
            other_folder.to_str().unwrap(),
        )
        .unwrap();
        assert_eq!(forked_default.cwd, other_folder.to_str().unwrap());
    }

    #[tokio::test]
    async fn client_open_event_fires_before_execution() {
        let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let job = sample_job(std::env::temp_dir().to_str().unwrap());
        let forked_id = SessionId("forked-order".to_owned());
        let copy_metadata = build_fork_session_metadata(
            &job,
            &forked_id,
            OffsetDateTime::from_unix_timestamp(1_700_000_100).unwrap(),
            None,
            PROFILE_ROOT_CWD,
        )
        .unwrap();
        let open_order = Arc::clone(&order);
        let run_order = Arc::clone(&order);
        let expected_open_id = forked_id;
        let outcome = fork_scheduled_reply(
            || false,
            move || -> BoxedResultFuture {
                Box::pin(async move { Ok::<SessionMetadata, HermesError>(copy_metadata) })
            },
            move |forked| -> BoxedUnitFuture {
                Box::pin(async move {
                    assert_eq!(forked.id, expected_open_id);
                    open_order.lock().unwrap().push("open");
                })
            },
            move |_forked| -> BoxedRunFuture {
                Box::pin(async move {
                    run_order.lock().unwrap().push("run");
                    CronReplyForkOutcome::Forked
                })
            },
        )
        .await;
        assert!(matches!(outcome, CronReplyForkOutcome::Forked));
        assert_eq!(&*order.lock().unwrap(), &["open", "run"]);
    }

    #[tokio::test]
    async fn stop_during_transcript_copy_runs_nothing() {
        let directory = tempdir().unwrap();
        let job_folder = directory.path().join("job-folder");
        std::fs::create_dir_all(&job_folder).unwrap();
        let job = sample_job(job_folder.to_str().unwrap());
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        seed_job_chat(&store, &job);
        let assert_store = Arc::clone(&store);

        let stopped = Arc::new(AtomicBool::new(false));
        let copy_stop = Arc::clone(&stopped);
        let opened = Arc::new(AtomicBool::new(false));
        let open_flag = Arc::clone(&opened);
        let ran = Arc::new(AtomicBool::new(false));
        let run_flag = Arc::clone(&ran);
        let fork_id = SessionId("forked-after-copy-stop".to_owned());
        let copy_job = job.clone();
        let copy_forked = fork_id.clone();
        let outcome = fork_scheduled_reply(
            move || stopped.load(Ordering::SeqCst),
            move || -> BoxedResultFuture {
                Box::pin(async move {
                    let created = create_forked_session(
                        &store,
                        &copy_job,
                        &copy_forked,
                        OffsetDateTime::from_unix_timestamp(1_700_000_100).unwrap(),
                        None,
                        PROFILE_ROOT_CWD,
                    )?;
                    // A Stop arrives while the transcript is still copying.
                    copy_stop.store(true, Ordering::SeqCst);
                    Ok::<SessionMetadata, HermesError>(created)
                })
            },
            move |_forked| -> BoxedUnitFuture {
                Box::pin(async move {
                    open_flag.store(true, Ordering::SeqCst);
                })
            },
            move |_forked| -> BoxedRunFuture {
                Box::pin(async move {
                    run_flag.store(true, Ordering::SeqCst);
                    CronReplyForkOutcome::Forked
                })
            },
        )
        .await;
        assert!(matches!(outcome, CronReplyForkOutcome::Stopped));
        assert!(!opened.load(Ordering::SeqCst));
        assert!(!ran.load(Ordering::SeqCst));
        // The continuation chat holds the copied brief only; nothing runs there.
        assert_eq!(assert_store.load_messages(&fork_id).unwrap().len(), 5);
        let job_rows = assert_store.load_messages(&job.id).unwrap();
        assert_eq!(job_rows.len(), 7);
        assert_eq!(
            job_rows
                .iter()
                .filter(|message| message
                    .display_metadata
                    .as_ref()
                    .is_some_and(|metadata| { metadata.contains_key("continued_session_id") }))
                .count(),
            1
        );
    }

    #[tokio::test]
    async fn stop_while_new_chat_opens_runs_nothing() {
        let job = sample_job(std::env::temp_dir().to_str().unwrap());
        let fork_id = SessionId("forked-after-open-stop".to_owned());
        let copy_metadata = build_fork_session_metadata(
            &job,
            &fork_id,
            OffsetDateTime::from_unix_timestamp(1_700_000_100).unwrap(),
            None,
            PROFILE_ROOT_CWD,
        )
        .unwrap();
        let stopped = Arc::new(AtomicBool::new(false));
        let open_stop = Arc::clone(&stopped);
        let opened = Arc::new(AtomicBool::new(false));
        let open_flag = Arc::clone(&opened);
        let ran = Arc::new(AtomicBool::new(false));
        let run_flag = Arc::clone(&ran);
        let outcome = fork_scheduled_reply(
            move || stopped.load(Ordering::SeqCst),
            move || -> BoxedResultFuture {
                Box::pin(async move { Ok::<SessionMetadata, HermesError>(copy_metadata) })
            },
            move |_forked| -> BoxedUnitFuture {
                Box::pin(async move {
                    open_flag.store(true, Ordering::SeqCst);
                    // A Stop arrives while the new chat is opening.
                    open_stop.store(true, Ordering::SeqCst);
                })
            },
            move |_forked| -> BoxedRunFuture {
                Box::pin(async move {
                    run_flag.store(true, Ordering::SeqCst);
                    CronReplyForkOutcome::Forked
                })
            },
        )
        .await;
        assert!(matches!(outcome, CronReplyForkOutcome::Stopped));
        assert!(opened.load(Ordering::SeqCst));
        assert!(!ran.load(Ordering::SeqCst));
    }

    #[test]
    fn prebooked_job_chat_turn_latches_a_stop() {
        let runtime = test_runtime(Arc::new(RecordingAgent {
            ran: Arc::new(AtomicBool::new(false)),
        }));
        let job_id = SessionId("cron-job-chat".to_owned());
        let (_, active) = runtime.controls.begin(job_id.clone()).unwrap();
        assert!(!active.stop_requested());
        assert!(runtime.controls.interrupt_generation(
            &job_id,
            active.generation(),
            crate::settled_outcome_and_cooldown_parity::StopOrigin::UserCancelled,
        ));
        assert!(active.stop_requested());
        release_unstarted_active_turn(active);
        assert!(!runtime.controls.has_active_turn(&job_id));
    }

    #[tokio::test]
    async fn non_following_prompt_submit_on_job_chat_gets_the_read_only_refusal() {
        let runtime = test_runtime(Arc::new(RecordingAgent {
            ran: Arc::new(AtomicBool::new(false)),
        }));
        let job = sample_job(std::env::temp_dir().to_str().unwrap());
        seed_job_chat(&runtime.store, &job);
        let mut connection = crate::server::WsConnectionState::new(&runtime);
        let (outgoing, _incoming): (mpsc::Sender<WsMessage>, mpsc::Receiver<WsMessage>) =
            mpsc::channel(16);
        let turn_permits = Arc::new(tokio::sync::Semaphore::new(4));
        let control_permits = Arc::new(tokio::sync::Semaphore::new(4));
        let mut tasks = JoinSet::new();
        let response = crate::server::handle_ws_request(
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "prompt.submit",
                "params": {"session_id": "cron-job-chat", "text": "approve item 2"}
            }),
            &runtime,
            &outgoing,
            &turn_permits,
            &control_permits,
            &mut tasks,
            &mut connection,
        )
        .await
        .unwrap();
        assert_eq!(response["error"]["code"], json!(-32601));
        assert_eq!(
            response["error"]["data"]["reason"],
            json!(CRON_SESSION_READ_ONLY_CODE)
        );
        assert_eq!(
            response["error"]["data"]["error_surface"]["code"],
            json!(CRON_SESSION_READ_ONLY_CODE)
        );
        assert_eq!(
            response["error"]["data"]["error_surface"]["retryable"],
            json!(false)
        );
        while tasks.join_next().await.is_some() {}
        let sessions = runtime.store.list_sessions_snapshot(16, 0).unwrap();
        assert_eq!(sessions.len(), 1);
        assert_eq!(sessions[0].id, job.id);
        let job_rows = runtime.store.load_messages(&job.id).unwrap();
        assert_eq!(job_rows.len(), 8);
        assert_eq!(
            job_rows.last().unwrap().display_kind.as_deref(),
            Some(FAILED_TURN_DISPLAY_KIND)
        );
    }

    #[test]
    fn plain_prompt_params_are_the_only_rows_that_keep_fork_eligibility() {
        assert!(plain_reply_params(&json!({
            "session_id": "cron-job-chat",
            "text": "approve item 2",
            "input_id": "typed-1",
            "profile": null,
            "goal_resume": null,
            "surface": "desktop",
            "title_preview": "approve",
            "reply_to": {"row_id": 2}
        })));
        for params in [
            json!({"session_id": "cron-job-chat", "text": "x", "goal_resume": "goal-1"}),
            json!({"session_id": "cron-job-chat", "text": "x", "truncate_before_row_id": 2}),
            json!({"session_id": "cron-job-chat", "text": "x", "rebind_survivor_row_ids": true}),
            json!({"session_id": "cron-job-chat", "text": "x", "voice_context": "spoken"}),
            json!({"session_id": "cron-job-chat", "text": "x", "voice_turn": true}),
            json!({"session_id": "cron-job-chat", "text": "x", "queued": true}),
            json!({"session_id": "cron-job-chat", "text": "x", "interrupted": true}),
            json!({"session_id": "cron-job-chat", "text": "x", "unattended": true}),
        ] {
            assert!(!plain_reply_params(&params), "{params}");
        }

        let mut advertised = BTreeSet::new();
        advertised.insert(FOLLOW_CRON_REPLY_FORK_CAPABILITY.to_owned());
        assert_eq!(
            scheduled_reply_decision(
                &advertised,
                Some("desktop"),
                "approve",
                Some("internal_notification")
            ),
            None
        );
    }

    #[tokio::test]
    async fn missing_job_folder_keeps_the_card_and_creates_no_chat() {
        let directory = tempdir().unwrap();
        let job_folder = directory.path().join("job-folder");
        std::fs::create_dir_all(&job_folder).unwrap();
        let runtime = test_runtime(Arc::new(RecordingAgent {
            ran: Arc::new(AtomicBool::new(false)),
        }));
        let job = sample_job(job_folder.to_str().unwrap());
        seed_job_chat(&runtime.store, &job);
        std::fs::remove_dir_all(&job_folder).unwrap();

        let mut connection = crate::server::WsConnectionState::new(&runtime);
        connection.record_client_capabilities(submitted_capability());
        let (outgoing, mut incoming): (mpsc::Sender<WsMessage>, mpsc::Receiver<WsMessage>) =
            mpsc::channel(16);
        let turn_permits = Arc::new(tokio::sync::Semaphore::new(4));
        let control_permits = Arc::new(tokio::sync::Semaphore::new(4));
        let mut tasks = JoinSet::new();
        let immediate = crate::server::handle_ws_request(
            &json!({
                "jsonrpc": "2.0",
                "id": 9,
                "method": "prompt.submit",
                "params": {"session_id": "cron-job-chat", "text": "apply those changes"}
            }),
            &runtime,
            &outgoing,
            &turn_permits,
            &control_permits,
            &mut tasks,
            &mut connection,
        )
        .await;
        assert_eq!(immediate, None);
        while tasks.join_next().await.is_some() {}
        let frame = tokio::time::timeout(Duration::from_secs(5), incoming.recv())
            .await
            .unwrap()
            .unwrap();
        let response: Value = match frame {
            WsMessage::Text(text) => serde_json::from_str(text.as_str()).unwrap(),
            other => panic!("expected a text frame, got {other:?}"),
        };
        assert_eq!(response["error"]["code"], json!(-32601));
        assert_eq!(
            response["error"]["data"]["reason"],
            json!(CRON_SESSION_READ_ONLY_CODE)
        );
        assert_eq!(
            response["error"]["data"]["error_surface"]["code"],
            json!(CRON_SESSION_READ_ONLY_CODE)
        );
        assert_eq!(
            runtime.store.list_sessions_snapshot(16, 0).unwrap().len(),
            1
        );
        let job_rows = runtime.store.load_messages(&job.id).unwrap();
        assert_eq!(job_rows.len(), 8);
        assert_eq!(
            job_rows.last().unwrap().display_kind.as_deref(),
            Some(FAILED_TURN_DISPLAY_KIND)
        );
    }

    fn jsonrpc_frames(frames: &[Value]) -> Vec<&Value> {
        frames
            .iter()
            .filter(|frame| frame.get("method").and_then(Value::as_str) == Some("event"))
            .collect()
    }

    #[tokio::test]
    async fn following_prompt_submit_forks_and_announces_before_the_turn() {
        let directory = tempdir().unwrap();
        let job_folder = directory.path().join("job-folder");
        std::fs::create_dir_all(&job_folder).unwrap();
        let ran = Arc::new(AtomicBool::new(false));
        let runtime = test_runtime(Arc::new(RecordingAgent {
            ran: Arc::clone(&ran),
        }));
        let job = sample_job(job_folder.to_str().unwrap());
        seed_job_chat(&runtime.store, &job);
        let mut connection = crate::server::WsConnectionState::new(&runtime);
        connection.record_client_capabilities(submitted_capability());
        let (outgoing, mut incoming): (mpsc::Sender<WsMessage>, mpsc::Receiver<WsMessage>) =
            mpsc::channel(32);
        let turn_permits = Arc::new(tokio::sync::Semaphore::new(4));
        let control_permits = Arc::new(tokio::sync::Semaphore::new(4));
        let mut tasks = JoinSet::new();
        let response = crate::server::handle_ws_request(
            &json!({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "prompt.submit",
                "params": {
                    "session_id": "cron-job-chat",
                    "text": "why did it fail?"
                }
            }),
            &runtime,
            &outgoing,
            &turn_permits,
            &control_permits,
            &mut tasks,
            &mut connection,
        )
        .await;
        assert_eq!(response, None);
        while tasks.join_next().await.is_some() {}

        let mut frames = Vec::new();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while tokio::time::Instant::now() < deadline && frames.len() < 12 {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            let Ok(next) =
                tokio::time::timeout(remaining.min(Duration::from_millis(250)), incoming.recv())
                    .await
            else {
                continue;
            };
            let Some(WsMessage::Text(text)) = next else {
                break;
            };
            frames.push(serde_json::from_str::<Value>(text.as_str()).unwrap());
            let saw_announcement = frames
                .iter()
                .any(|frame| frame["params"]["type"] == json!(CONTINUED_ELSEWHERE_EVENT));
            let saw_fork_start = frames.iter().any(|frame| {
                frame["params"]["type"] == json!("message.start")
                    && frame["params"]["session_id"] != json!("cron-job-chat")
            });
            let saw_job_complete = frames.iter().any(|frame| {
                frame["params"]["type"] == json!("message.complete")
                    && frame["params"]["session_id"] == json!("cron-job-chat")
            });
            if ran.load(Ordering::SeqCst) && saw_announcement && saw_fork_start && saw_job_complete
            {
                break;
            }
        }

        let events = jsonrpc_frames(&frames);
        let announcement_index = events
            .iter()
            .position(|frame| frame["params"]["type"] == json!(CONTINUED_ELSEWHERE_EVENT))
            .expect("continuation announcement");
        let announcement = events[announcement_index];
        assert_eq!(announcement["params"]["session_id"], json!("cron-job-chat"));
        let forked_id = announcement["params"]["payload"]["continued_session_id"]
            .as_str()
            .expect("continued session id")
            .to_owned();
        assert_eq!(
            announcement["params"]["payload"]["session_id"],
            json!(forked_id)
        );
        assert_eq!(
            announcement["params"]["payload"]["from_session_id"],
            json!("cron-job-chat")
        );
        assert_eq!(
            announcement["params"]["payload"]["text"],
            json!(continued_message(None))
        );
        let turn_start_index = events
            .iter()
            .position(|frame| {
                frame["params"]["type"] == json!("message.start")
                    && frame["params"]["session_id"] == json!(forked_id)
            })
            .expect("forked turn start");
        assert!(announcement_index < turn_start_index);
        assert!(ran.load(Ordering::SeqCst));

        let forked_rows = runtime
            .store
            .load_messages(&SessionId(forked_id.clone()))
            .unwrap();
        assert_eq!(forked_rows.len(), 5);
        let forked_session = runtime
            .store
            .get_session(&SessionId(forked_id.clone()))
            .unwrap()
            .unwrap();
        assert_eq!(forked_session.platform, CONTINUED_CHAT_SOURCE);
        assert_eq!(forked_session.cwd, job_folder.to_str().unwrap());
        let job_rows = runtime.store.load_messages(&job.id).unwrap();
        let pointer = job_rows.last().unwrap();
        assert_eq!(pointer.role, Role::User);
        assert_eq!(
            pointer.display_kind.as_deref(),
            Some("internal_notification")
        );
        assert_eq!(
            pointer
                .display_metadata
                .as_ref()
                .and_then(|metadata| metadata.get("continued_session_id")),
            Some(&json!(forked_id))
        );
        let job_complete = events
            .iter()
            .find(|frame| {
                frame["params"]["type"] == json!("message.complete")
                    && frame["params"]["session_id"] == json!("cron-job-chat")
                    && frame["params"]["payload"]["continued_session_id"] == json!(forked_id)
            })
            .expect("job chat completion carrying the continuation id");
        assert_eq!(
            job_complete["params"]["payload"]["status"],
            json!("complete")
        );
    }

    #[tokio::test]
    async fn stop_latched_at_handoff_prevents_fork_turn_and_settles_interrupted() {
        let directory = tempdir().unwrap();
        let job_folder = directory.path().join("job-folder");
        std::fs::create_dir_all(&job_folder).unwrap();
        let ran = Arc::new(AtomicBool::new(false));
        let create_started = Arc::new(tokio::sync::Notify::new());
        let release_create = Arc::new(tokio::sync::Notify::new());
        let runtime = test_runtime(Arc::new(HandoffBlockingAgent {
            ran: Arc::clone(&ran),
            create_started: Arc::clone(&create_started),
            release_create: Arc::clone(&release_create),
        }));
        let job = sample_job(job_folder.to_str().unwrap());
        seed_job_chat(&runtime.store, &job);
        let (_, active_turn) = runtime.controls.begin(job.id.clone()).unwrap();
        let job_claim = active_turn.turn_claim();
        let job_generation = active_turn.generation();
        let forked_session_id = SessionId("forked-handoff-stop".to_owned());
        let (outgoing, mut incoming) = mpsc::channel(32);
        let mut tasks = JoinSet::new();
        spawn_scheduled_reply_fork(
            &mut tasks,
            fork_task_for(
                &runtime,
                &job,
                outgoing.clone(),
                Arc::new(tokio::sync::Semaphore::new(4)),
                Arc::new(tokio::sync::Semaphore::new(4)),
                forked_session_id.clone(),
                17,
                None,
                active_turn,
            ),
        );
        drop(outgoing);
        tokio::time::timeout(Duration::from_secs(5), create_started.notified())
            .await
            .expect("fork turn start reached session creation");
        assert!(runtime.controls.has_active_turn(&job.id));
        assert!(runtime.controls.interrupt_generation(
            &job.id,
            job_generation,
            StopOrigin::UserCancelled,
        ));
        release_create.notify_one();
        while tasks.join_next().await.is_some() {}

        assert!(!ran.load(Ordering::SeqCst));
        assert_eq!(job_claim.settled(), Some(TurnClaimOutcome::Interrupted));
        assert!(!runtime.controls.has_active_turn(&job.id));
        assert!(!runtime.controls.has_active_turn(&forked_session_id));
        let job_rows = runtime.store.load_messages(&job.id).unwrap();
        assert_eq!(job_rows.len(), 7);
        let frames = collect_frames(&mut incoming).await;
        assert!(!frames.iter().any(|frame| {
            frame["params"]["type"] == json!("message.start")
                && frame["params"]["session_id"] == json!(forked_session_id)
        }));
        let completion = frames
            .iter()
            .find(|frame| {
                frame["params"]["type"] == json!("message.complete")
                    && frame["params"]["session_id"] == json!(job.id)
            })
            .expect("job chat completion");
        assert_eq!(
            completion["params"]["payload"]["status"],
            json!("interrupted")
        );
        assert!(
            completion["params"]["payload"]["continued_session_id"].is_null(),
            "stopped handoff must not carry a continuation pointer"
        );
        assert!(
            !frames
                .iter()
                .any(|frame| { frame["params"]["payload"]["status"] == json!("complete") })
        );
    }

    #[tokio::test]
    async fn pre_cancelled_fork_launch_settles_job_turn_interrupted_without_continuation() {
        let directory = tempdir().unwrap();
        let job_folder = directory.path().join("job-folder");
        std::fs::create_dir_all(&job_folder).unwrap();
        let ran = Arc::new(AtomicBool::new(false));
        let runtime = test_runtime(Arc::new(RecordingAgent {
            ran: Arc::clone(&ran),
        }));
        let job = sample_job(job_folder.to_str().unwrap());
        seed_job_chat(&runtime.store, &job);
        let input_id = "pre-cancelled-input";
        let tombstone = runtime
            .controls
            .cancel_input_or_tombstone(&job.id, 7, input_id)
            .unwrap();
        assert!(matches!(
            tombstone,
            crate::server::InputCancelOutcome::PreAdmission
        ));
        let (_, active_turn) = runtime.controls.begin(job.id.clone()).unwrap();
        let job_claim = active_turn.turn_claim();
        let forked_session_id = SessionId("forked-pre-cancelled".to_owned());
        let (outgoing, mut incoming) = mpsc::channel(32);
        let mut tasks = JoinSet::new();
        spawn_scheduled_reply_fork(
            &mut tasks,
            fork_task_for(
                &runtime,
                &job,
                outgoing.clone(),
                Arc::new(tokio::sync::Semaphore::new(4)),
                Arc::new(tokio::sync::Semaphore::new(4)),
                forked_session_id.clone(),
                21,
                Some(input_id.to_owned()),
                active_turn,
            ),
        );
        drop(outgoing);
        while tasks.join_next().await.is_some() {}

        assert!(!ran.load(Ordering::SeqCst));
        assert_eq!(job_claim.settled(), Some(TurnClaimOutcome::Interrupted));
        assert!(!runtime.controls.has_active_turn(&job.id));
        assert!(!runtime.controls.has_active_turn(&forked_session_id));
        let job_rows = runtime.store.load_messages(&job.id).unwrap();
        assert_eq!(job_rows.len(), 7);
        let frames = collect_frames(&mut incoming).await;
        let receipt = frames
            .iter()
            .find(|frame| frame["id"] == json!(21))
            .expect("pre-cancelled response");
        assert_eq!(receipt["result"]["status"], json!("terminal"));
        assert_eq!(receipt["result"]["outcome"], json!("cancelled"));
        assert_eq!(receipt["result"]["pre_admission"], json!(true));
        let completion = frames
            .iter()
            .find(|frame| {
                frame["params"]["type"] == json!("message.complete")
                    && frame["params"]["session_id"] == json!(job.id)
            })
            .expect("job chat completion");
        assert_eq!(
            completion["params"]["payload"]["status"],
            json!("interrupted")
        );
        assert!(
            completion["params"]["payload"]["continued_session_id"].is_null(),
            "pre-cancelled launch must not carry a continuation pointer"
        );
        assert!(
            !frames
                .iter()
                .any(|frame| { frame["params"]["payload"]["status"] == json!("complete") })
        );
    }

    #[tokio::test]
    async fn failed_fork_launch_forwards_error_without_continuation() {
        let directory = tempdir().unwrap();
        let job_folder = directory.path().join("job-folder");
        std::fs::create_dir_all(&job_folder).unwrap();
        let ran = Arc::new(AtomicBool::new(false));
        let runtime = test_runtime(Arc::new(RecordingAgent {
            ran: Arc::clone(&ran),
        }));
        let job = sample_job(job_folder.to_str().unwrap());
        seed_job_chat(&runtime.store, &job);
        let (_, active_turn) = runtime.controls.begin(job.id.clone()).unwrap();
        let job_claim = active_turn.turn_claim();
        let forked_session_id = SessionId("forked-failed".to_owned());
        let (outgoing, mut incoming) = mpsc::channel(32);
        let mut tasks = JoinSet::new();
        spawn_scheduled_reply_fork(
            &mut tasks,
            fork_task_for(
                &runtime,
                &job,
                outgoing.clone(),
                Arc::new(tokio::sync::Semaphore::new(0)),
                Arc::new(tokio::sync::Semaphore::new(4)),
                forked_session_id.clone(),
                23,
                None,
                active_turn,
            ),
        );
        drop(outgoing);
        while tasks.join_next().await.is_some() {}

        assert!(!ran.load(Ordering::SeqCst));
        assert_eq!(job_claim.settled(), Some(TurnClaimOutcome::Unstarted));
        assert!(!runtime.controls.has_active_turn(&job.id));
        assert!(!runtime.controls.has_active_turn(&forked_session_id));
        let job_rows = runtime.store.load_messages(&job.id).unwrap();
        assert_eq!(job_rows.len(), 7);
        let frames = collect_frames(&mut incoming).await;
        let failure = frames
            .iter()
            .find(|frame| frame["id"] == json!(23))
            .expect("failed launch response");
        assert_eq!(failure["error"]["code"], json!(-32029));
        assert_eq!(
            failure["error"]["message"],
            json!("Too many concurrent turns on this connection")
        );
        assert!(!frames.iter().any(|frame| {
            frame["params"]["type"] == json!("message.complete")
                && frame["params"]["session_id"] == json!(job.id)
        }));
    }

    #[tokio::test]
    async fn spawn_ws_prompt_submit_turn_reports_typed_launch_outcomes() {
        let runtime = test_runtime(Arc::new(RecordingAgent {
            ran: Arc::new(AtomicBool::new(false)),
        }));
        let (outgoing, _incoming) = mpsc::channel(8);
        let mut tasks = JoinSet::new();

        let failed = spawn_ws_prompt_submit_turn(
            &runtime,
            &outgoing,
            &Arc::new(tokio::sync::Semaphore::new(0)),
            &Arc::new(tokio::sync::Semaphore::new(4)),
            &mut tasks,
            SessionId("forked-failed-direct".to_owned()),
            "hello".to_owned(),
            json!(31),
            7,
            None,
            None,
        )
        .await;
        match failed {
            ForkTurnLaunchOutcome::Failed(response) => {
                assert_eq!(response["error"]["code"], json!(-32029));
            }
            other => panic!("expected a failed launch, got {other:?}"),
        }
        assert!(tasks.is_empty());

        let tombstone = runtime
            .controls
            .cancel_input_or_tombstone(&SessionId("job".to_owned()), 7, "pending")
            .unwrap();
        assert!(matches!(
            tombstone,
            crate::server::InputCancelOutcome::PreAdmission
        ));
        let pre_cancelled = spawn_ws_prompt_submit_turn(
            &runtime,
            &outgoing,
            &Arc::new(tokio::sync::Semaphore::new(4)),
            &Arc::new(tokio::sync::Semaphore::new(4)),
            &mut tasks,
            SessionId("forked-pre-cancelled-direct".to_owned()),
            "hello".to_owned(),
            json!(32),
            7,
            Some("pending".to_owned()),
            None,
        )
        .await;
        match pre_cancelled {
            ForkTurnLaunchOutcome::PreCancelled(response) => {
                assert_eq!(response["result"]["outcome"], json!("cancelled"));
                assert_eq!(response["result"]["pre_admission"], json!(true));
            }
            other => panic!("expected a pre-cancelled launch, got {other:?}"),
        }
        assert!(tasks.is_empty());
    }

    #[test]
    fn admitted_handoff_carries_a_late_stop_and_marks_source_interrupted() {
        let runtime = test_runtime(Arc::new(RecordingAgent {
            ran: Arc::new(AtomicBool::new(false)),
        }));
        let job_id = SessionId("cron-job-admitted-stop".to_owned());
        let forked_id = SessionId("forked-admitted-stop".to_owned());
        let (_, job_turn) = runtime.controls.begin(job_id.clone()).unwrap();
        let job_generation = job_turn.generation();
        let job_claim = job_turn.turn_claim();
        let source_slot = StdMutex::new(Some(job_turn));
        let (_, forked_turn) = runtime.controls.begin(forked_id.clone()).unwrap();
        let forked_generation = forked_turn.generation();

        assert!(runtime.controls.interrupt_generation(
            &job_id,
            job_generation,
            StopOrigin::UserCancelled
        ));
        let carried = finish_admitted_handoff(
            runtime.controls.as_ref(),
            &source_slot,
            &forked_id,
            Some(forked_generation),
        );
        assert!(carried);
        assert_eq!(job_claim.settled(), Some(TurnClaimOutcome::Interrupted));
        assert!(forked_turn.stop_requested());
        assert!(source_slot.lock().unwrap().is_none());

        let _ = forked_turn.release_unstarted();
        let _ = forked_turn.settle_claim(TurnClaimOutcome::Interrupted);
    }

    #[test]
    fn admitted_handoff_without_a_stop_settles_source_unstarted() {
        let runtime = test_runtime(Arc::new(RecordingAgent {
            ran: Arc::new(AtomicBool::new(false)),
        }));
        let job_id = SessionId("cron-job-admitted-clean".to_owned());
        let forked_id = SessionId("forked-admitted-clean".to_owned());
        let (_, job_turn) = runtime.controls.begin(job_id.clone()).unwrap();
        let job_claim = job_turn.turn_claim();
        let source_slot = StdMutex::new(Some(job_turn));
        let (_, forked_turn) = runtime.controls.begin(forked_id.clone()).unwrap();
        let forked_generation = forked_turn.generation();

        let carried = finish_admitted_handoff(
            runtime.controls.as_ref(),
            &source_slot,
            &forked_id,
            Some(forked_generation),
        );
        assert!(!carried);
        assert_eq!(job_claim.settled(), Some(TurnClaimOutcome::Unstarted));
        assert!(!forked_turn.stop_requested());
        assert!(source_slot.lock().unwrap().is_none());

        let _ = forked_turn.release_unstarted();
        let _ = forked_turn.settle_claim(TurnClaimOutcome::Unstarted);
    }

    #[test]
    fn admitted_handoff_keeps_pointer_when_stop_cannot_be_carried() {
        let runtime = test_runtime(Arc::new(RecordingAgent {
            ran: Arc::new(AtomicBool::new(false)),
        }));
        let job_id = SessionId("cron-job-uncarried-stop".to_owned());
        let forked_id = SessionId("forked-uncarried-stop".to_owned());
        let (_, job_turn) = runtime.controls.begin(job_id.clone()).unwrap();
        let job_generation = job_turn.generation();
        let job_claim = job_turn.turn_claim();
        let source_slot = StdMutex::new(Some(job_turn));
        assert!(runtime.controls.interrupt_generation(
            &job_id,
            job_generation,
            StopOrigin::UserCancelled
        ));

        // The forked generation is gone or unknown: the Stop cannot be carried,
        // so the caller keeps the continuation pointer instead of reporting a
        // stopped fork.
        let carried = finish_admitted_handoff(
            runtime.controls.as_ref(),
            &source_slot,
            &forked_id,
            Some(u64::MAX),
        );
        assert!(!carried);
        assert_eq!(job_claim.settled(), Some(TurnClaimOutcome::Interrupted));
        assert!(source_slot.lock().unwrap().is_none());
    }

    #[tokio::test]
    async fn closed_window_before_the_reply_opens_hands_the_viewer_back() {
        let runtime = test_runtime(Arc::new(RecordingAgent {
            ran: Arc::new(AtomicBool::new(false)),
        }));
        let job = sample_job(std::env::temp_dir().to_str().unwrap());
        let forked_id = SessionId("forked-closed-window".to_owned());
        let forked = build_fork_session_metadata(
            &job,
            &forked_id,
            OffsetDateTime::from_unix_timestamp(1_700_000_100).unwrap(),
            None,
            PROFILE_ROOT_CWD,
        )
        .unwrap();
        let mut owner = WsConnectionState::new(&runtime);
        assert!(owner.claim(&forked_id).unwrap());
        let conn_id = owner.conn_id;
        let (outgoing, incoming) = mpsc::channel(8);
        drop(incoming);
        let mut shutdown = runtime.shutdown.clone();

        let live = open_fork_viewer(
            &runtime,
            &outgoing,
            &job.id,
            &forked,
            "continuing in a new chat",
            &mut shutdown,
            conn_id,
        )
        .await;

        assert!(!live);
        assert_eq!(runtime.notifications.session(forked_id.as_str()), None);
        assert!(!ws_session_owned_by_connection(&runtime, conn_id, forked_id.as_str()).unwrap());
    }

    #[tokio::test]
    async fn open_window_keeps_the_viewer_until_handed_back() {
        let runtime = test_runtime(Arc::new(RecordingAgent {
            ran: Arc::new(AtomicBool::new(false)),
        }));
        let job = sample_job(std::env::temp_dir().to_str().unwrap());
        let forked_id = SessionId("forked-open-window".to_owned());
        let forked = build_fork_session_metadata(
            &job,
            &forked_id,
            OffsetDateTime::from_unix_timestamp(1_700_000_100).unwrap(),
            None,
            PROFILE_ROOT_CWD,
        )
        .unwrap();
        let mut owner = WsConnectionState::new(&runtime);
        assert!(owner.claim(&forked_id).unwrap());
        let conn_id = owner.conn_id;
        let (outgoing, _incoming) = mpsc::channel(8);
        let mut shutdown = runtime.shutdown.clone();

        let live = open_fork_viewer(
            &runtime,
            &outgoing,
            &job.id,
            &forked,
            "continuing in a new chat",
            &mut shutdown,
            conn_id,
        )
        .await;

        assert!(live);
        assert!(runtime.notifications.session(forked_id.as_str()).is_some());
        assert!(ws_session_owned_by_connection(&runtime, conn_id, forked_id.as_str()).unwrap());
        hand_back_viewer(&runtime, &forked_id, conn_id);
        assert_eq!(runtime.notifications.session(forked_id.as_str()), None);
        assert!(!ws_session_owned_by_connection(&runtime, conn_id, forked_id.as_str()).unwrap());
    }
}
