//! Agent Client Protocol (ACP) transport.
//!
//! ACP uses one JSON-RPC 2.0 object per line. Prompt execution happens in a
//! separate task, which keeps the reader available for `session/cancel` while a
//! model turn is running. No process-global stdin, stdout, or sockets are used,
//! so the transport can be exercised with `tokio::io::duplex`.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hermes_agent::AIAgent;
use hermes_core::{AgentEvent, HermesError, HermesResult, SecretScope, SessionId};
use hermes_security::Redactor;
use hermes_storage::StateStore;
use serde_json::{Value, json};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufWriter};
use tokio::sync::{Semaphore, mpsc, oneshot};
use tokio::task::JoinSet;

use crate::server::{
    GatewayAgent, TurnControls, cancel_session, redact_json_value, run_controlled_turn_prebooked,
};
use crate::stream::ReplySegmentTracker;

/// Maximum bytes buffered for a single newline-delimited ACP JSON-RPC frame (1 MiB).
const MAX_ACP_LINE_BYTES: usize = 1024 * 1024;
/// Maximum concatenated UTF-8 bytes accepted for one `session/prompt` request (256 KiB).
const MAX_ACP_PROMPT_BYTES: usize = 256 * 1024;
/// Maximum number of sessions that may ever be created on a single ACP connection.
const MAX_ACP_SESSIONS: usize = 128;
/// Maximum concurrently pending blocking control workers per ACP connection.
const MAX_ACP_CONTROL_WORKERS: usize = 32;
/// Maximum bytes held back while redacting a streaming text or reasoning delta.
const MAX_ACP_DELTA_OVERLAP_BYTES: usize = 4096;
/// Minimum lookback while waiting for a split secret to complete.
const MIN_ACP_DELTA_OVERLAP_BYTES: usize = 64;
/// Hard cap on a single delta stream's pending redaction buffer.
const MAX_ACP_DELTA_BUFFER_BYTES: usize = 64 * 1024;
/// Longest built-in trigger suffix that can still grow into a full pattern.
const MAX_ACP_SECRET_TRIGGER_BYTES: usize = 32;
/// Maximum UTF-8 bytes accepted for an ACP model identifier.
const MAX_ACP_MODEL_ID_BYTES: usize = 128;
/// ACP mode identifier for normal read/write agent operation.
const ACP_MODE_STANDARD: &str = "standard";
/// ACP mode identifier for read-only planning.
const ACP_MODE_PLAN: &str = "plan";
/// Bounded capacity of the outgoing ACP JSON-RPC writer channel.
const ACP_OUTGOING_CHANNEL_CAPACITY: usize = 256;
/// Maximum time an ACP prompt task or writer waits on a stalled output stream.
const ACP_SEND_TIMEOUT: Duration = Duration::from_secs(5);
/// Maximum time waited for active-session cancellation tasks on EOF/error teardown.
const ACP_EOF_CANCEL_TIMEOUT: Duration = Duration::from_secs(2);
/// Maximum time a control-loop request waits on a backend control operation.
const ACP_CONTROL_OP_TIMEOUT: Duration = Duration::from_secs(5);
/// Maximum time spent on best-effort cleanup after a failed session creation.
const ACP_SESSION_CLEANUP_TIMEOUT: Duration = Duration::from_secs(1);
/// Maximum time orphan cleanup waits for a saturated control slot.
const ACP_SESSION_CLEANUP_SLOT_WAIT: Duration = Duration::from_millis(250);

/// Serve Agent Client Protocol JSON-RPC over arbitrary asynchronous I/O.
///
/// Supported methods are `initialize`, `session/new`, `session/list`,
/// `session/get_model`, `session/set_model`, `session/get_mode`, `session/set_mode`,
/// `session/prompt`, `session/cancel`, and `session/close`. Assistant text is emitted as
/// `session/update` notifications carrying `agent_message_chunk` updates. Invalid JSON receives
/// a JSON-RPC parse-error response, and EOF closes the transport cleanly.
///
/// Every prompt turn holds behind the session's in-flight compression lease in
/// `store`, which must be the state store `agent` persists its sessions to.
///
/// # Errors
///
/// Returns an error when the underlying reader or writer fails.
pub async fn serve_acp_io<R: AsyncBufRead + Unpin, W: AsyncWrite + Unpin>(
    reader: R,
    writer: W,
    agent: Arc<AIAgent>,
    store: Arc<StateStore>,
) -> HermesResult<()> {
    serve_acp_io_with_secrets(reader, writer, agent, store, None).await
}

/// Serve Agent Client Protocol JSON-RPC over arbitrary asynchronous I/O with an
/// explicit [`SecretScope`] used to scrub configured secrets from error frames.
///
/// Every prompt turn holds behind the session's in-flight compression lease in
/// `store`, which must be the state store `agent` persists its sessions to.
///
/// # Errors
///
/// Returns an error when the underlying reader or writer fails.
pub async fn serve_acp_io_with_secrets<R: AsyncBufRead + Unpin, W: AsyncWrite + Unpin>(
    reader: R,
    writer: W,
    agent: Arc<AIAgent>,
    store: Arc<StateStore>,
    secrets: Option<Arc<SecretScope>>,
) -> HermesResult<()> {
    serve_acp_io_inner(reader, writer, agent, acp_turn_controls(store), secrets).await
}

/// The turn registry a production ACP connection admits prompt turns through:
/// fresh turns hold behind the session's in-flight compression lease in `store`.
fn acp_turn_controls(store: Arc<StateStore>) -> Arc<TurnControls> {
    Arc::new(TurnControls::with_store_compression_hold(store))
}

/// Internal transport entry point which allows a deterministic test agent.
#[cfg(test)]
pub(crate) async fn serve_acp_io_with_agent<R: AsyncBufRead + Unpin, W: AsyncWrite + Unpin>(
    reader: R,
    writer: W,
    agent: Arc<dyn GatewayAgent>,
) -> HermesResult<()> {
    serve_acp_io_inner(
        reader,
        writer,
        agent,
        Arc::new(TurnControls::default()),
        None,
    )
    .await
}

async fn serve_acp_io_inner<R: AsyncBufRead + Unpin, W: AsyncWrite + Unpin>(
    mut reader: R,
    writer: W,
    agent: Arc<dyn GatewayAgent>,
    controls: Arc<TurnControls>,
    secrets: Option<Arc<SecretScope>>,
) -> HermesResult<()> {
    let mut line_buf = Vec::new();
    let mut writer = BufWriter::new(writer);
    let (outgoing_tx, mut outgoing_rx) = mpsc::channel::<Value>(ACP_OUTGOING_CHANNEL_CAPACITY);
    let sessions = Arc::new(Mutex::new(HashSet::<SessionId>::new()));
    let pending_sessions: PendingSessions = Arc::new(Mutex::new(HashSet::new()));
    let active_sessions: ActiveSessions = Arc::new(Mutex::new(HashMap::new()));
    let control_slots: ControlSlots = Arc::new(Semaphore::new(MAX_ACP_CONTROL_WORKERS));
    let cancel_slots: CancelSlots = Arc::new(Semaphore::new(MAX_ACP_CONTROL_WORKERS));
    let mut tasks = JoinSet::new();
    let mut initialized = false;
    let mut created_sessions_total = 0usize;
    let mut loop_error: Option<HermesError> = None;

    loop {
        tokio::select! {
            line = read_bounded_line(&mut reader, &mut line_buf, MAX_ACP_LINE_BYTES) => {
                let line = match line {
                    Ok(BoundedLine::Line(line)) => line,
                    Ok(BoundedLine::TooLong) => {
                        let response = rpc_error(
                            Value::Null,
                            -32600,
                            "Invalid Request",
                            Some(json!(format!(
                                "ACP frame exceeds maximum size of {MAX_ACP_LINE_BYTES} bytes"
                            ))),
                            secrets.as_deref(),
                        );
                        let _ = write_json_line_bounded(
                            &mut writer,
                            &response,
                            ACP_SEND_TIMEOUT,
                        )
                        .await;
                        break;
                    }
                    Ok(BoundedLine::Eof) => break,
                    Err(error) => {
                        loop_error = Some(error);
                        break;
                    }
                };
                if line.trim().is_empty() {
                    continue;
                }
                let response = match serde_json::from_str::<Value>(&line) {
                    Ok(value) => handle_request(
                        &value,
                        &agent,
                        &sessions,
                        &pending_sessions,
                        &mut created_sessions_total,
                        &active_sessions,
                        &controls,
                        &control_slots,
                        &cancel_slots,
                        &outgoing_tx,
                        secrets.as_ref(),
                        &mut tasks,
                        &mut initialized,
                    )
                    .await,
                    Err(error) => Some(rpc_error(
                        Value::Null,
                        -32700,
                        "Parse error",
                        Some(json!(error.to_string())),
                        secrets.as_deref(),
                    )),
                };
                if let Some(response) = response
                    && let Err(error) =
                        write_json_line_bounded(&mut writer, &response, ACP_SEND_TIMEOUT).await
                {
                    loop_error = Some(error);
                    break;
                }
            }
            outgoing = outgoing_rx.recv() => {
                if let Some(outgoing) = outgoing
                    && let Err(error) =
                        write_json_line_bounded(&mut writer, &outgoing, ACP_SEND_TIMEOUT).await
                {
                    loop_error = Some(error);
                    break;
                }
            }
            completed = tasks.join_next(), if !tasks.is_empty() => {
                if let Some(Err(error)) = completed
                    && !error.is_cancelled()
                {
                    let error =
                        Redactor::redact_text(&error.to_string(), secrets.as_deref());
                    tracing::warn!(%error, "ACP prompt task failed");
                }
            }
        }
    }

    // Snapshot active sessions before dropping `outgoing_rx` so a prompt task
    // waking on `SendError` cannot drop its guard and hide an in-flight turn.
    let pending = drain_active_sessions(&active_sessions);
    drop(outgoing_rx);
    cancel_active_sessions_on_shutdown(
        &agent,
        &controls,
        &cancel_slots,
        pending,
        secrets.as_deref(),
    )
    .await;
    tasks.abort_all();
    while tasks.join_next().await.is_some() {}
    if let Some(error) = loop_error {
        let _ = tokio::time::timeout(ACP_SEND_TIMEOUT, writer.shutdown()).await;
        return Err(error);
    }
    match tokio::time::timeout(ACP_SEND_TIMEOUT, writer.shutdown()).await {
        Ok(result) => result?,
        Err(_) => {
            return Err(HermesError::Io(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "ACP writer shutdown timed out",
            )));
        }
    }
    Ok(())
}

enum BoundedLine {
    Line(String),
    TooLong,
    Eof,
}

/// Read one `\n`-terminated UTF-8 line without buffering more than `max_bytes`.
///
/// Callers must pass a persistent `buf` across `tokio::select!` polls so a
/// cancelled poll retains any bytes already consumed from `reader`.
async fn read_bounded_line<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max_bytes: usize,
) -> HermesResult<BoundedLine> {
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            if buf.is_empty() {
                return Ok(BoundedLine::Eof);
            }
            return decode_line_buffer(buf).map(BoundedLine::Line);
        }
        if let Some(newline_idx) = available.iter().position(|&byte| byte == b'\n') {
            if buf.len().saturating_add(newline_idx) > max_bytes {
                reader.consume(newline_idx + 1);
                buf.clear();
                return Ok(BoundedLine::TooLong);
            }
            buf.extend_from_slice(&available[..newline_idx]);
            reader.consume(newline_idx + 1);
            return decode_line_buffer(buf).map(BoundedLine::Line);
        }
        let chunk_len = available.len();
        if buf.len().saturating_add(chunk_len) > max_bytes {
            reader.consume(chunk_len);
            buf.clear();
            return Ok(BoundedLine::TooLong);
        }
        buf.extend_from_slice(available);
        reader.consume(chunk_len);
    }
}

fn decode_line_buffer(buf: &mut Vec<u8>) -> HermesResult<String> {
    if buf.last() == Some(&b'\r') {
        buf.pop();
    }
    let raw = std::mem::take(buf);
    String::from_utf8(raw).map_err(|_| {
        HermesError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "ACP input stream is not valid UTF-8",
        ))
    })
}

type ActiveSessions = Arc<Mutex<HashMap<SessionId, usize>>>;
type PendingSessions = Arc<Mutex<HashSet<SessionId>>>;
type ControlSlots = Arc<Semaphore>;
type CancelSlots = Arc<Semaphore>;

#[derive(Debug)]
enum AcpControlError {
    Busy,
    TimedOut,
    Backend(HermesError),
    /// The session creation task panicked or was cancelled. The detached
    /// supervisor joins the failed task and removes any uncommitted durable
    /// state before this variant reaches the caller.
    TaskFailed(HermesError),
    /// The detached creation supervisor itself ended without delivering a
    /// verdict, so uncommitted state may remain and the caller must clean
    /// it up.
    SupervisorFailed(HermesError),
}

const fn control_busy_error() -> AcpError {
    (-32029, "Too many pending ACP control operations")
}

fn acp_control_error_text(error: &AcpControlError, secrets: Option<&SecretScope>) -> String {
    match error {
        AcpControlError::Busy => "too many pending ACP control operations".to_owned(),
        AcpControlError::TimedOut => "ACP control operation timed out".to_owned(),
        AcpControlError::Backend(error)
        | AcpControlError::TaskFailed(error)
        | AcpControlError::SupervisorFailed(error) => {
            Redactor::redact_text(&error.to_string(), secrets)
        }
    }
}

struct ActiveSessionGuard {
    active_sessions: ActiveSessions,
    session_id: SessionId,
}

impl ActiveSessionGuard {
    fn acquire(active_sessions: &ActiveSessions, session_id: SessionId) -> Self {
        let mut active = active_sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let count = active.entry(session_id.clone()).or_insert(0);
        *count = count.saturating_add(1);
        Self {
            active_sessions: Arc::clone(active_sessions),
            session_id,
        }
    }
}

impl Drop for ActiveSessionGuard {
    fn drop(&mut self) {
        let mut active = self
            .active_sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Entry::Occupied(mut entry) = active.entry(self.session_id.clone()) {
            let count = entry.get_mut();
            *count = count.saturating_sub(1);
            if *count == 0 {
                entry.remove();
            }
        }
    }
}

struct SessionReservation {
    pending_sessions: PendingSessions,
    session_id: SessionId,
    committed: bool,
}

impl SessionReservation {
    fn acquire(
        sessions: &Arc<Mutex<HashSet<SessionId>>>,
        active_sessions: &ActiveSessions,
        pending_sessions: &PendingSessions,
        created_sessions_total: usize,
        tasks_len: usize,
        session_id: SessionId,
    ) -> Result<Self, AcpError> {
        if tasks_len >= MAX_ACP_SESSIONS {
            return Err(too_many_sessions());
        }
        let sessions = sessions
            .lock()
            .map_err(|_| (-32603, "Session registry is unavailable"))?;
        let active = active_sessions
            .lock()
            .map_err(|_| (-32603, "Session registry is unavailable"))?;
        let mut pending = pending_sessions
            .lock()
            .map_err(|_| (-32603, "Session registry is unavailable"))?;
        // Creation is cumulative: closing a session releases live capacity but
        // never another `session/new` attempt. A reservation stays counted until
        // its creation commits or rolls back.
        if created_sessions_total.saturating_add(pending.len()) >= MAX_ACP_SESSIONS {
            return Err(too_many_sessions());
        }
        let detached = active
            .keys()
            .filter(|session_id| !sessions.contains(*session_id))
            .count();
        let tracked = sessions
            .len()
            .saturating_add(detached)
            .saturating_add(pending.len());
        if tracked >= MAX_ACP_SESSIONS {
            return Err(too_many_sessions());
        }
        pending.insert(session_id.clone());
        Ok(Self {
            pending_sessions: Arc::clone(pending_sessions),
            session_id,
            committed: false,
        })
    }

    fn commit(
        mut self,
        sessions: &Arc<Mutex<HashSet<SessionId>>>,
        created_sessions_total: &mut usize,
    ) -> Result<(), AcpError> {
        let mut sessions = sessions
            .lock()
            .map_err(|_| (-32603, "Session registry is unavailable"))?;
        let mut pending = self
            .pending_sessions
            .lock()
            .map_err(|_| (-32603, "Session registry is unavailable"))?;
        sessions.insert(self.session_id.clone());
        pending.remove(&self.session_id);
        *created_sessions_total = (*created_sessions_total).saturating_add(1);
        self.committed = true;
        Ok(())
    }
}

impl Drop for SessionReservation {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        let mut pending = self
            .pending_sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        pending.remove(&self.session_id);
    }
}

fn drain_active_sessions(active_sessions: &ActiveSessions) -> Vec<SessionId> {
    let mut guard = active_sessions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.drain().map(|(id, _)| id).collect()
}

/// Cleanup policy applied when a bounded session creation attempt fails.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CreateFailureCleanup {
    /// Keep durable state; the session is already established and owned.
    None,
    /// Delete durable state left behind by an uncommitted creation attempt.
    DeleteUncommitted,
}

/// Remove any state left behind by a failed or abandoned session creation.
///
/// Runs after creation has finished, so it cannot race ahead of the persisted
/// session it is meant to delete. Cleanup failures are logged with redacted
/// detail instead of being swallowed silently.
fn cleanup_abandoned_session(
    agent: &Arc<dyn GatewayAgent>,
    session_id: &SessionId,
    secrets: Option<&SecretScope>,
) {
    if let Err(error) = agent.stop_session(session_id, "acp_create_failed") {
        let error = Redactor::redact_text(&error.to_string(), secrets);
        tracing::warn!(%error, session_id = %session_id, "ACP abandoned session stop failed");
    }
    if let Err(error) = agent.delete_session_sync(session_id) {
        let error = Redactor::redact_text(&error.to_string(), secrets);
        tracing::warn!(
            %error,
            session_id = %session_id,
            "ACP abandoned session deletion failed"
        );
    }
}

/// Convert a panicked or cancelled session creation task into a distinct
/// control error.
///
/// The detached supervisor observes the failed join and runs the bounded
/// uncommitted-state cleanup itself, so this variant reaching the caller
/// means that cleanup has already completed.
fn create_task_failed(error: &tokio::task::JoinError) -> AcpControlError {
    AcpControlError::TaskFailed(HermesError::Io(std::io::Error::other(format!(
        "ACP session creation task failed: {error}"
    ))))
}

/// Run abandoned-session cleanup on the blocking pool and report a failed
/// cleanup task instead of ignoring it.
///
/// The control permit held across this call by the creation supervisor keeps
/// the cleanup bounded, and the joined result is inspected so a panicked
/// cleanup cannot vanish silently.
async fn cleanup_abandoned_session_bounded(
    agent: &Arc<dyn GatewayAgent>,
    session_id: &SessionId,
    secrets: Option<&SecretScope>,
) {
    let cleanup_agent = Arc::clone(agent);
    let cleanup_session_id = session_id.clone();
    let cleanup_secrets = secrets.cloned();
    let cleanup = tokio::task::spawn_blocking(move || {
        cleanup_abandoned_session(
            &cleanup_agent,
            &cleanup_session_id,
            cleanup_secrets.as_ref(),
        );
    });
    if let Err(error) = cleanup.await {
        let error = Redactor::redact_text(&error.to_string(), secrets);
        tracing::warn!(
            %error,
            session_id = %session_id,
            "ACP abandoned session cleanup task failed"
        );
    }
}

/// Supervise a bounded session-creation attempt.
///
/// The caller races a detached supervisor against `ACP_CONTROL_OP_TIMEOUT`
/// over a oneshot channel. The supervisor holds the control permit for the
/// entire creation lifecycle, spawns the inner creation task, and always
/// joins that task to completion even after the caller has timed out and
/// dropped its receiver. A panic in the inner task at any point, before or
/// after the caller's timeout, therefore still triggers the bounded
/// stop-and-delete cleanup under the same permit, with no duplicate
/// deletion and no second permit.
///
/// A successful creation is handed off explicitly. The supervisor delivers
/// the success verdict and then waits for the caller to acknowledge ownership.
/// If the caller times out first, is cancelled, or otherwise drops the
/// acknowledgment sender, the supervisor retains ownership and tears down the
/// newly created session. This closes the window where a success delivered at
/// the timeout boundary could leave the session uncommitted and leaked.
async fn create_session_bounded(
    agent: &Arc<dyn GatewayAgent>,
    session_id: &SessionId,
    control_slots: &ControlSlots,
    abandoned: &Arc<AtomicBool>,
    cleanup: CreateFailureCleanup,
    secrets: Option<&Arc<SecretScope>>,
) -> Result<(), AcpControlError> {
    create_session_bounded_with_timeout(
        agent,
        session_id,
        control_slots,
        abandoned,
        cleanup,
        secrets,
        ACP_CONTROL_OP_TIMEOUT,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn create_session_bounded_with_timeout(
    agent: &Arc<dyn GatewayAgent>,
    session_id: &SessionId,
    control_slots: &ControlSlots,
    abandoned: &Arc<AtomicBool>,
    cleanup: CreateFailureCleanup,
    secrets: Option<&Arc<SecretScope>>,
    timeout: Duration,
) -> Result<(), AcpControlError> {
    let permit = Arc::clone(control_slots)
        .try_acquire_owned()
        .map_err(|_| AcpControlError::Busy)?;
    let (outcome_tx, outcome_rx) = oneshot::channel::<Result<(), AcpControlError>>();
    let (ownership_tx, ownership_rx) = oneshot::channel::<()>();
    let supervisor_agent = Arc::clone(agent);
    let supervisor_session_id = session_id.clone();
    let supervisor_abandoned = Arc::clone(abandoned);
    let supervisor_secrets = secrets.cloned();
    tokio::spawn(async move {
        let inner: tokio::task::JoinHandle<HermesResult<()>> =
            if supervisor_agent.uses_blocking_create_session() {
                let agent = Arc::clone(&supervisor_agent);
                let session_id = supervisor_session_id.clone();
                tokio::task::spawn_blocking(move || agent.create_session_sync(&session_id, "acp"))
            } else {
                let agent = Arc::clone(&supervisor_agent);
                let session_id = supervisor_session_id.clone();
                tokio::spawn(async move { agent.create_session(&session_id, "acp").await })
            };
        let outcome = match inner.await {
            Ok(result) => result.map_err(AcpControlError::Backend),
            Err(error) => Err(create_task_failed(&error)),
        };
        match outcome {
            Ok(()) => {
                // Deliver the success verdict first. A failed send means the
                // caller dropped the receiver before the session was offered,
                // so no caller can ever take ownership.
                if outcome_tx.send(Ok(())).is_err() {
                    if cleanup == CreateFailureCleanup::DeleteUncommitted {
                        cleanup_abandoned_session_bounded(
                            &supervisor_agent,
                            &supervisor_session_id,
                            supervisor_secrets.as_deref(),
                        )
                        .await;
                    }
                    return;
                }
                // The caller acknowledges ownership before it can commit the
                // session. Dropping the sender instead means the caller timed
                // out or was cancelled, and the supervisor must clean up.
                if ownership_rx.await.is_err() && cleanup == CreateFailureCleanup::DeleteUncommitted
                {
                    cleanup_abandoned_session_bounded(
                        &supervisor_agent,
                        &supervisor_session_id,
                        supervisor_secrets.as_deref(),
                    )
                    .await;
                }
            }
            Err(error) => {
                if cleanup == CreateFailureCleanup::DeleteUncommitted {
                    cleanup_abandoned_session_bounded(
                        &supervisor_agent,
                        &supervisor_session_id,
                        supervisor_secrets.as_deref(),
                    )
                    .await;
                }
                // Release the permit before delivering so a caller never
                // observes a still-held permit after the failure response.
                drop(permit);
                if !supervisor_abandoned.load(Ordering::Acquire) {
                    // A failed send only means the caller timed out while the
                    // cleanup above ran; the timeout response it already
                    // returned covers this attempt.
                    let _ = outcome_tx.send(Err(error));
                }
            }
        }
    });
    match tokio::time::timeout(timeout, outcome_rx).await {
        Ok(Ok(outcome)) => {
            if outcome.is_ok() {
                // Acknowledging transfers ownership. This send is synchronous
                // and happens before any later await, so a caller that received
                // the success verdict always commits the session afterward.
                let _ = ownership_tx.send(());
            }
            outcome
        }
        Ok(Err(_)) => Err(AcpControlError::SupervisorFailed(HermesError::Io(
            std::io::Error::other("ACP session creation supervisor ended without a verdict"),
        ))),
        Err(_) => {
            abandoned.store(true, Ordering::Release);
            // Dropping the acknowledgment sender tells the supervisor that no
            // caller owns a session that finishes creation after this timeout.
            drop(ownership_tx);
            Err(AcpControlError::TimedOut)
        }
    }
}

async fn cancel_session_blocking(
    agent: &Arc<dyn GatewayAgent>,
    controls: &Arc<TurnControls>,
    cancel_slots: &CancelSlots,
    session_id: &SessionId,
) -> Result<bool, AcpControlError> {
    // Signal the running turn before waiting for a blocking worker slot or the
    // backend's lineage stop, so latency in `stop_session` cannot delay a
    // cancellation that is already live.
    let _ = controls.cancel(session_id);
    let permit = Arc::clone(cancel_slots)
        .try_acquire_owned()
        .map_err(|_| AcpControlError::Busy)?;
    let agent = Arc::clone(agent);
    let controls = Arc::clone(controls);
    let session_id = session_id.clone();
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        cancel_session(&agent, &controls, &session_id).map_err(AcpControlError::Backend)
    })
    .await
    .map_err(|error| {
        AcpControlError::Backend(HermesError::Io(std::io::Error::other(format!(
            "ACP cancellation task failed: {error}"
        ))))
    })?
}

async fn cancel_active_sessions_on_shutdown(
    agent: &Arc<dyn GatewayAgent>,
    controls: &Arc<TurnControls>,
    cancel_slots: &CancelSlots,
    pending: Vec<SessionId>,
    secrets: Option<&SecretScope>,
) {
    if pending.is_empty() {
        return;
    }
    let mut cancels = JoinSet::new();
    for session_id in pending {
        // The gateway is shutting down, so this stop names the system producer
        // rather than a user cancellation.
        let _ = controls.cancel_system(&session_id);
        let agent = Arc::clone(agent);
        let controls = Arc::clone(controls);
        let cancel_slots = Arc::clone(cancel_slots);
        let secrets = secrets.cloned();
        cancels.spawn(async move {
            if let Err(error) =
                cancel_session_blocking(&agent, &controls, &cancel_slots, &session_id).await
            {
                let error = acp_control_error_text(&error, secrets.as_ref());
                tracing::warn!(%error, session_id = %session_id, "ACP EOF session cancellation failed");
            }
        });
    }
    if tokio::time::timeout(ACP_EOF_CANCEL_TIMEOUT, async {
        while cancels.join_next().await.is_some() {}
    })
    .await
    .is_err()
    {
        tracing::warn!("ACP EOF session cancellation timed out");
        cancels.abort_all();
    }
}

async fn send_outgoing(outgoing: &mpsc::Sender<Value>, message: Value, timeout: Duration) -> bool {
    matches!(
        tokio::time::timeout(timeout, outgoing.send(message)).await,
        Ok(Ok(()))
    )
}

async fn send_updates(
    outgoing: &mpsc::Sender<Value>,
    notifications: Vec<Value>,
    timeout: Duration,
) -> bool {
    for notification in notifications {
        if !send_outgoing(outgoing, notification, timeout).await {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
async fn run_prompt_task(
    agent: Arc<dyn GatewayAgent>,
    controls: Arc<TurnControls>,
    cancel_slots: CancelSlots,
    session_id: SessionId,
    prompt: String,
    prebooked: (
        tokio::sync::watch::Receiver<bool>,
        crate::server::ActiveTurn,
    ),
    request_id: Value,
    has_response_id: bool,
    outgoing: mpsc::Sender<Value>,
    task_secrets: Option<Arc<SecretScope>>,
    active_guard: ActiveSessionGuard,
    send_timeout: Duration,
) {
    let task_agent = Arc::clone(&agent);
    let (events_tx, mut events_rx) =
        mpsc::channel::<AgentEvent>(crate::server::TURN_EVENT_CHANNEL_CAPACITY);
    let mut reply_stream = ReplySegmentTracker::default();
    let mut updates = AcpSessionUpdates::new(task_secrets.as_deref());
    let reply_prefix = uuid::Uuid::new_v4().to_string();
    let mut events_closed = false;
    let mut writer_stalled = false;
    let result = {
        let turn = run_controlled_turn_prebooked(
            agent,
            Arc::clone(&controls),
            session_id.clone(),
            prompt,
            Some(events_tx),
            prebooked,
        );
        tokio::pin!(turn);
        loop {
            tokio::select! {
                event = events_rx.recv(), if !events_closed => {
                    match event {
                        Some(event) => {
                            let notifications = updates.push(
                                &session_id,
                                &event,
                                &mut reply_stream,
                                &reply_prefix,
                                task_secrets.as_deref(),
                            );
                            if !send_updates(&outgoing, notifications, send_timeout).await {
                                writer_stalled = true;
                                let _ = controls.cancel(&session_id);
                                break Err(HermesError::Cancelled(
                                    "ACP writer closed or stalled".to_owned(),
                                ));
                            }
                        }
                        None => events_closed = true,
                    }
                }
                result = &mut turn => break result,
            }
        }
    };
    if writer_stalled {
        if !outgoing.is_closed()
            && let Ok(Err(error)) = tokio::time::timeout(
                ACP_EOF_CANCEL_TIMEOUT,
                cancel_session_blocking(&task_agent, &controls, &cancel_slots, &session_id),
            )
            .await
        {
            let error = acp_control_error_text(&error, task_secrets.as_deref());
            tracing::warn!(%error, session_id = %session_id, "ACP stalled-writer cancellation failed");
        }
        return;
    }
    while let Ok(event) = events_rx.try_recv() {
        let notifications = updates.push(
            &session_id,
            &event,
            &mut reply_stream,
            &reply_prefix,
            task_secrets.as_deref(),
        );
        if !send_updates(&outgoing, notifications, send_timeout).await {
            writer_stalled = true;
            break;
        }
    }
    if !writer_stalled {
        let notifications = updates.finish(
            &session_id,
            &mut reply_stream,
            &reply_prefix,
            task_secrets.as_deref(),
        );
        if !send_updates(&outgoing, notifications, send_timeout).await {
            writer_stalled = true;
        }
    }
    if !writer_stalled && has_response_id {
        let response = match result {
            Ok(_) => rpc_result(request_id, json!({ "stopReason": "end_turn" })),
            Err(HermesError::Cancelled(_)) => {
                rpc_result(request_id, json!({ "stopReason": "cancelled" }))
            }
            Err(error) => rpc_error(
                request_id,
                -32603,
                "Agent turn failed",
                Some(json!(error.to_string())),
                task_secrets.as_deref(),
            ),
        };
        let _ = send_outgoing(&outgoing, response, send_timeout).await;
    }
    drop(active_guard);
}

type AcpError = (i64, &'static str);

#[allow(clippy::too_many_arguments)]
async fn handle_request(
    value: &Value,
    agent: &Arc<dyn GatewayAgent>,
    sessions: &Arc<Mutex<HashSet<SessionId>>>,
    pending_sessions: &PendingSessions,
    created_sessions_total: &mut usize,
    active_sessions: &ActiveSessions,
    controls: &Arc<TurnControls>,
    control_slots: &ControlSlots,
    cancel_slots: &CancelSlots,
    outgoing: &mpsc::Sender<Value>,
    secrets: Option<&Arc<SecretScope>>,
    tasks: &mut JoinSet<()>,
    initialized: &mut bool,
) -> Option<Value> {
    handle_request_with_control_timeout(
        value,
        agent,
        sessions,
        pending_sessions,
        created_sessions_total,
        active_sessions,
        controls,
        control_slots,
        cancel_slots,
        outgoing,
        secrets,
        tasks,
        initialized,
        ACP_CONTROL_OP_TIMEOUT,
    )
    .await
}

/// `control_op_timeout` bounds only `session/new` creation. Production entry
/// points always pass `ACP_CONTROL_OP_TIMEOUT`; the parameter exists so a test
/// can wait out a slow panic hook without changing that production budget.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
async fn handle_request_with_control_timeout(
    value: &Value,
    agent: &Arc<dyn GatewayAgent>,
    sessions: &Arc<Mutex<HashSet<SessionId>>>,
    pending_sessions: &PendingSessions,
    created_sessions_total: &mut usize,
    active_sessions: &ActiveSessions,
    controls: &Arc<TurnControls>,
    control_slots: &ControlSlots,
    cancel_slots: &CancelSlots,
    outgoing: &mpsc::Sender<Value>,
    secrets: Option<&Arc<SecretScope>>,
    tasks: &mut JoinSet<()>,
    initialized: &mut bool,
    control_op_timeout: Duration,
) -> Option<Value> {
    let secret_ref = secrets.map(Arc::as_ref);
    let id = value.get("id").cloned();
    if let Some(id) = id.as_ref()
        && !matches!(id, Value::Null | Value::Number(_) | Value::String(_))
    {
        return Some(rpc_error(
            Value::Null,
            -32600,
            "Invalid Request",
            Some(json!("id must be null, a number, or a string")),
            secret_ref,
        ));
    }
    if let Some(Value::String(id_text)) = id.as_ref() {
        let redacted_id = Redactor::redact_text(id_text, secret_ref);
        if redacted_id.as_str() != id_text.as_str() {
            return Some(rpc_error(
                Value::Null,
                -32600,
                "Invalid Request",
                Some(json!("id must not contain secrets")),
                secret_ref,
            ));
        }
    }
    let response_id = id.clone().unwrap_or(Value::Null);
    let has_response_id = id.is_some();

    if value.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return Some(rpc_error(
            response_id,
            -32600,
            "Invalid Request",
            Some(json!("jsonrpc must be '2.0'")),
            secret_ref,
        ));
    }
    let Some(method) = value.get("method").and_then(Value::as_str) else {
        return Some(rpc_error(
            response_id,
            -32600,
            "Invalid Request",
            None,
            secret_ref,
        ));
    };
    let params = value.get("params").cloned().unwrap_or_else(|| json!({}));

    match method {
        "initialize" => {
            if let Some(params) = value.get("params")
                && !params.is_null()
                && !params.is_object()
            {
                return has_response_id.then(|| {
                    rpc_error(
                        response_id,
                        -32602,
                        "params must be a JSON object",
                        None,
                        secret_ref,
                    )
                });
            }
            *initialized = true;
            has_response_id.then(|| rpc_result(response_id, initialize_result()))
        }
        "session/new" => {
            handle_new_session(
                agent,
                sessions,
                pending_sessions,
                created_sessions_total,
                active_sessions,
                controls,
                control_slots,
                cancel_slots,
                tasks.len(),
                *initialized,
                &params,
                response_id,
                has_response_id,
                secrets,
                control_op_timeout,
            )
            .await
        }
        "session/prompt" => {
            handle_prompt(
                agent,
                sessions,
                active_sessions,
                controls,
                control_slots,
                cancel_slots,
                outgoing,
                secrets,
                tasks,
                *initialized,
                &params,
                response_id,
                has_response_id,
            )
            .await
        }
        "session/list" => handle_session_list(
            sessions,
            *initialized,
            &params,
            response_id,
            has_response_id,
            secret_ref,
        ),
        "session/get_model" => handle_get_model(
            agent,
            sessions,
            *initialized,
            &params,
            response_id,
            has_response_id,
            secret_ref,
        ),
        "session/set_model" => handle_set_model(
            agent,
            sessions,
            active_sessions,
            *initialized,
            &params,
            response_id,
            has_response_id,
            secret_ref,
        ),
        "session/get_mode" => handle_get_mode(
            agent,
            sessions,
            *initialized,
            &params,
            response_id,
            has_response_id,
            secret_ref,
        ),
        "session/set_mode" => handle_set_mode(
            agent,
            sessions,
            active_sessions,
            *initialized,
            &params,
            response_id,
            has_response_id,
            secret_ref,
        ),
        "session/cancel" => {
            handle_cancel(
                agent,
                sessions,
                controls,
                cancel_slots,
                *initialized,
                &params,
                response_id,
                has_response_id,
                secret_ref,
            )
            .await
        }
        "session/close" => {
            handle_close(
                agent,
                sessions,
                controls,
                cancel_slots,
                *initialized,
                &params,
                response_id,
                has_response_id,
                secret_ref,
            )
            .await
        }
        _ => has_response_id.then(|| {
            rpc_error(
                response_id,
                -32601,
                "Method not found",
                Some(json!(method)),
                secret_ref,
            )
        }),
    }
}

fn initialize_result() -> Value {
    json!({
        "protocolVersion": 1,
        "agentCapabilities": {
            "loadSession": false,
            "promptCapabilities": {
                "audio": false,
                "embeddedContext": false,
                "image": false
            },
            "sessionCapabilities": {
                "close": {}
            }
        },
        "serverInfo": {
            "name": "hermes-agent",
            "version": crate::CRATE_VERSION
        }
    })
}

const fn too_many_sessions() -> AcpError {
    (-32029, "Too many ACP sessions")
}

fn session_capacity_data(code: i64) -> Option<Value> {
    (code == -32029).then(|| json!(format!("maximum of {MAX_ACP_SESSIONS} sessions reached")))
}

async fn cleanup_orphaned_session(
    agent: &Arc<dyn GatewayAgent>,
    controls: &Arc<TurnControls>,
    control_slots: &ControlSlots,
    cancel_slots: &CancelSlots,
    session_id: &SessionId,
    secrets: Option<&SecretScope>,
) {
    match tokio::time::timeout(
        ACP_SESSION_CLEANUP_TIMEOUT,
        cancel_session_blocking(agent, controls, cancel_slots, session_id),
    )
    .await
    {
        Ok(Ok(_)) => {}
        Ok(Err(error)) => {
            let error = acp_control_error_text(&error, secrets);
            tracing::warn!(
                %error,
                session_id = %session_id,
                "ACP orphaned session cleanup failed"
            );
        }
        Err(_) => {
            tracing::warn!(
                session_id = %session_id,
                "ACP orphaned session cleanup timed out"
            );
        }
    }
    // The deletion worker is gated on a control permit so a burst of commit
    // failures can never spawn unbounded blocking deletions. A short bounded
    // wait absorbs transient saturation without extending the cleanup budget.
    let permit = if let Ok(permit) = Arc::clone(control_slots).try_acquire_owned() {
        permit
    } else {
        match tokio::time::timeout(
            ACP_SESSION_CLEANUP_SLOT_WAIT,
            Arc::clone(control_slots).acquire_owned(),
        )
        .await
        {
            Ok(Ok(permit)) => permit,
            Ok(Err(_)) => {
                tracing::warn!(
                    session_id = %session_id,
                    "ACP orphaned session deletion skipped: control slots closed"
                );
                return;
            }
            Err(_) => {
                tracing::warn!(
                    session_id = %session_id,
                    "ACP orphaned session deletion skipped: control workers busy"
                );
                return;
            }
        }
    };
    let delete_agent = Arc::clone(agent);
    let delete_session_id = session_id.clone();
    let deletion = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        delete_agent.delete_session_sync(&delete_session_id)
    });
    match tokio::time::timeout(ACP_SESSION_CLEANUP_TIMEOUT, deletion).await {
        Ok(Ok(Ok(_))) => {}
        Ok(Ok(Err(error))) => {
            let error = Redactor::redact_text(&error.to_string(), secrets);
            tracing::warn!(
                %error,
                session_id = %session_id,
                "ACP orphaned session deletion failed"
            );
        }
        Ok(Err(error)) => {
            let error = Redactor::redact_text(&error.to_string(), secrets);
            tracing::warn!(
                %error,
                session_id = %session_id,
                "ACP orphaned session deletion task failed"
            );
        }
        Err(_) => {
            tracing::warn!(
                session_id = %session_id,
                "ACP orphaned session deletion timed out"
            );
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
async fn handle_new_session(
    agent: &Arc<dyn GatewayAgent>,
    sessions: &Arc<Mutex<HashSet<SessionId>>>,
    pending_sessions: &PendingSessions,
    created_sessions_total: &mut usize,
    active_sessions: &ActiveSessions,
    controls: &Arc<TurnControls>,
    control_slots: &ControlSlots,
    cancel_slots: &CancelSlots,
    tasks_len: usize,
    initialized: bool,
    params: &Value,
    response_id: Value,
    has_response_id: bool,
    secrets: Option<&Arc<SecretScope>>,
    control_op_timeout: Duration,
) -> Option<Value> {
    let secret_ref = secrets.map(Arc::as_ref);
    if !initialized {
        return has_response_id.then(|| {
            rpc_error(
                response_id,
                -32002,
                "ACP is not initialized",
                None,
                secret_ref,
            )
        });
    }
    if let Err((code, message)) = ensure_object_params(params, &["cwd", "mcpServers"]) {
        return has_response_id.then(|| rpc_error(response_id, code, message, None, secret_ref));
    }
    if let Some(cwd) = params.get("cwd")
        && !cwd.is_null()
        && !cwd.is_string()
    {
        return has_response_id.then(|| {
            rpc_error(
                response_id,
                -32602,
                "cwd must be a string",
                None,
                secret_ref,
            )
        });
    }
    if let Some(mcp_servers) = params.get("mcpServers")
        && !mcp_servers.is_null()
        && !mcp_servers.is_array()
    {
        return has_response_id.then(|| {
            rpc_error(
                response_id,
                -32602,
                "mcpServers must be an array",
                None,
                secret_ref,
            )
        });
    }
    let session_id = SessionId::generate();
    let reservation = match SessionReservation::acquire(
        sessions,
        active_sessions,
        pending_sessions,
        *created_sessions_total,
        tasks_len,
        session_id.clone(),
    ) {
        Ok(reservation) => reservation,
        Err((code, message)) => {
            return has_response_id.then(|| {
                rpc_error(
                    response_id,
                    code,
                    message,
                    session_capacity_data(code),
                    secret_ref,
                )
            });
        }
    };
    let abandoned = Arc::new(AtomicBool::new(false));
    match create_session_bounded_with_timeout(
        agent,
        &session_id,
        control_slots,
        &abandoned,
        CreateFailureCleanup::DeleteUncommitted,
        secrets,
        control_op_timeout,
    )
    .await
    {
        Ok(()) => {}
        Err(AcpControlError::Busy) => {
            drop(reservation);
            let (code, message) = control_busy_error();
            return has_response_id
                .then(|| rpc_error(response_id, code, message, None, secret_ref));
        }
        Err(AcpControlError::TimedOut) => {
            // The detached creation supervisor still owns cleanup after the
            // inner task finishes; deleting here could run before the
            // session exists.
            drop(reservation);
            return has_response_id.then(|| {
                rpc_error(
                    response_id,
                    -32603,
                    "Agent session creation timed out",
                    None,
                    secret_ref,
                )
            });
        }
        Err(AcpControlError::Backend(error)) => {
            // The creation supervisor already removed any uncommitted durable
            // state while holding its control permit.
            drop(reservation);
            let detail = Redactor::redact_text(&error.to_string(), secret_ref);
            return has_response_id.then(|| {
                rpc_error(
                    response_id,
                    -32603,
                    "Agent session creation failed",
                    Some(json!(detail)),
                    secret_ref,
                )
            });
        }
        Err(AcpControlError::TaskFailed(error)) => {
            // The creation supervisor joined the failed task and already
            // removed any uncommitted durable state while holding its
            // control permit, so no caller-side cleanup is needed here.
            drop(reservation);
            let detail = Redactor::redact_text(&error.to_string(), secret_ref);
            tracing::warn!(
                error = %detail.as_str(),
                session_id = %session_id,
                "ACP session creation task failed after supervisor cleanup"
            );
            return has_response_id.then(|| {
                rpc_error(
                    response_id,
                    -32603,
                    "Agent session creation failed",
                    Some(json!(detail)),
                    secret_ref,
                )
            });
        }
        Err(AcpControlError::SupervisorFailed(error)) => {
            // The supervisor itself ended without a verdict, so uncommitted
            // state may remain; remove it here before responding.
            drop(reservation);
            let detail = Redactor::redact_text(&error.to_string(), secret_ref);
            tracing::warn!(
                error = %detail.as_str(),
                session_id = %session_id,
                "ACP session creation supervisor failed; cleaning up uncommitted session"
            );
            cleanup_orphaned_session(
                agent,
                controls,
                control_slots,
                cancel_slots,
                &session_id,
                secret_ref,
            )
            .await;
            return has_response_id.then(|| {
                rpc_error(
                    response_id,
                    -32603,
                    "Agent session creation failed",
                    Some(json!(detail)),
                    secret_ref,
                )
            });
        }
    }
    if let Err((code, message)) = reservation.commit(sessions, created_sessions_total) {
        cleanup_orphaned_session(
            agent,
            controls,
            control_slots,
            cancel_slots,
            &session_id,
            secret_ref,
        )
        .await;
        return has_response_id.then(|| rpc_error(response_id, code, message, None, secret_ref));
    }
    has_response_id.then(|| rpc_result(response_id, json!({ "sessionId": session_id.as_str() })))
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
async fn handle_prompt(
    agent: &Arc<dyn GatewayAgent>,
    sessions: &Arc<Mutex<HashSet<SessionId>>>,
    active_sessions: &ActiveSessions,
    controls: &Arc<TurnControls>,
    control_slots: &ControlSlots,
    cancel_slots: &CancelSlots,
    outgoing: &mpsc::Sender<Value>,
    secrets: Option<&Arc<SecretScope>>,
    tasks: &mut JoinSet<()>,
    initialized: bool,
    params: &Value,
    response_id: Value,
    has_response_id: bool,
) -> Option<Value> {
    let secret_ref = secrets.map(Arc::as_ref);
    if !initialized {
        return has_response_id.then(|| {
            rpc_error(
                response_id,
                -32002,
                "ACP is not initialized",
                None,
                secret_ref,
            )
        });
    }
    if let Err((code, message)) = ensure_object_params(params, &["sessionId", "prompt"]) {
        return has_response_id.then(|| rpc_error(response_id, code, message, None, secret_ref));
    }
    if tasks.len() >= MAX_ACP_SESSIONS {
        return has_response_id.then(|| {
            rpc_error(
                response_id,
                -32029,
                "Too many active ACP turns",
                Some(json!(format!(
                    "maximum of {MAX_ACP_SESSIONS} active turns reached"
                ))),
                secret_ref,
            )
        });
    }
    let session_id = match required_session(params, sessions) {
        Ok(session_id) => session_id,
        Err((code, message)) => {
            return has_response_id
                .then(|| rpc_error(response_id, code, message, None, secret_ref));
        }
    };
    let prompt = match prompt_text(params) {
        Ok(prompt) => prompt,
        Err(message) => {
            return has_response_id
                .then(|| rpc_error(response_id, -32602, &message, None, secret_ref));
        }
    };
    let already_active = match active_sessions.lock() {
        Ok(active) => active.contains_key(&session_id),
        Err(_) => {
            return has_response_id.then(|| {
                rpc_error(
                    response_id,
                    -32603,
                    "Session registry is unavailable",
                    None,
                    secret_ref,
                )
            });
        }
    };
    if already_active {
        return has_response_id.then(|| {
            rpc_error(
                response_id,
                -32009,
                "Session already has an active turn",
                None,
                secret_ref,
            )
        });
    }
    let abandoned = Arc::new(AtomicBool::new(false));
    match create_session_bounded(
        agent,
        &session_id,
        control_slots,
        &abandoned,
        CreateFailureCleanup::None,
        secrets,
    )
    .await
    {
        Ok(()) => {}
        Err(AcpControlError::Busy) => {
            let (code, message) = control_busy_error();
            return has_response_id
                .then(|| rpc_error(response_id, code, message, None, secret_ref));
        }
        Err(AcpControlError::TimedOut) => {
            // The session stays owned: a transient persistence timeout must
            // never erase an established session or its transcript.
            return has_response_id.then(|| {
                rpc_error(
                    response_id,
                    -32603,
                    "Agent session persistence timed out",
                    None,
                    secret_ref,
                )
            });
        }
        Err(
            AcpControlError::Backend(error)
            | AcpControlError::TaskFailed(error)
            | AcpControlError::SupervisorFailed(error),
        ) => {
            // The session stays owned: a transient persistence failure, a
            // crashed persistence task, or a failed supervisor must never
            // erase an established session or its transcript.
            let detail = Redactor::redact_text(&error.to_string(), secret_ref);
            return has_response_id.then(|| {
                rpc_error(
                    response_id,
                    -32603,
                    "Agent session persistence failed",
                    Some(json!(detail)),
                    secret_ref,
                )
            });
        }
    }
    let prebooked = match controls.begin(session_id.clone()) {
        Ok(pair) => pair,
        Err(HermesError::Validation(_)) => {
            return has_response_id.then(|| {
                rpc_error(
                    response_id,
                    -32009,
                    "Session already has an active turn",
                    None,
                    secret_ref,
                )
            });
        }
        Err(error) => {
            return has_response_id.then(|| {
                rpc_error(
                    response_id,
                    -32603,
                    "Agent turn failed",
                    Some(json!(error.to_string())),
                    secret_ref,
                )
            });
        }
    };
    let request_id = response_id.clone();
    let agent = Arc::clone(agent);
    let controls = Arc::clone(controls);
    let cancel_slots = Arc::clone(cancel_slots);
    let outgoing = outgoing.clone();
    let task_secrets = secrets.cloned();
    let active_guard = ActiveSessionGuard::acquire(active_sessions, session_id.clone());
    tasks.spawn(run_prompt_task(
        agent,
        controls,
        cancel_slots,
        session_id,
        prompt,
        prebooked,
        request_id,
        has_response_id,
        outgoing,
        task_secrets,
        active_guard,
        ACP_SEND_TIMEOUT,
    ));
    None
}

#[allow(clippy::too_many_arguments)]
async fn handle_cancel(
    agent: &Arc<dyn GatewayAgent>,
    sessions: &Arc<Mutex<HashSet<SessionId>>>,
    controls: &Arc<TurnControls>,
    cancel_slots: &CancelSlots,
    initialized: bool,
    params: &Value,
    response_id: Value,
    has_response_id: bool,
    secrets: Option<&SecretScope>,
) -> Option<Value> {
    if !initialized {
        return has_response_id
            .then(|| rpc_error(response_id, -32002, "ACP is not initialized", None, secrets));
    }
    if let Err((code, message)) = ensure_object_params(params, &["sessionId"]) {
        return has_response_id.then(|| rpc_error(response_id, code, message, None, secrets));
    }
    let session_id = match required_session(params, sessions) {
        Ok(session_id) => session_id,
        Err((code, message)) => {
            return has_response_id.then(|| rpc_error(response_id, code, message, None, secrets));
        }
    };
    match tokio::time::timeout(
        ACP_CONTROL_OP_TIMEOUT,
        cancel_session_blocking(agent, controls, cancel_slots, &session_id),
    )
    .await
    {
        Ok(Ok(_)) => {}
        Ok(Err(AcpControlError::Busy)) => {
            let (code, message) = control_busy_error();
            return has_response_id.then(|| rpc_error(response_id, code, message, None, secrets));
        }
        Ok(Err(error)) => {
            return has_response_id.then(|| {
                rpc_error(
                    response_id,
                    -32603,
                    "Agent session cancellation failed",
                    Some(json!(acp_control_error_text(&error, secrets))),
                    secrets,
                )
            });
        }
        Err(_) => {
            return has_response_id.then(|| {
                rpc_error(
                    response_id,
                    -32603,
                    "Agent session cancellation timed out",
                    None,
                    secrets,
                )
            });
        }
    }
    has_response_id.then(|| rpc_result(response_id, json!({})))
}

fn remove_owned_session(
    sessions: &Arc<Mutex<HashSet<SessionId>>>,
    session_id: &SessionId,
) -> Result<bool, AcpError> {
    let mut registry = sessions
        .lock()
        .map_err(|_| (-32603, "Session registry is unavailable"))?;
    Ok(registry.remove(session_id))
}

/// Handle `session/close`, which is idempotent for unknown session IDs.
///
/// A session is only cancelled when this connection owns it. Ownership is
/// checked before cancellation and released only after the cancellation slot
/// was acquired, so a `Busy` retry can still restore durable lineage stopping.
#[allow(clippy::too_many_arguments)]
async fn handle_close(
    agent: &Arc<dyn GatewayAgent>,
    sessions: &Arc<Mutex<HashSet<SessionId>>>,
    controls: &Arc<TurnControls>,
    cancel_slots: &CancelSlots,
    initialized: bool,
    params: &Value,
    response_id: Value,
    has_response_id: bool,
    secrets: Option<&SecretScope>,
) -> Option<Value> {
    if !initialized {
        return has_response_id
            .then(|| rpc_error(response_id, -32002, "ACP is not initialized", None, secrets));
    }
    if params.is_object()
        && let Err((code, message)) = ensure_object_params(params, &["sessionId"])
    {
        return has_response_id.then(|| rpc_error(response_id, code, message, None, secrets));
    }
    let session_id = match required_session_id(params) {
        Ok(session_id) => session_id,
        Err((code, message)) => {
            return has_response_id.then(|| rpc_error(response_id, code, message, None, secrets));
        }
    };
    let owned = {
        let Ok(registry) = sessions.lock() else {
            return has_response_id.then(|| {
                rpc_error(
                    response_id,
                    -32603,
                    "Session registry is unavailable",
                    None,
                    secrets,
                )
            });
        };
        registry.contains(&session_id)
    };
    if owned {
        match tokio::time::timeout(
            ACP_CONTROL_OP_TIMEOUT,
            cancel_session_blocking(agent, controls, cancel_slots, &session_id),
        )
        .await
        {
            Ok(Ok(_)) => {}
            Ok(Err(AcpControlError::Busy)) => {
                // Keep ownership so the client's retry can durably stop the
                // lineage once a cancellation slot is available.
                let (code, message) = control_busy_error();
                return has_response_id
                    .then(|| rpc_error(response_id, code, message, None, secrets));
            }
            Ok(Err(error)) => {
                // The cancellation slot was acquired; closing is best-effort
                // and idempotent, so record the failure but release ownership.
                let error = acp_control_error_text(&error, secrets);
                tracing::warn!(
                    %error,
                    session_id = %session_id,
                    "ACP session close cancellation failed"
                );
            }
            Err(_) => {
                tracing::warn!(
                    session_id = %session_id,
                    "ACP session close cancellation timed out"
                );
            }
        }
        if let Err((code, message)) = remove_owned_session(sessions, &session_id) {
            return has_response_id.then(|| rpc_error(response_id, code, message, None, secrets));
        }
    }
    has_response_id.then(|| rpc_result(response_id, json!({})))
}

#[allow(clippy::too_many_arguments)]
fn handle_set_model(
    agent: &Arc<dyn GatewayAgent>,
    sessions: &Arc<Mutex<HashSet<SessionId>>>,
    active_sessions: &ActiveSessions,
    initialized: bool,
    params: &Value,
    response_id: Value,
    has_response_id: bool,
    secrets: Option<&SecretScope>,
) -> Option<Value> {
    method_response(response_id, has_response_id, secrets, || {
        ensure_initialized(initialized)?;
        ensure_object_params(params, &["sessionId", "modelId"])?;
        let session_id = required_session(params, sessions)?;
        let raw_id = params
            .get("modelId")
            .and_then(Value::as_str)
            .ok_or((-32602, "modelId is required"))?;
        let model_id = validate_acp_model_id(raw_id).map_err(|message| (-32602, message))?;
        let has_active_turn = {
            let guard = active_sessions
                .lock()
                .map_err(|_| (-32603, "Session registry is unavailable"))?;
            !guard.is_empty()
        };
        if has_active_turn {
            return Err((-32009, "Model switch conflicts with active turn"));
        }
        agent.set_model(&model_id).map_err(|error| match error {
            HermesError::Validation(_) => (-32602, "Invalid or unsupported modelId"),
            HermesError::Conflict(_) => (-32009, "Model switch conflict"),
            _ => (-32603, "Model switch failed"),
        })?;
        let redacted_model = Redactor::redact_text(&model_id, secrets);
        Ok(json!({
            "sessionId": session_id.as_str(),
            "modelId": redacted_model,
            "scope": "agent"
        }))
    })
}

fn handle_get_model(
    agent: &Arc<dyn GatewayAgent>,
    sessions: &Arc<Mutex<HashSet<SessionId>>>,
    initialized: bool,
    params: &Value,
    response_id: Value,
    has_response_id: bool,
    secrets: Option<&SecretScope>,
) -> Option<Value> {
    method_response(response_id, has_response_id, secrets, || {
        ensure_initialized(initialized)?;
        ensure_object_params(params, &["sessionId"])?;
        let session_id = required_session(params, sessions)?;
        let current = Redactor::redact_text(&agent.current_model(), secrets);
        Ok(json!({
            "sessionId": session_id.as_str(),
            "modelId": current,
            "scope": "agent"
        }))
    })
}

fn handle_set_mode(
    agent: &Arc<dyn GatewayAgent>,
    sessions: &Arc<Mutex<HashSet<SessionId>>>,
    active_sessions: &ActiveSessions,
    initialized: bool,
    params: &Value,
    response_id: Value,
    has_response_id: bool,
    secrets: Option<&SecretScope>,
) -> Option<Value> {
    method_response(response_id, has_response_id, secrets, || {
        ensure_initialized(initialized)?;
        ensure_object_params(params, &["sessionId", "modeId"])?;
        let session_id = required_session(params, sessions)?;
        let raw_id = params
            .get("modeId")
            .and_then(Value::as_str)
            .ok_or((-32602, "modeId is required"))?;
        let plan_enabled = parse_acp_mode_id(raw_id).map_err(|message| (-32602, message))?;
        let has_active_turn = {
            let guard = active_sessions
                .lock()
                .map_err(|_| (-32603, "Session registry is unavailable"))?;
            !guard.is_empty()
        };
        if has_active_turn {
            return Err((-32009, "Mode change conflicts with active turn"));
        }
        agent
            .set_plan_mode_enabled(plan_enabled)
            .map_err(|error| match error {
                HermesError::Validation(_) => (-32602, "Mode switching is not supported"),
                HermesError::Conflict(_) => (-32009, "Mode change conflicts with active turn"),
                _ => (-32603, "Failed to update mode"),
            })?;
        Ok(json!({
            "sessionId": session_id.as_str(),
            "modeId": mode_id_for_plan(agent.plan_mode_enabled()),
            "scope": "agent"
        }))
    })
}

fn handle_get_mode(
    agent: &Arc<dyn GatewayAgent>,
    sessions: &Arc<Mutex<HashSet<SessionId>>>,
    initialized: bool,
    params: &Value,
    response_id: Value,
    has_response_id: bool,
    secrets: Option<&SecretScope>,
) -> Option<Value> {
    method_response(response_id, has_response_id, secrets, || {
        ensure_initialized(initialized)?;
        ensure_object_params(params, &["sessionId"])?;
        let session_id = required_session(params, sessions)?;
        let available_modes: &[&str] = if agent.plan_mode_configured() {
            &[ACP_MODE_STANDARD, ACP_MODE_PLAN]
        } else {
            &[ACP_MODE_STANDARD]
        };
        Ok(json!({
            "sessionId": session_id.as_str(),
            "modeId": mode_id_for_plan(agent.plan_mode_enabled()),
            "availableModes": available_modes,
            "scope": "agent"
        }))
    })
}

fn mode_id_for_plan(plan_enabled: bool) -> &'static str {
    if plan_enabled {
        ACP_MODE_PLAN
    } else {
        ACP_MODE_STANDARD
    }
}

fn parse_acp_mode_id(raw: &str) -> Result<bool, &'static str> {
    match raw {
        ACP_MODE_STANDARD => Ok(false),
        ACP_MODE_PLAN => Ok(true),
        _ => Err("Invalid or unsupported modeId"),
    }
}

fn handle_session_list(
    sessions: &Arc<Mutex<HashSet<SessionId>>>,
    initialized: bool,
    params: &Value,
    response_id: Value,
    has_response_id: bool,
    secrets: Option<&SecretScope>,
) -> Option<Value> {
    method_response(response_id, has_response_id, secrets, || {
        ensure_initialized(initialized)?;
        ensure_object_params(params, &[])?;
        let sessions = sessions
            .lock()
            .map_err(|_| (-32603, "Session registry is unavailable"))?;
        let mut ids = sessions
            .iter()
            .map(|id| id.as_str().to_owned())
            .collect::<Vec<_>>();
        ids.sort_unstable();
        Ok(json!({
            "sessions": ids
                .into_iter()
                .map(|id| json!({ "sessionId": id }))
                .collect::<Vec<_>>()
        }))
    })
}

fn method_response(
    response_id: Value,
    has_response_id: bool,
    secrets: Option<&SecretScope>,
    method: impl FnOnce() -> Result<Value, AcpError>,
) -> Option<Value> {
    let result = method();
    has_response_id.then(|| match result {
        Ok(result) => rpc_result(response_id, result),
        Err((code, message)) => rpc_error(response_id, code, message, None, secrets),
    })
}

fn ensure_initialized(initialized: bool) -> Result<(), AcpError> {
    if initialized {
        Ok(())
    } else {
        Err((-32002, "ACP is not initialized"))
    }
}

fn ensure_object_params(params: &Value, allowed: &[&str]) -> Result<(), AcpError> {
    let Some(params) = params.as_object() else {
        return Err((-32602, "params must be a JSON object"));
    };
    if params.keys().any(|key| !allowed.contains(&key.as_str())) {
        Err((-32602, "params contain unknown keys"))
    } else {
        Ok(())
    }
}

fn validate_acp_model_id(raw: &str) -> Result<String, &'static str> {
    if raw.len() > MAX_ACP_MODEL_ID_BYTES
        || raw
            .chars()
            .any(|character| character.is_control() || is_forbidden_acp_model_char(character))
    {
        return Err("Invalid modelId");
    }
    let trimmed = raw.trim();
    if trimmed.len() > MAX_ACP_MODEL_ID_BYTES
        || trimmed.is_empty()
        || trimmed.chars().any(char::is_whitespace)
    {
        Err("Invalid modelId")
    } else {
        Ok(trimmed.to_owned())
    }
}

fn is_forbidden_acp_model_char(character: char) -> bool {
    matches!(
        character,
        '\u{0085}'
            | '\u{00ad}'
            | '\u{034f}'
            | '\u{061c}'
            | '\u{180e}'
            | '\u{200b}'..='\u{200f}'
            | '\u{2028}'..='\u{202e}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{2069}'
            | '\u{feff}'
            | '\u{e0000}'..='\u{e007f}'
    )
}

/// Validate the `sessionId` string carried by session-scoped methods.
fn required_session_id(params: &Value) -> Result<SessionId, AcpError> {
    let raw_id = params
        .get("sessionId")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or((-32602, "sessionId is required"))?;
    Ok(SessionId(raw_id.to_owned()))
}

/// Resolve a `sessionId` that must be owned by this connection.
fn required_session(
    params: &Value,
    sessions: &Arc<Mutex<HashSet<SessionId>>>,
) -> Result<SessionId, AcpError> {
    let session_id = required_session_id(params)?;
    let sessions = sessions
        .lock()
        .map_err(|_| (-32603, "Session registry is unavailable"))?;
    if sessions.contains(&session_id) {
        Ok(session_id)
    } else {
        Err((-32602, "Unknown sessionId"))
    }
}

fn prompt_text(params: &Value) -> Result<String, String> {
    let prompt = params
        .get("prompt")
        .and_then(Value::as_array)
        .ok_or_else(|| "prompt must be an array of content blocks".to_owned())?;
    let mut text = String::new();
    for block in prompt {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => {
                let Some(fragment) = block.get("text").and_then(Value::as_str) else {
                    return Err("text content blocks require string text".to_owned());
                };
                if text.len().saturating_add(fragment.len()) > MAX_ACP_PROMPT_BYTES {
                    return Err(format!(
                        "prompt exceeds maximum size of {MAX_ACP_PROMPT_BYTES} bytes"
                    ));
                }
                text.push_str(fragment);
            }
            Some(other) => return Err(format!("unsupported prompt content type: {other}")),
            None => return Err("every prompt content block requires a type".to_owned()),
        }
    }
    if text.trim().is_empty() {
        return Err("prompt must contain non-empty text".to_owned());
    }
    Ok(text)
}

const ACP_BUILTIN_SECRET_TRIGGERS: &[&str] = &[
    "-----begin ",
    "sk-",
    "aizasy",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "akia",
    "xox",
    "sk_live_",
    "rk_live_",
    "glpat-",
    "npm_",
    "hf_",
    "eyj",
    "bearer",
];

const ACP_ASSIGNMENT_SECRET_TRIGGERS: &[&str] = &[
    "aws_secret_access_key",
    "private_key",
    "private-key",
    "access_key",
    "access-key",
    "api_key",
    "api-key",
    "password",
    "passwd",
    "secret",
    "token",
    "credential",
    "cookie",
    "key",
    "pass",
    "pw",
];

const ACP_AUTH_SECRET_TRIGGERS: &[&str] = &["authorization:", "bearer", "basic"];

/// Whether a PEM header label is within the redactor's private-key scope.
///
/// Mirrors `-----BEGIN[ A-Z0-9]+PRIVATE KEY(?: BLOCK)?-----` from
/// `hermes-security`'s redactor, where `label` is the text between `-----BEGIN`
/// and the closing `-----` of the header line.
fn pem_label_is_private_key(label: &str) -> bool {
    if !label
        .bytes()
        .all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit() || byte == b' ')
    {
        return false;
    }
    label
        .strip_suffix("PRIVATE KEY BLOCK")
        .or_else(|| label.strip_suffix("PRIVATE KEY"))
        .is_some_and(|prefix| !prefix.is_empty())
}

/// Return the earliest offset of a `-----BEGIN ` marker that must be retained.
///
/// `Redactor` has already removed complete private-key PEM blocks, so any
/// remaining private-key header is incomplete or malformed and is retained
/// until the stream finishes. An incomplete header is retained because it may
/// still grow into a private key. Complete benign headers such as `CERTIFICATE`
/// or `PUBLIC KEY` are skipped so their blocks stream through even when larger
/// than the delta buffer, while later markers in the buffer are still checked.
fn incomplete_pem_block_start(pending: &str) -> Option<usize> {
    let marker = b"-----BEGIN";
    let bytes = pending.as_bytes();
    let mut search = 0;
    while search < bytes.len() {
        let relative_begin = bytes[search..]
            .windows(marker.len())
            .position(|window| window.eq_ignore_ascii_case(marker))?;
        let begin = search + relative_begin;
        let label_start = begin + marker.len();
        let rest = &pending[label_start..];
        let line_end = rest.find(['\r', '\n']).unwrap_or(rest.len());
        let Some(header_close) = rest.find("-----") else {
            if line_end < rest.len() {
                // The line ended without the header's closing delimiter, so
                // this marker can never match the redactor's PEM pattern.
                search = label_start;
                continue;
            }
            return Some(begin);
        };
        if header_close > line_end {
            // The closing delimiter only appears on a later line, which no PEM
            // header can span.
            search = label_start;
            continue;
        }
        if pem_label_is_private_key(&rest[..header_close]) {
            return Some(begin);
        }
        // Resume inside this header so a `-----BEGIN ` marker immediately
        // following the benign one is never skipped.
        search = label_start;
    }
    None
}

fn unterminated_value_tail(value: &str) -> bool {
    let value = value.trim_start();
    let Some(quote) = value
        .chars()
        .next()
        .filter(|character| matches!(character, '"' | '\''))
    else {
        return value.is_empty() || !value.chars().next_back().is_some_and(char::is_whitespace);
    };
    let mut escaped = false;
    for character in value.chars().skip(1) {
        if escaped {
            escaped = false;
        } else if character == '\\' {
            escaped = true;
        } else if character == quote {
            return false;
        }
    }
    true
}

fn has_telegram_token_prefix(token: &str) -> bool {
    let Some((prefix, suffix)) = token.split_once(':') else {
        return false;
    };
    (8..=12).contains(&prefix.len())
        && prefix.bytes().all(|byte| byte.is_ascii_digit())
        && (suffix.starts_with("AA") || "AA".starts_with(suffix))
}

fn token_contains_secret_trigger(lowercase: &str) -> bool {
    ACP_BUILTIN_SECRET_TRIGGERS
        .iter()
        .chain(ACP_ASSIGNMENT_SECRET_TRIGGERS)
        .chain(ACP_AUTH_SECRET_TRIGGERS)
        .any(|trigger| lowercase.contains(trigger))
}

fn token_is_secret_trigger_prefix(lowercase: &str) -> bool {
    ACP_BUILTIN_SECRET_TRIGGERS
        .iter()
        .chain(ACP_ASSIGNMENT_SECRET_TRIGGERS)
        .chain(ACP_AUTH_SECRET_TRIGGERS)
        .any(|trigger| trigger.starts_with(lowercase))
}

fn token_may_extend_secret(token: &str) -> bool {
    let lowercase = token.to_ascii_lowercase();
    if token_contains_secret_trigger(&lowercase) || token_is_secret_trigger_prefix(&lowercase) {
        return true;
    }
    let search_start = lowercase.len().saturating_sub(MAX_ACP_SECRET_TRIGGER_BYTES);
    lowercase
        .char_indices()
        .filter(|(index, _)| *index >= search_start)
        .any(|(index, _)| {
            let suffix = &lowercase[index..];
            suffix.len() >= 2 && token_is_secret_trigger_prefix(suffix)
        })
}

fn acp_secret_tail_start(pending: &str) -> Option<usize> {
    if let Some(start) = incomplete_pem_block_start(pending) {
        return Some(start);
    }
    let token_start = pending
        .char_indices()
        .rev()
        .find_map(|(index, character)| {
            character
                .is_whitespace()
                .then_some(index + character.len_utf8())
        })
        .unwrap_or(0);
    let token = &pending[token_start..];
    if !token.is_empty() && (token_may_extend_secret(token) || has_telegram_token_prefix(token)) {
        return Some(token_start);
    }

    let line_start = pending.rfind('\n').map_or(0, |index| index + 1);
    let line = pending[line_start..].to_ascii_lowercase();
    let mut tail_start = None;
    for trigger in ACP_AUTH_SECRET_TRIGGERS {
        let Some(offset) = line.rfind(trigger) else {
            continue;
        };
        if !unterminated_value_tail(&line[offset + trigger.len()..]) {
            continue;
        }
        tail_start = Some(tail_start.map_or(line_start + offset, |current: usize| {
            current.min(line_start + offset)
        }));
    }
    for trigger in ACP_ASSIGNMENT_SECRET_TRIGGERS {
        let Some(offset) = line.rfind(trigger) else {
            continue;
        };
        let after = &line[offset + trigger.len()..];
        let Some(separator) = after.find([':', '=']) else {
            continue;
        };
        if !unterminated_value_tail(&after[separator + 1..]) {
            continue;
        }
        tail_start = Some(tail_start.map_or(line_start + offset, |current: usize| {
            current.min(line_start + offset)
        }));
    }
    tail_start
}

struct AcpDeltaRedactor {
    pending: String,
    overlap: usize,
    overflowed: bool,
}

impl AcpDeltaRedactor {
    fn new(secrets: Option<&SecretScope>) -> Self {
        let overlap = secrets.map_or(MIN_ACP_DELTA_OVERLAP_BYTES, |scope| {
            scope
                .max_secret_len()
                .clamp(MIN_ACP_DELTA_OVERLAP_BYTES, MAX_ACP_DELTA_OVERLAP_BYTES)
        });
        Self {
            pending: String::new(),
            overlap,
            overflowed: false,
        }
    }

    fn push(&mut self, delta: &str, secrets: Option<&SecretScope>) -> Option<String> {
        if delta.is_empty() || self.overflowed {
            return None;
        }
        self.pending.push_str(delta);
        // Replace every complete credential before choosing a split point. A
        // complete match can otherwise be cut into frames that individually no
        // longer resemble a secret. Incomplete PEM armor is retained instead of
        // being shrunk to a placeholder here, so an unclosed key keeps the
        // buffer above the overflow bound and latches fail-closed below
        // instead of silently shrinking under it.
        let redacted = Redactor::redact_streaming_text(&self.pending, secrets);
        if redacted != self.pending {
            self.pending = redacted;
        }
        // Always retain a full overlap so an incomplete credential split across
        // deltas remains inspectable, and never cut a multi-byte character.
        let mut split = self
            .pending
            .floor_char_boundary(self.pending.len().saturating_sub(self.overlap));
        if let Some(secrets) = secrets {
            split = secrets.clamp_split_for_secrets(&self.pending, split);
        }
        if let Some(tail_start) = acp_secret_tail_start(&self.pending) {
            split = split.min(tail_start);
        }
        if self.pending.len() > MAX_ACP_DELTA_BUFFER_BYTES
            && (split == 0 || self.pending.len().saturating_sub(split) > MAX_ACP_DELTA_BUFFER_BYTES)
        {
            // No safe bounded prefix exists. Drop the unsafe bytes and suppress
            // the rest of this segment instead of emitting raw secret material.
            self.pending.clear();
            self.overflowed = true;
            return Some("[REDACTED]".to_owned());
        }
        if split == 0 {
            return None;
        }
        let split = self.pending.floor_char_boundary(split);
        if split == 0 {
            return None;
        }
        let tail = self.pending.split_off(split);
        let head = std::mem::replace(&mut self.pending, tail);
        let redacted = Redactor::redact_text(&head, secrets);
        (!redacted.is_empty()).then_some(redacted)
    }

    fn finish(&mut self, secrets: Option<&SecretScope>) -> Option<String> {
        let pending = std::mem::take(&mut self.pending);
        if std::mem::take(&mut self.overflowed) {
            return None;
        }
        if pending.is_empty() {
            None
        } else {
            let redacted = Redactor::redact_text(&pending, secrets);
            (!redacted.is_empty()).then_some(redacted)
        }
    }
}

struct AcpSessionUpdates {
    text: AcpDeltaRedactor,
    reasoning: AcpDeltaRedactor,
}

impl AcpSessionUpdates {
    fn new(secrets: Option<&SecretScope>) -> Self {
        Self {
            text: AcpDeltaRedactor::new(secrets),
            reasoning: AcpDeltaRedactor::new(secrets),
        }
    }

    fn push(
        &mut self,
        session_id: &SessionId,
        event: &AgentEvent,
        stream: &mut ReplySegmentTracker,
        reply_prefix: &str,
        secrets: Option<&SecretScope>,
    ) -> Vec<Value> {
        let mut notifications = Vec::new();
        match event {
            AgentEvent::TextDelta { delta } => {
                if let Some(reasoning) = self.flush_reasoning(session_id, secrets) {
                    notifications.push(reasoning);
                }
                if let Some(text) = self.text.push(delta, secrets) {
                    notifications.push(text_notification(session_id, &text, stream, reply_prefix));
                }
            }
            AgentEvent::ReasoningDelta { delta } => {
                if let Some(text) = self.flush_text(session_id, stream, reply_prefix, secrets) {
                    notifications.push(text);
                }
                if let Some(reasoning) = self.reasoning.push(delta, secrets) {
                    notifications.push(reasoning_notification(session_id, &reasoning));
                }
            }
            AgentEvent::ReplySegmentSealed { next_segment, .. } => {
                if let Some(text) = self.flush_text(session_id, stream, reply_prefix, secrets) {
                    notifications.push(text);
                }
                if let Some(reasoning) = self.flush_reasoning(session_id, secrets) {
                    notifications.push(reasoning);
                }
                if let Some(sealed) = stream.seal_before_follow_up(*next_segment) {
                    notifications.push(json!({
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {
                            "sessionId": session_id.as_str(),
                            "update": {
                                "sessionUpdate": "agent_message_complete",
                                "messageId": format!("{reply_prefix}-reply-{}", sealed.sealed_segment),
                                "segment": sealed.sealed_segment,
                                "nextSegment": sealed.next_segment
                            }
                        }
                    }));
                }
            }
            _ => {}
        }
        notifications
    }

    fn finish(
        &mut self,
        session_id: &SessionId,
        stream: &mut ReplySegmentTracker,
        reply_prefix: &str,
        secrets: Option<&SecretScope>,
    ) -> Vec<Value> {
        let mut notifications = Vec::new();
        if let Some(text) = self.flush_text(session_id, stream, reply_prefix, secrets) {
            notifications.push(text);
        }
        if let Some(reasoning) = self.flush_reasoning(session_id, secrets) {
            notifications.push(reasoning);
        }
        notifications
    }

    fn flush_text(
        &mut self,
        session_id: &SessionId,
        stream: &mut ReplySegmentTracker,
        reply_prefix: &str,
        secrets: Option<&SecretScope>,
    ) -> Option<Value> {
        let text = self.text.finish(secrets)?;
        Some(text_notification(session_id, &text, stream, reply_prefix))
    }

    fn flush_reasoning(
        &mut self,
        session_id: &SessionId,
        secrets: Option<&SecretScope>,
    ) -> Option<Value> {
        let reasoning = self.reasoning.finish(secrets)?;
        Some(reasoning_notification(session_id, &reasoning))
    }
}

fn text_notification(
    session_id: &SessionId,
    text: &str,
    stream: &mut ReplySegmentTracker,
    reply_prefix: &str,
) -> Value {
    let streamed = stream.record_delta(text);
    json!({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": session_id.as_str(),
            "update": {
                "sessionUpdate": "agent_message_chunk",
                "messageId": format!("{reply_prefix}-reply-{}", streamed.segment),
                "segment": streamed.segment,
                "offset": streamed.offset,
                "content": { "type": "text", "text": text }
            }
        }
    })
}

fn reasoning_notification(session_id: &SessionId, reasoning: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "method": "session/update",
        "params": {
            "sessionId": session_id.as_str(),
            "update": {
                "sessionUpdate": "agent_thought_chunk",
                "content": { "type": "text", "text": reasoning }
            }
        }
    })
}

async fn write_json_line<W: AsyncWrite + Unpin>(
    writer: &mut BufWriter<W>,
    value: &Value,
) -> HermesResult<()> {
    let encoded = serde_json::to_vec(value)?;
    writer.write_all(&encoded).await?;
    writer.write_all(b"\n").await?;
    writer.flush().await?;
    Ok(())
}

/// Write one JSON-RPC frame while bounding the whole write/flush sequence.
///
/// A client that stops draining its pipe keeps individual writes pending
/// indefinitely. The timeout owns the entire frame write, so the caller can
/// break out of the transport loop and run session cleanup deterministically.
async fn write_json_line_bounded<W: AsyncWrite + Unpin>(
    writer: &mut BufWriter<W>,
    value: &Value,
    timeout: Duration,
) -> HermesResult<()> {
    match tokio::time::timeout(timeout, write_json_line(writer, value)).await {
        Ok(result) => result,
        Err(_) => Err(HermesError::Io(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            "ACP writer timed out",
        ))),
    }
}

fn rpc_result(id: Value, result: Value) -> Value {
    let mut map = serde_json::Map::with_capacity(3);
    map.insert("jsonrpc".to_owned(), Value::String("2.0".to_owned()));
    map.insert("id".to_owned(), id);
    map.insert("result".to_owned(), result);
    Value::Object(map)
}

fn redact_json_with_secrets(value: Value, secrets: Option<&SecretScope>) -> Value {
    if secrets.is_none() {
        return redact_json_value(value);
    }
    match value {
        Value::String(text) => Value::String(Redactor::redact_text(&text, secrets)),
        Value::Array(items) => Value::Array(
            items
                .into_iter()
                .map(|item| redact_json_with_secrets(item, secrets))
                .collect(),
        ),
        Value::Object(map) => Value::Object(
            map.into_iter()
                .map(|(key, value)| {
                    (
                        Redactor::redact_text(&key, secrets),
                        redact_json_with_secrets(value, secrets),
                    )
                })
                .collect(),
        ),
        Value::Null | Value::Bool(_) | Value::Number(_) => value,
    }
}

fn rpc_error(
    id: Value,
    code: i64,
    message: &str,
    data: Option<Value>,
    secrets: Option<&SecretScope>,
) -> Value {
    let message = Redactor::redact_text(message, secrets);
    let mut error = json!({ "code": code, "message": message });
    if let Some(data) = data {
        error["data"] = redact_json_with_secrets(data, secrets);
    }
    let mut map = serde_json::Map::with_capacity(3);
    map.insert("jsonrpc".to_owned(), Value::String("2.0".to_owned()));
    // Ingress rejects secret-bearing string IDs before dispatch, so accepted IDs
    // are echoed verbatim to preserve JSON-RPC correlation on success and error.
    map.insert("id".to_owned(), id);
    map.insert("error".to_owned(), error);
    Value::Object(map)
}

/// One candidate session row considered by the idle ACP sweep.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AcpCandidateSessionRow {
    /// Stored session id the row belongs to.
    pub logical_id: String,
    /// Platform source recorded on the row (`acp`, `local`, ...).
    pub source: String,
    /// Creation source recorded beside the row, when known.
    pub created_source: Option<String>,
    /// Epoch seconds the session ended, when it has ended.
    pub ended_at: Option<i64>,
    /// Serialized handoff receipt naming the live ACP target, when present.
    pub receipt_json: Option<String>,
}

/// The ACP target session named by one receipt, when it still names one.
///
/// Returns `None` for malformed JSON, a non-object `policy`, a
/// `policy.source` other than `acp`, a non-object `entry`, or a missing,
/// non-string, or empty `entry.session_id`.
fn acp_receipt_target(receipt_json: &str) -> Option<String> {
    let value: Value = serde_json::from_str(receipt_json).ok()?;
    let policy = value.get("policy")?.as_object()?;
    if policy.get("source").and_then(Value::as_str) != Some("acp") {
        return None;
    }
    let entry = value.get("entry")?.as_object()?;
    let session_id = entry.get("session_id")?.as_str()?;
    if session_id.is_empty() {
        None
    } else {
        Some(session_id.to_owned())
    }
}

/// Extract `(logical_id, target_session_id)` pairs for one idle ACP sweep.
///
/// A row is a sweep candidate when it came from ACP directly, was created by
/// ACP on the local platform, or is an open legacy local row with no creation
/// source and no end time. Each candidate's receipt is parsed defensively in
/// the same single pass: a malformed or moved receipt skips the row cleanly
/// instead of failing the sweep.
#[must_use]
pub fn extract_acp_idle_sweep_targets(rows: &[AcpCandidateSessionRow]) -> Vec<(String, String)> {
    let mut targets = Vec::new();
    for row in rows {
        let candidate = row.source == "acp"
            || (row.source == "local"
                && (row.created_source.as_deref() == Some("acp")
                    || (row.created_source.is_none() && row.ended_at.is_none())));
        if !candidate {
            continue;
        }
        let Some(receipt_json) = row.receipt_json.as_deref() else {
            continue;
        };
        if let Some(target) = acp_receipt_target(receipt_json) {
            targets.push((row.logical_id.clone(), target));
        }
    }
    targets
}

/// Whether the current receipt still names `expected_target_id` on ACP.
///
/// This is the `require_current_target` re-check between the sweep read and
/// the write: a `/handoff` that retired the receipt or a `/new` that moved it
/// to a fresh target returns `false`, leaving the row open for the next
/// sweep instead of writing over a moved session.
#[must_use]
pub fn receipt_still_names_acp_target(
    current_receipt_json: Option<&str>,
    expected_target_id: &str,
) -> bool {
    if expected_target_id.is_empty() {
        return false;
    }
    let Some(receipt_json) = current_receipt_json else {
        return false;
    };
    acp_receipt_target(receipt_json).is_some_and(|target| target == expected_target_id)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::assert_is_empty, clippy::too_many_lines)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use async_trait::async_trait;
    use hermes_core::TokenUsage;
    use tokio::io::BufReader;
    use tokio::sync::{Notify, watch};

    use super::*;
    use crate::server::{EventSender, TurnOutput};

    #[test]
    fn production_acp_turn_controls_arm_the_compression_hold() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let controls = acp_turn_controls(Arc::clone(&store));
        assert!(controls.compression_hold_gate().is_some());
        // Both the compression-hold gate and durable lost-turn recovery hold
        // clones of the very store the ACP agent persists to.
        assert_eq!(Arc::strong_count(&store), 3);
    }

    #[derive(Clone, Copy)]
    enum ModelFailure {
        Validation,
        Conflict,
    }

    #[derive(Clone, Copy)]
    enum ModeFailure {
        Validation(&'static str),
        Conflict(&'static str),
        Other(&'static str),
    }

    struct RecordingAgent {
        stopped: Arc<Mutex<Vec<String>>>,
        model: Arc<Mutex<String>>,
        model_failure: Arc<Mutex<Option<ModelFailure>>>,
        plan_mode: Arc<AtomicBool>,
        mode_failure: Arc<Mutex<Option<ModeFailure>>>,
        execute_calls: Arc<AtomicUsize>,
        started: Option<Arc<Notify>>,
        hold_prompt: Option<String>,
        emit_delta: Option<String>,
        delay_cancel: bool,
        release: Option<Arc<Notify>>,
    }

    impl RecordingAgent {
        fn new() -> Self {
            Self {
                stopped: Arc::new(Mutex::new(Vec::new())),
                model: Arc::new(Mutex::new("hermes".to_owned())),
                model_failure: Arc::new(Mutex::new(None)),
                plan_mode: Arc::new(AtomicBool::new(false)),
                mode_failure: Arc::new(Mutex::new(None)),
                execute_calls: Arc::new(AtomicUsize::new(0)),
                started: None,
                hold_prompt: None,
                emit_delta: None,
                delay_cancel: false,
                release: None,
            }
        }
    }

    #[async_trait]
    impl GatewayAgent for RecordingAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            prompt: &str,
            events: Option<EventSender>,
            mut cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            self.execute_calls.fetch_add(1, Ordering::SeqCst);
            if self.hold_prompt.as_deref() == Some(prompt) {
                if let (Some(delta), Some(tx)) = (&self.emit_delta, &events) {
                    let _ = tx
                        .send(AgentEvent::TextDelta {
                            delta: delta.clone(),
                        })
                        .await;
                }
                if let Some(started) = &self.started {
                    started.notify_one();
                }
                if self.delay_cancel {
                    if let Some(release) = &self.release {
                        release.notified().await;
                    }
                    return Err(HermesError::Cancelled("cancelled".to_owned()));
                }
                loop {
                    if *cancel.borrow() || cancel.changed().await.is_err() {
                        return Err(HermesError::Cancelled("cancelled".to_owned()));
                    }
                }
            }
            Ok(TurnOutput {
                content: "ok".to_owned(),
                usage: TokenUsage::default(),
                served_model: None,
            })
        }

        fn current_model(&self) -> String {
            self.model.lock().unwrap().clone()
        }

        fn set_model(&self, model: &str) -> HermesResult<()> {
            let failure = *self.model_failure.lock().unwrap();
            if let Some(failure) = failure {
                let message = format!("backend rejected {model}");
                return Err(match failure {
                    ModelFailure::Validation => HermesError::Validation(message),
                    ModelFailure::Conflict => HermesError::Conflict(message),
                });
            }
            *self.model.lock().unwrap() = model.to_owned();
            Ok(())
        }

        fn plan_mode_configured(&self) -> bool {
            true
        }

        fn plan_mode_enabled(&self) -> bool {
            self.plan_mode.load(Ordering::Acquire)
        }

        fn set_plan_mode_enabled(&self, enabled: bool) -> HermesResult<()> {
            let failure = *self.mode_failure.lock().unwrap();
            if let Some(failure) = failure {
                return Err(match failure {
                    ModeFailure::Validation(detail) => {
                        HermesError::Validation(format!("backend rejected {detail}"))
                    }
                    ModeFailure::Conflict(detail) => {
                        HermesError::Conflict(format!("backend rejected {detail}"))
                    }
                    ModeFailure::Other(detail) => {
                        HermesError::Provider(format!("backend rejected {detail}"))
                    }
                });
            }
            self.plan_mode.store(enabled, Ordering::Release);
            Ok(())
        }

        fn stop_session(&self, session_id: &SessionId, _reason: &str) -> HermesResult<usize> {
            self.stopped
                .lock()
                .unwrap()
                .push(session_id.as_str().to_owned());
            Ok(1)
        }
    }

    struct AcpTestContext {
        agent: Arc<dyn GatewayAgent>,
        sessions: Arc<Mutex<HashSet<SessionId>>>,
        pending_sessions: PendingSessions,
        created_sessions_total: usize,
        active_sessions: ActiveSessions,
        controls: Arc<TurnControls>,
        control_slots: ControlSlots,
        cancel_slots: CancelSlots,
        outgoing: mpsc::Sender<Value>,
        outgoing_rx: mpsc::Receiver<Value>,
        tasks: JoinSet<()>,
        initialized: bool,
        secrets: Option<Arc<SecretScope>>,
        control_op_timeout: Duration,
    }

    impl AcpTestContext {
        fn new(agent: Arc<dyn GatewayAgent>) -> Self {
            let (outgoing, outgoing_rx) = mpsc::channel(8);
            Self {
                agent,
                sessions: Arc::new(Mutex::new(HashSet::new())),
                pending_sessions: Arc::new(Mutex::new(HashSet::new())),
                created_sessions_total: 0,
                active_sessions: Arc::new(Mutex::new(HashMap::new())),
                controls: Arc::new(TurnControls::default()),
                control_slots: Arc::new(Semaphore::new(MAX_ACP_CONTROL_WORKERS)),
                cancel_slots: Arc::new(Semaphore::new(MAX_ACP_CONTROL_WORKERS)),
                outgoing,
                outgoing_rx,
                tasks: JoinSet::new(),
                initialized: false,
                secrets: None,
                control_op_timeout: ACP_CONTROL_OP_TIMEOUT,
            }
        }

        async fn request(&mut self, id: Option<i64>, method: &str, params: Value) -> Option<Value> {
            let mut request = json!({
                "jsonrpc": "2.0",
                "method": method,
                "params": params,
            });
            if let Some(id) = id {
                request["id"] = json!(id);
            }
            self.request_value(request).await
        }

        async fn request_value(&mut self, request: Value) -> Option<Value> {
            handle_request_with_control_timeout(
                &request,
                &self.agent,
                &self.sessions,
                &self.pending_sessions,
                &mut self.created_sessions_total,
                &self.active_sessions,
                &self.controls,
                &self.control_slots,
                &self.cancel_slots,
                &self.outgoing,
                self.secrets.as_ref(),
                &mut self.tasks,
                &mut self.initialized,
                self.control_op_timeout,
            )
            .await
        }

        async fn initialize_and_create_session(&mut self) -> String {
            let initialized = self
                .request(Some(0), "initialize", json!({}))
                .await
                .unwrap();
            assert_eq!(
                initialized["result"]["agentCapabilities"]["loadSession"],
                false
            );
            let created = self
                .request(Some(1), "session/new", json!({}))
                .await
                .unwrap();
            created["result"]["sessionId"].as_str().unwrap().to_owned()
        }
    }

    struct DefaultModeAgent;

    #[async_trait]
    impl GatewayAgent for DefaultModeAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Ok(TurnOutput {
                content: String::new(),
                usage: TokenUsage::default(),
                served_model: None,
            })
        }
    }

    struct BufferedEventAgent {
        started: Arc<Notify>,
        delta: String,
    }

    #[async_trait]
    impl GatewayAgent for BufferedEventAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            if let Some(events) = events {
                let _ = events
                    .send(AgentEvent::TextDelta {
                        delta: self.delta.clone(),
                    })
                    .await;
            }
            self.started.notify_one();
            Ok(TurnOutput {
                content: self.delta.clone(),
                usage: TokenUsage::default(),
                served_model: None,
            })
        }

        fn streams_events(&self) -> bool {
            true
        }
    }

    struct StalledControlAgent {
        stall_create: Arc<AtomicBool>,
        stall_cancel: Arc<AtomicBool>,
        release_cancel: Arc<AtomicBool>,
        cancel_finished: Arc<AtomicBool>,
    }

    impl StalledControlAgent {
        fn new() -> Self {
            Self {
                stall_create: Arc::new(AtomicBool::new(false)),
                stall_cancel: Arc::new(AtomicBool::new(false)),
                release_cancel: Arc::new(AtomicBool::new(false)),
                cancel_finished: Arc::new(AtomicBool::new(false)),
            }
        }
    }

    #[async_trait]
    impl GatewayAgent for StalledControlAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Ok(TurnOutput {
                content: String::new(),
                usage: TokenUsage::default(),
                served_model: None,
            })
        }

        async fn create_session(
            &self,
            _session_id: &SessionId,
            _platform: &str,
        ) -> HermesResult<()> {
            if self.stall_create.load(Ordering::Acquire) {
                std::future::pending::<()>().await;
            }
            Ok(())
        }

        fn stop_session(&self, _session_id: &SessionId, _reason: &str) -> HermesResult<usize> {
            if self.stall_cancel.load(Ordering::Acquire) {
                while !self.release_cancel.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(1));
                }
                self.cancel_finished.store(true, Ordering::Release);
            }
            Ok(1)
        }
    }

    struct BlockingCreateAgent {
        fail_create: Arc<AtomicBool>,
        block_create: Arc<AtomicBool>,
        release_create: Arc<AtomicBool>,
        block_delete: Arc<AtomicBool>,
        release_delete: Arc<AtomicBool>,
        create_started: Arc<AtomicUsize>,
        create_finished: Arc<AtomicUsize>,
        stop_calls: Arc<AtomicUsize>,
        delete_calls: Arc<AtomicUsize>,
        cleanup_before_create_finished: Arc<AtomicBool>,
    }

    impl BlockingCreateAgent {
        fn new() -> Self {
            Self {
                fail_create: Arc::new(AtomicBool::new(false)),
                block_create: Arc::new(AtomicBool::new(false)),
                release_create: Arc::new(AtomicBool::new(false)),
                block_delete: Arc::new(AtomicBool::new(false)),
                release_delete: Arc::new(AtomicBool::new(false)),
                create_started: Arc::new(AtomicUsize::new(0)),
                create_finished: Arc::new(AtomicUsize::new(0)),
                stop_calls: Arc::new(AtomicUsize::new(0)),
                delete_calls: Arc::new(AtomicUsize::new(0)),
                cleanup_before_create_finished: Arc::new(AtomicBool::new(false)),
            }
        }

        fn note_cleanup(&self) {
            if self.create_finished.load(Ordering::Acquire) == 0 {
                self.cleanup_before_create_finished
                    .store(true, Ordering::Release);
            }
        }
    }

    impl Drop for BlockingCreateAgent {
        fn drop(&mut self) {
            self.release_create.store(true, Ordering::Release);
            self.release_delete.store(true, Ordering::Release);
        }
    }

    #[async_trait]
    impl GatewayAgent for BlockingCreateAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Ok(TurnOutput {
                content: String::new(),
                usage: TokenUsage::default(),
                served_model: None,
            })
        }

        fn uses_blocking_create_session(&self) -> bool {
            true
        }

        fn create_session_sync(
            &self,
            _session_id: &SessionId,
            _platform: &str,
        ) -> HermesResult<()> {
            self.create_started.fetch_add(1, Ordering::SeqCst);
            if self.block_create.load(Ordering::Acquire) {
                while !self.release_create.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            self.create_finished.fetch_add(1, Ordering::SeqCst);
            if self.fail_create.load(Ordering::Acquire) {
                Err(HermesError::Storage(
                    "synthetic session creation failure".to_owned(),
                ))
            } else {
                Ok(())
            }
        }

        fn delete_session_sync(&self, _session_id: &SessionId) -> HermesResult<bool> {
            self.note_cleanup();
            self.delete_calls.fetch_add(1, Ordering::SeqCst);
            if self.block_delete.load(Ordering::Acquire) {
                while !self.release_delete.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            Ok(true)
        }

        fn stop_session(&self, _session_id: &SessionId, _reason: &str) -> HermesResult<usize> {
            self.note_cleanup();
            self.stop_calls.fetch_add(1, Ordering::SeqCst);
            Ok(0)
        }
    }

    struct AsyncCreateAgent {
        fail_create: Arc<AtomicBool>,
        stop_calls: Arc<AtomicUsize>,
        delete_calls: Arc<AtomicUsize>,
    }

    impl AsyncCreateAgent {
        fn new() -> Self {
            Self {
                fail_create: Arc::new(AtomicBool::new(false)),
                stop_calls: Arc::new(AtomicUsize::new(0)),
                delete_calls: Arc::new(AtomicUsize::new(0)),
            }
        }
    }

    #[async_trait]
    impl GatewayAgent for AsyncCreateAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Ok(TurnOutput {
                content: String::new(),
                usage: TokenUsage::default(),
                served_model: None,
            })
        }

        async fn create_session(
            &self,
            _session_id: &SessionId,
            _platform: &str,
        ) -> HermesResult<()> {
            if self.fail_create.load(Ordering::Acquire) {
                Err(HermesError::Storage(
                    "synthetic async session creation failure".to_owned(),
                ))
            } else {
                Ok(())
            }
        }

        fn stop_session(&self, _session_id: &SessionId, _reason: &str) -> HermesResult<usize> {
            self.stop_calls.fetch_add(1, Ordering::SeqCst);
            Ok(0)
        }

        fn delete_session_sync(&self, _session_id: &SessionId) -> HermesResult<bool> {
            self.delete_calls.fetch_add(1, Ordering::SeqCst);
            Ok(true)
        }
    }

    /// Persists a session and then unwinds, leaving cleanup to the transport.
    /// An optional stall holds the persist-and-panic until released, which
    /// lets tests unwind the task only after the caller has timed out.
    struct PanickingCreateAgent {
        blocking: bool,
        stall_create: Arc<AtomicBool>,
        release_create: Arc<AtomicBool>,
        persisted: Arc<Mutex<HashSet<SessionId>>>,
        stopped: Arc<Mutex<Vec<SessionId>>>,
        deleted: Arc<Mutex<Vec<SessionId>>>,
    }

    impl PanickingCreateAgent {
        fn new(blocking: bool) -> Self {
            Self {
                blocking,
                stall_create: Arc::new(AtomicBool::new(false)),
                release_create: Arc::new(AtomicBool::new(false)),
                persisted: Arc::new(Mutex::new(HashSet::new())),
                stopped: Arc::new(Mutex::new(Vec::new())),
                deleted: Arc::new(Mutex::new(Vec::new())),
            }
        }

        fn persist(&self, session_id: &SessionId) {
            self.persisted.lock().unwrap().insert(session_id.clone());
        }

        fn wait_until_released(&self) {
            while self.stall_create.load(Ordering::Acquire)
                && !self.release_create.load(Ordering::Acquire)
            {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }

    impl Drop for PanickingCreateAgent {
        fn drop(&mut self) {
            self.release_create.store(true, Ordering::Release);
        }
    }

    #[async_trait]
    impl GatewayAgent for PanickingCreateAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Ok(TurnOutput {
                content: String::new(),
                usage: TokenUsage::default(),
                served_model: None,
            })
        }

        fn uses_blocking_create_session(&self) -> bool {
            self.blocking
        }

        async fn create_session(
            &self,
            session_id: &SessionId,
            _platform: &str,
        ) -> HermesResult<()> {
            while self.stall_create.load(Ordering::Acquire)
                && !self.release_create.load(Ordering::Acquire)
            {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            self.persist(session_id);
            panic!("synthetic session creation panic");
        }

        fn create_session_sync(&self, session_id: &SessionId, _platform: &str) -> HermesResult<()> {
            self.wait_until_released();
            self.persist(session_id);
            panic!("synthetic session creation panic");
        }

        fn stop_session(&self, session_id: &SessionId, _reason: &str) -> HermesResult<usize> {
            self.stopped.lock().unwrap().push(session_id.clone());
            Ok(0)
        }

        fn delete_session_sync(&self, session_id: &SessionId) -> HermesResult<bool> {
            self.deleted.lock().unwrap().push(session_id.clone());
            Ok(true)
        }
    }

    struct BlockingCancelAgent {
        cancel: Mutex<Option<watch::Receiver<bool>>>,
        stop_started: Arc<AtomicUsize>,
        release_stop: Arc<AtomicBool>,
        stop_finished: Arc<AtomicUsize>,
        signal_seen: Arc<AtomicBool>,
    }

    impl BlockingCancelAgent {
        fn new() -> Self {
            Self {
                cancel: Mutex::new(None),
                stop_started: Arc::new(AtomicUsize::new(0)),
                release_stop: Arc::new(AtomicBool::new(false)),
                stop_finished: Arc::new(AtomicUsize::new(0)),
                signal_seen: Arc::new(AtomicBool::new(false)),
            }
        }
    }

    #[async_trait]
    impl GatewayAgent for BlockingCancelAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Ok(TurnOutput {
                content: String::new(),
                usage: TokenUsage::default(),
                served_model: None,
            })
        }

        fn stop_session(&self, _session_id: &SessionId, _reason: &str) -> HermesResult<usize> {
            self.stop_started.fetch_add(1, Ordering::SeqCst);
            if self
                .cancel
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|cancel| *cancel.borrow())
            {
                self.signal_seen.store(true, Ordering::Release);
            }
            while !self.release_stop.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(1));
            }
            self.stop_finished.fetch_add(1, Ordering::SeqCst);
            Ok(0)
        }
    }

    #[tokio::test]
    async fn mode_methods_require_initialization_and_owned_sessions() {
        let mut context = AcpTestContext::new(Arc::new(RecordingAgent::new()));
        let get_before = context
            .request(
                Some(10),
                "session/get_mode",
                json!({ "sessionId": "telegram-42" }),
            )
            .await
            .unwrap();
        let set_before = context
            .request(
                Some(11),
                "session/set_mode",
                json!({ "sessionId": "telegram-42", "modeId": "plan" }),
            )
            .await
            .unwrap();
        for response in [get_before, set_before] {
            assert_eq!(response["error"]["code"], -32002);
        }

        let session_id = context.initialize_and_create_session().await;
        let foreign_get = context
            .request(
                Some(12),
                "session/get_mode",
                json!({ "sessionId": "telegram-42" }),
            )
            .await
            .unwrap();
        let foreign_set = context
            .request(
                Some(13),
                "session/set_mode",
                json!({ "sessionId": "telegram-42", "modeId": "plan" }),
            )
            .await
            .unwrap();
        for response in [foreign_get, foreign_set] {
            assert_eq!(response["error"]["code"], -32602);
            assert_eq!(response["error"]["message"], "Unknown sessionId");
        }

        let unknown_get = context
            .request(
                Some(14),
                "session/get_mode",
                json!({ "sessionId": session_id, "extra": true }),
            )
            .await
            .unwrap();
        let unknown_set = context
            .request(
                Some(15),
                "session/set_mode",
                json!({ "sessionId": session_id, "modeId": "plan", "extra": true }),
            )
            .await
            .unwrap();
        for response in [unknown_get, unknown_set] {
            assert_eq!(response["error"]["code"], -32602);
            assert_eq!(response["error"]["message"], "params contain unknown keys");
        }
        assert!(!context.agent.plan_mode_enabled());
    }

    #[tokio::test]
    async fn mode_methods_toggle_and_strictly_validate_mode_ids() {
        let mut context = AcpTestContext::new(Arc::new(RecordingAgent::new()));
        let session_id = context.initialize_and_create_session().await;
        let initial = context
            .request(
                Some(20),
                "session/get_mode",
                json!({ "sessionId": session_id }),
            )
            .await
            .unwrap();
        assert_eq!(initial["result"]["sessionId"], session_id);
        assert_eq!(initial["result"]["modeId"], ACP_MODE_STANDARD);
        assert_eq!(
            initial["result"]["availableModes"],
            json!([ACP_MODE_STANDARD, ACP_MODE_PLAN])
        );
        assert_eq!(initial["result"]["scope"], "agent");

        let plan = context
            .request(
                Some(21),
                "session/set_mode",
                json!({ "sessionId": session_id, "modeId": "plan" }),
            )
            .await
            .unwrap();
        assert_eq!(plan["result"]["modeId"], ACP_MODE_PLAN);
        assert_eq!(plan["result"]["scope"], "agent");
        let current = context
            .request(
                Some(22),
                "session/get_mode",
                json!({ "sessionId": session_id }),
            )
            .await
            .unwrap();
        assert_eq!(current["result"]["modeId"], ACP_MODE_PLAN);

        let standard = context
            .request(
                Some(23),
                "session/set_mode",
                json!({ "sessionId": session_id, "modeId": "standard" }),
            )
            .await
            .unwrap();
        assert_eq!(standard["result"]["modeId"], ACP_MODE_STANDARD);
        assert!(!context.agent.plan_mode_enabled());

        let invalid = [
            json!({ "modeId": "plan" }),
            json!({ "sessionId": session_id }),
            json!({ "sessionId": session_id, "modeId": null }),
            json!({ "sessionId": session_id, "modeId": "" }),
            json!({ "sessionId": session_id, "modeId": "PLAN" }),
            json!({ "sessionId": session_id, "modeId": "admin" }),
            json!({ "sessionId": session_id, "modeId": " plan" }),
            json!({ "sessionId": session_id, "modeId": "plan " }),
            json!({ "sessionId": session_id, "modeId": 123 }),
            json!([]),
        ];
        for (id, params) in (30_i64..).zip(invalid) {
            let rejected = context
                .request(Some(id), "session/set_mode", params)
                .await
                .unwrap();
            assert_eq!(rejected["error"]["code"], -32602, "{rejected}");
        }
        let secret_mode = "sk-invalid-mode-secret-999";
        let secret_rejected = context
            .request(
                Some(49),
                "session/set_mode",
                json!({ "sessionId": session_id, "modeId": secret_mode }),
            )
            .await
            .unwrap();
        assert_eq!(
            secret_rejected["error"]["code"], -32602,
            "{secret_rejected}"
        );
        assert!(
            !secret_rejected.to_string().contains(secret_mode),
            "{secret_rejected}"
        );
        assert!(!context.agent.plan_mode_enabled());
    }

    #[tokio::test]
    async fn mode_methods_hide_backend_errors_and_suppress_notifications() {
        let secret = "sk-acp-mode-secret-42";
        let mut scope = SecretScope::in_memory();
        scope.set("ACP_MODE_SECRET", secret).unwrap();
        let mock = RecordingAgent::new();
        let failure = Arc::clone(&mock.mode_failure);
        let plan_mode = Arc::clone(&mock.plan_mode);
        let mut context = AcpTestContext::new(Arc::new(mock));
        context.secrets = Some(Arc::new(scope));
        let session_id = context.initialize_and_create_session().await;

        for (kind, code, message) in [
            (
                ModeFailure::Validation(secret),
                -32602,
                "Mode switching is not supported",
            ),
            (
                ModeFailure::Conflict(secret),
                -32009,
                "Mode change conflicts with active turn",
            ),
            (ModeFailure::Other(secret), -32603, "Failed to update mode"),
        ] {
            *failure.lock().unwrap() = Some(kind);
            let rejected = context
                .request(
                    Some(code),
                    "session/set_mode",
                    json!({ "sessionId": session_id, "modeId": "plan" }),
                )
                .await
                .unwrap();
            assert_eq!(rejected["error"]["code"], code);
            assert_eq!(rejected["error"]["message"], message);
            assert!(rejected["error"].get("data").is_none());
            assert!(!rejected.to_string().contains(secret), "{rejected}");
            assert!(!rejected.to_string().contains("backend rejected"));
        }
        assert!(!plan_mode.load(Ordering::Acquire));

        *failure.lock().unwrap() = None;
        let set_notification = context
            .request(
                None,
                "session/set_mode",
                json!({ "sessionId": session_id, "modeId": "plan" }),
            )
            .await;
        assert!(set_notification.is_none());
        assert!(plan_mode.load(Ordering::Acquire));
        let get_notification = context
            .request(None, "session/get_mode", json!({ "sessionId": session_id }))
            .await;
        assert!(get_notification.is_none());
    }

    #[tokio::test]
    async fn default_mode_backend_fails_closed() {
        let agent: Arc<dyn GatewayAgent> = Arc::new(DefaultModeAgent);
        let mut context = AcpTestContext::new(Arc::clone(&agent));
        let session_id = context.initialize_and_create_session().await;
        let current = context
            .request(
                Some(49),
                "session/get_mode",
                json!({ "sessionId": session_id }),
            )
            .await
            .unwrap();
        assert_eq!(current["result"]["modeId"], ACP_MODE_STANDARD);
        assert_eq!(
            current["result"]["availableModes"],
            json!([ACP_MODE_STANDARD])
        );
        let rejected = context
            .request(
                Some(50),
                "session/set_mode",
                json!({ "sessionId": session_id, "modeId": "plan" }),
            )
            .await
            .unwrap();
        assert_eq!(rejected["error"]["code"], -32602);
        assert_eq!(
            rejected["error"]["message"],
            "Mode switching is not supported"
        );
        assert!(!agent.plan_mode_enabled());
    }

    #[tokio::test]
    async fn mode_set_rejects_active_turn_and_covers_sibling_and_param_edges() {
        let mut context = AcpTestContext::new(Arc::new(RecordingAgent::new()));
        let first_session = context.initialize_and_create_session().await;
        let second_session = context
            .request(Some(2), "session/new", json!({}))
            .await
            .unwrap()["result"]["sessionId"]
            .as_str()
            .unwrap()
            .to_owned();

        let guard =
            ActiveSessionGuard::acquire(&context.active_sessions, SessionId(first_session.clone()));
        for (id, target) in [(10, &first_session), (11, &second_session)] {
            let conflict = context
                .request(
                    Some(id),
                    "session/set_mode",
                    json!({ "sessionId": target, "modeId": "plan" }),
                )
                .await
                .unwrap();
            assert_eq!(conflict["error"]["code"], -32009, "{conflict}");
            assert_eq!(
                conflict["error"]["message"],
                "Mode change conflicts with active turn"
            );
            assert!(!context.agent.plan_mode_enabled());
        }

        drop(guard);
        assert_eq!(context.active_sessions.lock().unwrap().len(), 0);

        let updated = context
            .request(
                Some(12),
                "session/set_mode",
                json!({ "sessionId": second_session, "modeId": "plan" }),
            )
            .await
            .unwrap();
        assert_eq!(updated["result"]["modeId"], ACP_MODE_PLAN);
        assert!(context.agent.plan_mode_enabled());

        let sibling_read = context
            .request(
                Some(13),
                "session/get_mode",
                json!({ "sessionId": first_session }),
            )
            .await
            .unwrap();
        assert_eq!(sibling_read["result"]["modeId"], ACP_MODE_PLAN);
        assert_eq!(
            sibling_read["result"]["availableModes"],
            json!([ACP_MODE_STANDARD, ACP_MODE_PLAN])
        );

        for (id, bad_params) in [
            (20, Value::Null),
            (21, json!([])),
            (22, json!("not-an-object")),
            (23, json!(42)),
        ] {
            let rejected = context
                .request(Some(id), "session/get_mode", bad_params)
                .await
                .unwrap();
            assert_eq!(rejected["error"]["code"], -32602, "{rejected}");
        }
        let omitted = handle_request(
            &json!({ "jsonrpc": "2.0", "id": 24, "method": "session/get_mode" }),
            &context.agent,
            &context.sessions,
            &context.pending_sessions,
            &mut context.created_sessions_total,
            &context.active_sessions,
            &context.controls,
            &context.control_slots,
            &context.cancel_slots,
            &context.outgoing,
            context.secrets.as_ref(),
            &mut context.tasks,
            &mut context.initialized,
        )
        .await
        .unwrap();
        assert_eq!(omitted["error"]["code"], -32602, "{omitted}");

        let invalid_notification = context
            .request(
                None,
                "session/set_mode",
                json!({ "sessionId": first_session, "modeId": "sk-invalid-notify-secret" }),
            )
            .await;
        assert!(invalid_notification.is_none());
        assert!(context.agent.plan_mode_enabled());
    }

    #[tokio::test]
    async fn model_methods_validate_requests_and_return_only_acp_sessions() {
        let secret = "sk-acp-model-secret-42";
        let mut scope = SecretScope::in_memory();
        scope.set("ACP_MODEL_SECRET", secret).unwrap();
        let mock = RecordingAgent::new();
        let failure = Arc::clone(&mock.model_failure);
        let agent: Arc<dyn GatewayAgent> = Arc::new(mock);
        let sessions = Arc::new(Mutex::new(HashSet::new()));
        let pending_sessions: PendingSessions = Arc::new(Mutex::new(HashSet::new()));
        let active_sessions: ActiveSessions = Arc::new(Mutex::new(HashMap::new()));
        let controls = Arc::new(TurnControls::default());
        let control_slots: ControlSlots = Arc::new(Semaphore::new(MAX_ACP_CONTROL_WORKERS));
        let cancel_slots: CancelSlots = Arc::new(Semaphore::new(MAX_ACP_CONTROL_WORKERS));
        let set = |initialized, params: &Value, id: Value, respond: bool| {
            handle_set_model(
                &agent,
                &sessions,
                &active_sessions,
                initialized,
                params,
                id,
                respond,
                Some(&scope),
            )
        };
        let get = |initialized, params: &Value, id: Value, respond: bool| {
            handle_get_model(
                &agent,
                &sessions,
                initialized,
                params,
                id,
                respond,
                Some(&scope),
            )
        };
        let list = |initialized, params: &Value, id: Value, respond: bool| {
            handle_session_list(&sessions, initialized, params, id, respond, Some(&scope))
        };

        let uninitialized = [
            set(
                false,
                &json!({ "sessionId": "telegram-42", "modelId": "model" }),
                json!(1),
                true,
            )
            .unwrap(),
            get(
                false,
                &json!({ "sessionId": "telegram-42" }),
                json!(2),
                true,
            )
            .unwrap(),
            list(false, &json!({}), json!(3), true).unwrap(),
        ];
        for response in uninitialized {
            assert_eq!(response["error"]["code"], -32002);
        }
        for response in [
            set(
                true,
                &json!({ "sessionId": "telegram-42", "modelId": "model" }),
                json!(4),
                true,
            )
            .unwrap(),
            get(true, &json!({ "sessionId": "telegram-42" }), json!(5), true).unwrap(),
        ] {
            assert_eq!(response["error"]["code"], -32602);
        }

        let empty = list(true, &json!({}), json!(6), true).unwrap();
        assert_eq!(empty["result"]["sessions"].as_array().unwrap().len(), 0);
        let mut session_ids = Vec::new();
        let mut created_sessions_total = 0_usize;
        for id in 7..9 {
            let created = handle_new_session(
                &agent,
                &sessions,
                &pending_sessions,
                &mut created_sessions_total,
                &active_sessions,
                &controls,
                &control_slots,
                &cancel_slots,
                0,
                true,
                &json!({}),
                json!(id),
                true,
                None,
                ACP_CONTROL_OP_TIMEOUT,
            )
            .await
            .unwrap();
            session_ids.push(created["result"]["sessionId"].as_str().unwrap().to_owned());
        }
        let owned = session_ids[0].clone();
        let listed = list(true, &json!({}), json!(9), true).unwrap();
        let actual = listed["result"]["sessions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry["sessionId"].as_str().unwrap().to_owned())
            .collect::<Vec<_>>();
        let mut expected = session_ids.clone();
        expected.sort_unstable();
        assert_eq!(actual, expected);

        let oversized = "x".repeat(MAX_ACP_MODEL_ID_BYTES + 1);
        let invalid = [
            json!({ "sessionId": owned }),
            json!({ "sessionId": owned, "modelId": null }),
            json!({ "sessionId": owned, "modelId": "" }),
            json!({ "sessionId": owned, "modelId": "bad model" }),
            json!({ "sessionId": owned, "modelId": oversized }),
            json!({ "sessionId": owned, "modelId": "bad\u{0007}" }),
            json!({ "sessionId": owned, "modelId": "bad\u{202e}" }),
            json!({ "sessionId": owned, "modelId": "bad\u{e0001}" }),
            json!({ "sessionId": owned, "modelId": "valid", "extra": true }),
            json!([]),
        ];
        for (index, params) in invalid.into_iter().enumerate() {
            let rejected = set(true, &params, json!(20 + index), true).unwrap();
            assert_eq!(rejected["error"]["code"], -32602, "{rejected}");
        }
        let unknown = get(
            true,
            &json!({ "sessionId": owned, "extra": true }),
            json!(30),
            true,
        )
        .unwrap();
        assert_eq!(unknown["error"]["code"], -32602);
        assert_eq!(
            list(true, &json!({ "extra": true }), json!(31), true).unwrap()["error"]["code"],
            -32602
        );

        let accepted = set(
            true,
            &json!({ "sessionId": owned, "modelId": secret }),
            json!(40),
            true,
        )
        .unwrap();
        assert_eq!(accepted["result"]["sessionId"], owned);
        assert_eq!(accepted["result"]["scope"], "agent");
        let redacted = accepted["result"]["modelId"].as_str().unwrap();
        assert!(redacted.contains("[REDACTED]"), "{accepted}");
        assert!(!redacted.contains(secret), "{accepted}");
        let current = get(true, &json!({ "sessionId": owned }), json!(41), true).unwrap();
        assert_eq!(current["result"]["modelId"], redacted);
        assert_eq!(current["result"]["scope"], "agent");
        assert_eq!(agent.current_model(), secret);

        for (kind, code, message) in [
            (
                ModelFailure::Validation,
                -32602,
                "Invalid or unsupported modelId",
            ),
            (ModelFailure::Conflict, -32009, "Model switch conflict"),
        ] {
            *failure.lock().unwrap() = Some(kind);
            let rejected = set(
                true,
                &json!({ "sessionId": owned, "modelId": secret }),
                json!(code),
                true,
            )
            .unwrap();
            assert_eq!(rejected["error"]["code"], code);
            assert_eq!(rejected["error"]["message"], message);
            assert!(!rejected.to_string().contains(secret), "{rejected}");
        }

        *failure.lock().unwrap() = None;
        assert!(
            set(
                true,
                &json!({ "sessionId": owned, "modelId": "notification-model" }),
                Value::Null,
                false,
            )
            .is_none()
        );
        assert!(list(true, &json!({}), Value::Null, false).is_none());
        let current = get(true, &json!({ "sessionId": owned }), json!(50), true).unwrap();
        assert_eq!(current["result"]["modelId"], "notification-model");
    }

    #[tokio::test]
    async fn set_model_rejects_active_turn_and_succeeds_once_idle() {
        let mut context = AcpTestContext::new(Arc::new(RecordingAgent::new()));
        let first_session = context.initialize_and_create_session().await;
        let second_session = context
            .request(Some(2), "session/new", json!({}))
            .await
            .unwrap()["result"]["sessionId"]
            .as_str()
            .unwrap()
            .to_owned();

        let guard = ActiveSessionGuard::acquire(&context.active_sessions, SessionId(first_session));
        let conflict = context
            .request(
                Some(10),
                "session/set_model",
                json!({ "sessionId": second_session, "modelId": "next-model" }),
            )
            .await
            .unwrap();
        assert_eq!(conflict["error"]["code"], -32009, "{conflict}");
        assert_eq!(
            conflict["error"]["message"],
            "Model switch conflicts with active turn"
        );
        assert_eq!(context.agent.current_model(), "hermes");

        drop(guard);
        let updated = context
            .request(
                Some(11),
                "session/set_model",
                json!({ "sessionId": second_session, "modelId": "next-model" }),
            )
            .await
            .unwrap();
        assert_eq!(updated["result"]["modelId"], "next-model");
        assert_eq!(updated["result"]["scope"], "agent");
        assert_eq!(context.agent.current_model(), "next-model");
    }

    #[tokio::test]
    async fn session_cancel_requires_initialize_and_owned_session() {
        let agent = Arc::new(RecordingAgent::new());
        let stopped = Arc::clone(&agent.stopped);
        let (client, server) = tokio::io::duplex(16 * 1024);
        let (c_read, mut c_write) = tokio::io::split(client);
        let (s_read, s_write) = tokio::io::split(server);
        let mut lines = BufReader::new(c_read).lines();
        let task = tokio::spawn(serve_acp_io_inner(
            BufReader::new(s_read),
            s_write,
            agent,
            Arc::new(TurnControls::default()),
            None,
        ));

        // 1. Uninitialized cancel request is rejected without calling stop_session.
        c_write
            .write_all(
                br#"{"jsonrpc":"2.0","id":1,"method":"session/cancel","params":{"sessionId":"telegram-42"}}"#,
            )
            .await
            .unwrap();
        c_write.write_all(b"\n").await.unwrap();
        let resp: Value = serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(resp["id"], 1);
        assert_eq!(resp["error"]["code"], -32002);
        assert!(stopped.lock().unwrap().is_empty());

        // Uninitialized session/prompt is also rejected with -32002.
        c_write
            .write_all(
                br#"{"jsonrpc":"2.0","id":11,"method":"session/prompt","params":{"sessionId":"telegram-42","prompt":[{"type":"text","text":"hi"}]}}"#,
            )
            .await
            .unwrap();
        c_write.write_all(b"\n").await.unwrap();
        let prompt_resp: Value =
            serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(prompt_resp["id"], 11);
        assert_eq!(prompt_resp["error"]["code"], -32002);

        // Also rejected when sent as a notification without id.
        c_write
            .write_all(
                br#"{"jsonrpc":"2.0","method":"session/cancel","params":{"sessionId":"telegram-42"}}"#,
            )
            .await
            .unwrap();
        c_write.write_all(b"\n").await.unwrap();

        // 2. Initialize, then attempt to cancel a foreign sessionId.
        c_write
            .write_all(br#"{"jsonrpc":"2.0","id":2,"method":"initialize","params":{}}"#)
            .await
            .unwrap();
        c_write.write_all(b"\n").await.unwrap();
        let init: Value = serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(init["id"], 2);
        assert!(init.get("result").is_some());

        c_write
            .write_all(
                br#"{"jsonrpc":"2.0","id":3,"method":"session/cancel","params":{"sessionId":"telegram-42"}}"#,
            )
            .await
            .unwrap();
        c_write.write_all(b"\n").await.unwrap();
        let foreign: Value =
            serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(foreign["id"], 3);
        assert_eq!(foreign["error"]["code"], -32602);
        assert!(stopped.lock().unwrap().is_empty());

        // 3. Create an owned session and verify cancel succeeds.
        c_write
            .write_all(br#"{"jsonrpc":"2.0","id":4,"method":"session/new","params":{}}"#)
            .await
            .unwrap();
        c_write.write_all(b"\n").await.unwrap();
        let created: Value =
            serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
        let sid = created["result"]["sessionId"].as_str().unwrap().to_owned();
        let cancel_owned = json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "session/cancel",
            "params": { "sessionId": sid }
        });
        c_write
            .write_all(format!("{cancel_owned}\n").as_bytes())
            .await
            .unwrap();
        let ok: Value = serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(ok["id"], 5);
        assert!(ok.get("result").is_some());
        assert_eq!(stopped.lock().unwrap().as_slice(), &[sid]);

        c_write.shutdown().await.unwrap();
        task.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn session_cancel_without_active_claim_does_not_latch_a_pending_stop() {
        // Upstream `2cfcf478bdb` parity: a pending Stop must only match an actively
        // claimed turn. Cancelling with nothing running still reaches lineage
        // cancellation (`stop_session`), but the controls match no claim, so nothing
        // is latched that a later prompt could settle as `cancelled`.
        let agent = Arc::new(RecordingAgent::new());
        let execute_calls = Arc::clone(&agent.execute_calls);
        let stopped = Arc::clone(&agent.stopped);
        let mut context = AcpTestContext::new(agent);
        let session_id = context.initialize_and_create_session().await;

        let cancelled = context
            .request(
                Some(2),
                "session/cancel",
                json!({ "sessionId": session_id }),
            )
            .await
            .unwrap();
        assert_eq!(cancelled["result"], json!({}));
        assert_eq!(
            stopped.lock().unwrap().as_slice(),
            std::slice::from_ref(&session_id)
        );
        assert!(
            !context
                .controls
                .has_active_turn(&SessionId(session_id.clone()))
        );

        let prompt = context
            .request(
                Some(3),
                "session/prompt",
                json!({
                    "sessionId": session_id,
                    "prompt": [{ "type": "text", "text": "run" }]
                }),
            )
            .await;
        assert!(prompt.is_none());
        while let Some(result) = context.tasks.join_next().await {
            result.unwrap();
        }

        // The next turn executes normally and settles `end_turn`: the earlier Stop
        // left no pending latch behind. Session-update notifications may precede
        // the response, so drain until the prompt reply arrives.
        assert_eq!(execute_calls.load(Ordering::SeqCst), 1);
        let response = context.outgoing_rx.recv().await.unwrap();
        let response = skip_session_updates(&mut context, response).await;
        assert_eq!(response["result"]["stopReason"], "end_turn");
    }

    #[tokio::test]
    async fn stop_latched_for_claimed_turn_before_execution_interrupts_the_turn() {
        // Upstream `6809a32bba1` parity: a Stop latched while a deferred-cancel
        // turn is claimed, but not yet executing, must interrupt that turn.
        // `session/prompt` claims its turn slot synchronously before the prompt
        // task is spawned, and `handle_request` never yields in between, so the
        // spawned task has not been polled yet when the request returns. Mirroring
        // `handle_cancel`'s `cancel_session` (lineage stop + claim-scoped latch)
        // here reproduces the deferred-cancel window deterministically.
        let agent = Arc::new(RecordingAgent::new());
        let execute_calls = Arc::clone(&agent.execute_calls);
        let stopped = Arc::clone(&agent.stopped);
        let mut context = AcpTestContext::new(agent);
        let session_id = context.initialize_and_create_session().await;

        let prompt = context
            .request(
                Some(2),
                "session/prompt",
                json!({
                    "sessionId": session_id,
                    "prompt": [{ "type": "text", "text": "run" }]
                }),
            )
            .await;
        assert!(prompt.is_none());

        assert!(
            cancel_session(
                &context.agent,
                &context.controls,
                &SessionId(session_id.clone())
            )
            .unwrap()
        );
        assert_eq!(stopped.lock().unwrap().as_slice(), &[session_id]);

        while let Some(result) = context.tasks.join_next().await {
            result.unwrap();
        }

        // The latched Stop interrupted the claimed turn before execution: the agent
        // never saw the prompt, and the turn settles `cancelled` instead of
        // `end_turn`.
        assert_eq!(execute_calls.load(Ordering::SeqCst), 0);
        let response = context.outgoing_rx.recv().await.unwrap();
        let response = skip_session_updates(&mut context, response).await;
        assert_eq!(response["result"]["stopReason"], "cancelled");
    }

    /// Drain buffered `session/update` notifications until the prompt reply arrives.
    async fn skip_session_updates(context: &mut AcpTestContext, message: Value) -> Value {
        let mut message = message;
        while message
            .pointer("/result/stopReason")
            .and_then(Value::as_str)
            .is_none()
        {
            assert_eq!(message["method"], "session/update", "{message}");
            message = context.outgoing_rx.recv().await.unwrap();
        }
        message
    }

    #[tokio::test]
    async fn initialize_advertises_session_close_capability() {
        let mut context = AcpTestContext::new(Arc::new(RecordingAgent::new()));
        let response = context
            .request(Some(1), "initialize", json!({}))
            .await
            .unwrap();
        assert_eq!(
            response["result"]["agentCapabilities"]["sessionCapabilities"]["close"],
            json!({})
        );
        assert_eq!(
            response["result"]["agentCapabilities"]["loadSession"],
            false
        );
        assert_eq!(
            response["result"]["agentCapabilities"]["promptCapabilities"]["image"],
            false
        );
        assert_eq!(response["result"]["protocolVersion"], 1);
        assert_eq!(response["result"]["serverInfo"]["name"], "hermes-agent");
    }

    #[tokio::test]
    async fn session_close_cancels_active_turn_and_frees_session_slot() {
        let started = Arc::new(Notify::new());
        let mut agent = RecordingAgent::new();
        agent.started = Some(Arc::clone(&started));
        agent.hold_prompt = Some("park".to_owned());
        let stopped = Arc::clone(&agent.stopped);
        let mut context = AcpTestContext::new(Arc::new(agent));
        let session_id = context.initialize_and_create_session().await;
        let session_key = SessionId(session_id.clone());

        {
            let mut registry = context.sessions.lock().unwrap();
            for index in 0..(MAX_ACP_SESSIONS - registry.len()) {
                registry.insert(SessionId(format!("filler-{index}")));
            }
            assert_eq!(registry.len(), MAX_ACP_SESSIONS);
        }
        let over_cap = context
            .request(Some(2), "session/new", json!({}))
            .await
            .unwrap();
        assert_eq!(over_cap["error"]["code"], -32029);

        let prompt = context
            .request(
                Some(3),
                "session/prompt",
                json!({
                    "sessionId": session_id,
                    "prompt": [{ "type": "text", "text": "park" }]
                }),
            )
            .await;
        assert!(prompt.is_none());
        tokio::time::timeout(Duration::from_secs(2), started.notified())
            .await
            .unwrap();
        assert_eq!(
            context.active_sessions.lock().unwrap().get(&session_key),
            Some(&1)
        );

        let closed = context
            .request(Some(4), "session/close", json!({ "sessionId": session_id }))
            .await
            .unwrap();
        assert_eq!(closed["result"], json!({}));
        assert_eq!(context.sessions.lock().unwrap().len(), MAX_ACP_SESSIONS - 1);
        assert!(!context.sessions.lock().unwrap().contains(&session_key));
        assert_eq!(
            stopped.lock().unwrap().as_slice(),
            std::slice::from_ref(&session_id)
        );

        while let Some(result) = context.tasks.join_next().await {
            result.unwrap();
        }
        assert!(context.active_sessions.lock().unwrap().is_empty());

        let replacement = context
            .request(Some(5), "session/new", json!({}))
            .await
            .unwrap();
        assert!(replacement.get("result").is_some(), "{replacement}");
        assert_eq!(context.sessions.lock().unwrap().len(), MAX_ACP_SESSIONS);
    }

    #[tokio::test]
    async fn closed_sessions_with_in_flight_turns_keep_the_session_cap() {
        let started = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let mut agent = RecordingAgent::new();
        agent.started = Some(Arc::clone(&started));
        agent.hold_prompt = Some("park".to_owned());
        agent.delay_cancel = true;
        agent.release = Some(Arc::clone(&release));
        let mut context = AcpTestContext::new(Arc::new(agent));
        let session_id = context.initialize_and_create_session().await;
        let session_key = SessionId(session_id.clone());

        {
            let mut registry = context.sessions.lock().unwrap();
            for index in 0..(MAX_ACP_SESSIONS - registry.len()) {
                registry.insert(SessionId(format!("filler-{index}")));
            }
        }
        let prompt = context
            .request(
                Some(2),
                "session/prompt",
                json!({
                    "sessionId": session_id,
                    "prompt": [{ "type": "text", "text": "park" }]
                }),
            )
            .await;
        assert!(prompt.is_none());
        tokio::time::timeout(Duration::from_secs(2), started.notified())
            .await
            .unwrap();

        let closed = context
            .request(Some(3), "session/close", json!({ "sessionId": session_id }))
            .await
            .unwrap();
        assert_eq!(closed["result"], json!({}));
        assert_eq!(context.sessions.lock().unwrap().len(), MAX_ACP_SESSIONS - 1);
        assert_eq!(
            context.active_sessions.lock().unwrap().get(&session_key),
            Some(&1)
        );
        assert_eq!(context.tasks.len(), 1);

        let rejected = context
            .request(Some(4), "session/new", json!({}))
            .await
            .unwrap();
        assert_eq!(rejected["error"]["code"], -32029, "{rejected}");

        release.notify_one();
        while let Some(result) = context.tasks.join_next().await {
            result.unwrap();
        }
        assert!(context.active_sessions.lock().unwrap().is_empty());

        let replacement = context
            .request(Some(5), "session/new", json!({}))
            .await
            .unwrap();
        assert!(replacement.get("result").is_some(), "{replacement}");
        assert_eq!(context.sessions.lock().unwrap().len(), MAX_ACP_SESSIONS);
    }

    #[tokio::test]
    async fn close_returns_at_once_while_a_finished_prompt_still_holds_its_guard() {
        // A finished prompt that has not handed over its last messages yet still
        // lists itself against the session. Closing the session must not wait
        // for that prompt to let go: its turn already ended.
        let agent = RecordingAgent::new();
        let stopped = Arc::clone(&agent.stopped);
        let mut context = AcpTestContext::new(Arc::new(agent));
        let session_id = context.initialize_and_create_session().await;
        let session_key = SessionId(session_id.clone());
        // A full writer queue parks the finished prompt behind its last sends.
        for index in 0..8 {
            context
                .outgoing
                .send(json!({ "filler": index }))
                .await
                .unwrap();
        }
        let prompt = context
            .request(
                Some(2),
                "session/prompt",
                json!({
                    "sessionId": session_id,
                    "prompt": [{ "type": "text", "text": "finish" }]
                }),
            )
            .await;
        assert!(prompt.is_none());
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        while context.controls.has_active_turn(&session_key) {
            assert!(
                tokio::time::Instant::now() < deadline,
                "the turn must end on its own"
            );
            tokio::task::yield_now().await;
        }
        assert_eq!(context.tasks.len(), 1, "the finished prompt still runs");
        assert_eq!(
            context.active_sessions.lock().unwrap().get(&session_key),
            Some(&1),
            "and still holds the session while it waits to write"
        );

        let close_started = tokio::time::Instant::now();
        let closed = tokio::time::timeout(
            Duration::from_secs(2),
            context.request(Some(3), "session/close", json!({ "sessionId": session_id })),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(closed["result"], json!({}));
        assert!(
            close_started.elapsed() < Duration::from_secs(2),
            "close must not wait for the parked prompt"
        );
        assert!(!context.sessions.lock().unwrap().contains(&session_key));
        assert_eq!(
            stopped.lock().unwrap().as_slice(),
            std::slice::from_ref(&session_id)
        );
        assert_eq!(
            context.tasks.len(),
            1,
            "close returned before the prompt task finished"
        );

        // Free the parked prompt: it hands over its reply and only then lets
        // the session go.
        tokio::time::timeout(Duration::from_secs(5), async {
            while !context.tasks.is_empty() {
                tokio::select! {
                    message = context.outgoing_rx.recv() => {
                        assert!(message.is_some(), "the writer closed before the prompt finished");
                    }
                    joined = context.tasks.join_next() => {
                        joined.unwrap().unwrap();
                    }
                }
            }
        })
        .await
        .unwrap();
        assert!(context.active_sessions.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn task_capacity_rejects_new_sessions_and_prompts() {
        let mut context = AcpTestContext::new(Arc::new(RecordingAgent::new()));
        let session_id = context.initialize_and_create_session().await;
        for _ in 0..MAX_ACP_SESSIONS {
            context.tasks.spawn(async {});
        }
        assert_eq!(context.tasks.len(), MAX_ACP_SESSIONS);

        let rejected_session = context
            .request(Some(2), "session/new", json!({}))
            .await
            .unwrap();
        assert_eq!(
            rejected_session["error"]["code"], -32029,
            "{rejected_session}"
        );

        let rejected_turn = context
            .request(
                Some(3),
                "session/prompt",
                json!({
                    "sessionId": session_id,
                    "prompt": [{ "type": "text", "text": "blocked" }]
                }),
            )
            .await
            .unwrap();
        assert_eq!(rejected_turn["error"]["code"], -32029, "{rejected_turn}");
        assert_eq!(
            rejected_turn["error"]["message"],
            "Too many active ACP turns"
        );

        while let Some(result) = context.tasks.join_next().await {
            result.unwrap();
        }
        assert!(context.active_sessions.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn session_close_is_idempotent_and_never_cancels_foreign_sessions() {
        let started = Arc::new(Notify::new());
        let mut agent = RecordingAgent::new();
        agent.started = Some(Arc::clone(&started));
        agent.hold_prompt = Some("park".to_owned());
        let stopped = Arc::clone(&agent.stopped);
        let agent: Arc<dyn GatewayAgent> = Arc::new(agent);

        let mut caller = AcpTestContext::new(Arc::clone(&agent));
        let mut owner = AcpTestContext::new(agent);
        let caller_session = caller.initialize_and_create_session().await;
        let owner_session = owner.initialize_and_create_session().await;
        let owner_key = SessionId(owner_session.clone());

        let prompt = owner
            .request(
                Some(2),
                "session/prompt",
                json!({
                    "sessionId": owner_session,
                    "prompt": [{ "type": "text", "text": "park" }]
                }),
            )
            .await;
        assert!(prompt.is_none());
        tokio::time::timeout(Duration::from_secs(2), started.notified())
            .await
            .unwrap();

        for (id, target) in (10_i64..).zip([owner_session.as_str(), "never-created"]) {
            let closed = caller
                .request(Some(id), "session/close", json!({ "sessionId": target }))
                .await
                .unwrap();
            assert_eq!(closed["result"], json!({}), "{closed}");
        }
        assert!(stopped.lock().unwrap().is_empty());
        assert!(owner.sessions.lock().unwrap().contains(&owner_key));
        assert_eq!(
            owner.active_sessions.lock().unwrap().get(&owner_key),
            Some(&1)
        );
        assert!(
            caller
                .sessions
                .lock()
                .unwrap()
                .contains(&SessionId(caller_session.clone()))
        );

        let closed = caller
            .request(
                Some(20),
                "session/close",
                json!({ "sessionId": caller_session }),
            )
            .await
            .unwrap();
        assert_eq!(closed["result"], json!({}));
        assert_eq!(
            stopped.lock().unwrap().as_slice(),
            std::slice::from_ref(&caller_session)
        );
        assert!(owner.sessions.lock().unwrap().contains(&owner_key));

        let closed_again = caller
            .request(
                Some(21),
                "session/close",
                json!({ "sessionId": caller_session }),
            )
            .await
            .unwrap();
        assert_eq!(closed_again["result"], json!({}));
        assert_eq!(
            stopped.lock().unwrap().as_slice(),
            std::slice::from_ref(&caller_session)
        );

        let owner_closed = owner
            .request(
                Some(3),
                "session/close",
                json!({ "sessionId": owner_session }),
            )
            .await
            .unwrap();
        assert_eq!(owner_closed["result"], json!({}));
        assert_eq!(
            stopped.lock().unwrap().as_slice(),
            &[caller_session, owner_session.clone()]
        );
        while let Some(result) = owner.tasks.join_next().await {
            result.unwrap();
        }
        assert!(owner.active_sessions.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn session_close_rejects_missing_or_invalid_session_id() {
        let mut context = AcpTestContext::new(Arc::new(RecordingAgent::new()));
        let uninitialized = context
            .request(
                Some(0),
                "session/close",
                json!({ "sessionId": "telegram-42" }),
            )
            .await
            .unwrap();
        assert_eq!(uninitialized["error"]["code"], -32002);

        let session_id = context.initialize_and_create_session().await;
        let invalid = [
            json!({}),
            json!({ "sessionId": null }),
            json!({ "sessionId": "" }),
            json!({ "sessionId": 42 }),
            json!({ "sessionId": ["array"] }),
            json!([]),
            Value::Null,
        ];
        for (id, params) in (30_i64..).zip(invalid) {
            let rejected = context
                .request(Some(id), "session/close", params)
                .await
                .unwrap();
            assert_eq!(rejected["error"]["code"], -32602, "{rejected}");
            assert_eq!(rejected["error"]["message"], "sessionId is required");
        }
        assert!(
            context
                .sessions
                .lock()
                .unwrap()
                .contains(&SessionId(session_id))
        );
    }

    #[tokio::test]
    async fn session_close_retains_ownership_when_cancellation_slots_are_exhausted() {
        let agent = RecordingAgent::new();
        let stopped = Arc::clone(&agent.stopped);
        let mut context = AcpTestContext::new(Arc::new(agent));
        context.cancel_slots = Arc::new(Semaphore::new(1));
        let session_id = context.initialize_and_create_session().await;
        let session_key = SessionId(session_id.clone());
        let held = Arc::clone(&context.cancel_slots)
            .try_acquire_owned()
            .unwrap();

        let busy = context
            .request(
                Some(2),
                "session/close",
                json!({ "sessionId": session_id.as_str() }),
            )
            .await
            .unwrap();
        assert_eq!(busy["error"]["code"], -32029, "{busy}");
        assert!(context.sessions.lock().unwrap().contains(&session_key));
        assert!(stopped.lock().unwrap().is_empty());

        drop(held);
        let closed = context
            .request(
                Some(3),
                "session/close",
                json!({ "sessionId": session_id.as_str() }),
            )
            .await
            .unwrap();
        assert_eq!(closed["result"], json!({}));
        assert!(!context.sessions.lock().unwrap().contains(&session_key));
        assert_eq!(
            stopped.lock().unwrap().as_slice(),
            std::slice::from_ref(&session_id)
        );
    }

    #[tokio::test]
    async fn oversized_newline_less_line_is_rejected_without_buffering_past_cap() {
        let agent = Arc::new(RecordingAgent::new());
        let (client, server) = tokio::io::duplex(64 * 1024);
        let (c_read, mut c_write) = tokio::io::split(client);
        let (s_read, s_write) = tokio::io::split(server);
        let mut lines = BufReader::new(c_read).lines();
        let task = tokio::spawn(serve_acp_io_inner(
            BufReader::new(s_read),
            s_write,
            agent,
            Arc::new(TurnControls::default()),
            None,
        ));

        let writer_task = tokio::spawn(async move {
            let chunk = vec![b'a'; 16 * 1024];
            for _ in 0..80 {
                if c_write.write_all(&chunk).await.is_err() {
                    break;
                }
            }
            let _ = c_write.shutdown().await;
        });

        let resp_line = tokio::time::timeout(Duration::from_secs(2), lines.next_line())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let resp: Value = serde_json::from_str(&resp_line).unwrap();
        assert_eq!(resp["error"]["code"], -32600);
        assert!(
            resp["error"]["data"]
                .as_str()
                .unwrap()
                .contains("maximum size")
        );
        // Server closes cleanly after rejecting the oversized frame.
        assert!(
            tokio::time::timeout(Duration::from_secs(2), lines.next_line())
                .await
                .unwrap()
                .unwrap()
                .is_none()
        );
        task.await.unwrap().unwrap();
        let _ = writer_task.await;
    }

    #[tokio::test]
    async fn session_cap_and_prompt_size_cap_are_enforced() {
        let agent = Arc::new(RecordingAgent::new());
        let (client, server) = tokio::io::duplex(64 * 1024);
        let (c_read, mut c_write) = tokio::io::split(client);
        let (s_read, s_write) = tokio::io::split(server);
        let mut lines = BufReader::new(c_read).lines();
        let task = tokio::spawn(serve_acp_io_inner(
            BufReader::new(s_read),
            s_write,
            agent,
            Arc::new(TurnControls::default()),
            None,
        ));

        c_write
            .write_all(br#"{"jsonrpc":"2.0","id":0,"method":"initialize","params":{}}"#)
            .await
            .unwrap();
        c_write.write_all(b"\n").await.unwrap();
        let _ = lines.next_line().await.unwrap().unwrap();

        let mut first_sid = String::new();
        for idx in 1..=MAX_ACP_SESSIONS {
            let req =
                format!(r#"{{"jsonrpc":"2.0","id":{idx},"method":"session/new","params":{{}}}}"#);
            c_write.write_all(req.as_bytes()).await.unwrap();
            c_write.write_all(b"\n").await.unwrap();
            let resp: Value =
                serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
            assert!(resp.get("result").is_some(), "session {idx}: {resp}");
            if idx == 1 {
                first_sid = resp["result"]["sessionId"].as_str().unwrap().to_owned();
            }
        }

        // Next session/new exceeds MAX_ACP_SESSIONS.
        c_write
            .write_all(br#"{"jsonrpc":"2.0","id":999,"method":"session/new","params":{}}"#)
            .await
            .unwrap();
        c_write.write_all(b"\n").await.unwrap();
        let over: Value = serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(over["error"]["code"], -32029);

        // Prompt exceeding MAX_ACP_PROMPT_BYTES is rejected.
        let huge = json!({
            "jsonrpc": "2.0",
            "id": 1000,
            "method": "session/prompt",
            "params": {
                "sessionId": first_sid,
                "prompt": [
                    { "type": "text", "text": "x".repeat(MAX_ACP_PROMPT_BYTES) },
                    { "type": "text", "text": "y" }
                ]
            }
        });
        c_write
            .write_all(format!("{huge}\n").as_bytes())
            .await
            .unwrap();
        let too_big: Value =
            serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
        assert_eq!(too_big["error"]["code"], -32602);
        assert!(
            too_big["error"]["message"]
                .as_str()
                .unwrap()
                .contains("maximum size")
        );

        c_write.shutdown().await.unwrap();
        task.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn session_close_churn_cannot_replenish_cumulative_session_budget() {
        let mut context = AcpTestContext::new(Arc::new(RecordingAgent::new()));
        let initialized = context
            .request(Some(0), "initialize", json!({}))
            .await
            .unwrap();
        assert!(initialized.get("result").is_some(), "{initialized}");

        for id in (1_i64..).take(MAX_ACP_SESSIONS) {
            let created = context
                .request(Some(id), "session/new", json!({}))
                .await
                .unwrap();
            let session_id = created["result"]["sessionId"].as_str().unwrap().to_owned();
            let closed = context
                .request(
                    Some(id + 1000),
                    "session/close",
                    json!({ "sessionId": session_id }),
                )
                .await
                .unwrap();
            assert_eq!(closed["result"], json!({}), "{closed}");
            assert!(context.sessions.lock().unwrap().is_empty());
            assert!(context.active_sessions.lock().unwrap().is_empty());
        }

        assert_eq!(context.created_sessions_total, MAX_ACP_SESSIONS);
        let rejected = context
            .request(Some(10_000), "session/new", json!({}))
            .await
            .unwrap();
        assert_eq!(rejected["error"]["code"], -32029, "{rejected}");
        assert_eq!(rejected["error"]["message"], "Too many ACP sessions");
        assert_eq!(context.created_sessions_total, MAX_ACP_SESSIONS);
        assert!(context.sessions.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn rpc_error_redacts_secret_scope_and_eof_cancels_only_active_sessions() {
        let mut scope = SecretScope::in_memory();
        let secret = "acp_custom_secret_token_9988";
        scope.set("ACP_TEST_SECRET", secret).unwrap();

        let err = rpc_error(
            json!(7),
            -32603,
            &format!("msg {secret}"),
            Some(json!({ "nested": [format!("val {secret}")] })),
            Some(&scope),
        )
        .to_string();
        assert!(!err.contains(secret), "{err}");
        assert!(err.contains("[REDACTED]"), "{err}");

        // End-to-end: turn failure redacts scope secret; EOF cancels active session only.
        let started = Arc::new(Notify::new());
        let mut agent = RecordingAgent::new();
        agent.started = Some(Arc::clone(&started));
        agent.hold_prompt = Some("park".to_owned());
        let stopped = Arc::clone(&agent.stopped);

        let (client, server) = tokio::io::duplex(16 * 1024);
        let (c_read, mut c_write) = tokio::io::split(client);
        let (s_read, s_write) = tokio::io::split(server);
        let mut lines = BufReader::new(c_read).lines();
        let task = tokio::spawn(serve_acp_io_inner(
            BufReader::new(s_read),
            s_write,
            Arc::new(agent),
            Arc::new(TurnControls::default()),
            Some(Arc::new(scope)),
        ));

        c_write
            .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}\n")
            .await
            .unwrap();
        let _ = lines.next_line().await.unwrap().unwrap();

        // Unknown method echoing secret is scrubbed via SecretScope.
        let echo_method = json!({ "jsonrpc": "2.0", "id": 2, "method": format!("bad/{secret}") });
        c_write
            .write_all(format!("{echo_method}\n").as_bytes())
            .await
            .unwrap();
        let method_err = lines.next_line().await.unwrap().unwrap();
        assert!(!method_err.contains(secret), "{method_err}");
        assert!(method_err.contains("[REDACTED]"), "{method_err}");

        // Idle session (completed) vs active session (parked).
        c_write
            .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"session/new\",\"params\":{}}\n")
            .await
            .unwrap();
        let idle_sid = serde_json::from_str::<Value>(&lines.next_line().await.unwrap().unwrap())
            .unwrap()["result"]["sessionId"]
            .as_str()
            .unwrap()
            .to_owned();
        let idle_prompt = json!({
            "jsonrpc": "2.0", "id": 4, "method": "session/prompt",
            "params": { "sessionId": idle_sid, "prompt": [{ "type": "text", "text": "quick" }] }
        });
        c_write
            .write_all(format!("{idle_prompt}\n").as_bytes())
            .await
            .unwrap();
        loop {
            let msg: Value =
                serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
            if msg.get("id") == Some(&json!(4)) {
                assert_eq!(msg["result"]["stopReason"], "end_turn");
                break;
            }
        }

        c_write
            .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"session/new\",\"params\":{}}\n")
            .await
            .unwrap();
        let active_sid = loop {
            let msg: Value =
                serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
            if msg.get("id") == Some(&json!(5)) {
                break msg["result"]["sessionId"].as_str().unwrap().to_owned();
            }
        };
        let active_prompt = json!({
            "jsonrpc": "2.0", "id": 6, "method": "session/prompt",
            "params": { "sessionId": active_sid, "prompt": [{ "type": "text", "text": "park" }] }
        });
        c_write
            .write_all(format!("{active_prompt}\n").as_bytes())
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(2), started.notified())
            .await
            .unwrap();

        // Trigger EOF while active_sid is still running.
        c_write.shutdown().await.unwrap();
        task.await.unwrap().unwrap();
        assert_eq!(stopped.lock().unwrap().as_slice(), &[active_sid]);
    }

    #[test]
    fn active_session_guard_is_refcounted_and_handles_drained_map() {
        let active: ActiveSessions = Arc::new(Mutex::new(HashMap::new()));
        let sid = SessionId("s-refcount".to_owned());

        let g1 = ActiveSessionGuard::acquire(&active, sid.clone());
        let g2 = ActiveSessionGuard::acquire(&active, sid.clone());
        assert_eq!(active.lock().unwrap().get(&sid), Some(&2));

        drop(g1);
        assert_eq!(active.lock().unwrap().get(&sid), Some(&1));

        drop(g2);
        assert!(active.lock().unwrap().is_empty());

        let g3 = ActiveSessionGuard::acquire(&active, sid.clone());
        let drained = drain_active_sessions(&active);
        assert_eq!(drained, vec![sid]);
        assert!(active.lock().unwrap().is_empty());

        // Dropping after shutdown drained the map must not panic or underflow.
        drop(g3);
        assert!(active.lock().unwrap().is_empty());
    }

    struct StalledWriter;

    impl AsyncWrite for StalledWriter {
        fn poll_write(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
            _buf: &[u8],
        ) -> std::task::Poll<std::io::Result<usize>> {
            std::task::Poll::Pending
        }

        fn poll_flush(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<std::io::Result<()>> {
            std::task::Poll::Pending
        }

        fn poll_shutdown(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<std::io::Result<()>> {
            std::task::Poll::Ready(Ok(()))
        }
    }

    #[tokio::test]
    async fn stalled_writer_send_hits_bounded_timeout() {
        let mut writer = BufWriter::new(StalledWriter);
        let started = std::time::Instant::now();
        let result = write_json_line_bounded(
            &mut writer,
            &json!({ "jsonrpc": "2.0", "id": 1, "result": {} }),
            Duration::from_millis(20),
        )
        .await;

        assert!(
            started.elapsed() < Duration::from_secs(1),
            "stalled write exceeded the bounded timeout"
        );
        match result {
            Err(HermesError::Io(error)) => {
                assert_eq!(error.kind(), std::io::ErrorKind::TimedOut);
                assert_eq!(error.to_string(), "ACP writer timed out");
            }
            other => panic!("expected a timed-out writer error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn writer_stall_during_in_flight_turn_calls_stop_session() {
        let mut agent = RecordingAgent::new();
        agent.hold_prompt = Some("stall".to_owned());
        agent.emit_delta = Some("streamed chunk ".repeat(8));
        let stopped = Arc::clone(&agent.stopped);
        let agent: Arc<dyn GatewayAgent> = Arc::new(agent);
        let controls = Arc::new(TurnControls::default());
        let cancel_slots: CancelSlots = Arc::new(Semaphore::new(MAX_ACP_CONTROL_WORKERS));
        let active: ActiveSessions = Arc::new(Mutex::new(HashMap::new()));
        let sid = SessionId("s-stall".to_owned());

        // Fill the bounded channel while keeping the receiver alive so the
        // prompt task hits a write timeout with `!outgoing.is_closed()`.
        let (outgoing_tx, _outgoing_rx) = mpsc::channel(1);
        outgoing_tx.send(json!({ "filler": true })).await.unwrap();

        let prebooked = controls.begin(sid.clone()).unwrap();
        let active_guard = ActiveSessionGuard::acquire(&active, sid.clone());
        tokio::time::timeout(
            Duration::from_secs(2),
            run_prompt_task(
                Arc::clone(&agent),
                Arc::clone(&controls),
                Arc::clone(&cancel_slots),
                sid.clone(),
                "stall".to_owned(),
                prebooked,
                json!(1),
                true,
                outgoing_tx,
                None,
                active_guard,
                Duration::from_millis(30),
            ),
        )
        .await
        .unwrap();

        assert_eq!(
            stopped.lock().unwrap().as_slice(),
            &[sid.as_str().to_owned()]
        );
        assert!(active.lock().unwrap().is_empty());

        // When `outgoing_rx` is closed after shutdown drains `active_sessions`,
        // `pending` captures the session before close and the prompt task does
        // not double-call `stop_session` on `SendError`.
        stopped.lock().unwrap().clear();
        let (closed_tx, closed_rx) = mpsc::channel(1);
        let prebooked = controls.begin(sid.clone()).unwrap();
        let active_guard = ActiveSessionGuard::acquire(&active, sid.clone());
        let pending = drain_active_sessions(&active);
        drop(closed_rx);
        assert_eq!(pending, vec![sid.clone()]);

        tokio::time::timeout(
            Duration::from_secs(2),
            run_prompt_task(
                agent,
                controls,
                cancel_slots,
                sid,
                "stall".to_owned(),
                prebooked,
                json!(2),
                true,
                closed_tx,
                None,
                active_guard,
                Duration::from_millis(30),
            ),
        )
        .await
        .unwrap();
        assert!(stopped.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn session_updates_redact_text_and_reasoning_deltas() {
        let secret = "acp_stream_secret_token_4242";
        let mut scope = SecretScope::in_memory();
        scope.set("ACP_STREAM_SECRET", secret).unwrap();
        let session_id = SessionId("s-stream".to_owned());
        let mut stream = ReplySegmentTracker::default();
        let mut updates = AcpSessionUpdates::new(Some(&scope));

        let mut notifications = updates.push(
            &session_id,
            &AgentEvent::TextDelta {
                delta: format!("before {secret} after"),
            },
            &mut stream,
            "reply",
            Some(&scope),
        );
        notifications.extend(updates.finish(&session_id, &mut stream, "reply", Some(&scope)));
        let mut text = String::new();
        for notification in &notifications {
            if notification["params"]["update"]["sessionUpdate"] == "agent_message_chunk"
                && let Some(content) = notification["params"]["update"]["content"]["text"].as_str()
            {
                text.push_str(content);
            }
        }
        assert!(text.contains("[REDACTED]"), "{text}");
        assert!(!text.contains(secret), "{text}");

        let mut notifications = updates.push(
            &session_id,
            &AgentEvent::ReasoningDelta {
                delta: format!("thought {secret} tail"),
            },
            &mut stream,
            "reply",
            Some(&scope),
        );
        notifications.extend(updates.finish(&session_id, &mut stream, "reply", Some(&scope)));
        let mut reasoning = String::new();
        for notification in &notifications {
            if notification["params"]["update"]["sessionUpdate"] == "agent_thought_chunk"
                && let Some(content) = notification["params"]["update"]["content"]["text"].as_str()
            {
                reasoning.push_str(content);
            }
        }
        assert!(reasoning.contains("[REDACTED]"), "{reasoning}");
        assert!(!reasoning.contains(secret), "{reasoning}");
    }

    #[tokio::test]
    async fn split_secret_across_text_and_reasoning_deltas_is_redacted() {
        let secret = "acp_stream_secret_token_4242";
        let mut scope = SecretScope::in_memory();
        scope.set("ACP_STREAM_SECRET", secret).unwrap();
        let session_id = SessionId("s-split-stream".to_owned());
        let mut stream = ReplySegmentTracker::default();
        let mut updates = AcpSessionUpdates::new(Some(&scope));
        let mut notifications = Vec::new();

        for delta in ["hello ", "acp_stream_secret_", "token_4242", " world"] {
            notifications.extend(updates.push(
                &session_id,
                &AgentEvent::TextDelta {
                    delta: delta.to_owned(),
                },
                &mut stream,
                "reply",
                Some(&scope),
            ));
        }
        notifications.extend(updates.finish(&session_id, &mut stream, "reply", Some(&scope)));

        for delta in ["thought ", "acp_stream_secret_", "token_4242", " tail"] {
            notifications.extend(updates.push(
                &session_id,
                &AgentEvent::ReasoningDelta {
                    delta: delta.to_owned(),
                },
                &mut stream,
                "reply",
                Some(&scope),
            ));
        }
        notifications.extend(updates.finish(&session_id, &mut stream, "reply", Some(&scope)));

        let mut text = String::new();
        let mut reasoning = String::new();
        for notification in &notifications {
            let Some(content) = notification["params"]["update"]["content"]["text"].as_str() else {
                continue;
            };
            if notification["params"]["update"]["sessionUpdate"] == "agent_message_chunk" {
                text.push_str(content);
            } else if notification["params"]["update"]["sessionUpdate"] == "agent_thought_chunk" {
                reasoning.push_str(content);
            }
        }

        assert_eq!(text, "hello [REDACTED] world");
        assert_eq!(reasoning, "thought [REDACTED] tail");
        for streamed in [&text, &reasoning] {
            assert!(!streamed.contains(secret), "{streamed}");
            assert!(!streamed.contains("acp_stream_secret"), "{streamed}");
            assert!(streamed.contains("[REDACTED]"), "{streamed}");
        }
    }

    #[tokio::test]
    async fn split_builtin_assignment_secret_is_redacted() {
        let secret = "synthetic_value";
        let session_id = SessionId("s-split-assignment".to_owned());
        let mut stream = ReplySegmentTracker::default();
        let mut updates = AcpSessionUpdates::new(None);
        let mut notifications = Vec::new();

        for delta in ["api_key", ": ", secret, " done"] {
            notifications.extend(updates.push(
                &session_id,
                &AgentEvent::TextDelta {
                    delta: delta.to_owned(),
                },
                &mut stream,
                "reply",
                None,
            ));
        }
        notifications.extend(updates.finish(&session_id, &mut stream, "reply", None));

        let text = notifications
            .iter()
            .filter_map(|notification| notification["params"]["update"]["content"]["text"].as_str())
            .collect::<String>();
        assert_eq!(text, "api_key: [REDACTED] done");
        assert!(!text.contains(secret), "{text}");
    }

    #[test]
    fn non_stream_events_do_not_flush_split_text_secret_state() {
        let first_half = "a".repeat(8);
        let second_half = "b".repeat(16);
        let secret = format!("sk-{first_half}{second_half}");
        let session_id = SessionId("s-non-stream-secret".to_owned());
        let mut stream = ReplySegmentTracker::default();
        let mut updates = AcpSessionUpdates::new(None);
        let mut notifications = updates.push(
            &session_id,
            &AgentEvent::TextDelta {
                delta: format!("sk-{first_half}"),
            },
            &mut stream,
            "reply",
            None,
        );
        assert!(notifications.is_empty(), "{notifications:?}");

        notifications.extend(updates.push(
            &session_id,
            &AgentEvent::ToolStarted {
                call_id: "call-1".to_owned(),
                name: "synthetic".to_owned(),
                summary: "synthetic".to_owned(),
            },
            &mut stream,
            "reply",
            None,
        ));
        assert!(notifications.is_empty(), "{notifications:?}");

        notifications.extend(updates.push(
            &session_id,
            &AgentEvent::TextDelta {
                delta: second_half.clone(),
            },
            &mut stream,
            "reply",
            None,
        ));
        notifications.extend(updates.finish(&session_id, &mut stream, "reply", None));

        let text = notifications
            .iter()
            .filter_map(|notification| notification["params"]["update"]["content"]["text"].as_str())
            .collect::<String>();
        assert_eq!(text, "[REDACTED]");
        assert!(!text.contains(secret.as_str()), "{text}");
        assert!(!text.contains(first_half.as_str()), "{text}");
        assert!(!text.contains(second_half.as_str()), "{text}");
    }

    #[test]
    fn malformed_pem_end_marker_does_not_release_retained_key_body() {
        let pem_begin = concat!("-----BEGIN ", "PRIVATE KEY-----");
        let pem_end = concat!("-----END ", "PRIVATE KEY-----");
        let body = "A".repeat(80);
        let padding = "padding ".repeat(16);
        let malformed = format!("{pem_begin}\n{body}\n-----END X-----\n{padding}");
        let mut redactor = AcpDeltaRedactor::new(None);
        let mut streamed = String::new();

        if let Some(part) = redactor.push(&malformed, None) {
            streamed.push_str(&part);
        }
        assert!(!streamed.contains(body.as_str()), "{streamed}");

        if let Some(part) = redactor.push(pem_end, None) {
            streamed.push_str(&part);
        }
        if let Some(part) = redactor.finish(None) {
            streamed.push_str(&part);
        }

        assert_eq!(streamed, "[REDACTED]");
        assert!(!streamed.contains(body.as_str()), "{streamed}");
        assert!(!streamed.contains("PRIVATE KEY"), "{streamed}");
    }

    fn redacted_delta_stream(chunks: &[&str], secrets: Option<&SecretScope>) -> String {
        let mut redactor = AcpDeltaRedactor::new(secrets);
        let mut output = String::new();
        for chunk in chunks {
            if let Some(part) = redactor.push(chunk, secrets) {
                output.push_str(&part);
            }
        }
        if let Some(part) = redactor.finish(secrets) {
            output.push_str(&part);
        }
        output
    }

    #[test]
    fn complete_builtin_secrets_are_never_split_across_delta_frames() {
        let credential = format!("x sk-abcdefghijklmnop {}", "y".repeat(46));
        let streamed = redacted_delta_stream(&[credential.as_str()], None);
        assert_eq!(streamed, format!("x [REDACTED] {}", "y".repeat(46)));
        assert!(!streamed.contains("x sk"), "{streamed}");
        assert!(!streamed.contains("sk-abcdefghijklmnop"), "{streamed}");

        let suffix = "y".repeat(46);
        let streamed = redacted_delta_stream(&["x sk-abcdefghijklmnop ", suffix.as_str()], None);
        assert_eq!(streamed, format!("x [REDACTED] {suffix}"));
        assert!(!streamed.contains("x sk"), "{streamed}");

        let pem_body = "A".repeat(80);
        let pem_begin = concat!("-----BEGIN ", "PRIVATE KEY-----");
        let pem_end = concat!("-----END ", "PRIVATE KEY-----");
        let pem = format!("pre {pem_begin}\n{pem_body}\n{pem_end} post");
        let streamed = redacted_delta_stream(&[pem.as_str()], None);
        assert_eq!(streamed, "pre [REDACTED] post");
        assert!(!streamed.contains("PRIVATE KEY"), "{streamed}");
        assert!(!streamed.contains(pem_body.as_str()), "{streamed}");

        let assignment_value = "z".repeat(60);
        let assignment = format!("lead password = '{assignment_value}' tail");
        let streamed = redacted_delta_stream(&[assignment.as_str()], None);
        assert_eq!(streamed, "lead password = [REDACTED] tail");
        assert!(!streamed.contains(assignment_value.as_str()), "{streamed}");
    }

    #[test]
    fn oversized_unsafe_delta_buffers_fail_closed() {
        let pem_body = "A".repeat(MAX_ACP_DELTA_BUFFER_BYTES + 1024);
        let pem_begin = concat!("-----BEGIN ", "PRIVATE KEY-----");
        let pem = format!("{pem_begin}\n{pem_body}");
        let mut redactor = AcpDeltaRedactor::new(None);
        let mut output = String::new();
        if let Some(part) = redactor.push(&pem, None) {
            output.push_str(&part);
        }
        assert_eq!(output, "[REDACTED]");
        let continuation = "body ".repeat(1024);
        assert!(redactor.push(&continuation, None).is_none());
        assert!(redactor.finish(None).is_none());
        assert!(!output.contains("BEGIN"), "{output}");
        assert!(!output.contains("AAAA"), "{output}");

        let secret = "supersecret".repeat(7000);
        let mut scope = SecretScope::in_memory();
        scope.set("ACP_OVERFLOW_SECRET", secret.clone()).unwrap();
        let partial = &secret[..MAX_ACP_DELTA_BUFFER_BYTES + 512];
        let streamed = redacted_delta_stream(&[partial], Some(&scope));
        assert_eq!(streamed, "[REDACTED]");
        assert!(!streamed.contains("supersecret"), "{streamed}");

        let assignment_value = "a ".repeat((MAX_ACP_DELTA_BUFFER_BYTES / 2) + 1024);
        let assignment = format!("password = {assignment_value}tail");
        let streamed = redacted_delta_stream(&[assignment.as_str()], None);
        assert_eq!(streamed, "[REDACTED]");
        assert!(!streamed.contains("password"), "{streamed}");
        assert!(!streamed.contains("a a a"), "{streamed}");
    }

    #[test]
    fn oversized_benign_pem_blocks_stream_intact() {
        let certificate_begin = concat!("-----BEGIN ", "CERTIFICATE-----");
        let certificate_end = concat!("-----END ", "CERTIFICATE-----");
        let certificate_body = "A".repeat(MAX_ACP_DELTA_BUFFER_BYTES + 1024);
        let certificate = format!("{certificate_begin}\n{certificate_body}\n{certificate_end}\n");
        let trailing = "trailing text after the certificate";
        let expected = format!("{certificate}{trailing}");

        let streamed = redacted_delta_stream(&[expected.as_str()], None);

        assert!(streamed == expected, "benign certificate stream changed");
        assert!(!streamed.contains("[REDACTED]"), "{streamed}");
        assert!(streamed.ends_with(trailing), "{streamed}");
    }

    #[test]
    fn benign_pem_prefix_does_not_hide_a_split_private_key_block() {
        let certificate_begin = concat!("-----BEGIN ", "CERTIFICATE-----");
        let certificate_end = concat!("-----END ", "CERTIFICATE-----");
        let key_begin = concat!("-----BEGIN ", "PRIVATE KEY-----");
        let key_end = concat!("-----END ", "PRIVATE KEY-----");
        let certificate_body = "A".repeat(80);
        let key_body = "B".repeat(80);
        let certificate = format!("{certificate_begin}\n{certificate_body}\n{certificate_end}\n");

        let streamed = redacted_delta_stream(
            &[
                certificate.as_str(),
                key_begin,
                "\n",
                key_body.as_str(),
                "\n",
                key_end,
                " trailing",
            ],
            None,
        );

        assert_eq!(streamed, format!("{certificate}[REDACTED] trailing"));
        assert!(!streamed.contains(key_body.as_str()), "{streamed}");
        assert!(!streamed.contains("PRIVATE KEY"), "{streamed}");
    }

    #[test]
    fn leading_padding_does_not_bypass_split_private_key_retention() {
        let key_begin = concat!("-----BEGIN ", "RSA PRIVATE KEY-----");
        let key_end = concat!("-----END ", "RSA PRIVATE KEY-----");
        let padding = "leading benign padding ".repeat(8);
        let key_body = "C".repeat(80);

        let streamed = redacted_delta_stream(
            &[
                padding.as_str(),
                key_begin,
                "\n",
                key_body.as_str(),
                "\n",
                key_end,
                " trailing",
            ],
            None,
        );

        assert_eq!(streamed, format!("{padding}[REDACTED] trailing"));
        assert!(!streamed.contains(key_body.as_str()), "{streamed}");
        assert!(!streamed.contains("PRIVATE KEY"), "{streamed}");
    }

    #[tokio::test]
    async fn buffered_events_and_final_response_keep_active_guard() {
        let started = Arc::new(Notify::new());
        let agent: Arc<dyn GatewayAgent> = Arc::new(BufferedEventAgent {
            started: Arc::clone(&started),
            delta: "buffered".to_owned(),
        });
        let controls = Arc::new(TurnControls::default());
        let cancel_slots: CancelSlots = Arc::new(Semaphore::new(MAX_ACP_CONTROL_WORKERS));
        let active: ActiveSessions = Arc::new(Mutex::new(HashMap::new()));
        let session_id = SessionId("s-guard".to_owned());
        let (outgoing_tx, mut outgoing_rx) = mpsc::channel(2);
        outgoing_tx.send(json!({ "filler": true })).await.unwrap();

        let prebooked = controls.begin(session_id.clone()).unwrap();
        let active_guard = ActiveSessionGuard::acquire(&active, session_id.clone());
        let task = tokio::spawn(run_prompt_task(
            Arc::clone(&agent),
            Arc::clone(&controls),
            cancel_slots,
            session_id.clone(),
            "buffered prompt".to_owned(),
            prebooked,
            json!(7),
            true,
            outgoing_tx,
            None,
            active_guard,
            Duration::from_secs(2),
        ));

        tokio::time::timeout(Duration::from_secs(2), started.notified())
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(
            !task.is_finished(),
            "prompt task should be blocked on output"
        );
        assert_eq!(
            active.lock().unwrap().get(&session_id),
            Some(&1),
            "guard must remain held while events and the response are sent"
        );

        let filler = outgoing_rx.recv().await.unwrap();
        assert_eq!(filler["filler"], true);
        task.await.unwrap();
        assert!(active.lock().unwrap().is_empty());

        let mut messages = Vec::new();
        while let Ok(message) = outgoing_rx.try_recv() {
            messages.push(message);
        }
        assert!(messages.iter().any(|message| {
            message["method"] == "session/update"
                && message["params"]["update"]["content"]["text"] == "buffered"
        }));
        assert!(messages.iter().any(|message| {
            message["id"] == json!(7) && message["result"]["stopReason"] == "end_turn"
        }));
    }

    #[tokio::test]
    async fn invalid_ids_are_rejected_and_secret_ids_are_redacted() {
        let secret = "acp_id_secret_token_5151";
        let mut scope = SecretScope::in_memory();
        scope.set("ACP_ID_SECRET", secret).unwrap();
        let mut context = AcpTestContext::new(Arc::new(RecordingAgent::new()));
        context.secrets = Some(Arc::new(scope));

        for id in [json!(true), json!({ "nested": 1 }), json!([1, 2])] {
            let response = context
                .request_value(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "method": "session/list",
                    "params": {}
                }))
                .await
                .unwrap();
            assert_eq!(response["id"], Value::Null);
            assert_eq!(response["error"]["code"], -32600, "{response}");
        }

        context
            .request(Some(1), "initialize", json!({}))
            .await
            .unwrap();
        for (method, params) in [
            ("initialize", json!({})),
            ("session/list", json!({})),
            ("session/get_mode", json!({ "sessionId": "missing" })),
            ("does/not/exist", json!({})),
        ] {
            let response = context
                .request_value(json!({
                    "jsonrpc": "2.0",
                    "id": secret,
                    "method": method,
                    "params": params
                }))
                .await
                .unwrap();
            assert_eq!(response["id"], Value::Null, "{response}");
            assert_eq!(response["error"]["code"], -32600, "{response}");
            assert!(!response.to_string().contains(secret), "{response}");
        }

        let builtin = "sk-abcdefghijklmnop";
        let response = context
            .request_value(json!({
                "jsonrpc": "2.0",
                "id": builtin,
                "method": "session/list",
                "params": {}
            }))
            .await
            .unwrap();
        assert_eq!(response["id"], Value::Null, "{response}");
        assert_eq!(response["error"]["code"], -32600, "{response}");
        assert!(!response.to_string().contains(builtin), "{response}");

        for id in [json!("client-request-9"), json!(9), json!(null)] {
            let response = context
                .request_value(json!({
                    "jsonrpc": "2.0",
                    "id": id.clone(),
                    "method": "session/list",
                    "params": {}
                }))
                .await
                .unwrap();
            assert_eq!(response["id"], id, "{response}");
            assert!(response.get("result").is_some(), "{response}");
        }

        let error_response = context
            .request_value(json!({
                "jsonrpc": "2.0",
                "id": "client-request-10",
                "method": "session/get_mode",
                "params": { "sessionId": "missing" }
            }))
            .await
            .unwrap();
        assert_eq!(error_response["id"], "client-request-10");
        assert_eq!(error_response["error"]["code"], -32602, "{error_response}");
    }

    #[tokio::test]
    async fn notification_requests_do_not_emit_responses() {
        let mut context = AcpTestContext::new(Arc::new(RecordingAgent::new()));
        assert!(
            context
                .request(None, "initialize", json!({}))
                .await
                .is_none()
        );
        assert!(context.initialized);
        assert!(
            context
                .request(None, "session/new", json!({}))
                .await
                .is_none()
        );
        assert_eq!(context.sessions.lock().unwrap().len(), 1);
        let session_id = context
            .sessions
            .lock()
            .unwrap()
            .iter()
            .next()
            .cloned()
            .unwrap();

        assert!(
            context
                .request(
                    None,
                    "session/prompt",
                    json!({
                        "sessionId": session_id.as_str(),
                        "prompt": [{ "type": "text", "text": "notify" }]
                    }),
                )
                .await
                .is_none()
        );
        while let Some(result) = context.tasks.join_next().await {
            result.unwrap();
        }
        while let Ok(message) = context.outgoing_rx.try_recv() {
            assert_eq!(message["method"], "session/update", "{message}");
        }
        assert!(
            context
                .request(None, "does/not/exist", json!({}))
                .await
                .is_none()
        );
    }

    #[tokio::test]
    async fn malformed_requests_without_ids_receive_invalid_request_errors() {
        let mut context = AcpTestContext::new(Arc::new(RecordingAgent::new()));
        for request in [
            json!({ "jsonrpc": "2.0" }),
            json!({ "method": "initialize" }),
            json!({ "jsonrpc": "2.0", "method": 7 }),
            json!({ "jsonrpc": "1.0", "method": "initialize" }),
        ] {
            let response = context.request_value(request).await.unwrap();
            assert_eq!(response["id"], Value::Null, "{response}");
            assert_eq!(response["error"]["code"], -32600, "{response}");
        }

        let with_id = context
            .request_value(json!({
                "jsonrpc": "1.0",
                "id": "keep-me",
                "method": "initialize"
            }))
            .await
            .unwrap();
        assert_eq!(with_id["id"], "keep-me", "{with_id}");
        assert_eq!(with_id["error"]["code"], -32600, "{with_id}");
    }

    #[tokio::test]
    async fn initialize_and_session_new_validate_param_types() {
        let mut context = AcpTestContext::new(Arc::new(RecordingAgent::new()));
        for (id, params) in (1_i64..).zip([json!([]), json!("bad"), json!(3)]) {
            let response = context
                .request_value(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "method": "initialize",
                    "params": params
                }))
                .await
                .unwrap();
            assert_eq!(response["error"]["code"], -32602, "{response}");
            assert_eq!(
                response["error"]["message"], "params must be a JSON object",
                "{response}"
            );
            assert!(!context.initialized);
        }

        let initialized = context
            .request_value(json!({
                "jsonrpc": "2.0",
                "id": 10,
                "method": "initialize",
                "params": null
            }))
            .await
            .unwrap();
        assert!(initialized.get("result").is_some(), "{initialized}");

        let sessions_before = context.sessions.lock().unwrap().len();
        for (id, params, message) in [
            (11_i64, json!({ "cwd": 7 }), "cwd must be a string"),
            (12, json!({ "cwd": ["/"] }), "cwd must be a string"),
            (
                13,
                json!({ "mcpServers": {} }),
                "mcpServers must be an array",
            ),
            (
                14,
                json!({ "mcpServers": "none" }),
                "mcpServers must be an array",
            ),
        ] {
            let response = context
                .request(Some(id), "session/new", params)
                .await
                .unwrap();
            assert_eq!(response["error"]["code"], -32602, "{response}");
            assert_eq!(response["error"]["message"], message, "{response}");
        }
        assert_eq!(context.sessions.lock().unwrap().len(), sessions_before);

        let allowed = context
            .request(
                Some(15),
                "session/new",
                json!({ "cwd": null, "mcpServers": null }),
            )
            .await
            .unwrap();
        assert!(allowed.get("result").is_some(), "{allowed}");
        assert_eq!(context.sessions.lock().unwrap().len(), sessions_before + 1);
    }

    #[tokio::test]
    async fn strict_params_reject_unknown_keys_on_session_methods() {
        let mut context = AcpTestContext::new(Arc::new(RecordingAgent::new()));
        let session_id = context.initialize_and_create_session().await;

        let allowed = context
            .request(
                Some(2),
                "session/new",
                json!({ "cwd": "/", "mcpServers": [] }),
            )
            .await
            .unwrap();
        assert!(allowed.get("result").is_some(), "{allowed}");

        for (id, method, params) in [
            (
                3,
                "session/new",
                json!({ "cwd": "/", "mcpServers": [], "extra": true }),
            ),
            (
                4,
                "session/prompt",
                json!({
                    "sessionId": session_id.as_str(),
                    "prompt": [{ "type": "text", "text": "hi" }],
                    "extra": true
                }),
            ),
            (
                5,
                "session/cancel",
                json!({ "sessionId": session_id.as_str(), "extra": true }),
            ),
            (
                6,
                "session/close",
                json!({ "sessionId": session_id.as_str(), "extra": true }),
            ),
        ] {
            let response = context.request(Some(id), method, params).await.unwrap();
            assert_eq!(response["error"]["code"], -32602, "{response}");
            assert_eq!(
                response["error"]["message"], "params contain unknown keys",
                "{response}"
            );
        }
    }

    #[tokio::test]
    async fn stalled_control_operations_return_bounded_errors() {
        let agent = Arc::new(StalledControlAgent::new());
        agent.stall_create.store(true, Ordering::Release);
        agent.stall_cancel.store(true, Ordering::Release);
        let backend: Arc<dyn GatewayAgent> = agent.clone();

        let mut new_context = AcpTestContext::new(Arc::clone(&backend));
        new_context.initialized = true;
        let mut cancel_context = AcpTestContext::new(backend);
        cancel_context.initialized = true;
        let owned = SessionId("owned-stalled".to_owned());
        cancel_context
            .sessions
            .lock()
            .unwrap()
            .insert(owned.clone());

        let started = std::time::Instant::now();
        let (created, cancelled) = tokio::time::timeout(Duration::from_secs(9), async {
            tokio::join!(
                new_context.request(Some(1), "session/new", json!({})),
                cancel_context.request(
                    Some(2),
                    "session/cancel",
                    json!({ "sessionId": owned.as_str() })
                )
            )
        })
        .await
        .unwrap();
        agent.release_cancel.store(true, Ordering::Release);
        assert!(started.elapsed() < Duration::from_secs(9));

        let created = created.unwrap();
        assert_eq!(created["error"]["code"], -32603, "{created}");
        assert_eq!(
            created["error"]["message"],
            "Agent session creation timed out"
        );
        let cancelled = cancelled.unwrap();
        assert_eq!(cancelled["error"]["code"], -32603, "{cancelled}");
        assert_eq!(
            cancelled["error"]["message"],
            "Agent session cancellation timed out"
        );

        tokio::time::timeout(Duration::from_secs(2), async {
            while !agent.cancel_finished.load(Ordering::Acquire) {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn live_cancel_signal_precedes_stalled_stop_session() {
        let agent = Arc::new(BlockingCancelAgent::new());
        let controls = Arc::new(TurnControls::default());
        let cancel_slots: CancelSlots = Arc::new(Semaphore::new(MAX_ACP_CONTROL_WORKERS));
        let session_id = SessionId("s-ordered-cancel".to_owned());
        let (cancel, active) = controls.begin(session_id.clone()).unwrap();
        *agent.cancel.lock().unwrap() = Some(cancel.clone());
        let backend: Arc<dyn GatewayAgent> = agent.clone();

        let task = tokio::spawn({
            let backend = Arc::clone(&backend);
            let controls = Arc::clone(&controls);
            let cancel_slots = Arc::clone(&cancel_slots);
            let session_id = session_id.clone();
            async move { cancel_session_blocking(&backend, &controls, &cancel_slots, &session_id).await }
        });
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        while agent.stop_started.load(Ordering::Acquire) == 0 {
            assert!(tokio::time::Instant::now() < deadline);
            tokio::time::sleep(Duration::from_millis(1)).await;
        }

        assert!(*cancel.borrow());
        assert!(agent.signal_seen.load(Ordering::Acquire));
        agent.release_stop.store(true, Ordering::Release);
        assert!(task.await.unwrap().unwrap());
        assert_eq!(agent.stop_finished.load(Ordering::Acquire), 1);
        drop(active);
    }

    #[tokio::test]
    async fn timed_out_cancellations_hit_bounded_worker_ceiling() {
        let agent = Arc::new(BlockingCancelAgent::new());
        let backend: Arc<dyn GatewayAgent> = agent.clone();
        let controls = Arc::new(TurnControls::default());
        let cancel_slots: CancelSlots = Arc::new(Semaphore::new(MAX_ACP_CONTROL_WORKERS));
        let session_id = SessionId("s-bounded-cancel".to_owned());
        let mut tasks = JoinSet::new();

        for _ in 0..MAX_ACP_CONTROL_WORKERS {
            let backend = Arc::clone(&backend);
            let controls = Arc::clone(&controls);
            let cancel_slots = Arc::clone(&cancel_slots);
            let session_id = session_id.clone();
            tasks.spawn(async move {
                tokio::time::timeout(
                    Duration::from_millis(20),
                    cancel_session_blocking(&backend, &controls, &cancel_slots, &session_id),
                )
                .await
            });
        }

        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        while agent.stop_started.load(Ordering::Acquire) < MAX_ACP_CONTROL_WORKERS {
            assert!(tokio::time::Instant::now() < deadline);
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        while let Some(result) = tasks.join_next().await {
            assert!(result.unwrap().is_err());
        }
        assert_eq!(cancel_slots.available_permits(), 0);

        let rejected = tokio::time::timeout(
            Duration::from_secs(1),
            cancel_session_blocking(&backend, &controls, &cancel_slots, &session_id),
        )
        .await
        .unwrap();
        assert!(matches!(rejected, Err(AcpControlError::Busy)));
        assert_eq!(
            agent.stop_started.load(Ordering::Acquire),
            MAX_ACP_CONTROL_WORKERS
        );

        agent.release_stop.store(true, Ordering::Release);
        tokio::time::timeout(Duration::from_secs(2), async {
            while agent.stop_finished.load(Ordering::Acquire) < MAX_ACP_CONTROL_WORKERS
                || cancel_slots.available_permits() != MAX_ACP_CONTROL_WORKERS
            {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(
            agent.stop_finished.load(Ordering::Acquire),
            MAX_ACP_CONTROL_WORKERS
        );
    }

    #[tokio::test]
    async fn session_reservation_rolls_back_on_create_failure_and_timeout() {
        let agent = Arc::new(BlockingCreateAgent::new());
        let backend: Arc<dyn GatewayAgent> = agent.clone();
        let mut context = AcpTestContext::new(backend);
        context.initialized = true;
        {
            let mut sessions = context.sessions.lock().unwrap();
            for index in 0..(MAX_ACP_SESSIONS - 1) {
                sessions.insert(SessionId(format!("existing-{index}")));
            }
            assert_eq!(sessions.len(), MAX_ACP_SESSIONS - 1);
        }

        agent.fail_create.store(true, Ordering::Release);
        let failed = context
            .request(Some(1), "session/new", json!({}))
            .await
            .unwrap();
        assert_eq!(failed["error"]["code"], -32603, "{failed}");
        assert_eq!(failed["error"]["message"], "Agent session creation failed");
        assert_eq!(context.sessions.lock().unwrap().len(), MAX_ACP_SESSIONS - 1);
        assert!(context.pending_sessions.lock().unwrap().is_empty());
        assert_eq!(agent.create_finished.load(Ordering::Acquire), 1);
        assert_eq!(agent.stop_calls.load(Ordering::Acquire), 1);
        assert_eq!(agent.delete_calls.load(Ordering::Acquire), 1);

        agent.fail_create.store(false, Ordering::Release);
        agent.block_create.store(true, Ordering::Release);
        let started = std::time::Instant::now();
        let timed_out = context
            .request(Some(2), "session/new", json!({}))
            .await
            .unwrap();
        let elapsed = started.elapsed();
        assert!(elapsed >= Duration::from_secs(4), "{elapsed:?}");
        assert!(elapsed < Duration::from_secs(7), "{elapsed:?}");
        assert_eq!(timed_out["error"]["code"], -32603, "{timed_out}");
        assert_eq!(
            timed_out["error"]["message"],
            "Agent session creation timed out"
        );
        assert_eq!(context.sessions.lock().unwrap().len(), MAX_ACP_SESSIONS - 1);
        assert!(context.pending_sessions.lock().unwrap().is_empty());
        assert_eq!(agent.create_started.load(Ordering::Acquire), 2);
        assert_eq!(agent.create_finished.load(Ordering::Acquire), 1);
        // The timed-out request must not clean up before the worker finishes.
        assert_eq!(agent.stop_calls.load(Ordering::Acquire), 1);
        assert_eq!(agent.delete_calls.load(Ordering::Acquire), 1);
        assert_eq!(
            context.control_slots.available_permits(),
            MAX_ACP_CONTROL_WORKERS - 1
        );

        agent.release_create.store(true, Ordering::Release);
        tokio::time::timeout(Duration::from_secs(2), async {
            while agent.create_finished.load(Ordering::Acquire) < 2
                || context.control_slots.available_permits() != MAX_ACP_CONTROL_WORKERS
            {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap();
        // The detached worker itself stops and deletes the abandoned session
        // only after creation has completed.
        assert_eq!(agent.stop_calls.load(Ordering::Acquire), 2);
        assert_eq!(agent.delete_calls.load(Ordering::Acquire), 2);
        assert!(!agent.cleanup_before_create_finished.load(Ordering::Acquire));
        assert_eq!(context.sessions.lock().unwrap().len(), MAX_ACP_SESSIONS - 1);
        assert!(context.pending_sessions.lock().unwrap().is_empty());

        let replacement = context
            .request(Some(3), "session/new", json!({}))
            .await
            .unwrap();
        assert!(replacement.get("result").is_some(), "{replacement}");
        assert_eq!(context.sessions.lock().unwrap().len(), MAX_ACP_SESSIONS);
        assert!(context.pending_sessions.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn timeout_completion_race_never_leaks_session_or_reservation() {
        let agent = Arc::new(BlockingCreateAgent::new());
        agent.block_create.store(true, Ordering::Release);
        let backend: Arc<dyn GatewayAgent> = agent.clone();
        let sessions: Arc<Mutex<HashSet<SessionId>>> = Arc::new(Mutex::new(HashSet::new()));
        let pending_sessions: PendingSessions = Arc::new(Mutex::new(HashSet::new()));
        let active_sessions: ActiveSessions = Arc::new(Mutex::new(HashMap::new()));
        let control_slots: ControlSlots = Arc::new(Semaphore::new(MAX_ACP_CONTROL_WORKERS));
        let session_id = SessionId("s-race-timeout".to_owned());
        let mut created_sessions_total = 0usize;
        let reservation = SessionReservation::acquire(
            &sessions,
            &active_sessions,
            &pending_sessions,
            created_sessions_total,
            0,
            session_id.clone(),
        )
        .unwrap();
        assert_eq!(pending_sessions.lock().unwrap().len(), 1);

        let abandoned = Arc::new(AtomicBool::new(false));
        let task_backend = Arc::clone(&backend);
        let task_session_id = session_id.clone();
        let task_slots = Arc::clone(&control_slots);
        let task_abandoned = Arc::clone(&abandoned);
        let create = tokio::spawn(async move {
            create_session_bounded_with_timeout(
                &task_backend,
                &task_session_id,
                &task_slots,
                &task_abandoned,
                CreateFailureCleanup::DeleteUncommitted,
                None,
                Duration::from_millis(20),
            )
            .await
        });

        tokio::time::timeout(Duration::from_secs(2), async {
            while agent.create_started.load(Ordering::Acquire) == 0 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap();

        let outcome = create.await.unwrap();
        assert!(matches!(outcome, Err(AcpControlError::TimedOut)));
        assert!(abandoned.load(Ordering::Acquire));
        drop(reservation);
        assert_eq!(pending_sessions.lock().unwrap().len(), 0);
        assert_eq!(sessions.lock().unwrap().len(), 0);

        // Let the creation succeed after the caller has already abandoned it.
        agent.release_create.store(true, Ordering::Release);
        tokio::time::timeout(Duration::from_secs(2), async {
            while agent.delete_calls.load(Ordering::Acquire) == 0
                || control_slots.available_permits() != MAX_ACP_CONTROL_WORKERS
            {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap();

        assert_eq!(agent.create_finished.load(Ordering::Acquire), 1);
        assert_eq!(agent.stop_calls.load(Ordering::Acquire), 1);
        assert_eq!(agent.delete_calls.load(Ordering::Acquire), 1);
        assert!(!agent.cleanup_before_create_finished.load(Ordering::Acquire));
        assert_eq!(sessions.lock().unwrap().len(), 0);
        assert_eq!(pending_sessions.lock().unwrap().len(), 0);

        // The other side of the handoff: a caller that receives the verdict
        // acknowledges ownership, commits, and never triggers cleanup.
        agent.block_create.store(false, Ordering::Release);
        let claimed_id = SessionId("s-race-claim".to_owned());
        let reservation = SessionReservation::acquire(
            &sessions,
            &active_sessions,
            &pending_sessions,
            created_sessions_total,
            0,
            claimed_id.clone(),
        )
        .unwrap();
        let claim_abandoned = Arc::new(AtomicBool::new(false));
        let outcome = create_session_bounded_with_timeout(
            &backend,
            &claimed_id,
            &control_slots,
            &claim_abandoned,
            CreateFailureCleanup::DeleteUncommitted,
            None,
            Duration::from_secs(1),
        )
        .await;
        assert!(outcome.is_ok());
        reservation
            .commit(&sessions, &mut created_sessions_total)
            .unwrap();
        assert_eq!(created_sessions_total, 1);
        tokio::time::timeout(Duration::from_secs(2), async {
            while control_slots.available_permits() != MAX_ACP_CONTROL_WORKERS {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap();

        assert!(sessions.lock().unwrap().contains(&claimed_id));
        assert_eq!(sessions.lock().unwrap().len(), 1);
        assert_eq!(pending_sessions.lock().unwrap().len(), 0);
        assert_eq!(agent.stop_calls.load(Ordering::Acquire), 1);
        assert_eq!(agent.delete_calls.load(Ordering::Acquire), 1);
    }

    #[tokio::test]
    async fn prompt_persistence_failures_keep_owned_session() {
        let agent = Arc::new(BlockingCreateAgent::new());
        let backend: Arc<dyn GatewayAgent> = agent.clone();
        let mut context = AcpTestContext::new(backend);
        context.initialized = true;
        let owned = SessionId("owned-persistence".to_owned());
        context.sessions.lock().unwrap().insert(owned.clone());
        let prompt = json!([{ "type": "text", "text": "hello" }]);

        // A failing persistence check must only surface the error.
        agent.fail_create.store(true, Ordering::Release);
        let failed = context
            .request(
                Some(1),
                "session/prompt",
                json!({ "sessionId": owned.as_str(), "prompt": prompt }),
            )
            .await
            .unwrap();
        assert_eq!(failed["error"]["code"], -32603, "{failed}");
        assert_eq!(
            failed["error"]["message"],
            "Agent session persistence failed"
        );
        assert!(context.sessions.lock().unwrap().contains(&owned));
        assert!(context.pending_sessions.lock().unwrap().is_empty());
        assert_eq!(agent.stop_calls.load(Ordering::Acquire), 0);
        assert_eq!(agent.delete_calls.load(Ordering::Acquire), 0);

        // A stalled persistence check must only surface the timeout.
        agent.fail_create.store(false, Ordering::Release);
        agent.block_create.store(true, Ordering::Release);
        let started = std::time::Instant::now();
        let timed_out = context
            .request(
                Some(2),
                "session/prompt",
                json!({ "sessionId": owned.as_str(), "prompt": prompt }),
            )
            .await
            .unwrap();
        let elapsed = started.elapsed();
        assert!(elapsed >= Duration::from_secs(4), "{elapsed:?}");
        assert!(elapsed < Duration::from_secs(7), "{elapsed:?}");
        assert_eq!(timed_out["error"]["code"], -32603, "{timed_out}");
        assert_eq!(
            timed_out["error"]["message"],
            "Agent session persistence timed out"
        );
        assert!(context.sessions.lock().unwrap().contains(&owned));
        assert!(context.pending_sessions.lock().unwrap().is_empty());
        assert_eq!(agent.stop_calls.load(Ordering::Acquire), 0);
        assert_eq!(agent.delete_calls.load(Ordering::Acquire), 0);
        assert_eq!(
            context.control_slots.available_permits(),
            MAX_ACP_CONTROL_WORKERS - 1
        );

        // Even once the stalled worker completes, the owned session and its
        // transcript must survive untouched.
        agent.release_create.store(true, Ordering::Release);
        tokio::time::timeout(Duration::from_secs(2), async {
            while agent.create_finished.load(Ordering::Acquire) < 2
                || context.control_slots.available_permits() != MAX_ACP_CONTROL_WORKERS
            {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap();
        assert!(context.sessions.lock().unwrap().contains(&owned));
        assert!(context.pending_sessions.lock().unwrap().is_empty());
        assert_eq!(agent.stop_calls.load(Ordering::Acquire), 0);
        assert_eq!(agent.delete_calls.load(Ordering::Acquire), 0);
    }

    #[tokio::test]
    async fn timed_out_creation_failure_cleans_up_under_control_permit() {
        let agent = Arc::new(BlockingCreateAgent::new());
        let backend: Arc<dyn GatewayAgent> = agent.clone();
        let mut context = AcpTestContext::new(backend);
        context.initialized = true;

        agent.fail_create.store(true, Ordering::Release);
        agent.block_create.store(true, Ordering::Release);
        agent.block_delete.store(true, Ordering::Release);
        let timed_out = context
            .request(Some(1), "session/new", json!({}))
            .await
            .unwrap();
        assert_eq!(timed_out["error"]["code"], -32603, "{timed_out}");
        assert_eq!(
            timed_out["error"]["message"],
            "Agent session creation timed out"
        );
        assert!(context.sessions.lock().unwrap().is_empty());
        assert!(context.pending_sessions.lock().unwrap().is_empty());
        assert_eq!(
            context.control_slots.available_permits(),
            MAX_ACP_CONTROL_WORKERS - 1
        );

        // The worker eventually fails its timed-out creation; the cleanup it
        // then runs must stop and delete the uncommitted session while the
        // control permit is still held.
        agent.release_create.store(true, Ordering::Release);
        tokio::time::timeout(Duration::from_secs(2), async {
            while agent.delete_calls.load(Ordering::Acquire) == 0 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(agent.create_finished.load(Ordering::Acquire), 1);
        assert_eq!(agent.stop_calls.load(Ordering::Acquire), 1);
        assert_eq!(
            context.control_slots.available_permits(),
            MAX_ACP_CONTROL_WORKERS - 1
        );

        agent.release_delete.store(true, Ordering::Release);
        tokio::time::timeout(Duration::from_secs(2), async {
            while context.control_slots.available_permits() != MAX_ACP_CONTROL_WORKERS {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(agent.stop_calls.load(Ordering::Acquire), 1);
        assert_eq!(agent.delete_calls.load(Ordering::Acquire), 1);
        assert!(!agent.cleanup_before_create_finished.load(Ordering::Acquire));
        assert!(context.sessions.lock().unwrap().is_empty());
        assert!(context.pending_sessions.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn failed_uncommitted_async_creation_cleans_up_under_control_permit() {
        let agent = Arc::new(AsyncCreateAgent::new());
        agent.fail_create.store(true, Ordering::Release);
        let backend: Arc<dyn GatewayAgent> = agent.clone();
        let mut context = AcpTestContext::new(backend);
        context.initialized = true;

        let failed = context
            .request(Some(1), "session/new", json!({}))
            .await
            .unwrap();
        assert_eq!(failed["error"]["code"], -32603, "{failed}");
        assert_eq!(failed["error"]["message"], "Agent session creation failed");
        assert!(context.sessions.lock().unwrap().is_empty());
        assert!(context.pending_sessions.lock().unwrap().is_empty());
        // The offloaded cleanup finishes before the failure response, so the
        // uncommitted state is gone and the control permit was already
        // released again.
        assert_eq!(agent.stop_calls.load(Ordering::Acquire), 1);
        assert_eq!(agent.delete_calls.load(Ordering::Acquire), 1);
        assert_eq!(
            context.control_slots.available_permits(),
            MAX_ACP_CONTROL_WORKERS
        );
    }

    async fn assert_panicking_creation_cleans_orphaned_session(blocking: bool) {
        let agent = Arc::new(PanickingCreateAgent::new(blocking));
        let backend: Arc<dyn GatewayAgent> = agent.clone();
        let mut context = AcpTestContext::new(backend);
        context.initialized = true;
        // A cold debug binary can spend longer than the production budget inside
        // the panic hook when `RUST_BACKTRACE=1` forces symbolication, so this
        // test must wait for the unwind instead of racing it.
        context.control_op_timeout = Duration::from_secs(30);

        let failed = context
            .request(Some(1), "session/new", json!({}))
            .await
            .unwrap();
        assert_eq!(failed["error"]["code"], -32603, "{failed}");
        assert_eq!(failed["error"]["message"], "Agent session creation failed");
        assert!(context.sessions.lock().unwrap().is_empty());
        assert!(context.pending_sessions.lock().unwrap().is_empty());
        assert_eq!(
            context.control_slots.available_permits(),
            MAX_ACP_CONTROL_WORKERS
        );

        let persisted = agent.persisted.lock().unwrap().clone();
        let stopped = agent.stopped.lock().unwrap().clone();
        let deleted = agent.deleted.lock().unwrap().clone();
        assert_eq!(persisted.len(), 1);
        assert_eq!(stopped.len(), 1);
        assert_eq!(stopped, deleted);
        assert_eq!(persisted.iter().next(), stopped.first());
    }

    #[tokio::test]
    async fn panicking_creation_task_cleans_orphaned_session() {
        assert_panicking_creation_cleans_orphaned_session(false).await;
        assert_panicking_creation_cleans_orphaned_session(true).await;
    }

    async fn assert_post_timeout_panicking_creation_cleans_orphaned_session(blocking: bool) {
        let agent = Arc::new(PanickingCreateAgent::new(blocking));
        let backend: Arc<dyn GatewayAgent> = agent.clone();
        let mut context = AcpTestContext::new(backend);
        context.initialized = true;

        agent.stall_create.store(true, Ordering::Release);
        let timed_out = context
            .request(Some(1), "session/new", json!({}))
            .await
            .unwrap();
        assert_eq!(timed_out["error"]["code"], -32603, "{timed_out}");
        assert_eq!(
            timed_out["error"]["message"],
            "Agent session creation timed out"
        );
        assert!(context.sessions.lock().unwrap().is_empty());
        assert!(context.pending_sessions.lock().unwrap().is_empty());
        assert_eq!(
            context.control_slots.available_permits(),
            MAX_ACP_CONTROL_WORKERS - 1
        );

        // Releasing the stalled creation lets it persist and unwind after
        // the caller already gave up; the supervisor must still join the
        // panicked task and run the bounded stop-and-delete cleanup under
        // the same control permit. The generous bound tolerates a slow first
        // unwind on a cold debug binary.
        agent.release_create.store(true, Ordering::Release);
        tokio::time::timeout(Duration::from_secs(15), async {
            while agent.stopped.lock().unwrap().is_empty()
                || context.control_slots.available_permits() != MAX_ACP_CONTROL_WORKERS
            {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap();

        let persisted = agent.persisted.lock().unwrap().clone();
        let stopped = agent.stopped.lock().unwrap().clone();
        let deleted = agent.deleted.lock().unwrap().clone();
        assert_eq!(persisted.len(), 1);
        assert_eq!(stopped.len(), 1);
        assert_eq!(stopped, deleted);
        assert_eq!(persisted.iter().next(), stopped.first());
        assert!(context.sessions.lock().unwrap().is_empty());
        assert!(context.pending_sessions.lock().unwrap().is_empty());
        assert_eq!(
            context.control_slots.available_permits(),
            MAX_ACP_CONTROL_WORKERS
        );
    }

    #[tokio::test]
    async fn post_timeout_panicking_creation_task_cleans_orphaned_session() {
        assert_post_timeout_panicking_creation_cleans_orphaned_session(false).await;
        assert_post_timeout_panicking_creation_cleans_orphaned_session(true).await;
    }

    fn acp_receipt(session_id: &str) -> String {
        json!({
            "policy": {"source": "acp"},
            "entry": {"session_id": session_id},
        })
        .to_string()
    }

    #[test]
    fn idle_sweep_targets_follow_source_created_source_and_receipt() {
        let row = |logical_id: &str,
                   source: &str,
                   created_source: Option<&str>,
                   ended_at: Option<i64>,
                   receipt: Option<String>| AcpCandidateSessionRow {
            logical_id: logical_id.to_owned(),
            source: source.to_owned(),
            created_source: created_source.map(str::to_owned),
            ended_at,
            receipt_json: receipt,
        };
        let rows = vec![
            row("acp-one", "acp", None, None, Some(acp_receipt("target-1"))),
            row(
                "peer-refresh",
                "local",
                Some("acp"),
                None,
                Some(acp_receipt("target-2")),
            ),
            row(
                "legacy-open",
                "local",
                None,
                None,
                Some(acp_receipt("target-3")),
            ),
            // An ended legacy row is no longer a sweep candidate.
            row(
                "legacy-ended",
                "local",
                None,
                Some(1_700_000_000),
                Some(acp_receipt("target-4")),
            ),
            // A local row created by another surface never sweeps.
            row(
                "cli-created",
                "local",
                Some("cli"),
                None,
                Some(acp_receipt("target-5")),
            ),
            row(
                "other-platform",
                "telegram",
                None,
                None,
                Some(acp_receipt("target-6")),
            ),
            // Defensive receipt parsing: each of these skips cleanly.
            row("malformed", "acp", None, None, Some("{oops".to_owned())),
            row(
                "policy-moved",
                "acp",
                None,
                None,
                Some(
                    json!({
                        "policy": {"source": "local"},
                        "entry": {"session_id": "target-7"},
                    })
                    .to_string(),
                ),
            ),
            row(
                "entry-not-object",
                "acp",
                None,
                None,
                Some(
                    json!({
                        "policy": {"source": "acp"},
                        "entry": "target-8",
                    })
                    .to_string(),
                ),
            ),
            row(
                "session-id-not-string",
                "acp",
                None,
                None,
                Some(
                    json!({
                        "policy": {"source": "acp"},
                        "entry": {"session_id": 7},
                    })
                    .to_string(),
                ),
            ),
            row("session-id-empty", "acp", None, None, Some(acp_receipt(""))),
            row(
                "session-id-missing",
                "acp",
                None,
                None,
                Some(json!({"policy": {"source": "acp"}}).to_string()),
            ),
            row("receipt-missing", "acp", None, None, None),
        ];
        assert_eq!(
            extract_acp_idle_sweep_targets(&rows),
            vec![
                ("acp-one".to_owned(), "target-1".to_owned()),
                ("peer-refresh".to_owned(), "target-2".to_owned()),
                ("legacy-open".to_owned(), "target-3".to_owned()),
            ]
        );
        assert_eq!(extract_acp_idle_sweep_targets(&[]), Vec::new());
    }

    #[test]
    fn receipt_recheck_refuses_moved_or_retired_targets() {
        assert!(receipt_still_names_acp_target(
            Some(&acp_receipt("target-1")),
            "target-1"
        ));
        assert!(!receipt_still_names_acp_target(
            Some(&acp_receipt("target-1")),
            "target-2"
        ));
        assert!(!receipt_still_names_acp_target(
            Some(&acp_receipt("target-1")),
            ""
        ));

        // A `/new` moved the receipt to a fresh target between the sweep read
        // and the write.
        assert!(!receipt_still_names_acp_target(
            Some(&acp_receipt("target-2")),
            "target-1"
        ));

        // A `/handoff` retired the receipt entirely.
        assert!(!receipt_still_names_acp_target(None, "target-1"));

        // A retired receipt no longer names ACP at all.
        let retired = json!({
            "policy": {"source": "local"},
            "entry": {"session_id": "target-1"},
        })
        .to_string();
        assert!(!receipt_still_names_acp_target(Some(&retired), "target-1"));

        // Malformed JSON never names a target.
        assert!(!receipt_still_names_acp_target(Some("{oops"), "target-1"));
    }
}
