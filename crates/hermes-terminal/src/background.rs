//! Background process registry with bounded output and completion broadcasts.

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{
    Arc, Mutex as StdMutex, PoisonError, RwLock as StdRwLock,
    RwLockWriteGuard as StdRwLockWriteGuard,
};
use std::time::{Duration, Instant};

use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_security::{CutSide, clean_cut, join_cut, redact_cut_suffix};
use time::OffsetDateTime;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command};
use tokio::sync::{Mutex, Notify, broadcast};

use crate::local::{
    ChildCleanupGuard, DEFAULT_MAX_OUTPUT_BYTES, MAX_TIMEOUT_SECS, OutputStream, RedactScopes,
    RedactingStream, SharedOutput, char_preview, child_spawn_env, duration_millis,
    redaction_mask_crosses_cut, resolve_spawn_cwd, scope_payload_argv,
    trim_trailing_incomplete_utf8,
};
use crate::process_group::{kill_optional_process_group, wait_and_cleanup_group};
use crate::process_owner::{conversation_home, started_in_profile};
use crate::types::{
    BackgroundProcessInfo, ExecRequest, PinnedCwd, ProcessCompletionEvent, ProcessState,
    TerminalErr,
};
use crate::worker_limits::{
    MemoryScopeSpawn, worker_oom_score_policy, wrap_with_systemd_memory_scope_fresh,
};

/// Default background process deadline in seconds (1 hour) when omitted.
pub const DEFAULT_BG_TIMEOUT_SECS: u64 = 3_600;

/// Grace period used to drain background output readers after process exit.
const READER_DRAIN_GRACE: Duration = Duration::from_secs(1);

/// Maximum time spent reaping a background child after process-group termination.
const REAP_GRACE: Duration = Duration::from_secs(2);

/// Interval between force-kill attempts while a deferred reaper waits for an
/// unreaped child that survived process-group termination.
const REAP_RESIGNAL_INTERVAL: Duration = Duration::from_secs(5);

/// Default broadcast capacity for completion events.
const DEFAULT_BROADCAST_CAPACITY: usize = 128;

/// Maximum number of completed process records retained in registry history.
const MAX_RETAINED_FINISHED: usize = 128;

/// Maximum number of completed process records retained per session.
pub const MAX_RETAINED_FINISHED_PER_SESSION: usize = 32;

/// Maximum running processes across every session in one registry.
pub const MAX_CONCURRENT_RUNNING: usize = 16;

/// Maximum running processes owned by one session.
pub const MAX_CONCURRENT_RUNNING_PER_SESSION: usize = 4;

/// Maximum bytes accepted by one background stdin write.
pub const MAX_STDIN_WRITE_BYTES: usize = 64 * 1024;

/// Maximum time spent acquiring stdin and flushing one write to a background child.
const STDIN_WRITE_TIMEOUT: Duration = Duration::from_secs(5);

/// Minimum timeout accepted by [`BackgroundProcessRegistry::wait`] in milliseconds.
pub const MIN_WAIT_TIMEOUT_MS: u64 = 100;

/// Maximum timeout accepted by [`BackgroundProcessRegistry::wait`] in milliseconds.
pub const MAX_WAIT_TIMEOUT_MS: u64 = 30_000;

/// Maximum captured output retained per background process for polling and logs.
const CAPTURE_MAX_BYTES: usize = 64 * 1024;

/// Maximum bytes returned by one log slice.
const MAX_LOG_SLICE_BYTES: usize = 64 * 1024;

/// Owner used by the legacy unscoped API.
const LEGACY_SESSION_ID: &str = "";

/// Snapshot returned by [`BackgroundProcessRegistry::poll`].
#[derive(Debug, Clone)]
pub struct ProcessPoll {
    /// Process identifier.
    pub id: String,
    /// Current lifecycle state.
    pub state: ProcessState,
    /// Exit code when the process exited normally.
    pub exit_code: Option<i32>,
    /// Redacted output captured since the previous poll.
    pub output: String,
    /// Number of bytes in `output`.
    pub output_bytes: usize,
    /// Number of raw captured bytes retained for this process.
    pub captured_bytes: usize,
    /// Number of complete or partial lines in the retained capture.
    pub captured_lines: usize,
    /// Total raw bytes observed, including bytes discarded past the capture bound.
    pub total_bytes: u64,
    /// Whether output was discarded or a partial line is still buffered.
    pub capture_truncated: bool,
}

/// Snapshot returned by [`BackgroundProcessRegistry::log`].
#[derive(Debug, Clone)]
pub struct ProcessLog {
    /// Process identifier.
    pub id: String,
    /// Current lifecycle state.
    pub state: ProcessState,
    /// Exit code when the process exited normally.
    pub exit_code: Option<i32>,
    /// Redacted log slice.
    pub output: String,
    /// Byte offset applied to the redacted captured output.
    pub offset: usize,
    /// Requested byte limit before bounding.
    pub limit: usize,
    /// Offset to request next, when more captured output remains.
    pub next_offset: Option<usize>,
    /// Number of raw captured bytes retained for this process.
    pub captured_bytes: usize,
    /// Number of complete or partial lines in the retained capture.
    pub captured_lines: usize,
    /// Total raw bytes observed, including bytes discarded past the capture bound.
    pub total_bytes: u64,
    /// Whether the capture or returned slice was shortened.
    pub truncated: bool,
}

/// Snapshot returned by [`BackgroundProcessRegistry::wait`].
#[derive(Debug, Clone)]
pub struct ProcessWait {
    /// Process identifier.
    pub id: String,
    /// Lifecycle state at return time.
    pub state: ProcessState,
    /// Exit code when the process exited normally.
    pub exit_code: Option<i32>,
    /// Whether the wait deadline elapsed before the process finished.
    pub timed_out: bool,
    /// Redacted captured output, bounded to the per-process capture limit.
    pub output: String,
    /// Number of bytes in `output`.
    pub output_bytes: usize,
    /// Number of raw captured bytes retained for this process.
    pub captured_bytes: usize,
    /// Number of complete or partial lines in the retained capture.
    pub captured_lines: usize,
    /// Total raw bytes observed, including bytes discarded past the capture bound.
    pub total_bytes: u64,
    /// Whether output was discarded past the capture bound.
    pub capture_truncated: bool,
}

/// Result returned by [`BackgroundProcessRegistry::write`].
#[derive(Debug, Clone)]
pub struct ProcessWrite {
    /// Process identifier.
    pub id: String,
    /// Number of bytes accepted by the child's stdin pipe.
    pub bytes_written: usize,
    /// Whether the write closed stdin and delivered EOF.
    pub stdin_closed: bool,
}

/// Result returned by [`BackgroundProcessRegistry::close`].
#[derive(Debug, Clone)]
pub struct ProcessClose {
    /// Process identifier.
    pub id: String,
    /// State observed when the process was removed from the registry.
    pub state: ProcessState,
    /// Whether the process was still running and received a termination signal.
    pub was_running: bool,
    /// Whether a termination signal was newly delivered.
    pub killed: bool,
}

type CaptureMap = BTreeMap<String, Arc<StdMutex<JobCapture>>>;

/// Completion channels keyed by session and the profile that owns them.
///
/// A session key alone would let two profiles that reuse it read each other's
/// completion events, including a command and output tail.
type SessionCompletionMap = BTreeMap<(String, String), broadcast::Sender<ProcessCompletionEvent>>;

/// Sort key for retaining the newest finished records: finish time, start time, id.
type FinishedRecordKey = (OffsetDateTime, OffsetDateTime, String);

/// Finished record sort keys grouped by owning session.
type FinishedRecordsBySession = BTreeMap<String, Vec<FinishedRecordKey>>;

/// Jobs whose terminal state was recorded before their child was reaped.
///
/// Values carry the owning `session_id` so the running caps keep counting a
/// process - whether `close()` removed its record or a kill/timeout never
/// reaped it - until the deferred reaper observes the actual exit.
type TerminatingMap = BTreeMap<String, String>;

/// Private channel key used when a caller asks for a blank session subscription.
///
/// Blank identifiers are rejected by mutating APIs, so no process can ever
/// publish to this channel and legacy events cannot leak through it.
const INVALID_SESSION_CHANNEL: &str = "\u{0}invalid-session";

/// Registry managing long-running background shell processes.
pub struct BackgroundProcessRegistry {
    /// Single authoritative synchronized snapshot store for every managed process.
    sync_snapshot: Arc<StdRwLock<BTreeMap<String, BackgroundProcessInfo>>>,
    /// Per-session completion broadcast channels backing scoped subscriptions.
    session_completions: Arc<StdMutex<SessionCompletionMap>>,
    controls: Arc<StdMutex<BTreeMap<String, Arc<KillControl>>>>,
    captures: Arc<StdMutex<CaptureMap>>,
    /// Jobs whose children have not been reaped yet, from `close()` or a kill
    /// or timeout that could not reap within its grace period.
    terminating: Arc<StdMutex<TerminatingMap>>,
    /// Unscoped legacy completion broadcast carrying every session's events.
    completions: broadcast::Sender<ProcessCompletionEvent>,
    default_cwd: PathBuf,
    default_timeout_secs: u64,
    max_timeout_secs: u64,
    default_max_output_bytes: usize,
    secrets: Option<Arc<SecretScope>>,
}

impl BackgroundProcessRegistry {
    /// Create a registry with a default working directory and output bound.
    pub fn new(default_cwd: impl Into<PathBuf>) -> Self {
        Self::with_limits(default_cwd, DEFAULT_MAX_OUTPUT_BYTES)
    }

    /// Create a registry with an explicit default output bound.
    pub fn with_limits(default_cwd: impl Into<PathBuf>, default_max_output_bytes: usize) -> Self {
        let (completions, _receiver) = broadcast::channel(DEFAULT_BROADCAST_CAPACITY);
        Self {
            sync_snapshot: Arc::new(StdRwLock::new(BTreeMap::new())),
            session_completions: Arc::new(StdMutex::new(BTreeMap::new())),
            controls: Arc::new(StdMutex::new(BTreeMap::new())),
            captures: Arc::new(StdMutex::new(BTreeMap::new())),
            terminating: Arc::new(StdMutex::new(BTreeMap::new())),
            completions,
            default_cwd: default_cwd.into(),
            default_timeout_secs: DEFAULT_BG_TIMEOUT_SECS,
            max_timeout_secs: MAX_TIMEOUT_SECS,
            default_max_output_bytes,
            secrets: None,
        }
    }

    /// Configure the default and maximum deadline (in seconds) for background processes.
    ///
    /// This legacy builder sets both bounds, so a short value also caps explicit
    /// per-request timeouts. Use [`Self::with_max_timeout`] afterwards to keep a
    /// short default while allowing callers to request up to 24 hours.
    #[must_use]
    pub fn with_timeout(mut self, default_timeout_secs: u64) -> Self {
        let bounded = default_timeout_secs.clamp(1, MAX_TIMEOUT_SECS);
        self.default_timeout_secs = bounded;
        self.max_timeout_secs = bounded;
        self
    }

    /// Configure only the maximum explicit deadline (in seconds) for background processes.
    ///
    /// Background jobs deliberately have a higher ceiling than short foreground
    /// commands: callers may request any value up to [`MAX_TIMEOUT_SECS`] (24
    /// hours) even when the default background deadline is much shorter.
    #[must_use]
    pub fn with_max_timeout(mut self, max_timeout_secs: u64) -> Self {
        self.max_timeout_secs = max_timeout_secs.clamp(1, MAX_TIMEOUT_SECS);
        self
    }

    /// Attach a secret scope used to redact logs, snapshots, and completion events.
    #[must_use]
    pub fn with_secrets(mut self, secrets: Arc<SecretScope>) -> Self {
        self.secrets = Some(secrets);
        self
    }

    /// Return the default deadline in seconds for managed processes.
    #[must_use]
    pub const fn default_timeout_secs(&self) -> u64 {
        self.default_timeout_secs
    }

    /// Return the maximum explicit deadline in seconds for managed processes.
    #[must_use]
    pub const fn max_timeout_secs(&self) -> u64 {
        self.max_timeout_secs
    }

    /// Resolve an omitted or explicit per-request background deadline.
    ///
    /// Explicit requests may exceed the default background deadline (and the
    /// shorter foreground default), but never exceed [`MAX_TIMEOUT_SECS`].
    fn effective_timeout_secs(&self, requested: Option<u64>) -> u64 {
        let max_timeout = self.max_timeout_secs.clamp(1, MAX_TIMEOUT_SECS);
        let default_timeout = self.default_timeout_secs.clamp(1, max_timeout);
        requested.map_or(default_timeout, |seconds| seconds.clamp(1, max_timeout))
    }

    /// Return the default and maximum combined output byte bound for managed processes.
    #[must_use]
    pub const fn default_max_output_bytes(&self) -> usize {
        self.default_max_output_bytes
    }

    /// Spawn an unscoped background process through the legacy API.
    pub fn spawn(&self, req: ExecRequest) -> HermesResult<String> {
        self.spawn_for_session_internal(req, LEGACY_SESSION_ID, false)
    }

    /// Spawn a background shell process owned by `session_id` with stdin redirected to null.
    ///
    /// Explicit session identifiers must be non-blank and have no surrounding
    /// whitespace; the blank legacy owner is reachable only through
    /// [`Self::spawn`].
    pub fn spawn_for_session(&self, req: ExecRequest, session_id: &str) -> HermesResult<String> {
        validate_session_id(session_id)?;
        self.spawn_for_session_internal(req, session_id, false)
    }

    /// Spawn a background shell process owned by `session_id`, optionally piping stdin.
    ///
    /// Explicit session identifiers must be non-blank and have no surrounding
    /// whitespace; the blank legacy owner is reachable only through
    /// [`Self::spawn`].
    pub fn spawn_for_session_with_stdin(
        &self,
        req: ExecRequest,
        session_id: &str,
        pipe_stdin: bool,
    ) -> HermesResult<String> {
        validate_session_id(session_id)?;
        self.spawn_for_session_internal(req, session_id, pipe_stdin)
    }

    fn spawn_for_session_internal(
        &self,
        req: ExecRequest,
        session_id: &str,
        pipe_stdin: bool,
    ) -> HermesResult<String> {
        let ExecRequest {
            command,
            cwd,
            timeout_secs,
            env,
            max_output_bytes,
            cwd_fd,
            secrets: request_secrets,
        } = req;
        if command.trim().is_empty() {
            return Err(TerminalErr::InvalidRequest(
                "background command must not be empty".to_owned(),
            )
            .into());
        }
        let cwd = cwd.unwrap_or_else(|| self.default_cwd.clone());
        // The redaction scopes are initialized before any validation error so
        // secret-bearing paths never travel back to the caller. The request's
        // explicit environment values are attached here, before any clone of
        // `secrets` is taken, so a secret passed through `ExecRequest.env` is
        // redacted from background job output exactly as it is for foreground
        // execution.
        let secrets =
            RedactScopes::new(request_secrets, self.secrets.clone()).with_env_values(&env);
        if cwd_fd.is_none() && !cwd.is_dir() {
            return Err(TerminalErr::InvalidRequest(format!(
                "background working directory does not exist: {}",
                secrets.redact(&cwd.display().to_string())
            ))
            .into());
        }
        validate_background_cwd(&cwd, cwd_fd.as_ref())?;
        let runtime = tokio::runtime::Handle::try_current().map_err(|_| {
            TerminalErr::Backend(
                "background process spawning requires an active Tokio runtime".to_owned(),
            )
        })?;
        let timeout_secs = self.effective_timeout_secs(timeout_secs);
        let max_output_bytes = max_output_bytes
            .map_or(self.default_max_output_bytes, |requested| {
                requested.min(self.default_max_output_bytes)
            });
        let redacted_command = secrets.redact(&command);
        // The snapshot outlives this request, and later callers only have
        // their own session scope when they echo it, so the recorded working
        // directory is stored already redacted with the request scope - the
        // one that also carries the sensitive values this request supplied
        // through `env`.
        let snapshot_cwd = redacted_snapshot_cwd(&cwd, &secrets);
        let id = uuid::Uuid::new_v4().to_string();
        let started_at = OffsetDateTime::now_utc();
        let started = Instant::now();

        tracing::debug!(
            process_id = %id,
            command = %char_preview(&redacted_command, 256),
            cwd = %snapshot_cwd.display(),
            timeout_secs,
            pipe_stdin,
            "spawning background process"
        );

        let snapshot = self.sync_snapshot.write().map_err(|_| {
            TerminalErr::Backend("background registry lock was unavailable during spawn".to_owned())
        })?;
        {
            let terminating = self.terminating.lock().map_err(|_| {
                TerminalErr::Backend(
                    "background terminating lock was unavailable during spawn".to_owned(),
                )
            })?;
            enforce_running_cap(&snapshot, &terminating, session_id)?;
        }

        // Enforce the per-worker memory bound where the worker starts: on
        // Linux, when a fresh systemd-run availability verdict exists, the
        // `sh -c` argv below is prefixed with a `systemd-run --user --scope`
        // wrapper carrying `MemoryMax=effective_worker_memory_max` of the
        // request's profile scope. This spawn path cannot await a probe, so a
        // stale verdict runs this one command unwrapped while a detached
        // refresh re-probes; fail-soft either way. Only the wrapper receives
        // the user-bus coordinates it needs to reach the user manager: the
        // payload is relay-wrapped so the command inside the scope cannot
        // observe them.
        let unit_suffix = format!(
            "background-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        );
        let memory_scope =
            wrap_with_systemd_memory_scope_fresh(&unit_suffix, secrets.request_scope(), &runtime);

        let mut child = spawn_background_child(
            &command,
            &cwd,
            cwd_fd.as_ref(),
            &env,
            pipe_stdin,
            memory_scope.as_ref(),
        )
        .inspect_err(|error| {
            tracing::warn!(
                process_id = %id,
                error = %secrets.redact(&error.to_string()),
                "failed to spawn background process"
            );
        })?;
        drop(cwd_fd);
        drop(command);
        let pgid = child.id();
        let (stdout, stderr, stdin) = take_child_pipes(&mut child, pgid, pipe_stdin)?;

        self.register_spawned_child(
            &runtime,
            snapshot,
            SpawnedChild {
                id: id.clone(),
                session_id: session_id.to_owned(),
                owner_home: conversation_home(),
                command: redacted_command,
                cwd: snapshot_cwd,
                started_at,
                started,
                timeout_secs,
                max_output_bytes,
                secrets,
                child,
                pgid,
                stdout,
                stderr,
                stdin,
                stdin_piped: pipe_stdin,
            },
        )?;
        Ok(id)
    }

    fn register_spawned_child(
        &self,
        runtime: &tokio::runtime::Handle,
        mut snapshot: StdRwLockWriteGuard<'_, BTreeMap<String, BackgroundProcessInfo>>,
        mut spawned: SpawnedChild,
    ) -> HermesResult<()> {
        let capture = Arc::new(StdMutex::new(JobCapture::new(
            spawned.secrets.clone(),
            spawned.max_output_bytes.min(CAPTURE_MAX_BYTES),
        )));
        if let Ok(mut captures) = self.captures.lock() {
            captures.insert(spawned.id.clone(), Arc::clone(&capture));
        } else {
            cleanup_failed_spawn(&mut spawned.child, spawned.pgid);
            return Err(TerminalErr::Backend(
                "background capture lock was unavailable during spawn".to_owned(),
            )
            .into());
        }

        let info = BackgroundProcessInfo {
            id: spawned.id.clone(),
            session_id: spawned.session_id.clone(),
            owner_home: spawned.owner_home.clone(),
            command: spawned.command.clone(),
            cwd: spawned.cwd,
            state: ProcessState::Running,
            started_at: spawned.started_at,
            finished_at: None,
            output_preview: String::new(),
        };
        snapshot.insert(spawned.id.clone(), info);
        evict_finished_records(&mut snapshot);
        prune_captures(&self.captures, &snapshot);
        prune_session_completions(&self.session_completions, &snapshot);
        drop(snapshot);

        let control = Arc::new(KillControl {
            notify: Notify::new(),
            kill_requested: AtomicBool::new(false),
            pgid: StdMutex::new(spawned.pgid),
            stdin: Mutex::new(spawned.stdin),
            stdin_piped: spawned.stdin_piped,
        });
        if let Ok(mut controls) = self.controls.lock() {
            controls.insert(spawned.id.clone(), Arc::clone(&control));
        } else {
            cleanup_failed_spawn(&mut spawned.child, spawned.pgid);
            if let Ok(mut snapshot) = self.sync_snapshot.write() {
                snapshot.remove(&spawned.id);
            }
            if let Ok(mut captures) = self.captures.lock() {
                captures.remove(&spawned.id);
            }
            return Err(TerminalErr::Backend(
                "background control lock was unavailable during spawn".to_owned(),
            )
            .into());
        }

        let session_sender = completion_sender_for_session(
            &self.session_completions,
            &spawned.session_id,
            &spawned.owner_home,
        );
        let context = MonitorContext {
            id: spawned.id,
            session_id: spawned.session_id,
            pgid: spawned.pgid,
            command: spawned.command,
            started: spawned.started,
            timeout_secs: spawned.timeout_secs,
            reap_grace: REAP_GRACE,
            max_output_bytes: spawned.max_output_bytes,
            secrets: spawned.secrets,
            sync_snapshot: Arc::clone(&self.sync_snapshot),
            session_completions: Arc::clone(&self.session_completions),
            session_sender,
            controls: Arc::clone(&self.controls),
            captures: Arc::clone(&self.captures),
            terminating: Arc::clone(&self.terminating),
            completions: self.completions.clone(),
            control,
            capture,
            #[cfg(test)]
            force_initial_reap_timeout: false,
        };
        let child = spawned.child;
        let stdout = spawned.stdout;
        let stderr = spawned.stderr;
        runtime.spawn(async move {
            monitor_process(child, stdout, stderr, context).await;
        });
        Ok(())
    }

    /// List snapshots of all known processes in start-time order.
    ///
    /// This unscoped administrative API returns records for every session;
    /// each [`BackgroundProcessInfo`] carries its owning `session_id`.
    /// Session-scoped operations must use [`Self::list_for_session`] instead.
    pub fn list(&self) -> Vec<BackgroundProcessInfo> {
        let Ok(snapshot) = self.sync_snapshot.read() else {
            return Vec::new();
        };
        let mut processes: Vec<BackgroundProcessInfo> = snapshot.values().cloned().collect();
        processes.sort_by(|left, right| {
            left.started_at
                .cmp(&right.started_at)
                .then_with(|| left.id.cmp(&right.id))
        });
        processes
    }

    /// Retrieve a legacy unscoped process snapshot by identifier.
    ///
    /// Session-scoped processes are only visible through
    /// [`Self::get_for_session`].
    #[cfg(test)]
    pub(crate) fn get(&self, id: &str) -> Option<BackgroundProcessInfo> {
        let Ok(snapshot) = self.sync_snapshot.read() else {
            return None;
        };
        snapshot
            .get(id)
            .filter(|info| info.session_id == LEGACY_SESSION_ID)
            .cloned()
    }

    /// List only processes owned by `session_id`, in start-time order.
    ///
    /// Explicit session identifiers must be non-blank and have no surrounding
    /// whitespace. Non-canonical identifiers never see legacy or session-owned
    /// records.
    pub fn list_for_session(&self, session_id: &str) -> Vec<BackgroundProcessInfo> {
        let Some(session_id) = explicit_session_id(session_id) else {
            return Vec::new();
        };
        let home = conversation_home();
        let Ok(snapshot) = self.sync_snapshot.read() else {
            return Vec::new();
        };
        let mut processes: Vec<BackgroundProcessInfo> = snapshot
            .values()
            .filter(|info| {
                info.session_id == session_id && started_in_profile(&info.owner_home, &home)
            })
            .cloned()
            .collect();
        processes.sort_by(|left, right| {
            left.started_at
                .cmp(&right.started_at)
                .then_with(|| left.id.cmp(&right.id))
        });
        processes
    }

    /// Retrieve a process only when it belongs to `session_id`.
    ///
    /// Blank, whitespace-padded, and reserved identifiers never resolve a record.
    pub fn get_for_session(&self, id: &str, session_id: &str) -> Option<BackgroundProcessInfo> {
        let session_id = explicit_session_id(session_id)?;
        let home = conversation_home();
        let Ok(snapshot) = self.sync_snapshot.read() else {
            return None;
        };
        snapshot
            .get(id)
            .filter(|info| {
                info.session_id == session_id && started_in_profile(&info.owner_home, &home)
            })
            .cloned()
    }

    /// Request termination only when the process belongs to `session_id`.
    pub fn kill_for_session(&self, id: &str, session_id: &str) -> HermesResult<bool> {
        if self.get_for_session(id, session_id).is_none() {
            return Ok(false);
        }
        Ok(self.kill_running(id))
    }

    /// Return redacted output captured since the previous poll.
    ///
    /// Only `session_id` may inspect the job. While the process is running,
    /// output is released at complete-line boundaries so a credential split
    /// across two pipe reads is redacted as one unit before being returned.
    pub fn poll(&self, session_id: &str, job_id: &str) -> HermesResult<ProcessPoll> {
        let info = self.owned_info(session_id, job_id)?;
        let capture = self.capture(job_id)?;
        let finished = is_finished(info.state);
        let mut guard = capture
            .lock()
            .map_err(|_| TerminalErr::Backend("background capture lock was poisoned".to_owned()))?;
        let (output, _raw_bytes, _truncated) = guard.take_unread(finished);
        if finished {
            guard.completion_consumed = true;
        }
        let output_bytes = output.len();
        let capture_truncated = guard.truncated || guard.has_pending_output();
        Ok(ProcessPoll {
            id: info.id,
            state: info.state,
            exit_code: exit_code(info.state),
            output,
            output_bytes,
            captured_bytes: guard.captured_bytes(),
            captured_lines: guard.captured_lines(),
            total_bytes: guard.total_bytes,
            capture_truncated,
        })
    }

    /// Return whether this session has read a finished process's exit or output.
    ///
    /// Running polls, unknown jobs, cross-session probes, and poisoned capture
    /// state all return `false`, so a queued completion is never withdrawn on
    /// incomplete evidence.
    #[must_use]
    pub fn is_completion_consumed(&self, session_id: &str, job_id: &str) -> bool {
        let Some(info) = self.get_for_session(job_id, session_id) else {
            return false;
        };
        if !is_finished(info.state) {
            return false;
        }
        self.capture(job_id)
            .ok()
            .and_then(|capture| capture.lock().ok().map(|guard| guard.completion_consumed))
            .unwrap_or(false)
    }

    /// Return a bounded slice of redacted captured output.
    ///
    /// `offset` and `limit` address the redacted captured byte stream. While the
    /// process is running, an incomplete trailing line is withheld so secrets
    /// split across pipe reads are redacted as one unit before being returned.
    /// Only `session_id` may inspect the job.
    pub fn log(
        &self,
        session_id: &str,
        job_id: &str,
        offset: usize,
        limit: usize,
    ) -> HermesResult<ProcessLog> {
        if limit == 0 {
            return Err(TerminalErr::InvalidRequest(
                "log limit must be greater than zero".to_owned(),
            )
            .into());
        }
        let info = self.owned_info(session_id, job_id)?;
        let capture = self.capture(job_id)?;
        let finished = is_finished(info.state);
        let mut guard = capture
            .lock()
            .map_err(|_| TerminalErr::Backend("background capture lock was poisoned".to_owned()))?;
        if finished {
            guard.finish();
            guard.completion_consumed = true;
        }
        let redacted = guard.redacted_text(finished);
        let total = redacted.len();
        let mut start = offset.min(total);
        while start < total && !redacted.is_char_boundary(start) {
            start = start.saturating_add(1);
        }
        let bounded_limit = limit.min(MAX_LOG_SLICE_BYTES);
        let mut end = start.saturating_add(bounded_limit).min(total);
        while end > start && !redacted.is_char_boundary(end) {
            end = end.saturating_sub(1);
        }
        if end == start && start < total {
            end = start.saturating_add(1);
            while end < total && !redacted.is_char_boundary(end) {
                end = end.saturating_add(1);
            }
        }
        start = clean_cut(&redacted, start, CutSide::Tail, |part| {
            guard.stdout_redactor.redact_complete(part)
        });
        end = clean_cut(&redacted, end.max(start), CutSide::Head, |part| {
            guard.stdout_redactor.redact_complete(part)
        })
        .max(start);
        let truncated =
            guard.truncated || end < total || guard.has_incomplete_trailing_line(finished);
        let output = redacted
            .get(start..end)
            .map_or_default(|slice| guard.stdout_redactor.redact_complete(slice));
        Ok(ProcessLog {
            id: info.id,
            state: info.state,
            exit_code: exit_code(info.state),
            output,
            offset: start,
            limit,
            next_offset: (end < total).then_some(end),
            captured_bytes: guard.captured_bytes(),
            captured_lines: guard.captured_lines(),
            total_bytes: guard.total_bytes,
            truncated,
        })
    }

    /// Await process exit for at most `timeout_ms`, clamped to 100–30,000 ms.
    ///
    /// No registry mutex is held across an `.await`; completion is observed by
    /// checking the session-scoped snapshot and waiting on the completion
    /// broadcast. Only `session_id` may observe the job.
    pub async fn wait(
        &self,
        session_id: &str,
        job_id: &str,
        timeout_ms: u64,
    ) -> HermesResult<ProcessWait> {
        let timeout =
            Duration::from_millis(timeout_ms.clamp(MIN_WAIT_TIMEOUT_MS, MAX_WAIT_TIMEOUT_MS));
        let deadline = Instant::now() + timeout;
        let initial = self.owned_info(session_id, job_id)?;
        if is_finished(initial.state) {
            return self.wait_snapshot(initial, false);
        }
        let mut receiver = self.subscribe_for_session(session_id);
        loop {
            let info = self.owned_info(session_id, job_id)?;
            if is_finished(info.state) {
                return self.wait_snapshot(info, false);
            }
            let remaining = match deadline.checked_duration_since(Instant::now()) {
                Some(remaining) if !remaining.is_zero() => remaining,
                _ => return self.wait_snapshot(info, true),
            };
            match tokio::time::timeout(remaining, receiver.recv()).await {
                Ok(Ok(event)) if event.id == job_id => {}
                Ok(Ok(_) | Err(broadcast::error::RecvError::Lagged(_))) => {}
                Ok(Err(broadcast::error::RecvError::Closed)) => {
                    tokio::task::yield_now().await;
                }
                Err(_) => return self.wait_snapshot(info, true),
            }
        }
    }

    /// Write bounded UTF-8 bytes to the child's stdin pipe.
    ///
    /// Returns a clear error when the job is not owned by `session_id`, has
    /// already exited, or its stdin has been closed. When `close_stdin` is
    /// `true`, stdin is dropped after the write to deliver EOF.
    pub async fn write(
        &self,
        session_id: &str,
        job_id: &str,
        data: &str,
        close_stdin: bool,
    ) -> HermesResult<ProcessWrite> {
        if data.len() > MAX_STDIN_WRITE_BYTES {
            return Err(TerminalErr::InvalidRequest(format!(
                "stdin write exceeds the {MAX_STDIN_WRITE_BYTES}-byte limit"
            ))
            .into());
        }
        let info = self.owned_info(session_id, job_id)?;
        if is_finished(info.state) {
            return Err(TerminalErr::InvalidRequest(format!(
                "background process '{job_id}' has already completed; stdin is closed"
            ))
            .into());
        }
        let control = {
            let controls = self.controls.lock().map_err(|_| {
                TerminalErr::Backend("background control lock was poisoned".to_owned())
            })?;
            controls.get(job_id).cloned()
        }
        .ok_or_else(|| {
            TerminalErr::InvalidRequest(format!(
                "stdin is not available for background process '{job_id}'"
            ))
        })?;
        if !control.stdin_piped {
            return Err(TerminalErr::InvalidRequest(format!(
                "stdin was not piped for background process '{job_id}'; start it with 'stdin: true'"
            ))
            .into());
        }
        let write_result = tokio::time::timeout(STDIN_WRITE_TIMEOUT, async {
            let mut guard = control.stdin.lock().await;
            let Some(stdin) = guard.as_mut() else {
                return Err(TerminalErr::InvalidRequest(format!(
                    "stdin for background process '{job_id}' is already closed"
                ))
                .into());
            };
            if let Err(error) = stdin.write_all(data.as_bytes()).await {
                if error.kind() == std::io::ErrorKind::BrokenPipe {
                    guard.take();
                    return Err(TerminalErr::InvalidRequest(format!(
                        "stdin for background process '{job_id}' is closed"
                    ))
                    .into());
                }
                return Err(TerminalErr::Io(error).into());
            }
            if let Err(error) = stdin.flush().await {
                if error.kind() == std::io::ErrorKind::BrokenPipe {
                    guard.take();
                    return Err(TerminalErr::InvalidRequest(format!(
                        "stdin for background process '{job_id}' is closed"
                    ))
                    .into());
                }
                return Err(TerminalErr::Io(error).into());
            }
            let mut closed = false;
            if close_stdin {
                guard.take();
                closed = true;
            }
            Ok::<bool, HermesError>(closed)
        })
        .await;
        let closed = if let Ok(inner) = write_result {
            inner?
        } else {
            close_stdin_after_write_timeout(&control).await;
            return Err(TerminalErr::Io(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                format!("timed out writing to stdin of background process '{job_id}'"),
            ))
            .into());
        };
        Ok(ProcessWrite {
            id: info.id,
            bytes_written: data.len(),
            stdin_closed: closed,
        })
    }

    /// Terminate a running job and remove it from the registry.
    ///
    /// Returns `None` when the identifier is unknown or owned by another
    /// session, making cross-session probes indistinguishable from missing ids.
    ///
    /// A running job stays counted against the per-session and global running
    /// caps until its child is actually reaped, so a tight spawn-and-close
    /// loop cannot exceed either bound.
    pub fn close(&self, session_id: &str, job_id: &str) -> HermesResult<Option<ProcessClose>> {
        let Some(session_id) = explicit_session_id(session_id) else {
            return Ok(None);
        };
        let home = conversation_home();
        let (info, was_running) = {
            let mut snapshot = self
                .sync_snapshot
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            let Some(info) = snapshot
                .get(job_id)
                .filter(|info| {
                    info.session_id == session_id && started_in_profile(&info.owner_home, &home)
                })
                .cloned()
            else {
                return Ok(None);
            };
            let was_running = info.state == ProcessState::Running;
            let _ = snapshot.remove(job_id);
            if was_running {
                let _ = self
                    .terminating
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .insert(job_id.to_owned(), session_id.to_owned());
            }
            prune_session_completions(&self.session_completions, &snapshot);
            (info, was_running)
        };
        let killed = was_running && self.kill_running(job_id);
        let control = self
            .controls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(job_id);
        if let Some(control) = control
            && let Ok(mut stdin) = control.stdin.try_lock()
        {
            let _ = stdin.take();
        }
        let _ = self
            .captures
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(job_id);
        Ok(Some(ProcessClose {
            id: info.id,
            state: info.state,
            was_running,
            killed,
        }))
    }

    /// Resolve an owned snapshot or return a session-neutral not-found error.
    fn owned_info(&self, session_id: &str, job_id: &str) -> HermesResult<BackgroundProcessInfo> {
        self.get_for_session(job_id, session_id)
            .ok_or_else(|| not_found_error(job_id).into())
    }

    /// Clone the capture handle for an existing job.
    fn capture(&self, job_id: &str) -> HermesResult<Arc<StdMutex<JobCapture>>> {
        let captures = self
            .captures
            .lock()
            .map_err(|_| TerminalErr::Backend("background capture lock was poisoned".to_owned()))?;
        captures
            .get(job_id)
            .cloned()
            .ok_or_else(|| not_found_error(job_id).into())
    }

    /// Collect the redacted captured output for a finished or timed-out wait.
    ///
    /// While the process is still running, an incomplete trailing line is withheld
    /// until terminated or process exit to avoid exposing split secrets.
    fn wait_snapshot(
        &self,
        info: BackgroundProcessInfo,
        timed_out: bool,
    ) -> HermesResult<ProcessWait> {
        let capture = self.capture(&info.id)?;
        let finished = !timed_out && is_finished(info.state);
        let mut guard = capture
            .lock()
            .map_err(|_| TerminalErr::Backend("background capture lock was poisoned".to_owned()))?;
        if finished {
            guard.finish();
            guard.completion_consumed = true;
        }
        let output = guard.redacted_text(finished);
        let output_bytes = output.len();
        Ok(ProcessWait {
            id: info.id,
            state: info.state,
            exit_code: exit_code(info.state),
            timed_out,
            output,
            output_bytes,
            captured_bytes: guard.captured_bytes(),
            captured_lines: guard.captured_lines(),
            total_bytes: guard.total_bytes,
            capture_truncated: guard.truncated || guard.has_incomplete_trailing_line(finished),
        })
    }

    /// Request termination of a legacy unscoped running process.
    ///
    /// Returns `true` when a live process was signalled and `false` when the
    /// identifier is unknown, owned by a session, or already completed.
    #[cfg(test)]
    pub(crate) fn kill(&self, id: &str) -> bool {
        if self.get(id).is_none() {
            return false;
        }
        self.kill_running(id)
    }

    /// Request termination of a running process after ownership is checked.
    fn kill_running(&self, id: &str) -> bool {
        let control = {
            let controls = self.controls.lock().unwrap_or_else(PoisonError::into_inner);
            controls.get(id).cloned()
        };
        let Some(control) = control else {
            return false;
        };
        if control.kill_requested.swap(true, Ordering::SeqCst) {
            return false;
        }
        control.signal_group();
        control.notify.notify_one();
        true
    }

    /// Subscribe to terminal-state completion events for every session.
    ///
    /// This unscoped compatibility API receives events from all sessions; each
    /// [`ProcessCompletionEvent`] carries its owning `session_id` field so
    /// callers can filter. Prefer [`Self::subscribe_for_session`] to observe
    /// only one session.
    pub fn subscribe(&self) -> broadcast::Receiver<ProcessCompletionEvent> {
        self.completions.subscribe()
    }

    /// Subscribe to terminal-state completion events for `session_id` only.
    ///
    /// Blank, whitespace-padded, and reserved identifiers are routed to a
    /// private unused channel, so they can never observe legacy or session-owned
    /// events.
    pub fn subscribe_for_session(
        &self,
        session_id: &str,
    ) -> broadcast::Receiver<ProcessCompletionEvent> {
        let key = explicit_session_id(session_id).unwrap_or(INVALID_SESSION_CHANNEL);
        let home = conversation_home();
        completion_sender_for_session(&self.session_completions, key, &home).subscribe()
    }

    /// Request termination of every live background process.
    ///
    /// Returns the number of processes that were newly signalled.
    pub fn kill_all(&self) -> usize {
        let controls: Vec<_> = self
            .controls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .values()
            .cloned()
            .collect();
        let mut signalled = 0;
        for control in controls {
            if !control.kill_requested.swap(true, Ordering::SeqCst) {
                control.signal_group();
                control.notify.notify_one();
                signalled += 1;
            }
        }
        signalled
    }

    /// Serialize all known process snapshots as a structured JSON array.
    #[cfg(test)]
    pub(crate) fn list_json(&self) -> HermesResult<String> {
        Ok(serde_json::to_string(&self.list())?)
    }
}

impl Drop for BackgroundProcessRegistry {
    fn drop(&mut self) {
        let _ = self.kill_all();
    }
}

/// Return whether a process snapshot represents a terminal state.
fn is_finished(state: ProcessState) -> bool {
    !matches!(state, ProcessState::Running)
}

/// Reject a spawn when either the global or the owner's running cap is full.
///
/// Deferred reaps remain charged to their owning session, so one session can
/// hold at most its per-session share of the global capacity even while its
/// children are stuck unreaped.
fn enforce_running_cap(
    records: &BTreeMap<String, BackgroundProcessInfo>,
    terminating: &TerminatingMap,
    session_id: &str,
) -> HermesResult<()> {
    let mut global_running = 0_usize;
    let mut session_running = 0_usize;
    for info in records
        .values()
        .filter(|info| info.state == ProcessState::Running)
    {
        global_running = global_running.saturating_add(1);
        if info.session_id == session_id {
            session_running = session_running.saturating_add(1);
        }
    }
    for owner in terminating.values() {
        global_running = global_running.saturating_add(1);
        if owner == session_id {
            session_running = session_running.saturating_add(1);
        }
    }
    if global_running >= MAX_CONCURRENT_RUNNING {
        return Err(TerminalErr::Backend(format!(
            "background process limit reached: at most {MAX_CONCURRENT_RUNNING} processes may run concurrently"
        ))
        .into());
    }
    if session_running >= MAX_CONCURRENT_RUNNING_PER_SESSION {
        return Err(TerminalErr::Backend(format!(
            "session background process limit reached: at most {MAX_CONCURRENT_RUNNING_PER_SESSION} processes may run concurrently"
        ))
        .into());
    }
    Ok(())
}

/// Retain only the newest completed records under per-session and global caps.
///
/// Each session is trimmed to [`MAX_RETAINED_FINISHED_PER_SESSION`] first so a
/// noisy session evicts its own oldest records. The global
/// [`MAX_RETAINED_FINISHED`] bound is then enforced by evicting from the session
/// with the most finished records, so a busy session cannot wipe out a quiet
/// session's history.
fn evict_finished_records(records: &mut BTreeMap<String, BackgroundProcessInfo>) {
    let mut per_session = FinishedRecordsBySession::new();
    for (id, info) in records.iter().filter(|(_, info)| is_finished(info.state)) {
        per_session
            .entry(info.session_id.clone())
            .or_default()
            .push((
                info.finished_at.unwrap_or(info.started_at),
                info.started_at,
                id.clone(),
            ));
    }
    for entries in per_session.values_mut() {
        if entries.len() <= MAX_RETAINED_FINISHED_PER_SESSION {
            continue;
        }
        entries.sort_by(compare_finished_records);
        let excess = entries
            .len()
            .saturating_sub(MAX_RETAINED_FINISHED_PER_SESSION);
        for (_, _, id) in entries.iter().take(excess) {
            records.remove(id);
        }
    }

    loop {
        let mut by_session = FinishedRecordsBySession::new();
        let mut total = 0_usize;
        for (id, info) in records.iter().filter(|(_, info)| is_finished(info.state)) {
            total = total.saturating_add(1);
            by_session
                .entry(info.session_id.clone())
                .or_default()
                .push((
                    info.finished_at.unwrap_or(info.started_at),
                    info.started_at,
                    id.clone(),
                ));
        }
        if total <= MAX_RETAINED_FINISHED {
            break;
        }
        let Some((_session, mut entries)) =
            by_session
                .into_iter()
                .max_by(|(left_session, left), (right_session, right)| {
                    left.len()
                        .cmp(&right.len())
                        .then_with(|| right_session.cmp(left_session))
                })
        else {
            break;
        };
        entries.sort_by(compare_finished_records);
        let Some((_, _, id)) = entries.into_iter().next() else {
            break;
        };
        records.remove(&id);
    }
}

fn compare_finished_records(
    left: &FinishedRecordKey,
    right: &FinishedRecordKey,
) -> std::cmp::Ordering {
    left.0
        .cmp(&right.0)
        .then_with(|| left.1.cmp(&right.1))
        .then_with(|| left.2.cmp(&right.2))
}

/// Completion event sender plus immutable context for one background process.
struct MonitorContext {
    id: String,
    session_id: String,
    pgid: Option<u32>,
    command: String,
    started: Instant,
    timeout_secs: u64,
    reap_grace: Duration,
    max_output_bytes: usize,
    secrets: RedactScopes,
    sync_snapshot: Arc<StdRwLock<BTreeMap<String, BackgroundProcessInfo>>>,
    session_completions: Arc<StdMutex<SessionCompletionMap>>,
    session_sender: broadcast::Sender<ProcessCompletionEvent>,
    controls: Arc<StdMutex<BTreeMap<String, Arc<KillControl>>>>,
    captures: Arc<StdMutex<CaptureMap>>,
    terminating: Arc<StdMutex<TerminatingMap>>,
    completions: broadcast::Sender<ProcessCompletionEvent>,
    control: Arc<KillControl>,
    capture: Arc<StdMutex<JobCapture>>,
    /// Test-only hook: report the initial reap as timed out without signalling
    /// the child, so `monitor_process` hands a still-running child to the
    /// deferred reaper.
    #[cfg(test)]
    force_initial_reap_timeout: bool,
}

struct SpawnedChild {
    id: String,
    session_id: String,
    owner_home: String,
    command: String,
    cwd: PathBuf,
    started_at: OffsetDateTime,
    started: Instant,
    timeout_secs: u64,
    max_output_bytes: usize,
    secrets: RedactScopes,
    child: Child,
    pgid: Option<u32>,
    stdout: ChildStdout,
    stderr: ChildStderr,
    stdin: Option<ChildStdin>,
    stdin_piped: bool,
}

fn take_child_pipes(
    child: &mut Child,
    pgid: Option<u32>,
    pipe_stdin: bool,
) -> HermesResult<(ChildStdout, ChildStderr, Option<ChildStdin>)> {
    let Some(stdout) = child.stdout.take() else {
        cleanup_failed_spawn(child, pgid);
        return Err(
            TerminalErr::Backend("background stdout pipe was not available".to_owned()).into(),
        );
    };
    let Some(stderr) = child.stderr.take() else {
        cleanup_failed_spawn(child, pgid);
        return Err(
            TerminalErr::Backend("background stderr pipe was not available".to_owned()).into(),
        );
    };
    let stdin = if pipe_stdin {
        let Some(stdin) = child.stdin.take() else {
            cleanup_failed_spawn(child, pgid);
            return Err(
                TerminalErr::Backend("background stdin pipe was not available".to_owned()).into(),
            );
        };
        Some(stdin)
    } else {
        None
    };
    Ok((stdout, stderr, stdin))
}

struct KillControl {
    notify: Notify,
    kill_requested: AtomicBool,
    pgid: StdMutex<Option<u32>>,
    stdin: Mutex<Option<ChildStdin>>,
    stdin_piped: bool,
}

impl KillControl {
    fn signal_group(&self) {
        let pgid = self.pgid.lock().unwrap_or_else(PoisonError::into_inner);
        kill_optional_process_group(*pgid);
    }

    fn mark_reaped(&self) {
        *self.pgid.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }
}

fn live_child_process_group(child: &Child, pgid: Option<u32>) -> Option<u32> {
    child.id().filter(|&pid| pgid == Some(pid))
}

async fn close_stdin_after_write_timeout(control: &KillControl) {
    let _ = control.stdin.lock().await.take();
}

fn finish_capture(capture: &StdMutex<JobCapture>) {
    capture
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .finish();
}

fn redacted_command_preview(secrets: &RedactScopes, command: &str, max_chars: usize) -> String {
    char_preview(&secrets.redact(command), max_chars)
}

fn redacted_error_text(secrets: &RedactScopes, error: &std::io::Error) -> String {
    secrets.redact(&error.to_string())
}

enum WaitOutcome {
    Exited(std::io::Result<std::process::ExitStatus>),
    KillRequested,
    Deadline,
}

async fn monitor_process(
    mut child: Child,
    stdout: ChildStdout,
    stderr: ChildStderr,
    context: MonitorContext,
) {
    let shared_output = Arc::new(Mutex::new(SharedOutput::with_secrets(
        context.max_output_bytes,
        context.secrets.clone(),
    )));
    let stdout_task = tokio::spawn(read_stream_captured(
        stdout,
        Arc::clone(&shared_output),
        OutputStream::Stdout,
        Arc::clone(&context.capture),
    ));
    let stderr_task = tokio::spawn(read_stream_captured(
        stderr,
        Arc::clone(&shared_output),
        OutputStream::Stderr,
        Arc::clone(&context.capture),
    ));
    let mut cleanup = ChildCleanupGuard::new(context.pgid);
    cleanup.track_readers(&stdout_task, &stderr_task);

    let (state, reaped) = wait_for_terminal_state(&mut child, &context).await;
    if reaped {
        context.control.mark_reaped();
        sync_control_removal(&context.controls, &context.id);
        cleanup.child_reaped();
    }
    if !matches!(state, ProcessState::Exited { .. }) {
        stdout_task.abort();
        stderr_task.abort();
    }

    let duration_ms = duration_millis(context.started.elapsed());
    let finished_at = Some(OffsetDateTime::now_utc());

    let stdout_abort = stdout_task.abort_handle();
    let stderr_abort = stderr_task.abort_handle();
    let drained = tokio::time::timeout(READER_DRAIN_GRACE, async {
        let _ = stdout_task.await;
        let _ = stderr_task.await;
    })
    .await
    .is_ok();
    if !drained {
        stdout_abort.abort();
        stderr_abort.abort();
        tokio::task::yield_now().await;
    }

    let (stdout, stderr, _truncated) = {
        let mut sink = shared_output.lock().await;
        sink.finish()
    };
    finish_capture(&context.capture);
    let combined = combine_output(&stdout, &stderr);
    let redacted_combined = context.secrets.redact(&combined);
    let output_preview = char_preview(&redacted_combined, 1024);
    let output_tail = char_tail(&redacted_combined, 4096);

    if reaped {
        sync_control_removal(&context.controls, &context.id);
    }

    tracing::debug!(
        process_id = %context.id,
        command = %redacted_command_preview(&context.secrets, &context.command, 256),
        state = ?state,
        duration_ms,
        "background process completed"
    );

    // Completion events outlive the spawning request and its own scope, so the
    // command is redacted with the request's scopes exactly like the log
    // preview and snapshot fields above.
    let event = ProcessCompletionEvent {
        id: context.id.clone(),
        session_id: context.session_id.clone(),
        command: context.secrets.redact(&context.command),
        state,
        duration_ms,
        output_tail,
    };
    let mut snapshot = match context.sync_snapshot.write() {
        Ok(snapshot) => snapshot,
        Err(poisoned) => poisoned.into_inner(),
    };
    if let Some(info) = snapshot.get_mut(&context.id) {
        info.state = state;
        info.finished_at = finished_at;
        info.output_preview.clone_from(&output_preview);
    }
    let still_registered = snapshot.contains_key(&context.id);
    evict_finished_records(&mut snapshot);
    prune_captures(&context.captures, &snapshot);
    prune_session_completions(&context.session_completions, &snapshot);
    // The snapshot write guard is still held, so the record's state change and
    // the terminating charge switch atomically for any concurrent spawn.
    if reaped {
        update_terminating_charge(&context.terminating, &context.id, None);
    } else {
        update_terminating_charge(
            &context.terminating,
            &context.id,
            Some(context.session_id.as_str()),
        );
    }
    if still_registered {
        let _ = context.completions.send(event.clone());
        let _ = context.session_sender.send(event);
    }
    drop(snapshot);

    if !reaped {
        // Reader tasks have been drained above, so the guard only carries the
        // group-kill duty for the still-unreaped child.
        tokio::spawn(reap_unreaped_child(
            child,
            cleanup,
            DeferredReap {
                id: context.id.clone(),
                pgid: context.pgid,
                secrets: context.secrets.clone(),
                control: Arc::clone(&context.control),
                controls: Arc::clone(&context.controls),
                terminating: Arc::clone(&context.terminating),
            },
            std::iter::empty(),
        ));
    }
}

async fn wait_for_terminal_state(
    child: &mut Child,
    context: &MonitorContext,
) -> (ProcessState, bool) {
    #[cfg(test)]
    let force_initial_reap_timeout = context.force_initial_reap_timeout;
    #[cfg(not(test))]
    let force_initial_reap_timeout = false;
    let outcome = wait_for_child(child, context.pgid, &context.control, context.timeout_secs).await;
    match outcome {
        WaitOutcome::Exited(result) => match result {
            Ok(status) => {
                let state = if context.control.kill_requested.load(Ordering::SeqCst) {
                    ProcessState::Killed
                } else {
                    ProcessState::Exited {
                        exit_code: status.code().unwrap_or(-1),
                    }
                };
                (state, true)
            }
            Err(error) => {
                tracing::warn!(
                    process_id = %context.id,
                    error = %context.secrets.redact(&error.to_string()),
                    "failed while waiting for background process"
                );
                kill_optional_process_group(live_child_process_group(child, context.pgid));
                if let Err(kill_error) = child.start_kill() {
                    tracing::debug!(
                        process_id = %context.id,
                        error = %context.secrets.redact(&kill_error.to_string()),
                        "failed to clean up background process after wait error"
                    );
                }
                let reaped = child.id().is_none()
                    || reap_child(
                        child,
                        &context.control,
                        &context.id,
                        &context.secrets,
                        context.reap_grace,
                        force_initial_reap_timeout,
                    )
                    .await;
                (ProcessState::Exited { exit_code: -1 }, reaped)
            }
        },
        WaitOutcome::KillRequested => {
            let reaped = terminate_child(
                child,
                &context.id,
                context.pgid,
                &context.control,
                &context.secrets,
                context.reap_grace,
                force_initial_reap_timeout,
            )
            .await;
            (ProcessState::Killed, reaped)
        }
        WaitOutcome::Deadline => {
            let reaped = terminate_child(
                child,
                &context.id,
                context.pgid,
                &context.control,
                &context.secrets,
                context.reap_grace,
                force_initial_reap_timeout,
            )
            .await;
            let state = if context.control.kill_requested.load(Ordering::SeqCst) {
                ProcessState::Killed
            } else {
                ProcessState::TimedOut
            };
            (state, reaped)
        }
    }
}

async fn wait_for_child(
    child: &mut Child,
    pgid: Option<u32>,
    control: &KillControl,
    timeout_secs: u64,
) -> WaitOutcome {
    let notified = control.notify.notified();
    tokio::pin!(notified);
    let deadline = tokio::time::sleep(Duration::from_secs(timeout_secs.clamp(1, MAX_TIMEOUT_SECS)));
    tokio::pin!(deadline);

    tokio::select! {
        result = wait_and_cleanup_group(child, pgid, || control.mark_reaped()) => {
            WaitOutcome::Exited(result)
        }
        () = &mut notified => WaitOutcome::KillRequested,
        () = &mut deadline => WaitOutcome::Deadline,
    }
}

async fn terminate_child(
    child: &mut Child,
    process_id: &str,
    pgid: Option<u32>,
    control: &KillControl,
    secrets: &RedactScopes,
    reap_grace: Duration,
    force_initial_reap_timeout: bool,
) -> bool {
    if !force_initial_reap_timeout {
        kill_optional_process_group(live_child_process_group(child, pgid));
        if let Err(error) = child.start_kill() {
            tracing::debug!(
                process_id = %process_id,
                error = %redacted_error_text(secrets, &error),
                "failed to signal background process"
            );
        }
    }
    child.id().is_none()
        || reap_child(
            child,
            control,
            process_id,
            secrets,
            reap_grace,
            force_initial_reap_timeout,
        )
        .await
}

/// Wait for a signalled background child to exit within `reap_grace`.
///
/// The control is marked reaped the moment the exit is observed, so a
/// concurrent `signal_group` cannot signal a recycled process group between
/// the reap and `monitor_process`'s own cleanup.
async fn reap_child(
    child: &mut Child,
    control: &KillControl,
    process_id: &str,
    secrets: &RedactScopes,
    reap_grace: Duration,
    force_initial_reap_timeout: bool,
) -> bool {
    if force_initial_reap_timeout {
        tracing::debug!(
            process_id = %process_id,
            "forced initial reap timeout left the background process running"
        );
        return false;
    }
    match tokio::time::timeout(reap_grace, child.wait()).await {
        Ok(Ok(_)) => {
            control.mark_reaped();
            true
        }
        Ok(Err(error)) => {
            tracing::debug!(
                process_id = %process_id,
                error = %secrets.redact(&error.to_string()),
                "failed to reap background process"
            );
            false
        }
        Err(_) => {
            tracing::debug!(
                process_id = %process_id,
                "background process did not exit within the reap grace period"
            );
            false
        }
    }
}

/// Return whether a wait failure proves the child is already gone.
///
/// `ECHILD` on Unix and an invalid process handle on Windows are the wait
/// failures that confirm the exit. Transient registration failures leave the
/// child live, so its registry charge must be retained.
fn wait_error_confirms_child_gone(error: &std::io::Error) -> bool {
    #[cfg(unix)]
    {
        error.raw_os_error() == Some(rustix::io::Errno::CHILD.raw_os_error())
    }
    #[cfg(windows)]
    {
        windows_wait_error_confirms_child_gone(error)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = error;
        false
    }
}

#[cfg(any(windows, test))]
const WINDOWS_ERROR_INVALID_HANDLE: i32 = 6;

#[cfg(any(windows, test))]
fn windows_wait_error_confirms_child_gone(error: &std::io::Error) -> bool {
    error.raw_os_error() == Some(WINDOWS_ERROR_INVALID_HANDLE)
}

/// Return whether a failed deferred wait proves the child is gone.
///
/// The child is only released when its wait failed with `ECHILD`, its handle no
/// longer carries a pid, or a direct `try_wait` observes the exit. Any other
/// failure leaves the child live and charged.
fn deferred_wait_confirms_child_gone(child: &mut Child, error: &std::io::Error) -> bool {
    child.id().is_none()
        || wait_error_confirms_child_gone(error)
        || match child.try_wait() {
            Ok(Some(_)) => true,
            Err(try_error) => wait_error_confirms_child_gone(&try_error),
            Ok(None) => false,
        }
}

/// Registry ownership retained by a deferred reaper until the child's exit is
/// observed.
struct DeferredReap {
    id: String,
    pgid: Option<u32>,
    secrets: RedactScopes,
    control: Arc<KillControl>,
    controls: Arc<StdMutex<BTreeMap<String, Arc<KillControl>>>>,
    terminating: Arc<StdMutex<TerminatingMap>>,
}

/// Keep a child that survived termination charged against the running caps
/// until its exit is actually observed, then release every registry handle.
///
/// `monitor_process` hands the still-unreaped child over instead of dropping
/// it, so per-session and global capacity is only freed once the operating
/// system confirms the exit. The loop re-signals the process group and the
/// direct child every `REAP_RESIGNAL_INTERVAL`, so survivors without a
/// matching process group (Windows or mismatched PGIDs) are still re-signalled;
/// a wait error releases the charge only when it proves the child is gone.
/// The control is marked reaped the moment a wait observes the exit, so a
/// concurrent `signal_group` cannot signal a recycled process group before
/// this task's cleanup runs.
///
/// `scripted_wait_errors` is empty in production; unit tests use it to model
/// transient registration failures without synthesizing a [`Child`].
async fn reap_unreaped_child(
    mut child: Child,
    mut cleanup: ChildCleanupGuard,
    reap: DeferredReap,
    mut scripted_wait_errors: impl Iterator<Item = std::io::Error>,
) {
    let DeferredReap {
        id,
        pgid,
        secrets,
        control,
        controls,
        terminating,
    } = reap;
    let mut wait_error_logged = false;
    loop {
        let resolved = match scripted_wait_errors.next() {
            Some(error) => Some(Err(error)),
            None => tokio::time::timeout(REAP_RESIGNAL_INTERVAL, child.wait())
                .await
                .ok(),
        };
        let Some(resolved) = resolved else {
            kill_optional_process_group(live_child_process_group(&child, pgid));
            let _ = child.start_kill();
            continue;
        };
        match resolved {
            Ok(_) => {
                control.mark_reaped();
                break;
            }
            Err(error) => {
                let redacted_error = redacted_error_text(&secrets, &error);
                if deferred_wait_confirms_child_gone(&mut child, &error) {
                    tracing::debug!(
                        process_id = %id,
                        error = %redacted_error,
                        "deferred reap wait confirmed the background process exited"
                    );
                    break;
                }
                if !wait_error_logged {
                    wait_error_logged = true;
                    tracing::debug!(
                        process_id = %id,
                        error = %redacted_error,
                        "deferred reap wait did not confirm the background process exited; retaining its charge"
                    );
                }
                kill_optional_process_group(live_child_process_group(&child, pgid));
                let _ = child.start_kill();
                tokio::time::sleep(REAP_RESIGNAL_INTERVAL).await;
            }
        }
    }
    control.mark_reaped();
    cleanup.child_reaped();
    sync_control_removal(&controls, &id);
    update_terminating_charge(&terminating, &id, None);
}

fn combine_output(stdout: &str, stderr: &str) -> String {
    match (stdout.is_empty(), stderr.is_empty()) {
        (true, true) => String::new(),
        (false, true) => stdout.to_owned(),
        (true, false) => stderr.to_owned(),
        (false, false) => format!("{stdout}\n{stderr}"),
    }
}

fn char_tail(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_owned();
    }
    let Some((byte_start, _)) = text.char_indices().nth(count - max_chars) else {
        return text.to_owned();
    };
    redact_cut_suffix(text, text.len().saturating_sub(byte_start), |part| {
        part.to_owned()
    })
}

fn sync_control_removal(controls: &StdMutex<BTreeMap<String, Arc<KillControl>>>, id: &str) {
    let _ = controls
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .remove(id);
}

/// Charge a job against the per-session and global running caps (`Some`) or
/// release the charge once the child's exit has been observed (`None`).
fn update_terminating_charge(
    terminating: &Arc<StdMutex<TerminatingMap>>,
    id: &str,
    owner: Option<&str>,
) {
    let mut guard = match terminating.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    match owner {
        Some(session_id) => {
            guard.insert(id.to_owned(), session_id.to_owned());
        }
        None => {
            guard.remove(id);
        }
    }
}

fn not_found_error(job_id: &str) -> TerminalErr {
    TerminalErr::InvalidRequest(format!(
        "background process '{job_id}' was not found for this session"
    ))
}

/// Return the explicit session identifier when it is canonical and unreserved.
///
/// The blank legacy owner and the private invalid-subscription key are reserved
/// even when padded with whitespace. Surrounding whitespace is rejected rather
/// than normalized because it would otherwise create a second, visually
/// indistinguishable owner and completion channel for the same session.
fn explicit_session_id(session_id: &str) -> Option<&str> {
    let trimmed = session_id.trim();
    if trimmed.is_empty()
        || trimmed != session_id
        || trimmed == LEGACY_SESSION_ID
        || trimmed == INVALID_SESSION_CHANNEL
    {
        return None;
    }
    Some(trimmed)
}

/// Reject non-canonical explicit session identifiers with a caller-visible error.
fn validate_session_id(session_id: &str) -> HermesResult<()> {
    if explicit_session_id(session_id).is_none() {
        return Err(TerminalErr::InvalidRequest(
            "background session id must not be empty, whitespace-only, or padded with whitespace"
                .to_owned(),
        )
        .into());
    }
    Ok(())
}

fn exit_code(state: ProcessState) -> Option<i32> {
    match state {
        ProcessState::Exited { exit_code } => Some(exit_code),
        ProcessState::Running | ProcessState::TimedOut | ProcessState::Killed => None,
    }
}

fn prune_captures(
    captures: &StdMutex<CaptureMap>,
    records: &BTreeMap<String, BackgroundProcessInfo>,
) {
    captures
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .retain(|id, _| records.contains_key(id));
}

/// Return the completion sender for one session in one profile, creating the
/// channel on demand.
fn completion_sender_for_session(
    channels: &StdMutex<SessionCompletionMap>,
    session_id: &str,
    owner_home: &str,
) -> broadcast::Sender<ProcessCompletionEvent> {
    let mut channels = match channels.lock() {
        Ok(channels) => channels,
        Err(poisoned) => poisoned.into_inner(),
    };
    channels
        .entry((session_id.to_owned(), owner_home.to_owned()))
        .or_insert_with(|| broadcast::channel(DEFAULT_BROADCAST_CAPACITY).0)
        .clone()
}

/// Drop completion channels with no receivers and no retained process records,
/// while keeping channels for any live session subscriber.
fn prune_session_completions(
    channels: &StdMutex<SessionCompletionMap>,
    records: &BTreeMap<String, BackgroundProcessInfo>,
) {
    let mut channels = match channels.lock() {
        Ok(channels) => channels,
        Err(poisoned) => poisoned.into_inner(),
    };
    channels.retain(|(session_id, owner_home), sender| {
        sender.receiver_count() > 0
            || records.values().any(|info| {
                info.session_id == session_id.as_str() && info.owner_home == owner_home.as_str()
            })
    });
}

/// Bounded head-and-tail output store that never discards both ends.
///
/// Once the cap is exceeded, the first half of the budget stays pinned to the
/// earliest output (startup diagnostics) while the second half rolls forward to
/// keep the newest output (final errors and summaries). [`Self::render`] joins
/// the two regions with a marker reporting how many bytes were dropped, trimming
/// partial UTF-8 sequences at both cut points.
#[derive(Debug, Clone)]
struct HeadTailOutput {
    head_capacity: usize,
    tail_capacity: usize,
    head: Vec<u8>,
    tail: VecDeque<u8>,
    total: u64,
    dropped: u64,
    truncated: bool,
}

impl HeadTailOutput {
    fn new(max_bytes: usize) -> Self {
        let head_capacity = max_bytes / 2;
        Self {
            head_capacity,
            tail_capacity: max_bytes.saturating_sub(head_capacity),
            head: Vec::new(),
            tail: VecDeque::new(),
            total: 0,
            dropped: 0,
            truncated: false,
        }
    }

    fn push(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        self.total = self.total.saturating_add(bytes.len() as u64);
        let mut rest = bytes;
        let head_remaining = self.head_capacity.saturating_sub(self.head.len());
        if head_remaining > 0 {
            let take = head_remaining.min(rest.len());
            self.head
                .extend_from_slice(rest.get(..take).unwrap_or_default());
            rest = rest.get(take..).unwrap_or_default();
        }
        if rest.is_empty() {
            return;
        }
        if self.tail_capacity == 0 {
            self.truncated = true;
            self.dropped = self.dropped.saturating_add(rest.len() as u64);
            return;
        }
        if rest.len() >= self.tail_capacity {
            if !self.tail.is_empty() || rest.len() > self.tail_capacity {
                self.truncated = true;
            }
            self.dropped = self.dropped.saturating_add(self.tail.len() as u64);
            self.tail.clear();
            let start = rest.len().saturating_sub(self.tail_capacity);
            self.dropped = self.dropped.saturating_add(start as u64);
            self.tail
                .extend(rest.get(start..).unwrap_or_default().iter().copied());
        } else {
            self.tail.extend(rest.iter().copied());
            while self.tail.len() > self.tail_capacity {
                self.tail.pop_front();
                self.dropped = self.dropped.saturating_add(1);
                self.truncated = true;
            }
        }
    }

    const fn is_truncated(&self) -> bool {
        self.truncated
    }

    const fn total(&self) -> u64 {
        self.total
    }

    fn retained_len(&self) -> usize {
        self.head.len().saturating_add(self.tail.len())
    }

    fn retained_bytes(&self) -> Vec<u8> {
        let mut retained = Vec::with_capacity(self.retained_len());
        retained.extend_from_slice(&self.head);
        retained.extend(self.tail.iter().copied());
        retained
    }

    fn render(&self) -> String {
        self.render_since(0)
    }

    fn render_since(&self, from: u64) -> String {
        let from = from.min(self.total);
        if !self.truncated {
            let retained = self.retained_bytes();
            let start = usize::try_from(from)
                .unwrap_or(usize::MAX)
                .min(retained.len());
            let slice = retained.get(start..).unwrap_or_default();
            let slice = trim_trailing_incomplete_utf8(trim_leading_continuations(slice));
            return String::from_utf8_lossy(slice).into_owned();
        }

        let head_len = self.head.len() as u64;
        let tail_len = self.tail.len() as u64;
        let tail_start = self.total.saturating_sub(tail_len);
        let mut head = String::new();
        let mut tail = String::new();
        if from < head_len {
            let start = usize::try_from(from)
                .unwrap_or(usize::MAX)
                .min(self.head.len());
            let bytes = self.head.get(start..).unwrap_or_default();
            head.push_str(&String::from_utf8_lossy(trim_leading_continuations(
                trim_trailing_incomplete_utf8(bytes),
            )));
        }
        if tail_len > 0 {
            let tail_from = from.saturating_sub(tail_start).min(tail_len);
            let start = usize::try_from(tail_from).unwrap_or(usize::MAX);
            let bytes = self.tail.iter().copied().collect::<Vec<_>>();
            let slice = bytes.get(start..).unwrap_or_default();
            let slice = trim_trailing_incomplete_utf8(trim_leading_continuations(slice));
            tail.push_str(&String::from_utf8_lossy(slice));
        }
        let mask_cut = redaction_mask_crosses_cut(&head, &tail);
        let joined = if mask_cut {
            join_cut(&head, "", &tail, true, str::to_owned)
        } else {
            format!("{head}{tail}")
        };
        let removed = head
            .len()
            .saturating_add(tail.len())
            .saturating_sub(joined.len());
        if from < tail_start {
            let dropped = self
                .dropped
                .saturating_add(u64::try_from(removed).unwrap_or(u64::MAX));
            let notice = truncation_marker(dropped);
            if mask_cut {
                join_cut(&head, &notice, &tail, true, str::to_owned)
            } else {
                format!("{head}{notice}{tail}")
            }
        } else {
            joined
        }
    }

    /// Highest logical offset whose bytes are complete enough to consume now.
    ///
    /// An incomplete trailing UTF-8 sequence is withheld by [`Self::render_since`]
    /// until its remaining bytes arrive, so callers must not advance their read
    /// cursor past it on a non-final poll.
    fn unread_end(&self, finished: bool) -> u64 {
        if finished {
            return self.total;
        }
        let retained = self.retained_bytes();
        let complete = trim_trailing_incomplete_utf8(&retained).len();
        let held = retained.len().saturating_sub(complete);
        let Ok(held) = u64::try_from(held) else {
            return self.total;
        };
        self.total.saturating_sub(held)
    }
}

fn truncation_marker(dropped: u64) -> String {
    format!("\n... [truncated {dropped} bytes] ...\n")
}

fn trim_leading_continuations(bytes: &[u8]) -> &[u8] {
    let first_complete = bytes
        .iter()
        .position(|byte| byte & 0b1100_0000 != 0b1000_0000)
        .unwrap_or(bytes.len());
    bytes.get(first_complete..).unwrap_or_default()
}

/// Bounded, redacted capture shared by the monitor and process-management APIs.
///
/// Each child pipe (`stdout` and `stderr`) passes through its own
/// [`RedactingStream`] *before* bytes are copied into a head-and-tail buffer up
/// to `max_bytes`, preventing truncation-boundary secret splits, cross-pipe
/// interleaving of mid-line secrets, and loss of either startup or final output.
struct JobCapture {
    stdout_redactor: RedactingStream,
    stderr_redactor: RedactingStream,
    max_bytes: usize,
    output: HeadTailOutput,
    total_bytes: u64,
    truncated: bool,
    unread: u64,
    completion_consumed: bool,
}

impl JobCapture {
    fn new(secrets: RedactScopes, max_bytes: usize) -> Self {
        Self {
            stdout_redactor: RedactingStream::new(secrets.clone()),
            stderr_redactor: RedactingStream::new(secrets),
            max_bytes,
            output: HeadTailOutput::new(max_bytes),
            total_bytes: 0,
            truncated: false,
            unread: 0,
            completion_consumed: false,
        }
    }

    #[cfg(test)]
    fn push(&mut self, chunk: &[u8]) {
        self.push_stream(OutputStream::Stdout, chunk);
    }

    fn push_stream(&mut self, stream: OutputStream, chunk: &[u8]) {
        if chunk.is_empty() {
            return;
        }
        self.total_bytes = self.total_bytes.saturating_add(chunk.len() as u64);
        let output = &mut self.output;
        let redactor = match stream {
            OutputStream::Stdout => &mut self.stdout_redactor,
            OutputStream::Stderr => &mut self.stderr_redactor,
        };
        redactor.push(chunk, |emitted| {
            output.push(emitted.as_bytes());
            true
        });
        self.truncated = self.max_bytes == 0 || self.output.is_truncated();
    }

    fn finish(&mut self) {
        let output = &mut self.output;
        self.stdout_redactor.finish(|emitted| {
            output.push(emitted.as_bytes());
        });
        self.stderr_redactor.finish(|emitted| {
            output.push(emitted.as_bytes());
        });
        self.truncated = self.max_bytes == 0 || self.output.is_truncated();
    }

    fn has_buffered_pending(&self) -> bool {
        !self.stdout_redactor.is_empty() || !self.stderr_redactor.is_empty()
    }

    fn captured_bytes(&self) -> usize {
        self.output.retained_len()
    }

    fn captured_lines(&self) -> usize {
        let retained = self.output.retained_bytes();
        let newlines = retained
            .split(|byte| *byte == b'\n')
            .count()
            .saturating_sub(1);
        let trailing = usize::from(!retained.is_empty() && !retained.ends_with(b"\n"));
        newlines.saturating_add(trailing)
    }

    fn has_pending_output(&self) -> bool {
        self.unread < self.output.total() || self.has_buffered_pending()
    }

    fn has_incomplete_trailing_line(&self, finished: bool) -> bool {
        !finished
            && (self.has_buffered_pending() || self.output.unread_end(false) < self.output.total())
    }

    fn take_unread(&mut self, finished: bool) -> (String, usize, bool) {
        if finished {
            self.finish();
        }
        let output = self.output.render_since(self.unread);
        let output = self.stdout_redactor.redact_complete(&output);
        let unread_end = self.output.unread_end(finished);
        self.unread = self.unread.max(unread_end);
        let consumed = output.len();
        (output, consumed, self.truncated)
    }

    fn redacted_text(&self, finished: bool) -> String {
        if self.max_bytes == 0 {
            return String::new();
        }
        if !finished || !self.has_buffered_pending() {
            let rendered = self.output.render();
            return self.stdout_redactor.redact_complete(&rendered);
        }
        let mut combined = self.output.clone();
        combined.push(self.stdout_redactor.finish_preview().as_bytes());
        combined.push(self.stderr_redactor.finish_preview().as_bytes());
        let rendered = combined.render();
        self.stdout_redactor.redact_complete(&rendered)
    }
}

/// Read a child pipe into the shared preview capture and the pollable capture.
async fn read_stream_captured<R>(
    mut reader: R,
    shared: Arc<Mutex<SharedOutput>>,
    stream: OutputStream,
    job: Arc<StdMutex<JobCapture>>,
) -> std::io::Result<()>
where
    R: AsyncRead + Unpin + Send + 'static,
{
    let mut buffer = [0_u8; 8192];
    loop {
        match reader.read(&mut buffer).await {
            Ok(0) => return Ok(()),
            Ok(read) => {
                let bytes = buffer.get(..read).unwrap_or_default();
                {
                    let mut sink = shared.lock().await;
                    sink.push(stream, bytes);
                }
                let mut capture = job
                    .lock()
                    .map_err(|_| std::io::Error::other("background capture lock was poisoned"))?;
                capture.push_stream(stream, bytes);
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
}

/// Redact a job's working directory before it is recorded in a snapshot.
///
/// The snapshot outlives the spawning request: `poll`, `wait`, and job
/// listings echo it back while holding only the caller's own session scope, so
/// a secret that reached the path would survive there forever. Redacting with
/// the spawning request's scope - which also carries the sensitive values the
/// request supplied through `env` - closes that window at the source. The path
/// is kept byte-for-byte whenever redaction changes nothing, so a non-UTF-8
/// directory is never replaced by a lossy rendering.
fn redacted_snapshot_cwd(cwd: &Path, secrets: &RedactScopes) -> PathBuf {
    let display = cwd.display().to_string();
    let redacted = secrets.redact(&display);
    if redacted == display {
        cwd.to_path_buf()
    } else {
        PathBuf::from(redacted)
    }
}

/// Validate the working directory before any memory-scope probe or child spawn.
///
/// The shared resolver rejects parent traversal and symlinked components, and
/// on macOS it permits only Apple's verified `/var` and `/tmp` root aliases.
/// Windows additionally rejects every reparse-point component, including
/// junctions that are not reported as ordinary symlinks.
fn validate_background_cwd(cwd: &Path, cwd_fd: Option<&PinnedCwd>) -> HermesResult<()> {
    let spawn_cwd = resolve_spawn_cwd(Some(cwd), cwd_fd)?;
    #[cfg(windows)]
    if let Some(spawn_cwd) = spawn_cwd.as_ref() {
        reject_windows_reparse_components(spawn_cwd.path())?;
    }
    #[cfg(not(windows))]
    let _ = spawn_cwd;
    Ok(())
}

#[cfg(any(windows, test))]
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

#[cfg(any(windows, test))]
const fn windows_path_attributes_are_reparse(attributes: u32) -> bool {
    attributes & FILE_ATTRIBUTE_REPARSE_POINT != 0
}

#[cfg(windows)]
fn reject_windows_reparse_components(path: &Path) -> HermesResult<()> {
    use std::os::windows::fs::MetadataExt;

    for ancestor in path.ancestors() {
        let metadata = std::fs::symlink_metadata(ancestor).map_err(|_| {
            HermesError::Security(
                "working directory could not be inspected without following reparse points"
                    .to_owned(),
            )
        })?;
        if metadata.file_type().is_symlink()
            || windows_path_attributes_are_reparse(metadata.file_attributes())
        {
            return Err(HermesError::Security(
                "working directory must not contain symlinks or reparse points".to_owned(),
            ));
        }
    }
    Ok(())
}

fn spawn_background_child(
    command: &str,
    cwd: &Path,
    cwd_fd: Option<&PinnedCwd>,
    env: &BTreeMap<String, String>,
    pipe_stdin: bool,
    memory_scope: Option<&MemoryScopeSpawn>,
) -> HermesResult<Child> {
    // `wrapped_argv` with an empty payload is exactly the wrapper's own argv
    // prefix, `--` separator included.
    let wrapper_argv = memory_scope.map(|scope| scope.wrapped_argv(&[]));
    let wrapper_env: &[(String, String)] = memory_scope.map_or(&[], MemoryScopeSpawn::env);
    spawn_wrapped_background_child(
        command,
        cwd,
        cwd_fd,
        env,
        pipe_stdin,
        wrapper_argv.as_deref(),
        wrapper_env,
    )
}

/// Absolute locations considered trustworthy for the worker's POSIX shell.
///
/// POSIX installs the shell at `/bin/sh`; `/usr/bin/sh` covers installations
/// that only populate the merged-`usr` location.
#[cfg(not(windows))]
const TRUSTED_SHELL_CANDIDATES: &[&str] = &["/bin/sh", "/usr/bin/sh"];

/// Pick the shell that runs a background worker's command.
///
/// The worker's command is passed to `sh -c`, so the shell program decides how
/// every background job is interpreted. A bare `sh` would be resolved through
/// the inherited `PATH` - and, on some platforms, through the spawn directory
/// first - which lets a rogue `sh` planted on that search path run the
/// caller's command instead of the platform shell. Unix therefore names the
/// shell absolutely, preferring an installation that is a regular file owned
/// by root and not writable by group or others, and fails closed when no
/// candidate passes that predicate rather than falling back to an unverified
/// interpreter or to a lookup.
///
/// Windows has no POSIX shell at a fixed absolute location: `sh` comes from an
/// optional installation (Git, MSYS), so the platform's own lookup is
/// preserved there.
#[cfg(not(windows))]
fn trusted_shell_program() -> HermesResult<String> {
    let candidates = TRUSTED_SHELL_CANDIDATES
        .iter()
        .map(|candidate| Path::new(*candidate))
        .collect::<Vec<&Path>>();
    select_trusted_shell_from(&candidates)
}

/// Return the first candidate that passes [`trusted_shell_candidate`].
///
/// The caller supplies absolute candidates only. When every candidate is
/// missing or writable by group or others, this returns a spawn error and no
/// worker is started, so an untrusted interpreter can never run the caller's
/// command.
#[cfg(not(windows))]
fn select_trusted_shell_from(candidates: &[&Path]) -> HermesResult<String> {
    candidates
        .iter()
        .copied()
        .find(|candidate| trusted_shell_candidate(candidate))
        .map(|candidate| candidate.to_string_lossy().into_owned())
        .ok_or_else(|| {
            TerminalErr::Backend(format!(
                "background spawn failed: no trusted shell candidate passed validation ({})",
                candidates
                    .iter()
                    .map(|candidate| candidate.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
            .into()
        })
}

/// Keep the platform's `sh` lookup on Windows, which ships no POSIX shell at a
/// fixed absolute path.
#[cfg(windows)]
fn trusted_shell_program() -> HermesResult<String> {
    Ok("sh".to_owned())
}

/// Whether `path` is a regular file owned by root and not writable by group or
/// others, matching the trust predicate the `env` relay uses.
#[cfg(not(windows))]
fn trusted_shell_candidate(path: &Path) -> bool {
    let Ok(metadata) = std::fs::metadata(path) else {
        return false;
    };
    if !metadata.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;

        metadata.uid() == 0 && metadata.mode() & 0o022 == 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// The `sh -c` payload of one background worker.
///
/// The shell is resolved through [`trusted_shell_program`], so a Unix worker
/// names a verified absolute interpreter and an unverified host fails closed
/// instead of running the caller's command through an untrusted shell.
#[cfg(all(test, unix))]
fn background_shell_argv(command: &str) -> HermesResult<Vec<String>> {
    let shell = trusted_shell_program()?;
    Ok(vec![shell, "-c".to_owned(), command.to_owned()])
}

/// The argv one background worker is spawned with, wrapper prefix included.
///
/// A decided memory scope prefixes the relay-wrapped payload: the worker's
/// command still reaches `sh -c` untouched, behind the wrapper's `--`, after
/// the relay unsets the bus coordinates the wrapper needed. Both the relay
/// shell and the payload shell use the same validated shell returned by
/// [`trusted_shell_program`], so an untrusted `/bin/sh` is never executed on
/// fallback. Shell resolution failures propagate so no spawn can proceed
/// without a trusted shell.
fn background_spawn_argv(
    command: &str,
    wrapper_argv: Option<&[String]>,
) -> HermesResult<Vec<String>> {
    let shell = trusted_shell_program()?;
    Ok(background_spawn_argv_with_shell(
        command,
        shell,
        wrapper_argv,
    ))
}

fn background_spawn_argv_with_shell(
    command: &str,
    shell: String,
    wrapper_argv: Option<&[String]>,
) -> Vec<String> {
    let guarded = crate::local::refuse_git_prompts(command);
    let payload = crate::agent_job::shell_command_argv(shell.clone(), &guarded);
    match wrapper_argv {
        Some(prefix) => {
            let mut relay = scope_payload_argv(&payload);
            if let Some(relay_shell) = relay.first_mut() {
                *relay_shell = shell;
            }
            let mut wrapped = prefix.to_vec();
            wrapped.extend(relay);
            wrapped
        }
        None => payload,
    }
}

/// Spawn one background worker directly or behind a memory-scope wrapper.
///
/// `wrapper_argv` is the `systemd-run` prefix (through its `--` separator) and
/// `wrapper_env` the user-bus coordinates that wrapper alone needs. The
/// worker's `sh -c` payload is relay-wrapped with [`scope_payload_argv`]
/// before the prefix is attached, so the bus coordinates still reach the
/// `systemd-run` wrapper but are unset again inside the scope, before the
/// worker's command runs. The seam takes the wrapper as plain data because a
/// real [`MemoryScopeSpawn`] exists only where a user systemd manager
/// answered the availability probe; tests drive it with a stand-in wrapper
/// that execs its payload with the environment it was given, exactly like
/// `systemd-run` does. On Unix the payload shell is a verified root-owned
/// absolute `/bin/sh` (or `/usr/bin/sh`) resolved by
/// [`trusted_shell_program`], never from `PATH`; Windows keeps its platform
/// `sh` resolution.
fn spawn_wrapped_background_child(
    command: &str,
    cwd: &Path,
    cwd_fd: Option<&PinnedCwd>,
    env: &BTreeMap<String, String>,
    pipe_stdin: bool,
    wrapper_argv: Option<&[String]>,
    wrapper_env: &[(String, String)],
) -> HermesResult<Child> {
    let spawn_cwd = resolve_spawn_cwd(Some(cwd), cwd_fd)?;
    let has_wrapper = wrapper_argv.is_some();
    let spawn_argv = background_spawn_argv(command, wrapper_argv)?;
    let (program, program_args) = spawn_argv
        .split_first()
        .ok_or_else(|| TerminalErr::InvalidRequest("empty background argv".to_owned()))?;
    let mut child_command = Command::new(program);
    child_command
        .args(program_args)
        .stdin(if pipe_stdin {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .env_clear()
        .envs(child_spawn_env(env)?);
    // The systemd-run wrapper reaches the user manager through the bus
    // environment derived when the scope was built; the relay inside the
    // scope strips it again from the payload before the worker's command
    // runs. A direct, unwrapped spawn never receives these coordinates.
    if has_wrapper {
        child_command.envs(wrapper_env.iter().cloned());
    }
    if let Some(directory) = spawn_cwd.as_ref() {
        child_command.current_dir(directory.path());
    }
    #[cfg(unix)]
    child_command.process_group(0);
    let child = child_command.spawn().map_err(TerminalErr::Io)?;
    // Kill-first marking: a background worker that exhausts the host must die
    // before the server that spawned it, instead of inheriting its OOM score.
    if let Some(pid) = child.id() {
        worker_oom_score_policy().raise_child_score(pid);
    }
    Ok(child)
}

fn cleanup_failed_spawn(child: &mut Child, pgid: Option<u32>) {
    kill_optional_process_group(live_child_process_group(child, pgid));
    let _ = child.start_kill();
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex as StdMutex, PoisonError};
    use std::time::Duration;

    use hermes_core::SecretScope;
    use tempfile::tempdir;
    use time::OffsetDateTime;
    use tokio::sync::{Mutex, Notify};

    use super::{
        BackgroundProcessRegistry, DEFAULT_BG_TIMEOUT_SECS, DeferredReap, INVALID_SESSION_CHANNEL,
        JobCapture, KillControl, LEGACY_SESSION_ID, MAX_CONCURRENT_RUNNING,
        MAX_CONCURRENT_RUNNING_PER_SESSION, MAX_RETAINED_FINISHED,
        MAX_RETAINED_FINISHED_PER_SESSION, MAX_TIMEOUT_SECS, char_tail,
        completion_sender_for_session, evict_finished_records, explicit_session_id, finish_capture,
        prune_captures, reap_unreaped_child, redacted_command_preview, redacted_error_text,
        sync_control_removal, update_terminating_charge, windows_path_attributes_are_reparse,
        windows_wait_error_confirms_child_gone,
    };
    #[cfg(unix)]
    use super::{
        close_stdin_after_write_timeout, deferred_wait_confirms_child_gone,
        live_child_process_group, wait_error_confirms_child_gone,
    };
    use crate::local::{ChildCleanupGuard, OutputStream, RedactScopes};
    use crate::types::{BackgroundProcessInfo, ExecRequest, ProcessCompletionEvent, ProcessState};

    fn finished_info_for_session(
        id: &str,
        session_id: &str,
        started_at: OffsetDateTime,
    ) -> BackgroundProcessInfo {
        BackgroundProcessInfo {
            id: id.to_owned(),
            session_id: session_id.to_owned(),
            owner_home: String::new(),
            command: "true".to_owned(),
            cwd: PathBuf::from("/tmp"),
            state: ProcessState::Exited { exit_code: 0 },
            started_at,
            finished_at: Some(started_at),
            output_preview: String::new(),
        }
    }

    fn finished_info(id: &str, started_at: OffsetDateTime) -> BackgroundProcessInfo {
        finished_info_for_session(id, "history-test", started_at)
    }

    fn test_kill_control(pgid: Option<u32>) -> Arc<KillControl> {
        Arc::new(KillControl {
            notify: Notify::new(),
            kill_requested: AtomicBool::new(false),
            pgid: StdMutex::new(pgid),
            stdin: Mutex::new(None),
            stdin_piped: false,
        })
    }

    async fn wait_for_terminating_empty(registry: &BackgroundProcessRegistry) {
        for _ in 0..500 {
            if registry.terminating.lock().unwrap().is_empty() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("background jobs did not finish terminating");
    }

    /// Probe asserting that no spelling of the session-bus coordinates -
    /// canonical or mixed-case - survives into a background worker, while an
    /// unrelated explicit variable still does.
    #[cfg(unix)]
    const SESSION_BUS_PROBE_COMMAND: &str = "if [ -n \"${XDG_RUNTIME_DIR:-}\" ] || [ -n \"${DBUS_SESSION_BUS_ADDRESS:-}\" ] || [ -n \"${Xdg_Runtime_Dir:-}\" ] || [ -n \"${dbus_SESSION_BUS_address:-}\" ]; then printf leak; elif [ \"${BG_KEEP:-}\" != kept-value ]; then printf missing; else printf clean; fi";

    #[cfg(unix)]
    #[tokio::test]
    async fn direct_background_spawn_strips_session_bus_coordinates() {
        let directory = tempdir().unwrap();
        let mut env = BTreeMap::new();
        env.insert("XDG_RUNTIME_DIR".to_owned(), "/run/user/1000".to_owned());
        env.insert(
            "DBUS_SESSION_BUS_ADDRESS".to_owned(),
            "unix:path=/run/user/1000/bus".to_owned(),
        );
        env.insert("Xdg_Runtime_Dir".to_owned(), "/run/user/1000".to_owned());
        env.insert(
            "dbus_SESSION_BUS_address".to_owned(),
            "unix:path=/run/user/1000/bus".to_owned(),
        );
        env.insert("BG_KEEP".to_owned(), "kept-value".to_owned());
        let child = super::spawn_wrapped_background_child(
            SESSION_BUS_PROBE_COMMAND,
            directory.path(),
            None,
            &env,
            false,
            None,
            &[],
        )
        .unwrap();
        let output = child.wait_with_output().await.unwrap();
        assert!(
            output.status.success(),
            "probe command failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        assert_eq!(stdout, "clean");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn scoped_background_spawn_strips_session_bus_coordinates() {
        let directory = tempdir().unwrap();
        // Stand-in for the `systemd-run` prefix: skip the `--` separator and
        // exec the relay payload with the environment this process received,
        // bus coordinates included - exactly how `systemd-run` starts the
        // payload of a scope.
        let wrapper_argv: Vec<String> = [
            "/bin/sh",
            "-c",
            "shift; exec \"$@\"",
            "fake-systemd-run",
            "--",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let wrapper_env = vec![
            ("XDG_RUNTIME_DIR".to_owned(), "/run/user/1000".to_owned()),
            (
                "DBUS_SESSION_BUS_ADDRESS".to_owned(),
                "unix:path=/run/user/1000/bus".to_owned(),
            ),
        ];
        let mut env = BTreeMap::new();
        env.insert("Xdg_Runtime_Dir".to_owned(), "/run/user/1000".to_owned());
        env.insert(
            "dbus_SESSION_BUS_address".to_owned(),
            "unix:path=/run/user/1000/bus".to_owned(),
        );
        env.insert("BG_KEEP".to_owned(), "kept-value".to_owned());
        let child = super::spawn_wrapped_background_child(
            SESSION_BUS_PROBE_COMMAND,
            directory.path(),
            None,
            &env,
            false,
            Some(wrapper_argv.as_slice()),
            &wrapper_env,
        )
        .unwrap();
        let output = child.wait_with_output().await.unwrap();
        assert!(
            output.status.success(),
            "probe command failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        assert_eq!(stdout, "clean");
    }

    /// The worker shell must never be a `PATH` lookup: a request cannot set
    /// `PATH`, but the daemon inherits one, and some platforms also search the
    /// spawn directory for a relative program. A rogue `sh` reachable that way
    /// would run the caller's command instead of the platform shell.
    #[cfg(unix)]
    #[test]
    fn background_shell_argv_uses_an_absolute_trusted_shell() {
        let argv = super::background_shell_argv("printf worker-ran").unwrap();
        assert_eq!(argv.len(), 3);
        assert_eq!(argv[1], "-c");
        assert_eq!(argv[2], "printf worker-ran");
        assert_ne!(
            argv[0], "sh",
            "the worker shell must not be resolved by name"
        );
        assert!(
            std::path::Path::new(&argv[0]).is_absolute(),
            "worker shell {} is not an absolute path",
            argv[0]
        );
        assert_eq!(argv[0], super::trusted_shell_program().unwrap());
    }

    /// No trusted candidate must fail the shell selection instead of falling
    /// back to an absolute path that failed the root-owned, non-writable
    /// trust check.
    #[cfg(unix)]
    #[test]
    fn trusted_shell_selection_fails_closed_without_a_trusted_candidate() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir().unwrap();
        let writable = directory.path().join("sh");
        std::fs::write(&writable, "#!/bin/sh\nexit 0\n").unwrap();
        std::fs::set_permissions(&writable, std::fs::Permissions::from_mode(0o777)).unwrap();
        let missing = directory.path().join("missing-sh");
        let candidates = [writable.as_path(), missing.as_path()];
        let error = super::select_trusted_shell_from(&candidates)
            .expect_err("untrusted or missing shell candidates must fail closed");
        let message = error.to_string();
        assert!(
            message.contains("no trusted shell candidate"),
            "unexpected shell selection error: {message}"
        );
    }

    /// A memory scope must not turn the payload back into a `PATH` lookup: the
    /// relay keeps the absolute shell as the argv it execs.
    #[cfg(unix)]
    #[test]
    fn wrapped_background_argv_keeps_the_absolute_shell_in_the_payload() {
        let wrapper: Vec<String> = [
            "/bin/sh",
            "-c",
            "shift; exec \"$@\"",
            "fake-systemd-run",
            "--",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let argv =
            super::background_spawn_argv("printf worker-ran", Some(wrapper.as_slice())).unwrap();
        assert_eq!(&argv[..wrapper.len()], wrapper.as_slice());
        let relayed = &argv[wrapper.len()..];
        // Both the relay shell and the payload shell use the validated shell
        // path, never a hardcoded untrusted `/bin/sh` when fallback selects
        // `/usr/bin/sh`.
        let expected_shell = super::trusted_shell_program().unwrap();
        assert_eq!(relayed[0], expected_shell);
        assert_eq!(relayed[3], "sh");
        let payload = &relayed[relayed.len() - 3..];
        assert_eq!(payload[0], expected_shell);
        assert!(
            std::path::Path::new(&payload[0]).is_absolute(),
            "payload shell {} is not an absolute path",
            payload[0]
        );
        assert_eq!(payload[1], "-c");
        assert!(payload[2].ends_with("\nprintf worker-ran"));
        assert!(payload[2].contains("GIT_TERMINAL_PROMPT=0"));
        assert!(payload[2].contains("no_terminal_for_editor"));

        let fallback_argv = super::background_spawn_argv_with_shell(
            "printf worker-ran",
            "/usr/bin/sh".to_owned(),
            Some(wrapper.as_slice()),
        );
        let fallback_relayed = &fallback_argv[wrapper.len()..];
        assert_eq!(fallback_relayed[0], "/usr/bin/sh");
        assert_eq!(fallback_relayed[fallback_relayed.len() - 3], "/usr/bin/sh");
    }

    /// The resolved shell must actually run a worker, and a runnable decoy
    /// named `sh` beside the worker must never be picked up.
    #[cfg(unix)]
    #[tokio::test]
    async fn background_spawn_runs_through_the_trusted_shell() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir().unwrap();
        let decoy = directory.path().join("sh");
        std::fs::write(&decoy, "#!/bin/sh\nexit 42\n").unwrap();
        std::fs::set_permissions(&decoy, std::fs::Permissions::from_mode(0o755)).unwrap();
        let child = super::spawn_wrapped_background_child(
            "printf trusted-shell",
            directory.path(),
            None,
            &BTreeMap::new(),
            false,
            None,
            &[],
        )
        .unwrap();
        let output = child.wait_with_output().await.unwrap();
        assert!(
            output.status.success(),
            "worker failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        assert_eq!(stdout, "trusted-shell");
    }

    /// A job snapshot is echoed long after the spawning request is gone, so a
    /// secret the request supplied through `env` must be redacted out of the
    /// recorded working directory at spawn time rather than relying on a later
    /// caller's session scope.
    #[tokio::test]
    async fn background_snapshot_redacts_request_env_secret_from_cwd() {
        let directory = tempdir().unwrap();
        let secret = "request-env-value-00000";
        let job_cwd = directory.path().join(format!("job-{secret}"));
        std::fs::create_dir(&job_cwd).unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let mut request = ExecRequest {
            command: "printf snapshot".to_owned(),
            ..ExecRequest::default()
        };
        request.cwd = Some(job_cwd);
        request
            .env
            .insert("API_TOKEN".to_owned(), secret.to_owned());
        let id = registry
            .spawn_for_session(request, "snapshot-session")
            .unwrap();
        let info = registry
            .get_for_session(&id, "snapshot-session")
            .expect("background snapshot was not recorded");
        let recorded = info.cwd.to_string_lossy().into_owned();
        assert!(
            !recorded.contains(secret),
            "request env secret leaked into the recorded working directory: {recorded}"
        );
        assert!(recorded.contains("[REDACTED]"), "{recorded}");
        let _ = registry.kill_for_session(&id, "snapshot-session");
        registry.close("snapshot-session", &id).unwrap();
    }

    #[test]
    fn finished_history_evicts_oldest_session_records_and_keeps_running_processes() {
        let mut records = BTreeMap::new();
        let running_started = OffsetDateTime::now_utc() - time::Duration::hours(1);
        records.insert(
            "running-oldest".to_owned(),
            BackgroundProcessInfo {
                id: "running-oldest".to_owned(),
                session_id: "history-test".to_owned(),
                owner_home: String::new(),
                command: "sleep 30".to_owned(),
                cwd: PathBuf::from("/tmp"),
                state: ProcessState::Running,
                started_at: running_started,
                finished_at: None,
                output_preview: String::new(),
            },
        );
        let base_started = OffsetDateTime::now_utc();
        for index in 0..MAX_RETAINED_FINISHED_PER_SESSION + 3 {
            let id = format!("finished-{index:03}");
            let offset = i64::try_from(index).unwrap();
            let started_at = base_started + time::Duration::milliseconds(offset);
            records.insert(id.clone(), finished_info(&id, started_at));
        }

        evict_finished_records(&mut records);

        assert_eq!(records.len(), MAX_RETAINED_FINISHED_PER_SESSION + 1);
        assert!(records.contains_key("running-oldest"));
        assert!(!records.contains_key("finished-000"));
        assert!(!records.contains_key("finished-001"));
        assert!(!records.contains_key("finished-002"));
        assert!(records.contains_key("finished-003"));
        let newest = format!("finished-{:03}", MAX_RETAINED_FINISHED_PER_SESSION + 2);
        assert!(records.contains_key(&newest));
    }

    #[test]
    fn noisy_session_history_does_not_evict_quiet_session_records() {
        let mut records = BTreeMap::new();
        let base_started = OffsetDateTime::now_utc();
        for index in 0..40 {
            let id = format!("noisy-{index:03}");
            let offset = i64::from(index);
            let started_at = base_started + time::Duration::milliseconds(offset);
            records.insert(
                id.clone(),
                finished_info_for_session(&id, "noisy-session", started_at),
            );
        }
        records.insert(
            "quiet-001".to_owned(),
            finished_info_for_session("quiet-001", "quiet-session", base_started),
        );

        evict_finished_records(&mut records);

        assert!(records.contains_key("quiet-001"));
        assert_eq!(
            records
                .values()
                .filter(|info| info.session_id == "noisy-session")
                .count(),
            MAX_RETAINED_FINISHED_PER_SESSION
        );
        assert_eq!(records.len(), MAX_RETAINED_FINISHED_PER_SESSION + 1);
    }

    #[test]
    fn global_history_cap_evicts_from_the_noisiest_session() {
        let mut records = BTreeMap::new();
        let base_started = OffsetDateTime::now_utc();
        for session in 0..5 {
            for index in 0..MAX_RETAINED_FINISHED_PER_SESSION {
                let id = format!("noisy-{session}-{index:03}");
                let offset =
                    i64::try_from(session * MAX_RETAINED_FINISHED_PER_SESSION + index).unwrap();
                let started_at = base_started + time::Duration::milliseconds(offset);
                records.insert(
                    id.clone(),
                    finished_info_for_session(&id, &format!("noisy-session-{session}"), started_at),
                );
            }
        }
        records.insert(
            "quiet-001".to_owned(),
            finished_info_for_session("quiet-001", "quiet-session", base_started),
        );

        evict_finished_records(&mut records);

        assert_eq!(records.len(), MAX_RETAINED_FINISHED);
        assert!(records.contains_key("quiet-001"));
        assert_eq!(
            records
                .values()
                .filter(|info| info.session_id.starts_with("noisy-session-"))
                .count(),
            MAX_RETAINED_FINISHED - 1
        );
    }

    #[tokio::test]
    async fn dropping_registry_terminates_running_children_without_blocking() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let mut receiver = registry.subscribe();
        let id = registry
            .spawn(ExecRequest {
                command: "sleep 30".to_owned(),
                ..ExecRequest::default()
            })
            .unwrap();

        drop(registry);

        let event = tokio::time::timeout(Duration::from_secs(3), receiver.recv())
            .await
            .expect("background child was not terminated during registry drop")
            .expect("completion broadcast channel closed unexpectedly");
        assert_eq!(event.id, id);
        assert_eq!(event.state, ProcessState::Killed);
    }

    #[tokio::test]
    async fn owning_poll_marks_a_finished_completion_consumed() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let mut completions = registry.subscribe_for_session("reader-session");
        let id = registry
            .spawn_for_session(
                ExecRequest {
                    command: "printf finished".to_owned(),
                    ..ExecRequest::default()
                },
                "reader-session",
            )
            .unwrap();
        let event = tokio::time::timeout(Duration::from_secs(6), completions.recv())
            .await
            .expect("background completion was not observed")
            .expect("completion broadcast closed");
        assert_eq!(event.id, id);
        assert!(!registry.is_completion_consumed("reader-session", &id));
        assert!(!registry.is_completion_consumed("other-session", &id));

        let polled = registry.poll("reader-session", &id).unwrap();
        assert_eq!(polled.exit_code, Some(0));
        assert!(registry.is_completion_consumed("reader-session", &id));
        assert!(!registry.is_completion_consumed("other-session", &id));
    }

    #[tokio::test]
    async fn log_utf8_pagination_advances_past_multibyte_chars_and_returns_adjusted_offset() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let id = registry
            .spawn_for_session(
                ExecRequest {
                    command: "printf 'é🚀a'".to_owned(),
                    ..ExecRequest::default()
                },
                "utf8-session",
            )
            .unwrap();
        let waited = registry.wait("utf8-session", &id, 5_000).await.unwrap();
        assert!(!waited.timed_out);

        let mut offset = 0_usize;
        let mut combined = String::new();
        let mut offsets = Vec::new();
        for _ in 0..10 {
            let page = registry.log("utf8-session", &id, offset, 1).unwrap();
            offsets.push(page.offset);
            combined.push_str(&page.output);
            let Some(next) = page.next_offset else {
                break;
            };
            assert!(next > offset, "pagination must advance past {offset}");
            offset = next;
        }
        assert_eq!(combined, "é🚀a");
        assert_eq!(offsets, vec![0, 2, 6]);

        let mid = registry.log("utf8-session", &id, 1, 1).unwrap();
        assert_eq!(mid.offset, 2);
        assert_eq!(mid.output, "🚀");
        assert_eq!(mid.next_offset, Some(6));
    }

    #[tokio::test]
    async fn split_secret_trailing_line_is_withheld_and_stdin_is_opt_in() {
        use std::sync::Arc;

        use hermes_core::{HermesError, SecretScope};

        use super::{JobCapture, STDIN_WRITE_TIMEOUT};
        use crate::local::RedactScopes;

        let mut scope = SecretScope::in_memory();
        scope.set("SPLIT_KEY", "sk-split-part1part2").unwrap();
        let mut capture = JobCapture::new(RedactScopes::new(Some(Arc::new(scope)), None), 4096);
        capture.push(b"line1\nvalue=sk-split-part1");
        assert_eq!(capture.redacted_text(false), "line1\n");
        assert!(capture.has_incomplete_trailing_line(false));
        capture.push(b"part2\n");
        assert_eq!(capture.redacted_text(false), "line1\nvalue=[REDACTED]\n");
        assert!(!capture.has_incomplete_trailing_line(false));
        capture.push(b"tail-no-nl");
        assert_eq!(capture.redacted_text(false), "line1\nvalue=[REDACTED]\n");
        assert_eq!(
            capture.redacted_text(true),
            "line1\nvalue=[REDACTED]\ntail-no-nl"
        );
        assert_eq!(STDIN_WRITE_TIMEOUT, Duration::from_secs(5));

        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let cat_id = registry
            .spawn_for_session(
                ExecRequest {
                    command: "cat".to_owned(),
                    ..ExecRequest::default()
                },
                "eof-session",
            )
            .unwrap();
        let cat_wait = registry.wait("eof-session", &cat_id, 5_000).await.unwrap();
        assert!(!cat_wait.timed_out);
        assert_eq!(cat_wait.exit_code, Some(0));

        let sleep_id = registry
            .spawn_for_session(
                ExecRequest {
                    command: "sleep 30".to_owned(),
                    ..ExecRequest::default()
                },
                "eof-session",
            )
            .unwrap();
        let err = registry
            .write("eof-session", &sleep_id, "hi", false)
            .await
            .unwrap_err();
        assert!(matches!(err, HermesError::Validation(_)), "{err}");
        assert!(err.to_string().contains("not piped"), "{err}");
        let _ = registry.close("eof-session", &sleep_id);
    }

    #[tokio::test]
    async fn background_redacts_secret_straddling_capture_and_preview_cap() {
        use std::sync::Arc;

        use hermes_core::SecretScope;

        use super::JobCapture;
        use crate::local::{OutputStream, RedactScopes};

        let secret = "P4v-bg-boundary-secret-6021";
        let mut scope = SecretScope::in_memory();
        scope.set("BG_SECRET", secret).unwrap();
        let scopes = RedactScopes::new(Some(Arc::new(scope)), None);

        // JobCapture: secret straddles max_bytes (20), split across chunks with interleaved stderr.
        let mut capture = JobCapture::new(scopes, 20);
        capture.push_stream(OutputStream::Stdout, b"012345678901234P4v-");
        capture.push_stream(OutputStream::Stderr, b"note\n");
        capture.push_stream(OutputStream::Stdout, b"bg-boundary-secret-6021\n");
        let text = capture.redacted_text(false);
        assert!(capture.truncated);
        assert!(text.contains("... [truncated "));
        assert!(!text.contains("P4v"));
        assert!(!text.contains("6021"));

        // End-to-end registry: preview, completion event, log, and wait redact before truncating.
        let directory = tempdir().unwrap();
        let mut reg_scope = SecretScope::in_memory();
        reg_scope.set("BG_SECRET", secret).unwrap();
        let registry = BackgroundProcessRegistry::with_limits(directory.path().to_path_buf(), 24)
            .with_secrets(Arc::new(reg_scope));
        let mut receiver = registry.subscribe_for_session("redact-session");
        let id = registry
            .spawn_for_session(
                ExecRequest {
                    command: format!("printf '01234567890123456789{secret}'"),
                    ..ExecRequest::default()
                },
                "redact-session",
            )
            .unwrap();
        let event = tokio::time::timeout(Duration::from_secs(5), receiver.recv())
            .await
            .expect("completion timed out")
            .expect("channel closed");
        assert_eq!(event.id, id);
        assert_eq!(event.session_id, "redact-session");
        let polled = registry.poll("redact-session", &id).unwrap();
        for surface in [
            event.output_tail.as_str(),
            registry
                .get_for_session(&id, "redact-session")
                .unwrap()
                .output_preview
                .as_str(),
            polled.output.as_str(),
            registry
                .log("redact-session", &id, 0, 1024)
                .unwrap()
                .output
                .as_str(),
            registry
                .wait("redact-session", &id, 5_000)
                .await
                .unwrap()
                .output
                .as_str(),
        ] {
            assert!(!surface.contains("P4v"), "leaked prefix in {surface:?}");
            assert!(!surface.contains("6021"), "leaked suffix in {surface:?}");
            assert!(!surface.contains("boundary"), "leaked body in {surface:?}");
        }
        assert!(event.output_tail.contains("[REDACTED]"));
    }

    #[tokio::test]
    async fn background_redacts_exec_request_env_values_from_job_output() {
        use std::sync::Arc;

        use hermes_core::SecretScope;

        // A secret passed through `ExecRequest.env` must be redacted from
        // background job output exactly as it is for foreground execution, so
        // echoing it from the job can never surface its value.
        let secret = concat!("sk-", "env-echo-secret-4173");
        let directory = tempdir().unwrap();
        let mut backend_scope = SecretScope::in_memory();
        backend_scope
            .set("BACKEND_SECRET", "backend-secret-628")
            .unwrap();
        let registry = BackgroundProcessRegistry::with_limits(directory.path().to_path_buf(), 24)
            .with_secrets(Arc::new(backend_scope));
        let mut receiver = registry.subscribe_for_session("env-redact-session");
        let id = registry
            .spawn_for_session(
                ExecRequest {
                    command: "printf '%s' \"$BG_ENV_TOKEN\"".to_owned(),
                    env: BTreeMap::from([("BG_ENV_TOKEN".to_owned(), secret.to_owned())]),
                    ..ExecRequest::default()
                },
                "env-redact-session",
            )
            .unwrap();
        let event = tokio::time::timeout(Duration::from_secs(5), receiver.recv())
            .await
            .expect("completion timed out")
            .expect("channel closed");
        assert_eq!(event.id, id);
        assert_eq!(event.session_id, "env-redact-session");
        for surface in [
            event.output_tail.as_str(),
            registry
                .get_for_session(&id, "env-redact-session")
                .unwrap()
                .output_preview
                .as_str(),
            registry
                .poll("env-redact-session", &id)
                .unwrap()
                .output
                .as_str(),
            registry
                .log("env-redact-session", &id, 0, 1024)
                .unwrap()
                .output
                .as_str(),
            registry
                .wait("env-redact-session", &id, 5_000)
                .await
                .unwrap()
                .output
                .as_str(),
        ] {
            assert!(!surface.contains("sk-env"), "leaked prefix in {surface:?}");
            assert!(!surface.contains("4173"), "leaked suffix in {surface:?}");
            assert!(
                !surface.contains("echo-secret"),
                "leaked body in {surface:?}"
            );
        }
        assert!(
            event.output_tail.contains("[REDACTED]"),
            "tail was {:?}",
            event.output_tail
        );
    }

    #[test]
    fn job_capture_redacts_control_split_configured_values() {
        let secret = concat!("background-", "as-read-value-731");
        for code in ["\x1b[0m", "\u{200b}", "q\x1b[1D", LINK_FOR_TEST] {
            let input = format!("{}{code}{}\n", &secret[..6], &secret[6..]);
            let mut scope = SecretScope::in_memory();
            scope.set("BACKGROUND_AS_READ_SECRET", secret).unwrap();
            let redaction = RedactScopes::new(Some(Arc::new(scope)), None);
            let mut capture = JobCapture::new(redaction.clone(), 4096);
            capture.push(input.as_bytes());
            let rendered = capture.redacted_text(true);
            assert!(!rendered.contains(secret), "{rendered:?}");
            assert!(rendered.contains("[REDACTED]"), "{rendered:?}");

            let mut capture = JobCapture::new(redaction, 4096);
            capture.push(input.as_bytes());
            let (polled, _, _) = capture.take_unread(true);
            assert!(!polled.contains(secret), "{polled:?}");
            assert!(polled.contains("[REDACTED]"), "{polled:?}");
        }
    }

    const LINK_FOR_TEST: &str = "\x1b]8;;http://x.y\x1b\\";

    #[tokio::test]
    async fn background_result_surfaces_hide_overwrite_split_configured_values() {
        let secret = concat!("background-", "preview-as-read-731");
        let directory = tempdir().unwrap();
        let mut scope = SecretScope::in_memory();
        scope.set("BACKGROUND_PREVIEW_AS_READ", secret).unwrap();
        let registry = BackgroundProcessRegistry::with_limits(directory.path().to_path_buf(), 4096)
            .with_secrets(Arc::new(scope));
        let mut receiver = registry.subscribe_for_session("as-read-session");
        let id = registry
            .spawn_for_session(
                ExecRequest {
                    command: format!("printf '{}q\\033[1D{}'", &secret[..6], &secret[6..]),
                    ..ExecRequest::default()
                },
                "as-read-session",
            )
            .unwrap();
        let event = tokio::time::timeout(Duration::from_secs(5), receiver.recv())
            .await
            .expect("completion timed out")
            .expect("channel closed");
        let polled = registry.poll("as-read-session", &id).unwrap();
        let logged = registry.log("as-read-session", &id, 0, 4096).unwrap();
        let waited = registry.wait("as-read-session", &id, 5_000).await.unwrap();
        let preview = registry
            .get_for_session(&id, "as-read-session")
            .unwrap()
            .output_preview;
        for output in [
            event.output_tail,
            preview,
            polled.output,
            logged.output,
            waited.output,
        ] {
            assert!(!output.contains(secret), "secret survived in {output:?}");
            assert!(output.contains("[REDACTED]"), "mask absent in {output:?}");
        }
    }

    #[test]
    fn background_timeout_ceiling_exceeds_foreground_default_and_clamps_at_max() {
        use crate::local::DEFAULT_TIMEOUT_SECS;

        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        assert_eq!(registry.max_timeout_secs(), MAX_TIMEOUT_SECS);
        assert_eq!(
            registry.effective_timeout_secs(None),
            DEFAULT_BG_TIMEOUT_SECS
        );

        let longer_than_foreground = DEFAULT_TIMEOUT_SECS.saturating_add(1);
        assert_eq!(
            registry.effective_timeout_secs(Some(longer_than_foreground)),
            longer_than_foreground
        );
        assert_eq!(
            registry.effective_timeout_secs(Some(u64::MAX)),
            MAX_TIMEOUT_SECS
        );

        let narrowed = BackgroundProcessRegistry::new(directory.path().to_path_buf())
            .with_max_timeout(MAX_TIMEOUT_SECS.saturating_add(100));
        assert_eq!(narrowed.max_timeout_secs(), MAX_TIMEOUT_SECS);
    }

    #[test]
    fn job_capture_seals_long_cookie_lines_and_redaction_masks() {
        let secret = format!("syn{}_{}", "theticOpaque", "SessionValue431Q7wE9rT2yU5");
        let payload = format!(
            "Cookie: preferences={}; sid={secret}; token={secret}\n",
            "prefs".repeat(10_000)
        );
        for chunk_size in [1, 31, 509, 8192] {
            let mut capture = JobCapture::new(RedactScopes::default(), 512);
            for chunk in payload.as_bytes().chunks(chunk_size) {
                capture.push(chunk);
            }
            let rendered = capture.redacted_text(true);
            let without_masks = rendered.replace("[REDACTED]", "");
            assert!(!without_masks.contains("[REDACTED"), "{rendered:?}");
            assert!(!without_masks.contains("REDACTED]"), "{rendered:?}");
            for start in 0..=secret.len().saturating_sub(4) {
                assert!(
                    !without_masks.contains(&secret[start..start + 4]),
                    "chunk size {chunk_size} left a fragment at {start}: {without_masks:?}"
                );
            }
            for limit in 0..64 {
                let preview = char_tail(&rendered, limit);
                let partial = preview.replace("[REDACTED]", "");
                assert!(!partial.contains("[REDACTED"), "{preview:?}");
                assert!(!partial.contains("REDACTED]"), "{preview:?}");
            }
        }

        let scoped_value = format!("Q7wE{}", "9rT2yU5iO8pA3sD6fG1hJ4kL0zXcVbNm");
        let mut scope = SecretScope::in_memory();
        scope.set("BACKGROUND_MASK_CUT", &scoped_value).unwrap();
        let redact_scopes = RedactScopes::new(Some(Arc::new(scope)), None);
        for max_bytes in 8..64 {
            let mut capture = JobCapture::new(redact_scopes.clone(), max_bytes);
            capture.push(format!("before {scoped_value} after").as_bytes());
            let rendered = capture.redacted_text(true);
            let partial = rendered.replace("[REDACTED]", "");
            assert!(!partial.contains(&scoped_value[..4]), "{rendered:?}");
            assert!(!partial.contains("[REDACTED"), "{rendered:?}");
            assert!(!partial.contains("REDACTED]"), "{rendered:?}");
        }
    }

    #[test]
    fn job_capture_preserves_head_and_tail_on_utf8_boundaries() {
        use super::JobCapture;
        use crate::local::RedactScopes;

        let max_bytes = 48;
        let mut capture = JobCapture::new(RedactScopes::default(), max_bytes);
        capture.push(b"head-start alpha\n");
        capture.push(&[b'x'; 4096]);
        capture.push("\ntail-end omega 🚀\n".as_bytes());

        let text = capture.redacted_text(true);
        assert!(capture.truncated);
        assert_eq!(capture.output.retained_len(), max_bytes);
        assert!(text.contains("head-start alpha"));
        assert!(text.contains("tail-end omega"));
        assert!(text.contains('🚀'));
        assert!(text.contains("... [truncated "));
        assert!(text.contains(" bytes] ..."));
        assert!(!text.contains('\u{fffd}'), "boundary split: {text:?}");

        let head_at = text.find("head-start").unwrap();
        let marker_at = text.find("[truncated").unwrap();
        let tail_at = text.find("tail-end").unwrap();
        assert!(head_at < marker_at && marker_at < tail_at);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn background_normal_exit_kills_orphaned_grandchildren() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let id = registry
            .spawn_for_session(
                ExecRequest {
                    command: "sleep 30 & echo $!; sleep 0.05; exit 0".to_owned(),
                    ..ExecRequest::default()
                },
                "orphan-session",
            )
            .unwrap();
        let waited = registry.wait("orphan-session", &id, 5_000).await.unwrap();
        assert!(!waited.timed_out);
        assert_eq!(waited.exit_code, Some(0));
        let pid = waited.output.trim().parse::<u32>().unwrap();
        let target = rustix::process::Pid::from_raw(i32::try_from(pid).unwrap()).unwrap();
        for _ in 0..50 {
            if matches!(
                rustix::process::test_kill_process(target),
                Err(rustix::io::Errno::SRCH)
            ) {
                return;
            }
            let zombie = std::process::Command::new("ps")
                .args(["-o", "stat=", "-p", &pid.to_string()])
                .output()
                .is_ok_and(|out| {
                    !out.status.success()
                        || String::from_utf8_lossy(&out.stdout).trim().starts_with('Z')
                });
            if zombie {
                return;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        panic!("background grandchild process {pid} survived leader exit");
    }

    #[tokio::test]
    async fn completion_subscriptions_and_global_events_carry_session_scope() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let mut global = registry.subscribe();
        let mut alpha = registry.subscribe_for_session("session-alpha");
        let mut beta = registry.subscribe_for_session("session-beta");

        let alpha_id = registry
            .spawn_for_session(
                ExecRequest {
                    command: "printf 'alpha-output'".to_owned(),
                    ..ExecRequest::default()
                },
                "session-alpha",
            )
            .unwrap();
        let beta_id = registry
            .spawn_for_session(
                ExecRequest {
                    command: "printf 'beta-output'".to_owned(),
                    ..ExecRequest::default()
                },
                "session-beta",
            )
            .unwrap();

        let alpha_event = tokio::time::timeout(Duration::from_secs(5), alpha.recv())
            .await
            .expect("alpha completion timed out")
            .expect("alpha channel closed");
        assert_eq!(alpha_event.id, alpha_id);
        assert_eq!(alpha_event.session_id, "session-alpha");
        assert!(alpha_event.output_tail.contains("alpha-output"));
        assert!(!alpha_event.output_tail.contains("beta-output"));

        let beta_event = tokio::time::timeout(Duration::from_secs(5), beta.recv())
            .await
            .expect("beta completion timed out")
            .expect("beta channel closed");
        assert_eq!(beta_event.id, beta_id);
        assert_eq!(beta_event.session_id, "session-beta");
        assert!(beta_event.output_tail.contains("beta-output"));
        assert!(!beta_event.output_tail.contains("alpha-output"));

        let mut seen = Vec::new();
        for _ in 0..2 {
            let event = tokio::time::timeout(Duration::from_secs(5), global.recv())
                .await
                .expect("global completion timed out")
                .expect("global channel closed");
            seen.push((event.id, event.session_id));
        }
        seen.sort();
        let mut expected = vec![
            (alpha_id, "session-alpha".to_owned()),
            (beta_id, "session-beta".to_owned()),
        ];
        expected.sort();
        assert_eq!(seen, expected);
    }

    #[tokio::test]
    async fn unscoped_lookup_and_kill_do_not_touch_session_processes() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let id = registry
            .spawn_for_session(
                ExecRequest {
                    command: "sleep 30".to_owned(),
                    ..ExecRequest::default()
                },
                "private-session",
            )
            .unwrap();

        // The unscoped administrative snapshot carries the owning session_id
        // for gateway visibility filtering, while unscoped get/kill helpers
        // never resolve or signal session-owned processes.
        let admin = registry.list();
        assert_eq!(admin.len(), 1);
        assert_eq!(admin[0].session_id, "private-session");
        let json = registry.list_json().unwrap();
        assert!(json.contains("\"session_id\":\"private-session\""));
        assert!(registry.get(&id).is_none());
        assert!(!registry.kill(&id));
        assert_eq!(
            registry
                .get_for_session(&id, "private-session")
                .unwrap()
                .state,
            ProcessState::Running
        );
        assert_eq!(registry.list_for_session("private-session").len(), 1);
        assert!(registry.kill_for_session(&id, "private-session").unwrap());
        assert!(registry.close("private-session", &id).unwrap().is_some());
        assert_eq!(registry.list(), Vec::new());
    }

    #[tokio::test]
    async fn rapid_spawn_and_close_leaves_no_stale_registry_entries() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        for index in 0..MAX_CONCURRENT_RUNNING {
            let session = format!("rapid-session-{index}");
            let id = registry
                .spawn_for_session(
                    ExecRequest {
                        command: "sleep 30".to_owned(),
                        ..ExecRequest::default()
                    },
                    &session,
                )
                .unwrap();
            let closed = registry.close(&session, &id).unwrap();
            assert!(closed.is_some(), "close missed spawn {index}");

            let snapshot = registry.sync_snapshot.read().unwrap();
            assert!(
                snapshot.is_empty(),
                "stale authoritative snapshot entry after close {index}"
            );
            drop(snapshot);
            assert!(registry.captures.lock().unwrap().is_empty());
            assert_eq!(registry.list_for_session(&session), Vec::new());
            assert!(registry.get_for_session(&id, &session).is_none());
            assert_eq!(registry.list(), Vec::new());
            assert_eq!(registry.list_json().unwrap(), "[]");
        }
        wait_for_terminating_empty(&registry).await;
    }

    #[tokio::test]
    async fn close_keeps_unreaped_processes_counted_against_the_session_cap() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        for _ in 0..MAX_CONCURRENT_RUNNING_PER_SESSION {
            let id = registry
                .spawn_for_session(
                    ExecRequest {
                        command: "sleep 30".to_owned(),
                        ..ExecRequest::default()
                    },
                    "terminating-session",
                )
                .unwrap();
            assert!(
                registry
                    .close("terminating-session", &id)
                    .unwrap()
                    .is_some()
            );
        }
        let error = registry
            .spawn_for_session(
                ExecRequest {
                    command: "printf should-not-run".to_owned(),
                    ..ExecRequest::default()
                },
                "terminating-session",
            )
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("session background process limit"),
            "{error}"
        );
        wait_for_terminating_empty(&registry).await;
    }

    #[tokio::test]
    async fn unreaped_terminating_entries_block_session_and_global_caps_until_cleared() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());

        // Deferred charges for jobs whose monitor reached a terminal state
        // without reaping keep counting against the owning session's cap.
        {
            let mut terminating = registry.terminating.lock().unwrap();
            for index in 0..MAX_CONCURRENT_RUNNING_PER_SESSION {
                terminating.insert(format!("unreaped-{index}"), "unreaped-session".to_owned());
            }
        }
        let error = registry
            .spawn_for_session(
                ExecRequest {
                    command: "printf should-not-run".to_owned(),
                    ..ExecRequest::default()
                },
                "unreaped-session",
            )
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("session background process limit"),
            "{error}"
        );

        // Growing the deferred charges to the global cap blocks every session.
        {
            let mut terminating = registry.terminating.lock().unwrap();
            for index in 0..(MAX_CONCURRENT_RUNNING - MAX_CONCURRENT_RUNNING_PER_SESSION) {
                terminating.insert(format!("global-{index}"), format!("global-session-{index}"));
            }
        }
        let error = registry
            .spawn_for_session(
                ExecRequest {
                    command: "printf should-not-run".to_owned(),
                    ..ExecRequest::default()
                },
                "fresh-session",
            )
            .unwrap_err();
        assert!(
            error.to_string().contains("background process limit"),
            "{error}"
        );
        assert!(
            !error
                .to_string()
                .contains("session background process limit"),
            "{error}"
        );

        // Once every deferred reaper observes the exit and clears its entry,
        // the caps release again.
        registry.terminating.lock().unwrap().clear();
        let id = registry
            .spawn_for_session(
                ExecRequest {
                    command: "printf ok".to_owned(),
                    ..ExecRequest::default()
                },
                "unreaped-session",
            )
            .unwrap();
        assert!(registry.close("unreaped-session", &id).unwrap().is_some());
        wait_for_terminating_empty(&registry).await;
    }

    #[tokio::test]
    async fn deferred_reaper_releases_unreaped_charge_after_child_exit() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let child = tokio::process::Command::new("sh")
            .arg("-c")
            .arg("sleep 0.2")
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let pgid = child.id();
        let control = Arc::new(KillControl {
            notify: Notify::new(),
            kill_requested: AtomicBool::new(false),
            pgid: StdMutex::new(pgid),
            stdin: Mutex::new(None),
            stdin_piped: false,
        });
        registry
            .controls
            .lock()
            .unwrap()
            .insert("unreaped-job".to_owned(), Arc::clone(&control));
        update_terminating_charge(
            &registry.terminating,
            "unreaped-job",
            Some("reaper-session"),
        );

        reap_unreaped_child(
            child,
            ChildCleanupGuard::new(pgid),
            DeferredReap {
                id: "unreaped-job".to_owned(),
                pgid,
                secrets: crate::local::RedactScopes::default(),
                control: Arc::clone(&control),
                controls: Arc::clone(&registry.controls),
                terminating: Arc::clone(&registry.terminating),
            },
            std::iter::empty(),
        )
        .await;

        assert!(
            registry
                .terminating
                .lock()
                .unwrap()
                .get("unreaped-job")
                .is_none(),
            "terminating charge outlived the deferred reap"
        );
        assert!(
            registry
                .controls
                .lock()
                .unwrap()
                .get("unreaped-job")
                .is_none(),
            "kill control outlived the deferred reap"
        );
        assert!(
            control.pgid.lock().unwrap().is_none(),
            "kill control was not marked reaped"
        );
    }

    /// The control must be marked reaped by `reap_child` itself the moment
    /// the exit is observed: leaving the stored process group in place until
    /// `monitor_process` cleans up lets a concurrent `signal_group` hit a
    /// recycled process group.
    #[cfg(unix)]
    #[tokio::test]
    async fn reap_child_marks_the_control_reaped_as_soon_as_the_exit_is_observed() {
        use super::reap_child;
        use crate::local::RedactScopes;

        let mut child = tokio::process::Command::new("sleep")
            .arg("0.2")
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let control = test_kill_control(child.id());

        let reaped = reap_child(
            &mut child,
            &control,
            "immediate-reap-job",
            &RedactScopes::default(),
            Duration::from_secs(5),
            false,
        )
        .await;

        assert!(
            reaped,
            "the quick-exit child was not reaped within the grace period"
        );
        assert!(
            control.pgid.lock().unwrap().is_none(),
            "the kill control still carried a process group after the reap"
        );
    }

    #[cfg(unix)]
    fn register_running_snapshot(
        registry: &BackgroundProcessRegistry,
        id: &str,
        session_id: &str,
        cwd: &std::path::Path,
    ) {
        registry.sync_snapshot.write().unwrap().insert(
            id.to_owned(),
            BackgroundProcessInfo {
                id: id.to_owned(),
                session_id: session_id.to_owned(),
                owner_home: String::new(),
                command: "sleep 30".to_owned(),
                cwd: cwd.to_path_buf(),
                state: ProcessState::Running,
                started_at: OffsetDateTime::now_utc(),
                finished_at: None,
                output_preview: String::new(),
            },
        );
    }

    #[cfg(unix)]
    fn monitor_context_for_test(
        registry: &BackgroundProcessRegistry,
        secrets: &crate::local::RedactScopes,
        id: &str,
        session_id: &str,
        pgid: Option<u32>,
        control: &Arc<KillControl>,
        force_initial_reap_timeout: bool,
    ) -> super::MonitorContext {
        super::MonitorContext {
            id: id.to_owned(),
            session_id: session_id.to_owned(),
            pgid,
            command: "sleep 30".to_owned(),
            started: std::time::Instant::now(),
            timeout_secs: DEFAULT_BG_TIMEOUT_SECS,
            reap_grace: Duration::from_millis(10),
            max_output_bytes: super::DEFAULT_MAX_OUTPUT_BYTES,
            secrets: secrets.clone(),
            sync_snapshot: Arc::clone(&registry.sync_snapshot),
            session_completions: Arc::clone(&registry.session_completions),
            session_sender: completion_sender_for_session(
                &registry.session_completions,
                session_id,
                &crate::conversation_home(),
            ),
            controls: Arc::clone(&registry.controls),
            captures: Arc::clone(&registry.captures),
            terminating: Arc::clone(&registry.terminating),
            completions: registry.completions.clone(),
            control: Arc::clone(control),
            capture: Arc::new(StdMutex::new(super::JobCapture::new(
                secrets.clone(),
                super::CAPTURE_MAX_BYTES,
            ))),
            force_initial_reap_timeout,
        }
    }

    #[cfg(unix)]
    async fn wait_for_deferred_release(registry: &BackgroundProcessRegistry, id: &str) {
        let released = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let charged = registry.terminating.lock().unwrap().contains_key(id);
                let controlled = registry.controls.lock().unwrap().contains_key(id);
                if !charged && !controlled {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await;
        assert!(
            released.is_ok(),
            "the deferred reaper did not release the charge after the child exited"
        );
    }

    #[cfg(unix)]
    #[test]
    fn wait_error_confirms_child_gone_only_for_echild() {
        use rustix::io::Errno;

        assert!(wait_error_confirms_child_gone(
            &std::io::Error::from_raw_os_error(Errno::CHILD.raw_os_error())
        ));
        for code in [Errno::IO, Errno::INVAL, Errno::AGAIN] {
            let error = std::io::Error::from_raw_os_error(code.raw_os_error());
            assert!(
                !wait_error_confirms_child_gone(&error),
                "{code:?} was treated as a confirmed child exit"
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn deferred_wait_error_confirms_exit_only_for_a_gone_child() {
        use rustix::io::Errno;

        let mut child = tokio::process::Command::new("sleep")
            .arg("30")
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let transient = std::io::Error::from_raw_os_error(Errno::IO.raw_os_error());
        assert!(
            !deferred_wait_confirms_child_gone(&mut child, &transient),
            "a transient wait failure was treated as a confirmed child exit"
        );
        let reaped = std::io::Error::from_raw_os_error(Errno::CHILD.raw_os_error());
        assert!(
            deferred_wait_confirms_child_gone(&mut child, &reaped),
            "ECHILD did not confirm an already-gone child"
        );
        child.kill().await.unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn deferred_reaper_keeps_the_charge_for_unverified_wait_errors() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let id = "unverified-wait-job";
        let session_id = "unverified-wait-session";
        let child = tokio::process::Command::new("sleep")
            .arg("30")
            .process_group(0)
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let pgid = child.id();
        let control = Arc::new(KillControl {
            notify: Notify::new(),
            kill_requested: AtomicBool::new(false),
            pgid: StdMutex::new(pgid),
            stdin: Mutex::new(None),
            stdin_piped: false,
        });
        registry
            .controls
            .lock()
            .unwrap()
            .insert(id.to_owned(), Arc::clone(&control));
        update_terminating_charge(&registry.terminating, id, Some(session_id));

        let reaper = tokio::spawn(reap_unreaped_child(
            child,
            ChildCleanupGuard::new(pgid),
            DeferredReap {
                id: id.to_owned(),
                pgid,
                secrets: crate::local::RedactScopes::default(),
                control: Arc::clone(&control),
                controls: Arc::clone(&registry.controls),
                terminating: Arc::clone(&registry.terminating),
            },
            std::iter::once(std::io::Error::from_raw_os_error(
                rustix::io::Errno::IO.raw_os_error(),
            )),
        ));

        // The scripted failure cannot confirm the exit, so the reaper keeps
        // both the live child and its charge.
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(
            registry
                .terminating
                .lock()
                .unwrap()
                .get(id)
                .map(String::as_str),
            Some(session_id),
            "an unverified wait error released the terminating charge"
        );
        assert!(
            registry.controls.lock().unwrap().contains_key(id),
            "an unverified wait error released the kill control"
        );
        assert!(
            control.pgid.lock().unwrap().is_some(),
            "an unverified wait error marked the control reaped"
        );

        reaper.abort();
        let _ = reaper.await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn monitor_process_hands_a_live_child_to_the_deferred_reaper() {
        use std::process::Stdio;

        use super::{enforce_running_cap, monitor_process};
        use crate::local::RedactScopes;
        use crate::process_group::kill_optional_process_group;

        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let session_id = "handoff-session";
        let id = "handoff-job";
        let secrets = RedactScopes::default();

        let mut child = tokio::process::Command::new("sleep")
            .arg("30")
            .process_group(0)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let pgid = child.id();
        let stdout = child.stdout.take().unwrap();
        let stderr = child.stderr.take().unwrap();

        let control = Arc::new(KillControl {
            notify: Notify::new(),
            kill_requested: AtomicBool::new(true),
            pgid: StdMutex::new(pgid),
            stdin: Mutex::new(None),
            stdin_piped: false,
        });
        registry
            .controls
            .lock()
            .unwrap()
            .insert(id.to_owned(), Arc::clone(&control));
        register_running_snapshot(&registry, id, session_id, directory.path());

        // The stored notification wins the wait, and the forced initial reap
        // timeout leaves the child running so it is genuinely alive at handoff.
        let context =
            monitor_context_for_test(&registry, &secrets, id, session_id, pgid, &control, true);
        control.notify.notify_one();
        monitor_process(child, stdout, stderr, context).await;

        assert_eq!(
            registry
                .terminating
                .lock()
                .unwrap()
                .get(id)
                .map(String::as_str),
            Some(session_id),
            "the live child was not charged while the deferred reaper owned it"
        );
        assert!(
            registry.controls.lock().unwrap().contains_key(id),
            "the kill control was released before the child exited"
        );
        assert!(
            control.pgid.lock().unwrap().is_some(),
            "the kill control was marked reaped before the child exited"
        );
        assert_eq!(
            registry
                .sync_snapshot
                .read()
                .unwrap()
                .get(id)
                .map(|info| info.state),
            Some(ProcessState::Killed)
        );

        // The deferred charge still counts against the per-session cap.
        let mut charged = registry.terminating.lock().unwrap().clone();
        for index in 0..(MAX_CONCURRENT_RUNNING_PER_SESSION - 1) {
            charged.insert(format!("cap-charge-{index}"), session_id.to_owned());
        }
        let error = enforce_running_cap(&BTreeMap::new(), &charged, session_id).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("session background process limit"),
            "{error}"
        );

        // Releasing the child lets the deferred reaper observe the exit and
        // retire both registry handles.
        kill_optional_process_group(pgid);
        wait_for_deferred_release(&registry, id).await;
        assert!(
            control.pgid.lock().unwrap().is_none(),
            "the deferred reaper did not mark the kill control reaped"
        );
        assert!(
            !registry.terminating.lock().unwrap().contains_key(id),
            "the terminating charge outlived the deferred reap"
        );
        assert!(
            !registry.controls.lock().unwrap().contains_key(id),
            "the kill control outlived the deferred reap"
        );
    }

    /// A completion event outlives the spawning request, so its `command`
    /// field must be redacted with the request's scopes on both the legacy
    /// and the session broadcast before it leaves the monitor.
    #[cfg(unix)]
    #[tokio::test]
    async fn monitor_process_redacts_the_command_in_completion_events() {
        use std::process::Stdio;

        use hermes_core::SecretScope;

        use super::monitor_process;
        use crate::local::RedactScopes;

        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let session_id = "completion-redaction-session";
        let id = "completion-redaction-job";
        let secret = ["completion", "placeholder", "value"].join("-");
        let mut scope = SecretScope::in_memory();
        scope.set("COMPLETION_SECRET", &secret).unwrap();
        let secrets = RedactScopes::new(Some(Arc::new(scope)), None);

        let mut child = tokio::process::Command::new("sleep")
            .arg("0.2")
            .process_group(0)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let pgid = child.id();
        let stdout = child.stdout.take().unwrap();
        let stderr = child.stderr.take().unwrap();
        let control = test_kill_control(pgid);
        registry
            .controls
            .lock()
            .unwrap()
            .insert(id.to_owned(), Arc::clone(&control));
        register_running_snapshot(&registry, id, session_id, directory.path());

        let mut global_events = registry.subscribe();
        let mut session_events = registry.subscribe_for_session(session_id);
        let mut context =
            monitor_context_for_test(&registry, &secrets, id, session_id, pgid, &control, false);
        context.command =
            format!("curl -H 'Authorization: Bearer {secret}' https://api.example.invalid/items");
        monitor_process(child, stdout, stderr, context).await;

        let global_event = global_events.try_recv().unwrap();
        let session_event = session_events.try_recv().unwrap();
        for event in [&global_event, &session_event] {
            assert_eq!(event.id, id);
            assert!(
                !event.command.contains(&secret),
                "the completion event leaked the raw command secret: {}",
                event.command
            );
            assert!(
                event.command.contains("[REDACTED]"),
                "the completion event command was not redacted: {}",
                event.command
            );
            assert!(
                event.command.contains("curl"),
                "the completion event lost the command text: {}",
                event.command
            );
        }
        assert_eq!(
            global_event.command, session_event.command,
            "the session broadcast diverged from the legacy broadcast"
        );
    }

    #[tokio::test]
    async fn close_suppresses_completion_events_for_removed_jobs() {
        use tokio::sync::broadcast::error::TryRecvError;

        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let mut global = registry.subscribe();
        let mut session = registry.subscribe_for_session("closed-session");
        let id = registry
            .spawn_for_session(
                ExecRequest {
                    command: "sleep 30".to_owned(),
                    ..ExecRequest::default()
                },
                "closed-session",
            )
            .unwrap();
        assert!(registry.close("closed-session", &id).unwrap().is_some());
        wait_for_terminating_empty(&registry).await;

        assert!(matches!(global.try_recv(), Err(TryRecvError::Empty)));
        assert!(matches!(session.try_recv(), Err(TryRecvError::Empty)));
    }

    #[tokio::test]
    async fn blank_session_ids_are_rejected_and_cannot_read_legacy_or_scoped_records() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let legacy_id = registry
            .spawn(ExecRequest {
                command: "sleep 30".to_owned(),
                ..ExecRequest::default()
            })
            .unwrap();
        let scoped_id = registry
            .spawn_for_session(
                ExecRequest {
                    command: "sleep 30".to_owned(),
                    ..ExecRequest::default()
                },
                "scoped-session",
            )
            .unwrap();

        for blank in ["", "   ", "\t\n"] {
            let error = registry
                .spawn_for_session(
                    ExecRequest {
                        command: "printf should-not-run".to_owned(),
                        ..ExecRequest::default()
                    },
                    blank,
                )
                .unwrap_err();
            assert!(error.to_string().contains("session id"), "{error}");
            assert_eq!(registry.list_for_session(blank), Vec::new());
            assert!(registry.get_for_session(&legacy_id, blank).is_none());
            assert!(registry.get_for_session(&scoped_id, blank).is_none());
            assert!(!registry.kill_for_session(&legacy_id, blank).unwrap());
            assert!(registry.close(blank, &legacy_id).unwrap().is_none());
        }

        assert!(registry.get(&legacy_id).is_some());
        assert_eq!(registry.list_for_session("scoped-session").len(), 1);

        let mut blank = registry.subscribe_for_session("");
        let legacy_sender =
            completion_sender_for_session(&registry.session_completions, LEGACY_SESSION_ID, "");
        let _ = legacy_sender.send(ProcessCompletionEvent {
            id: legacy_id.clone(),
            session_id: String::new(),
            command: "true".to_owned(),
            state: ProcessState::Killed,
            duration_ms: 0,
            output_tail: String::new(),
        });
        assert!(blank.try_recv().is_err());

        let _ = registry.kill(&legacy_id);
        let _ = registry.kill_for_session(&scoped_id, "scoped-session");
        wait_for_terminating_empty(&registry).await;
    }

    #[test]
    fn background_missing_cwd_error_redacts_registry_and_request_secrets() {
        use hermes_core::SecretScope;

        let directory = tempdir().unwrap();
        let registry_secret = "M3y-registry-secret-90812";
        let request_secret = "U9n-request-secret-44670";
        let mut registry_scope = SecretScope::in_memory();
        registry_scope
            .set("BG_CWD_SECRET", registry_secret)
            .unwrap();
        let mut request_scope = SecretScope::in_memory();
        request_scope.set("REQ_CWD_SECRET", request_secret).unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf())
            .with_secrets(Arc::new(registry_scope));
        let mut req = ExecRequest {
            command: "printf 'no'".to_owned(),
            ..ExecRequest::default()
        };
        req.cwd = Some(PathBuf::from(format!(
            "/definitely/missing/{registry_secret}/{request_secret}"
        )));
        req.secrets = Some(Arc::new(request_scope));
        let error = registry.spawn(req).unwrap_err();
        let message = error.to_string();
        assert!(
            !message.contains(registry_secret),
            "leaked registry secret in {message}"
        );
        assert!(
            !message.contains(request_secret),
            "leaked request secret in {message}"
        );
        assert!(
            message.contains("[REDACTED]"),
            "missing redaction marker in {message}"
        );
    }

    #[test]
    fn zero_budget_capture_counts_only_redacted_dropped_bytes() {
        use hermes_core::SecretScope;

        let secret = "P4v-zero-budget-secret-6021";
        let mut scope = SecretScope::in_memory();
        scope.set("BG_ZERO_SECRET", secret).unwrap();
        let scopes = RedactScopes::new(Some(Arc::new(scope)), None);
        let mut capture = JobCapture::new(scopes, 0);

        let first = format!("prefix {secret}\n");
        let first_redacted = "prefix [REDACTED]\n";
        capture.push_stream(OutputStream::Stdout, first.as_bytes());
        assert!(capture.truncated);
        assert_eq!(capture.redacted_text(false), "");
        assert_eq!(capture.captured_bytes(), 0);
        assert_eq!(capture.output.retained_bytes(), [] as [u8; 0]);
        assert_eq!(capture.output.total(), first_redacted.len() as u64);
        assert_eq!(capture.output.dropped, first_redacted.len() as u64);

        let second = format!("suffix {secret}");
        let second_redacted = "suffix [REDACTED]";
        capture.push_stream(OutputStream::Stderr, second.as_bytes());
        capture.finish();
        assert_eq!(
            capture.output.total(),
            (first_redacted.len() + second_redacted.len()) as u64
        );
        assert_eq!(capture.output.dropped, capture.output.total());
        assert_eq!(
            capture.total_bytes,
            (first.len() + second.len()) as u64,
            "raw input accounting must remain separate from redacted drops"
        );
        assert_eq!(capture.redacted_text(true), "");
    }

    #[test]
    fn take_unread_withholds_split_utf8_until_its_final_bytes_arrive() {
        use super::HeadTailOutput;

        let rocket = "🚀";
        let bytes = rocket.as_bytes();
        let mut capture = JobCapture::new(RedactScopes::default(), 4096);
        capture
            .output
            .push(bytes.get(..2).expect("rocket has at least two bytes"));
        let (first, _, _) = capture.take_unread(false);
        assert_eq!(first, "");
        assert_eq!(capture.unread, 0);

        capture
            .output
            .push(bytes.get(2..).expect("rocket has continuation bytes"));
        let (second, _, _) = capture.take_unread(false);
        assert_eq!(second, rocket);
        assert!(!second.contains('\u{fffd}'));

        let mut truncated = HeadTailOutput::new(8);
        truncated.push(b"abcd01234");
        truncated.push(bytes.get(..3).expect("three-byte rocket prefix"));
        let mut capture = JobCapture::new(RedactScopes::default(), 8);
        capture.output = truncated;
        let (head, _, _) = capture.take_unread(false);
        assert!(head.starts_with("abcd"));
        assert!(!head.contains('\u{fffd}'));
        assert!(capture.unread < capture.output.total());

        capture
            .output
            .push(bytes.get(3..).expect("rocket final byte"));
        let (tail, _, _) = capture.take_unread(false);
        assert!(tail.contains(rocket), "tail was {tail:?}");
        assert!(!tail.contains('\u{fffd}'));
        assert_eq!(capture.output.render_since(u64::MAX), "");

        let mut complete = HeadTailOutput::new(16);
        complete.push(b"abc");
        assert_eq!(complete.render_since(u64::MAX), "");
    }

    #[test]
    fn poisoned_kill_control_lock_still_clears_and_stops_signalling() {
        let control = test_kill_control(Some(1));
        let poisoned = Arc::clone(&control);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = poisoned.pgid.lock().unwrap();
            panic!("poison the process-group lock");
        }));
        assert!(control.pgid.is_poisoned());

        control.signal_group();
        control.mark_reaped();
        assert!(
            control
                .pgid
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .is_none()
        );
        control.signal_group();
    }

    #[test]
    fn poisoned_control_and_capture_maps_are_still_pruned() {
        let control = test_kill_control(Some(1));
        let controls = StdMutex::new(BTreeMap::from([(
            "job-control".to_owned(),
            Arc::clone(&control),
        )]));
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = controls.lock().unwrap();
            panic!("poison the control map");
        }));
        assert!(controls.is_poisoned());
        sync_control_removal(&controls, "job-control");
        assert!(
            controls
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .is_empty()
        );

        let captures = StdMutex::new(BTreeMap::from([(
            "job-capture".to_owned(),
            Arc::new(StdMutex::new(JobCapture::new(RedactScopes::default(), 16))),
        )]));
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = captures.lock().unwrap();
            panic!("poison the capture map");
        }));
        assert!(captures.is_poisoned());
        prune_captures(&captures, &BTreeMap::new());
        assert!(
            captures
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .is_empty()
        );
    }

    #[test]
    fn finish_capture_recovers_a_poisoned_capture_lock() {
        use hermes_core::SecretScope;

        let sentinel = "example-finish-fixture-value";
        let expected = "value=[REDACTED]";
        let mut scope = SecretScope::in_memory();
        scope.set("BG_FINISH_SECRET", sentinel).unwrap();
        let capture = StdMutex::new(JobCapture::new(
            RedactScopes::new(Some(Arc::new(scope)), None),
            64,
        ));
        {
            let mut guard = capture.lock().unwrap();
            guard.push_stream(OutputStream::Stdout, format!("value={sentinel}").as_bytes());
        }
        let poisoned = &capture;
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = poisoned.lock().unwrap();
            panic!("poison the job capture");
        }));
        assert!(capture.is_poisoned());

        finish_capture(&capture);
        let guard = capture.lock().unwrap_or_else(PoisonError::into_inner);
        assert_eq!(guard.output.total(), expected.len() as u64);
        assert_eq!(guard.redacted_text(true), expected);
    }

    #[test]
    fn kill_all_recovers_a_poisoned_control_map() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let control = test_kill_control(Some(0));
        registry
            .controls
            .lock()
            .unwrap()
            .insert("poisoned-job".to_owned(), Arc::clone(&control));
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = registry.controls.lock().unwrap();
            panic!("poison the registry control map");
        }));
        assert!(registry.controls.is_poisoned());

        assert_eq!(registry.kill_all(), 1);
        assert!(
            control
                .kill_requested
                .load(std::sync::atomic::Ordering::SeqCst)
        );
        assert_eq!(registry.kill_all(), 0);
    }

    #[tokio::test]
    async fn close_recovers_poisoned_registry_locks() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let id = registry
            .spawn_for_session(
                ExecRequest {
                    command: "sleep 30".to_owned(),
                    ..ExecRequest::default()
                },
                "poisoned-close-session",
            )
            .unwrap();

        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = registry.controls.lock().unwrap();
            panic!("poison the registry control map");
        }));
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = registry.captures.lock().unwrap();
            panic!("poison the registry capture map");
        }));
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = registry.sync_snapshot.write().unwrap();
            panic!("poison the registry snapshot");
        }));
        assert!(registry.controls.is_poisoned());
        assert!(registry.captures.is_poisoned());
        assert!(registry.sync_snapshot.is_poisoned());

        let closed = registry
            .close("poisoned-close-session", &id)
            .unwrap()
            .expect("poisoned locks must not hide the owned job");
        assert!(closed.was_running);
        wait_for_terminating_empty(&registry).await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn write_timeout_cleanup_closes_the_stdin_handle() {
        use std::process::Stdio;

        let mut child = tokio::process::Command::new("sh")
            .arg("-c")
            .arg("sleep 30")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let stdin = child.stdin.take().unwrap();
        let control = KillControl {
            notify: Notify::new(),
            kill_requested: AtomicBool::new(false),
            pgid: StdMutex::new(None),
            stdin: Mutex::new(Some(stdin)),
            stdin_piped: true,
        };

        close_stdin_after_write_timeout(&control).await;
        assert!(control.stdin.lock().await.is_none());
        let _ = child.kill().await;
    }

    #[test]
    fn explicit_session_ids_reject_padding_and_reserved_channels() {
        let padded_reserved = format!(" {INVALID_SESSION_CHANNEL}");
        for rejected in [
            " session",
            "session ",
            "\tsession\n",
            INVALID_SESSION_CHANNEL,
            padded_reserved.as_str(),
            LEGACY_SESSION_ID,
        ] {
            assert!(
                explicit_session_id(rejected).is_none(),
                "accepted {rejected:?}"
            );
        }
        assert_eq!(explicit_session_id("session"), Some("session"));

        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let error = registry
            .spawn_for_session(
                ExecRequest {
                    command: "printf should-not-run".to_owned(),
                    ..ExecRequest::default()
                },
                " session",
            )
            .unwrap_err();
        assert!(
            error.to_string().contains("padded with whitespace"),
            "{error}"
        );
        assert_eq!(registry.list_for_session(" session").len(), 0);
        assert_eq!(registry.list_for_session("session").len(), 0);
    }

    #[test]
    fn command_and_wait_error_log_text_is_redacted() {
        use hermes_core::SecretScope;

        let secret = "L6g-log-secret-77310";
        let mut scope = SecretScope::in_memory();
        scope.set("BG_LOG_SECRET", secret).unwrap();
        let scopes = RedactScopes::new(Some(Arc::new(scope)), None);

        let preview = redacted_command_preview(
            &scopes,
            &format!("curl -H 'Authorization: Bearer {secret}'"),
            256,
        );
        assert!(
            !preview.contains(secret),
            "leaked command secret: {preview}"
        );
        assert!(preview.contains("[REDACTED]"), "{preview}");

        let error = std::io::Error::other(format!("wait failed with {secret}"));
        let logged = redacted_error_text(&scopes, &error);
        assert!(!logged.contains(secret), "leaked error secret: {logged}");
        assert!(logged.contains("[REDACTED]"), "{logged}");
    }

    #[test]
    fn windows_invalid_handle_and_reparse_attributes_are_recognized() {
        assert!(windows_wait_error_confirms_child_gone(
            &std::io::Error::from_raw_os_error(6)
        ));
        assert!(!windows_wait_error_confirms_child_gone(
            &std::io::Error::from_raw_os_error(5)
        ));
        assert!(windows_path_attributes_are_reparse(0x0400));
        assert!(windows_path_attributes_are_reparse(0x0400 | 0x0010));
        assert!(!windows_path_attributes_are_reparse(0x0200));
    }

    #[test]
    fn background_rejects_parent_traversal_cwd_before_spawning() {
        let directory = tempdir().unwrap();
        let nested = directory.path().join("nested");
        std::fs::create_dir(&nested).unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let error = registry
            .spawn_for_session(
                ExecRequest {
                    command: "printf should-not-run".to_owned(),
                    cwd: Some(nested.join("..")),
                    ..ExecRequest::default()
                },
                "cwd-hardening",
            )
            .unwrap_err();
        assert!(
            error.to_string().contains("parent-directory traversal"),
            "{error}"
        );
        assert_eq!(registry.list_for_session("cwd-hardening").len(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn background_rejects_symlinked_cwd_before_spawning() {
        let directory = tempdir().unwrap();
        let outside = tempdir().unwrap();
        let link = directory.path().join("linked-cwd");
        std::os::unix::fs::symlink(outside.path(), &link).unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let error = registry
            .spawn_for_session(
                ExecRequest {
                    command: "printf should-not-run".to_owned(),
                    cwd: Some(link),
                    ..ExecRequest::default()
                },
                "cwd-hardening",
            )
            .unwrap_err();
        assert!(error.to_string().contains("symlink components"), "{error}");
        assert_eq!(registry.list_for_session("cwd-hardening").len(), 0);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn direct_spawn_never_receives_wrapper_only_environment() {
        let directory = tempdir().unwrap();
        let wrapper_env = [("WRAPPER_BUS_ONLY".to_owned(), "must-not-leak".to_owned())];
        let child = super::spawn_wrapped_background_child(
            "if [ -n \"${WRAPPER_BUS_ONLY:-}\" ]; then printf leaked; else printf clean; fi",
            directory.path(),
            None,
            &BTreeMap::new(),
            false,
            None,
            &wrapper_env,
        )
        .unwrap();
        let output = child.wait_with_output().await.unwrap();
        assert!(output.status.success());
        assert_eq!(String::from_utf8_lossy(&output.stdout), "clean");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn live_child_process_group_rejects_a_mismatched_pgid() {
        let mut child = tokio::process::Command::new("sleep")
            .arg("30")
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let pid = child.id().unwrap();
        assert_eq!(live_child_process_group(&child, Some(pid)), Some(pid));
        assert_eq!(
            live_child_process_group(&child, Some(pid.wrapping_add(1))),
            None
        );
        let _ = child.kill().await;
    }

    #[tokio::test]
    async fn log_offset_past_the_end_is_clamped_without_panicking() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let id = registry
            .spawn_for_session(
                ExecRequest {
                    command: "printf 'abc'".to_owned(),
                    ..ExecRequest::default()
                },
                "log-offset-session",
            )
            .unwrap();
        let waited = registry
            .wait("log-offset-session", &id, 5_000)
            .await
            .unwrap();
        assert!(!waited.timed_out);

        let page = registry
            .log("log-offset-session", &id, usize::MAX, 1)
            .unwrap();
        assert_eq!(page.offset, 3);
        assert_eq!(page.output, "");
        assert_eq!(page.next_offset, None);
    }

    #[test]
    fn terminating_charges_preserve_per_session_fair_share() {
        let mut terminating = BTreeMap::new();
        for index in 0..MAX_CONCURRENT_RUNNING_PER_SESSION {
            terminating.insert(
                format!("noisy-{index}"),
                "noisy-terminating-session".to_owned(),
            );
        }
        assert!(
            super::enforce_running_cap(&BTreeMap::new(), &terminating, "quiet-terminating-session")
                .is_ok(),
            "one session's terminating jobs exhausted another session's share"
        );
        let error =
            super::enforce_running_cap(&BTreeMap::new(), &terminating, "noisy-terminating-session")
                .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("session background process limit"),
            "{error}"
        );

        for index in 0..MAX_CONCURRENT_RUNNING_PER_SESSION {
            terminating.insert(
                format!("quiet-{index}"),
                "quiet-terminating-session".to_owned(),
            );
        }
        assert!(
            super::enforce_running_cap(&BTreeMap::new(), &terminating, "fresh-terminating-session")
                .is_ok(),
            "two bounded sessions must not prevent a third from running"
        );
    }

    #[tokio::test]
    async fn background_control_is_scoped_to_the_starting_profile() {
        let directory = tempdir().unwrap();
        let first_home = directory.path().join("first");
        let second_home = directory.path().join("second");
        std::fs::create_dir(&first_home).unwrap();
        std::fs::create_dir(&second_home).unwrap();
        let first_profile = crate::process_owner::profile_record(Some(&first_home));
        let second_profile = crate::process_owner::profile_record(Some(&second_home));
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());

        let id = {
            let _guard = crate::process_owner::pin_conversation_home(&first_profile);
            registry
                .spawn_for_session(
                    ExecRequest {
                        command: "sleep 30".to_owned(),
                        ..ExecRequest::default()
                    },
                    "shared-session",
                )
                .unwrap()
        };

        {
            let _guard = crate::process_owner::pin_conversation_home(&second_profile);
            assert!(
                registry.list_for_session("shared-session").is_empty(),
                "another profile's session key does not reveal the job"
            );
            assert!(
                registry.get_for_session(&id, "shared-session").is_none(),
                "another profile's session key does not resolve the job"
            );
            assert!(
                !registry.kill_for_session(&id, "shared-session").unwrap(),
                "another profile's session key does not signal the job"
            );
            assert!(
                registry.wait("shared-session", &id, 100).await.is_err(),
                "another profile's session key does not observe the job"
            );
        }

        {
            let _guard = crate::process_owner::pin_conversation_home(&first_profile);
            let listed = registry.list_for_session("shared-session");
            assert_eq!(listed.len(), 1);
            assert_eq!(listed[0].id, id);
            assert_eq!(listed[0].owner_home, first_profile);
            assert!(
                registry.kill_for_session(&id, "shared-session").unwrap(),
                "the profile that started the job still controls it"
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_renamed_profile_keeps_its_jobs_when_its_old_name_is_reused() {
        let directory = tempdir().unwrap();
        let profiles = directory.path().join("profiles");
        let alpha = profiles.join("alpha");
        std::fs::create_dir_all(&alpha).unwrap();
        let alpha_profile = crate::process_owner::profile_record(Some(&alpha));
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());

        let id = {
            let _guard = crate::process_owner::pin_conversation_home(&alpha_profile);
            registry
                .spawn_for_session(
                    ExecRequest {
                        command: "sleep 30".to_owned(),
                        ..ExecRequest::default()
                    },
                    "shared-session",
                )
                .unwrap()
        };

        let beta = profiles.join("beta");
        std::fs::rename(&alpha, &beta).unwrap();
        std::fs::create_dir(&alpha).unwrap();
        let beta_profile = crate::process_owner::profile_record(Some(&beta));
        let reused_profile = crate::process_owner::profile_record(Some(&alpha));

        {
            let _guard = crate::process_owner::pin_conversation_home(&beta_profile);
            assert_eq!(
                registry.list_for_session("shared-session").len(),
                1,
                "the renamed profile still owns the job"
            );
            assert!(
                registry.kill_for_session(&id, "shared-session").unwrap(),
                "the renamed profile still controls the job"
            );
        }

        let second = {
            let _guard = crate::process_owner::pin_conversation_home(&beta_profile);
            registry
                .spawn_for_session(
                    ExecRequest {
                        command: "sleep 30".to_owned(),
                        ..ExecRequest::default()
                    },
                    "shared-session",
                )
                .unwrap()
        };
        {
            let _guard = crate::process_owner::pin_conversation_home(&reused_profile);
            assert!(
                registry
                    .list_for_session("shared-session")
                    .iter()
                    .all(|info| info.id != second),
                "a new profile under the old name does not inherit the job"
            );
            assert!(
                registry
                    .get_for_session(&second, "shared-session")
                    .is_none(),
                "a new profile under the old name does not resolve the job"
            );
        }
        {
            let _guard = crate::process_owner::pin_conversation_home(&beta_profile);
            assert!(
                registry
                    .list_for_session("shared-session")
                    .iter()
                    .any(|info| info.id == second),
                "the beta profile keeps the job it just started"
            );
            assert!(
                registry
                    .kill_for_session(&second, "shared-session")
                    .unwrap()
            );
        }
    }

    #[tokio::test]
    async fn completion_events_are_scoped_to_the_owning_profile() {
        let directory = tempdir().unwrap();
        let first_home = directory.path().join("first");
        let second_home = directory.path().join("second");
        std::fs::create_dir(&first_home).unwrap();
        std::fs::create_dir(&second_home).unwrap();
        let first_profile = crate::process_owner::profile_record(Some(&first_home));
        let second_profile = crate::process_owner::profile_record(Some(&second_home));
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());

        let (id, mut owner_events) = {
            let _guard = crate::process_owner::pin_conversation_home(&first_profile);
            let id = registry
                .spawn_for_session(
                    ExecRequest {
                        command: "sleep 30".to_owned(),
                        ..ExecRequest::default()
                    },
                    "shared-session",
                )
                .unwrap();
            let events = registry.subscribe_for_session("shared-session");
            (id, events)
        };
        let mut other_events = {
            let _guard = crate::process_owner::pin_conversation_home(&second_profile);
            registry.subscribe_for_session("shared-session")
        };

        {
            let _guard = crate::process_owner::pin_conversation_home(&first_profile);
            assert!(registry.kill_for_session(&id, "shared-session").unwrap());
        }
        let event = tokio::time::timeout(Duration::from_secs(5), owner_events.recv())
            .await
            .expect("the owner profile receives its completion event")
            .expect("the owner profile channel stays open");
        assert_eq!(event.id, id);
        assert_eq!(event.state, ProcessState::Killed);
        assert!(
            matches!(
                other_events.try_recv(),
                Err(tokio::sync::broadcast::error::TryRecvError::Empty)
            ),
            "another profile on the same session key never observes the event"
        );
    }
}
