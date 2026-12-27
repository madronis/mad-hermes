//! Argv-prefix sandbox shells with owned foreground, service, and secret lifecycles.
//!
//! `exec_prefix` words are never joined or reinterpreted. Commands and service
//! controls run through `bash -c` at the end of that prefix. Every execution
//! stores its own non-interactive teardown prefix and client environment before
//! launching, so close never asks a stalled or departed plugin how to kill work.
//! Close refuses launches, ends commands, stops services found or stalled in
//! progress, waits bounded controls, removes only this shell's snapshots, and
//! closes the backend last. Drop performs the same bounded synchronous cleanup.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use hermes_core::{HermesError, HermesResult, SecretScope};
use tokio::sync::Notify;

use crate::local::{RedactScopes, RunOptions, run_argv_with_options};
use crate::types::{ExecOutput, ExecRequest};

/// Maximum wait for command starts and all stop commands already in progress.
pub const SANDBOX_LAUNCH_WAIT: Duration = Duration::from_secs(5);

/// Maximum wait for every remote-kill round trip during one close.
pub const SANDBOX_KILL_WAIT: Duration = Duration::from_secs(5);

const CONTROL_POLL: Duration = Duration::from_millis(10);
const CWD_MARKER: &str = "__HERMES_PLUGIN_CWD_";

/// Process filesystem the launch scripts read process state from. It exists
/// on Linux and on the Bash environments of other systems that provide one;
/// everywhere else the scripts fall back to `ps`.
const PROCFS_ROOT: &str = "/proc";

/// Random value binding one launch's PID record and working-directory report
/// to that launch alone.
///
/// Every value comes from the operating system's cryptographic generator, so
/// nothing a command prints can anticipate it. The launch script carries the
/// token in its own text, which puts it in the launching shell's command
/// line; the stop script accepts a PID only when that command line still
/// holds the token, so a tampered record cannot redirect a stop at any
/// process this shell did not start. The working-directory report repeats the
/// token on both sides of its payload and is accepted only once per command,
/// so a command cannot forge or duplicate it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct LaunchToken(String);

impl LaunchToken {
    fn new() -> Self {
        Self(uuid::Uuid::new_v4().simple().to_string())
    }

    fn as_str(&self) -> &str {
        &self.0
    }

    /// `prefix` and `suffix` enclosing a working-directory report payload.
    fn cwd_delimiters(&self) -> (String, String) {
        let delimiter = format!("{CWD_MARKER}{}", self.0);
        (delimiter.clone(), delimiter)
    }
}

/// A backend reached through a local argv prefix.
pub trait ShellBackend: Send + Sync {
    /// Local words that execute their remainder in this sandbox.
    ///
    /// `None` means the sandbox is not running. `interactive` selects the form
    /// that keeps standard input open. Returning an empty prefix is malformed.
    fn exec_prefix(
        &self,
        user: Option<&str>,
        interactive: bool,
    ) -> HermesResult<Option<Vec<String>>>;

    /// Whether a session directory is currently visible.
    fn accept_cwd(&self, _cwd: &Path) -> bool {
        true
    }

    /// Whether commands may outlive their launch call.
    fn supports_background(&self) -> bool {
        true
    }

    /// Explanation returned instead of a background launch on a one-shot backend.
    fn background_refusal(&self) -> String {
        "this sandbox ends with each command, so it cannot run background processes".to_owned()
    }

    /// Whether this backend permits the passwordless-sudo capability probe.
    fn passwordless_sudo_probe(&self) -> bool {
        false
    }

    /// Close backend resources. Every shell calls this exactly once, last.
    fn close(&self);
}

/// Opening settings for one prefixed shell.
#[derive(Debug, Clone)]
pub struct ShellOpenOptions {
    /// Initial session directory.
    pub cwd: PathBuf,
    /// Writable sandbox scratch directory used by PID records and snapshots.
    pub scratch: PathBuf,
    /// Default command deadline.
    pub timeout_secs: u64,
    /// Default combined output bound.
    pub max_output_bytes: usize,
    /// Whether exports, functions, and aliases persist across commands.
    pub persistent: bool,
    /// Names and numbered families that must stay out of snapshots.
    pub declared_secrets: BTreeSet<String>,
}

impl ShellOpenOptions {
    /// Build persistent-shell options with ordinary terminal bounds.
    pub fn new(cwd: impl Into<PathBuf>, scratch: impl Into<PathBuf>) -> Self {
        Self {
            cwd: cwd.into(),
            scratch: scratch.into(),
            timeout_secs: crate::local::DEFAULT_TIMEOUT_SECS,
            max_output_bytes: crate::local::DEFAULT_MAX_OUTPUT_BYTES,
            persistent: true,
            declared_secrets: BTreeSet::new(),
        }
    }
}

/// Connection failure suitable for a degraded command result and a later reopen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnvironmentConnectionError {
    /// Safe connection reason, never a command or credential.
    pub reason: String,
    /// Optional operator-facing recovery hint.
    pub retry_hint: String,
}

impl fmt::Display for EnvironmentConnectionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.reason)
    }
}

impl std::error::Error for EnvironmentConnectionError {}

fn closed_error() -> HermesError {
    HermesError::Tool("the terminal sandbox is closed".to_owned())
}

fn stopped_error() -> HermesError {
    HermesError::Tool("the terminal sandbox is not running".to_owned())
}

#[derive(Clone)]
struct Teardown {
    prefix: Vec<String>,
    client_env: Vec<(String, String)>,
}

impl fmt::Debug for Teardown {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Teardown")
            .field("prefix_words", &self.prefix.len())
            .field("client_environment_entries", &self.client_env.len())
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone)]
struct ProcessRecord {
    readiness: String,
    teardown: Teardown,
    service: bool,
    stopping: bool,
    launch_token: LaunchToken,
}

#[derive(Debug, Default)]
struct Processes {
    closing: bool,
    starting: usize,
    records: BTreeMap<String, ProcessRecord>,
}

#[derive(Debug)]
struct Supervisor {
    processes: Mutex<Processes>,
    starting_finished: Notify,
}

impl Supervisor {
    fn new() -> Self {
        Self {
            processes: Mutex::new(Processes {
                closing: false,
                starting: 0,
                records: BTreeMap::new(),
            }),
            starting_finished: Notify::new(),
        }
    }

    fn lock(&self) -> HermesResult<MutexGuard<'_, Processes>> {
        self.processes
            .lock()
            .map_err(|_| HermesError::Protocol("sandbox process state is poisoned".to_owned()))
    }

    fn begin(self: &Arc<Self>) -> HermesResult<LaunchPermit> {
        let mut state = self.lock()?;
        if state.closing {
            return Err(closed_error());
        }
        state.starting = state.starting.saturating_add(1);
        Ok(LaunchPermit {
            supervisor: Arc::clone(self),
            record_id: None,
            finished: false,
        })
    }

    fn attach(&self, readiness: String, record: ProcessRecord) -> HermesResult<()> {
        self.lock()?.records.insert(readiness, record);
        Ok(())
    }

    fn refuse_if_closing(&self) -> HermesResult<()> {
        if self.lock()?.closing {
            Err(closed_error())
        } else {
            Ok(())
        }
    }

    fn is_closing(&self) -> bool {
        self.lock().map_or(true, |state| state.closing)
    }

    fn start_close(&self) -> HermesResult<Vec<ProcessRecord>> {
        let mut state = self.lock()?;
        state.closing = true;
        Ok(state.records.values().cloned().collect())
    }

    fn snapshot(&self) -> Vec<ProcessRecord> {
        self.lock()
            .map_or_default(|state| state.records.values().cloned().collect())
    }

    fn mark_stopping(&self, readiness: &str) {
        if let Ok(mut state) = self.lock()
            && let Some(record) = state.records.get_mut(readiness)
        {
            record.stopping = true;
        }
    }

    fn release(&self, readiness: &str) {
        if let Ok(mut state) = self.lock() {
            state.records.remove(readiness);
        }
    }

    fn release_stale(&self) {
        if let Ok(mut state) = self.lock() {
            state.records.retain(|_, record| !record.stopping);
        }
    }
}

struct LaunchPermit {
    supervisor: Arc<Supervisor>,
    record_id: Option<String>,
    finished: bool,
}

impl LaunchPermit {
    fn attach(&mut self, readiness: &str, record: ProcessRecord) -> HermesResult<()> {
        self.supervisor.attach(readiness.to_owned(), record)?;
        self.record_id = Some(readiness.to_owned());
        Ok(())
    }

    fn complete(&mut self) {
        if let Some(id) = self.record_id.take() {
            self.supervisor.release(&id);
        }
        self.finish();
    }

    fn finish(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        let late_kill = self
            .record_id
            .clone()
            .filter(|_| self.supervisor.is_closing());
        let late_kill = late_kill.and_then(|id| {
            self.supervisor
                .snapshot()
                .into_iter()
                .find(|record| record.readiness == id)
        });
        if let Some(record) = late_kill {
            let _ = kill_record_sync(&record, Instant::now() + SANDBOX_KILL_WAIT);
            self.supervisor.release(&record.readiness);
        }
        if let Ok(mut state) = self.supervisor.lock() {
            state.starting = state.starting.saturating_sub(1);
        }
        self.supervisor.starting_finished.notify_waiters();
    }
}

impl Drop for LaunchPermit {
    fn drop(&mut self) {
        self.finish();
    }
}

/// A validated relative workdir resolution before it reaches a wrapper.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkingDirectory {
    /// Absolute directory used by the command.
    pub used: PathBuf,
    /// `(requested, used)` when the session directory moved.
    pub fallback: Option<(PathBuf, PathBuf)>,
}

/// Bash inside an argv-prefix sandbox.
pub struct PrefixedShell {
    backend: Arc<dyn ShellBackend>,
    options: ShellOpenOptions,
    initial_cwd: PathBuf,
    current_cwd: Mutex<PathBuf>,
    snapshot: PathBuf,
    supervisor: Arc<Supervisor>,
    closed: AtomicBool,
    snapshot_ready: AtomicBool,
    last_teardown: Mutex<Option<Teardown>>,
    secrets: Option<Arc<SecretScope>>,
}

impl fmt::Debug for PrefixedShell {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PrefixedShell")
            .field("initial_cwd", &self.initial_cwd)
            .field("snapshot", &self.snapshot)
            .field("closed", &self.closed.load(Ordering::Acquire))
            .finish_non_exhaustive()
    }
}

impl PrefixedShell {
    /// Open a shell, failing closed and closing the backend if no valid prefix exists.
    pub fn open(
        backend: Arc<dyn ShellBackend>,
        options: ShellOpenOptions,
    ) -> Result<Self, EnvironmentConnectionError> {
        if options.scratch.as_os_str().is_empty()
            || !options.scratch.is_absolute()
            || !options.scratch.is_dir()
            || options.cwd.as_os_str().is_empty()
            || !options.cwd.is_absolute()
        {
            backend.close();
            return Err(EnvironmentConnectionError {
                reason: "sandbox directories must be absolute and the scratch directory must exist"
                    .to_owned(),
                retry_hint: "create a writable scratch directory in the sandbox".to_owned(),
            });
        }
        match backend.exec_prefix(None, false) {
            Ok(Some(prefix)) if valid_prefix(&prefix) => {}
            Ok(_) => {
                backend.close();
                return Err(EnvironmentConnectionError {
                    reason: "the terminal sandbox is not running".to_owned(),
                    retry_hint: "start the sandbox and retry".to_owned(),
                });
            }
            Err(_) => {
                backend.close();
                return Err(EnvironmentConnectionError {
                    reason: "the terminal sandbox prefix could not be read".to_owned(),
                    retry_hint: "restore the plugin host and retry".to_owned(),
                });
            }
        }
        let snapshot = options
            .scratch
            .join(format!("hermes-snap-{}.sh", uuid::Uuid::new_v4().simple()));
        Ok(Self {
            initial_cwd: options.cwd.clone(),
            current_cwd: Mutex::new(options.cwd.clone()),
            snapshot,
            supervisor: Arc::new(Supervisor::new()),
            backend,
            options,
            closed: AtomicBool::new(false),
            snapshot_ready: AtomicBool::new(false),
            last_teardown: Mutex::new(None),
            secrets: None,
        })
    }

    /// Attach a secret scope used solely to redact local diagnostics.
    #[must_use]
    pub fn with_secrets(mut self, secrets: Arc<SecretScope>) -> Self {
        self.secrets = Some(secrets);
        self
    }

    /// Initial directory before a command changed it.
    pub fn initial_cwd(&self) -> &Path {
        &self.initial_cwd
    }

    /// Whether the backend permits the passwordless-sudo probe.
    pub fn passwordless_sudo_probe_supported(&self) -> bool {
        self.backend.passwordless_sudo_probe()
    }

    /// Current session directory, or the initial one if its lock failed.
    pub fn current_cwd(&self) -> PathBuf {
        self.current_cwd
            .lock()
            .map_or_else(|_| self.initial_cwd.clone(), |cwd| cwd.clone())
    }

    fn validate_prefix(prefix: Option<Vec<String>>) -> HermesResult<Vec<String>> {
        let Some(prefix) = prefix else {
            return Err(stopped_error());
        };
        if !valid_prefix(&prefix) {
            return Err(HermesError::Validation(
                "exec_prefix must return a nonempty tuple of nonempty argv words, or None"
                    .to_owned(),
            ));
        }
        Ok(prefix)
    }

    fn teardown(&self, interactive: bool) -> HermesResult<Teardown> {
        let prefix = Self::validate_prefix(self.backend.exec_prefix(None, interactive)?)?;
        let empty = BTreeMap::new();
        let client_env = crate::bounded::try_build_clean_env(&empty)?;
        Ok(Teardown { prefix, client_env })
    }

    fn all_teardown(&self, interactive: bool) -> HermesResult<(Teardown, Teardown)> {
        let kill = self.teardown(false)?;
        let launch = if interactive {
            self.teardown(true)?
        } else {
            kill.clone()
        };
        if let Ok(mut latest) = self.last_teardown.lock() {
            *latest = Some(kill.clone());
        }
        Ok((kill, launch))
    }

    /// Resolve a session or explicit directory without landing in another project.
    pub fn working_directory(&self, requested: Option<&Path>) -> HermesResult<WorkingDirectory> {
        if let Some(requested) = requested
            && !requested.as_os_str().is_empty()
            && requested.is_absolute()
        {
            if !requested.is_dir() {
                return Err(HermesError::NotFound(
                    "the requested workdir does not exist or is not accessible".to_owned(),
                ));
            }
            return Ok(WorkingDirectory {
                used: requested.to_path_buf(),
                fallback: None,
            });
        }
        let current = self.current_cwd();
        let resolved = match requested {
            Some(relative) if !relative.as_os_str().is_empty() => current.join(relative),
            _ => current,
        };
        let used = if self.backend.accept_cwd(&resolved) {
            resolved.clone()
        } else if self.initial_cwd.is_dir() {
            self.initial_cwd.clone()
        } else {
            self.options.scratch.clone()
        };
        let fallback = (used != resolved).then(|| (resolved, used.clone()));
        Ok(WorkingDirectory { used, fallback })
    }

    /// Execute one foreground command and update its persistent shell state.
    pub async fn execute(&self, req: &ExecRequest) -> HermesResult<ExecOutput> {
        let mut launch = self.supervisor.begin()?;
        let (kill, execute) = self.all_teardown(self.backend.supports_background())?;
        let cwd = self.working_directory(req.cwd.as_deref())?;
        let readiness = self
            .options
            .scratch
            .join(format!(
                ".hermes-exec-{}.pid",
                uuid::Uuid::new_v4().simple()
            ))
            .to_string_lossy()
            .into_owned();
        let (command, launch_token) = self.wrap_command(req, &cwd, &readiness)?;
        let mut argv = execute.prefix.clone();
        argv.push("bash".to_owned());
        if !self.snapshot_ready.load(Ordering::Acquire) {
            argv.push("-l".to_owned());
        }
        argv.extend(["-c".to_owned(), command]);
        launch.attach(
            &readiness,
            ProcessRecord {
                readiness: readiness.clone(),
                teardown: kill.clone(),
                service: false,
                stopping: false,
                launch_token: launch_token.clone(),
            },
        )?;
        self.supervisor.refuse_if_closing()?;
        let timeout_secs = req
            .timeout_secs
            .unwrap_or(self.options.timeout_secs)
            .clamp(1, crate::local::MAX_TIMEOUT_SECS);
        let max_output_bytes = req
            .max_output_bytes
            .unwrap_or(self.options.max_output_bytes)
            .min(self.options.max_output_bytes);
        let secrets =
            RedactScopes::new(req.secrets.clone(), self.secrets.clone()).with_env_values(&req.env);
        let empty = BTreeMap::new();
        let output = run_argv_with_options(
            &argv,
            RunOptions {
                cwd: None,
                cwd_fd: None,
                env: &empty,
                timeout_secs,
                max_output_bytes,
                backend_label: "plugin-shell",
                secrets: &secrets,
                memory_scope: None,
            },
        )
        .await;
        launch.complete();
        let mut output = output?;
        self.snapshot_ready.store(true, Ordering::Release);
        if !output.timed_out && output.exit_code != 130 {
            self.update_cwd(&mut output.stdout, &launch_token);
        } else {
            strip_cwd_marker(&mut output.stdout, &launch_token);
        }
        if let Some((requested, used)) = cwd.fallback {
            if let Ok(mut current) = self.current_cwd.lock() {
                *current = used;
            }
            let warning = format!(
                "[cwd fallback: {} -> {}]\n",
                requested.display(),
                self.current_cwd().display()
            );
            output.stderr.insert_str(0, &warning);
        }
        Ok(output)
    }

    /// Start a long-lived service tracked for close without waiting for its result.
    pub async fn start_process(&self, req: &ExecRequest) -> HermesResult<String> {
        if !self.backend.supports_background() {
            return Err(HermesError::Tool(self.backend.background_refusal()));
        }
        let mut launch = self.supervisor.begin()?;
        let (kill, execute) = self.all_teardown(true)?;
        let cwd = self.working_directory(req.cwd.as_deref())?;
        let readiness = self
            .options
            .scratch
            .join(format!(".hermes-svc-{}.pid", uuid::Uuid::new_v4().simple()))
            .to_string_lossy()
            .into_owned();
        let (body, launch_token) = self.wrap_command(req, &cwd, &readiness)?;
        let mut argv = execute.prefix.clone();
        argv.extend(["bash".to_owned(), "-c".to_owned(), body]);
        launch.attach(
            &readiness,
            ProcessRecord {
                readiness: readiness.clone(),
                teardown: kill,
                service: true,
                stopping: false,
                launch_token,
            },
        )?;
        self.supervisor.refuse_if_closing()?;
        let supervisor = Arc::clone(&self.supervisor);
        let running_id = readiness.clone();
        let timeout_secs = req
            .timeout_secs
            .unwrap_or(self.options.timeout_secs)
            .clamp(1, crate::local::MAX_TIMEOUT_SECS);
        let max_output_bytes = req
            .max_output_bytes
            .unwrap_or(self.options.max_output_bytes)
            .min(self.options.max_output_bytes);
        let secrets =
            RedactScopes::new(req.secrets.clone(), self.secrets.clone()).with_env_values(&req.env);
        let empty = BTreeMap::new();
        tokio::spawn(async move {
            let _ = run_argv_with_options(
                &argv,
                RunOptions {
                    cwd: None,
                    cwd_fd: None,
                    env: &empty,
                    timeout_secs,
                    max_output_bytes,
                    backend_label: "plugin-shell-service",
                    secrets: &secrets,
                    memory_scope: None,
                },
            )
            .await;
            if supervisor.is_closing() {
                for record in supervisor.snapshot() {
                    if record.readiness == running_id {
                        let _ = kill_record(&record, SANDBOX_KILL_WAIT).await;
                    }
                }
            }
            supervisor.release(&running_id);
        });
        launch.finish();
        tokio::task::yield_now().await;
        Ok(readiness)
    }

    /// Stop a named service, returning whether it was tracked and still stopping.
    pub async fn stop_process(&self, readiness: &str) -> HermesResult<bool> {
        let Some(record) = self
            .supervisor
            .snapshot()
            .into_iter()
            .find(|record| record.readiness == readiness)
        else {
            return Ok(false);
        };
        self.supervisor.mark_stopping(readiness);
        let stopped = kill_record(&record, SANDBOX_KILL_WAIT).await?;
        self.supervisor.release(readiness);
        Ok(stopped)
    }

    /// End every process and secret before closing the backend.
    pub async fn close(&self) -> HermesResult<()> {
        if self.closed.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        let supervisor = Arc::clone(&self.supervisor);
        let backend = Arc::clone(&self.backend);
        let snapshot = self.snapshot.clone();
        let teardown = self.snapshot_teardown();
        tokio::task::spawn_blocking(move || {
            close_inner(&backend, &supervisor, &snapshot, &teardown);
        })
        .await
        .map_err(|_| HermesError::Tool("sandbox cleanup task failed".to_owned()))
    }

    fn snapshot_teardown(&self) -> Teardown {
        self.last_teardown
            .lock()
            .ok()
            .and_then(|latest| latest.clone())
            .or_else(|| {
                self.supervisor
                    .snapshot()
                    .first()
                    .map(|record| record.teardown.clone())
            })
            .unwrap_or_else(|| Teardown {
                prefix: Vec::new(),
                client_env: Vec::new(),
            })
    }

    /// Wrap a command in the bookkeeping script, returning the script and the
    /// token binding its PID record and working-directory report to it.
    fn wrap_command(
        &self,
        req: &ExecRequest,
        cwd: &WorkingDirectory,
        pidfile: &str,
    ) -> HermesResult<(String, LaunchToken)> {
        if cwd.used.to_string_lossy().contains(['\n', '\r', '\0']) {
            return Err(HermesError::Validation(
                "working directory must not contain control characters".to_owned(),
            ));
        }
        let escaped = req.command.replace('\'', "'\\''");
        let quoted_cwd = shell_quote(&shell_path(&cwd.used));
        let snapshot_path = shell_path(&self.snapshot);
        let snap = shell_quote(&snapshot_path);
        let tmp = shell_quote(&format!("{snapshot_path}.tmp.XXXXXX"));
        let launch_token = LaunchToken::new();
        let (report_prefix, report_suffix) = launch_token.cwd_delimiters();
        let mut parts = Vec::new();
        if self.snapshot_ready.load(Ordering::Acquire) {
            parts.push(format!(
                "__hermes_keep=\"{}\"",
                declared_exports_scan(
                    &self.options.declared_secrets,
                    "builtin declare -p $__hermes_v"
                )
            ));
            parts.push(format!(
                "builtin eval \"{}\"",
                declared_exports_scan(&self.options.declared_secrets, DECLARED_UNSET)
            ));
            parts.push(format!("builtin source {snap} >/dev/null 2>&1 || true"));
            parts.push("builtin eval \"$__hermes_keep\"; builtin unset __hermes_keep".to_owned());
        }
        parts.push(
            "export AI_AGENT=\"${AI_AGENT:-hermes-agent}\" HERMES_AGENT=\"${HERMES_AGENT:-true}\""
                .to_owned(),
        );
        parts.push("export GIT_PAGER=\"${GIT_PAGER:-cat}\" PAGER=\"${PAGER:-cat}\"".to_owned());
        parts.push(format!("builtin cd -- {quoted_cwd} || exit 126"));
        parts.push(format!("builtin eval '{escaped}'"));
        parts.push("__hermes_ec=$?".to_owned());
        parts.push("builtin umask 077".to_owned());
        if self.options.persistent {
            parts.push(format!(
                "__hermes_snap_tmp=$(mktemp {tmp}) && {{ {{ {}; }} > \"$__hermes_snap_tmp\" && mv -f \"$__hermes_snap_tmp\" {snap}; }} 2>/dev/null || rm -f \"$__hermes_snap_tmp\" 2>/dev/null || true",
                snapshot_dump(&self.options.declared_secrets)
            ));
        }
        // The report runs after the command inside the same subshell, so it
        // names the directory the command left behind. Both commands are
        // forced to the shell's own builtins: functions and disabled builtins
        // a command left behind cannot answer in their place.
        parts.push(format!(
            "builtin printf '\\n%s%s%s\\n' '{report_prefix}' \"$(builtin pwd -P)\" '{report_suffix}'"
        ));
        parts.push("exit $__hermes_ec".to_owned());
        let script = record_exec_group(&parts.join("\n"), pidfile, &launch_token);
        Ok((script, launch_token))
    }

    fn update_cwd(&self, stdout: &mut String, launch_token: &LaunchToken) {
        if let Some(cwd) = take_cwd_marker(stdout, launch_token)
            && let Ok(mut current) = self.current_cwd.lock()
        {
            *current = cwd;
        }
    }
}

impl Drop for PrefixedShell {
    fn drop(&mut self) {
        if self.closed.swap(true, Ordering::AcqRel) {
            return;
        }
        let teardown = self.snapshot_teardown();
        close_inner(&self.backend, &self.supervisor, &self.snapshot, &teardown);
    }
}

fn valid_prefix(prefix: &[String]) -> bool {
    !prefix.is_empty() && prefix.iter().all(|word| !word.is_empty())
}

fn close_inner(
    backend: &Arc<dyn ShellBackend>,
    supervisor: &Arc<Supervisor>,
    snapshot: &Path,
    snapshot_teardown: &Teardown,
) {
    let launch_stop = Instant::now();
    let mut commands = supervisor.start_close().unwrap_or_default();
    commands.sort_by_key(|record| (record.service, record.readiness.clone()));
    let deadline = Instant::now() + SANDBOX_KILL_WAIT;
    for record in commands {
        let _ = kill_record_sync(&record, deadline);
    }
    let wait_until = launch_stop + SANDBOX_LAUNCH_WAIT;
    while supervisor.lock().is_ok_and(|state| state.starting > 0) && Instant::now() < wait_until {
        std::thread::sleep(CONTROL_POLL);
    }
    let mut records = supervisor.snapshot();
    records.sort_by_key(|record| (record.service, record.readiness.clone()));
    for record in records {
        let _ = kill_record_sync(&record, deadline);
    }
    supervisor.release_stale();
    if valid_prefix(&snapshot_teardown.prefix) {
        let snapshot = shell_path(snapshot);
        let snap = shell_quote(&snapshot);
        let stem = snapshot.strip_suffix(".sh").unwrap_or(snapshot.as_str());
        let temporary = format!("{}*", shell_quote(&format!("{snapshot}.tmp.")));
        let children = format!("{}*.sh*", shell_quote(&format!("{stem}-")));
        let script = format!("rm -f -- {snap} {temporary} {children}");
        let _ = run_control_sync(
            snapshot_teardown,
            &script,
            Instant::now() + SANDBOX_KILL_WAIT,
        );
    }
    backend.close();
}

async fn kill_record(record: &ProcessRecord, timeout: Duration) -> HermesResult<bool> {
    let record = record.clone();
    tokio::task::spawn_blocking(move || {
        kill_record_sync(&record, Instant::now() + timeout).map(|()| true)
    })
    .await
    .map_err(|_| HermesError::Tool("sandbox kill task failed".to_owned()))?
}

fn kill_record_sync(record: &ProcessRecord, deadline: Instant) -> HermesResult<()> {
    let script = launch_stop_script(&record.readiness, &record.launch_token);
    run_control_sync(&record.teardown, &script, deadline)
}

/// Stop the launch that wrote `pidfile`, and nothing else.
///
/// The record lives in a directory sandbox commands can write to, so every
/// field in it is treated as hostile. The script only ever signals a process
/// that is still provably the launch this shell started:
///
/// - the PID is digits only, has no leading zero, and is greater than `1`,
///   so neither `-1` (every process the caller may signal), `0` (the
///   caller's own process group), nor a negative or malformed value can be
///   derived from the record;
/// - the process command line still carries the launch token, which only a
///   shell started with this launch's script has; a record pointed at any
///   other live process fails here;
/// - when the record carries the process start time, the process must still
///   report that same value, so a PID the kernel handed to a new process is
///   never mistaken for the launch;
/// - the whole process group is signalled only when the group is greater
///   than `1` and is not the stop script's own; otherwise only the launch's
///   process itself is signalled.
///
/// Process state is first read from `procfs` through the shell's own
/// builtins, so on a platform with a process filesystem the script depends
/// on no external tool. Where `procfs` is missing, which is the case on
/// macOS and the BSDs, the same checks are answered by `ps`: the command
/// line, and the process group of the launch and of the stop script itself.
/// `ps` is then taken from an administrator's binary directory, and only
/// when neither holds it from the search path the launch shell itself was
/// started with. A platform that offers neither source fails closed and
/// signals nothing. The identity is checked again before the escalation to
/// `SIGKILL`.
fn launch_stop_script(pidfile: &str, launch_token: &LaunchToken) -> String {
    launch_stop_script_with_procfs(pidfile, launch_token, Path::new(PROCFS_ROOT))
}

/// [`launch_stop_script`] reading process state from `procfs`.
fn launch_stop_script_with_procfs(
    pidfile: &str,
    launch_token: &LaunchToken,
    procfs: &Path,
) -> String {
    let pidfile = shell_quote(&shell_path(Path::new(pidfile)));
    let procfs = procfs.to_string_lossy();
    render_script(
        LAUNCH_STOP_SCRIPT,
        &[
            ("__HERMES_FIELD__", PROC_STAT_FIELD),
            ("__HERMES_TOKEN__", launch_token.as_str()),
            ("__HERMES_PIDFILE__", pidfile.as_str()),
            ("__HERMES_PROC__", procfs.as_ref()),
        ],
    )
}

/// Read one field of the `/proc/<pid>/stat` record of process `$1`.
///
/// `$2` is the field's number in the record itself, so `5` selects the
/// process group and `22` the start time. The field is empty without a
/// process filesystem.
const PROC_STAT_FIELD: &str = r#"__hermes_field() {
local s f=$2 i
s=$(< "__HERMES_PROC__/$1/stat") || s=
s=${s##*)}; set -- $s
i=$((f - 2))
builtin printf '%s' "${!i:-}"
}"#;

/// Body of the launch stop script; see [`launch_stop_script`].
///
/// Field numbers are those of `/proc/<pid>/stat` after the command name:
/// `5` is the process group, `22` the start time.
///
/// The launch token opens the script, so it sits at the start of the stop
/// script's own command line as it does for a launch.
const LAUNCH_STOP_SCRIPT: &str = r#"# hermes-launch __HERMES_TOKEN__
f='__HERMES_PIDFILE__'
__HERMES_FIELD__
__hermes_ps=
for d in /bin /usr/bin; do
if [ -x "$d/ps" ]; then __hermes_ps="$d/ps"; break; fi
done
[ -n "$__hermes_ps" ] || __hermes_ps=$(command -v ps 2>/dev/null)
__hermes_pgid() {
local g
g=$(__hermes_field "$1" 5)
if [ -z "$g" ] && [ -n "$__hermes_ps" ]; then
g=$("$__hermes_ps" -o pgid= -p "$1" 2>/dev/null)
g=${g// /}
fi
builtin printf '%s' "$g"
}
__hermes_valid() {
p=; t=
{ IFS=' ' read -r p t < "$f"; } 2>/dev/null
case "$p" in ''|*[!0-9]*|0*) p=;; esac
[ "$p" -gt 1 ] 2>/dev/null || p=
[ -n "$p" ] || return 1
case "$t" in *[!0-9]*) t=;; esac
c=
if [ -r "__HERMES_PROC__/$p/cmdline" ]; then
while IFS= read -r -d '' a; do
case "$a" in *__HERMES_TOKEN__*) c=1; break;; esac
done < "__HERMES_PROC__/$p/cmdline"
elif [ -n "$__hermes_ps" ]; then
case "$("$__hermes_ps" -o command= -p "$p" 2>/dev/null)" in *__HERMES_TOKEN__*) c=1;; esac
fi
[ -n "$c" ] || return 1
if [ -n "$t" ]; then
[ "$(__hermes_field "$p" 22)" = "$t" ] || return 1
fi
}
: 2>/dev/null > "$f.stop"
if __hermes_valid; then
g=$(__hermes_pgid "$p")
case "$g" in ''|*[!0-9]*|0*) g=;; esac
[ "$g" -gt 1 ] 2>/dev/null || g=
[ "$g" = "$(__hermes_pgid "$$")" ] && g=
if [ -n "$g" ]; then t="-$g"; else t=$p; fi
kill -TERM -- "$t" 2>/dev/null
n=0
while [ "$n" -lt 10 ] && kill -0 -- "$t" 2>/dev/null; do sleep 0.1; n=$((n + 1)); done
if kill -0 -- "$t" 2>/dev/null && __hermes_valid; then
if [ -n "$g" ]; then t="-$g"; else t=$p; fi
kill -KILL -- "$t" 2>/dev/null
fi
fi
rm -f "$f" "$f.stop"
exit 0"#;

/// Fill a script template's placeholders with `values`.
fn render_script(template: &str, values: &[(&str, &str)]) -> String {
    values
        .iter()
        .fold(template.to_owned(), |script, (name, value)| {
            script.replace(name, value)
        })
}

/// Run a control script through a teardown prefix with a hard deadline.
fn run_control_sync(teardown: &Teardown, script: &str, deadline: Instant) -> HermesResult<()> {
    if !valid_prefix(&teardown.prefix) {
        return Err(stopped_error());
    }
    let mut command = Command::new(&teardown.prefix[0]);
    command
        .args(teardown.prefix.get(1..).unwrap_or_default())
        .args(["bash", "-c", script])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .env_clear()
        .envs(teardown.client_env.iter().cloned());
    // The stop script signals process groups. Its own group must be a fresh
    // one, so a hostile group number can never name the group of this server.
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    let mut child = command
        .spawn()
        .map_err(|_| HermesError::Tool("the sandbox control command could not start".to_owned()))?;
    loop {
        if child
            .try_wait()
            .map_err(|_| {
                HermesError::Tool("the sandbox control command could not be reaped".to_owned())
            })?
            .is_some()
        {
            return Ok(());
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err(HermesError::Timeout(
                "the sandbox control command exceeded its deadline".to_owned(),
            ));
        }
        std::thread::sleep(CONTROL_POLL);
    }
}

/// Wrap `command` in the launch bookkeeping that records it in `pidfile`.
///
/// The record holds the launching shell's PID and, where `procfs` exposes it,
/// the process start time; the launch token opens the script, which places it
/// in the shell's command line for [`launch_stop_script`] to require. A launch
/// that finds its stop marker already present exits as interrupted without
/// running the command.
fn record_exec_group(command: &str, pidfile: &str, launch_token: &LaunchToken) -> String {
    record_exec_group_with_procfs(command, pidfile, launch_token, Path::new(PROCFS_ROOT))
}

/// [`record_exec_group`] reading the process start time from `procfs`.
fn record_exec_group_with_procfs(
    command: &str,
    pidfile: &str,
    launch_token: &LaunchToken,
    procfs: &Path,
) -> String {
    let quoted = shell_quote(&shell_path(Path::new(pidfile)));
    let procfs = procfs.to_string_lossy();
    format!(
        "# hermes-launch {token}
__hermes_start_time() {{
local s
s=$(< \"{procfs}/$$/stat\") || s=
s=${{s##*)}}; set -- $s
builtin printf '%s' \"${{20:-}}\"
}}
{{ builtin printf '%s %s\\n' \"$$\" \"$(__hermes_start_time)\" > {quoted}; }} 2>/dev/null
if [ -e {quoted}.stop ]; then rm -f {quoted} {quoted}.stop; exit 130; fi
(
{command}
)
__hermes_exec_rc=$?
rm -f {quoted}
exit $__hermes_exec_rc",
        token = launch_token.as_str()
    )
}

fn shell_quote(value: &str) -> String {
    if value.is_empty() {
        return "''".to_owned();
    }
    format!("'{}'", value.replace('\'', "'\\''"))
}

const DECLARED_UNSET: &str =
    "builtin printf 'builtin export -n %s; builtin unset %s\\n' $__hermes_v $__hermes_v";

fn declared_exports_scan(declared: &BTreeSet<String>, emit: &str) -> String {
    let mut exact: Vec<&str> = declared
        .iter()
        .map(String::as_str)
        .filter(valid_shell_name)
        .collect();
    exact.sort_unstable();
    let exact = if exact.is_empty() {
        "''".to_owned()
    } else {
        exact.join("|")
    };
    format!(
        "$(builtin shopt -s nocasematch; IFS=$'\\n'; for __hermes_v in $(builtin compgen -A export); do __hermes_b=; case ${{__hermes_v##*_}} in (*[!0-9]*) ;; (*) __hermes_b=${{__hermes_v%_*}} ;; esac; case $__hermes_v in ({exact}) {emit} ;; (*) case $__hermes_b in ('') ;; ({exact}) {emit} ;; esac ;; esac; done)"
    )
}

fn valid_shell_name(name: &&str) -> bool {
    let mut characters = name.chars();
    characters.next().is_some_and(|first| {
        (first.is_ascii_alphabetic() || first == '_')
            && characters.all(|character| character.is_ascii_alphanumeric() || character == '_')
    })
}

fn snapshot_dump(declared: &BTreeSet<String>) -> String {
    let declared = declared_exports_scan(declared, DECLARED_UNSET);
    format!(
        "( unset ${{!HERMES_SESSION_*}} ${{!HERMES_CRON_AUTO_DELIVER_*}} AI_AGENT HERMES_AGENT HERMES_DELEGATED_CHILD_CONTEXT HERMES_CRON_SESSION ${{!HERMES_RPC_*}} HERMES_KERNEL_DIR HERMES_UI_SESSION_ID 2>/dev/null; builtin export -n SHELLOPTS BASHOPTS 2>/dev/null; builtin eval \"{declared}\"; export -p; ) || true"
    )
}

fn strip_cwd_marker(stdout: &mut String, launch_token: &LaunchToken) {
    let _ = take_cwd_marker(stdout, launch_token);
}

/// Take this launch's working-directory report out of `stdout` and return it.
///
/// A report is a whole line holding exactly `marker token payload marker
/// token`, where the token is the one this launch generated, and the payload
/// is an absolute path free of control characters. The report is printed
/// once by the launching shell after the command finishes, so a command can
/// never suppress it. It can only add lines of the same shape, which the
/// token makes impossible to guess, or copy the real one after reading it
/// from the shell's command line; either way more than one matching line
/// then exists and every one of them is dropped without a directory being
/// reported, leaving the session directory where it was. Output the command
/// produced without a matching line is left untouched.
fn take_cwd_marker(stdout: &mut String, launch_token: &LaunchToken) -> Option<PathBuf> {
    let (prefix, suffix) = launch_token.cwd_delimiters();
    let mut reported = None;
    let mut reports = Vec::new();
    let mut line_start = 0_usize;
    for line in stdout.split_inclusive('\n') {
        let line_end = line_start.saturating_add(line.len());
        let body = line.strip_suffix('\n').unwrap_or(line);
        let body = body.strip_suffix('\r').unwrap_or(body);
        if let Some(path) = cwd_report_payload(body, &prefix, &suffix) {
            reported = Some(path);
            reports.push((line_start, line_end));
        }
        line_start = line_end;
    }
    if reports.is_empty() {
        return None;
    }
    let mut cleaned = String::with_capacity(stdout.len());
    let mut cursor = 0_usize;
    for (start, end) in reports.iter().copied() {
        cleaned.push_str(stdout.get(cursor..start).unwrap_or_default());
        cursor = end;
    }
    cleaned.push_str(stdout.get(cursor..).unwrap_or_default());
    *stdout = cleaned;
    (reports.len() == 1).then_some(reported).flatten()
}

/// Directory named by a report line of exactly the launch's shape.
fn cwd_report_payload(line: &str, prefix: &str, suffix: &str) -> Option<PathBuf> {
    let payload = line
        .strip_prefix(prefix)?
        .strip_suffix(suffix)
        .filter(|payload| {
            payload.starts_with('/')
                && !payload.contains(CWD_MARKER)
                && !payload.chars().any(char::is_control)
        })?;
    cwd_payload_path(payload)
}

/// Render a native path in the spelling the sandbox's POSIX `bash` accepts.
///
/// On Unix the native spelling already is a POSIX path. The Windows sandbox
/// shell is MSYS/Git Bash, which addresses a local drive as `/c/...`: leaving
/// `C:\...` inside a script makes backslashes act as glob escapes, so patterns
/// such as `rm -f 'C:\...\snapshot.tmp.'*` never match even though the file
/// exists.
fn shell_path(path: &Path) -> String {
    #[cfg(not(windows))]
    {
        path.to_string_lossy().into_owned()
    }
    #[cfg(windows)]
    {
        let path = hermes_security::strip_windows_verbatim_drive(path);
        let text = path.to_string_lossy().replace('\\', "/");
        let mut characters = text.chars();
        if let (Some(drive), Some(':')) = (characters.next(), characters.next())
            && drive.is_ascii_alphabetic()
        {
            let tail = text.get(2..).unwrap_or_default();
            let tail = tail.strip_prefix('/').unwrap_or(tail);
            return if tail.is_empty() {
                format!("/{}", drive.to_ascii_lowercase())
            } else {
                format!("/{}/{}", drive.to_ascii_lowercase(), tail)
            };
        }
        text
    }
}

/// Convert the `pwd -P` payload into a native absolute path.
fn cwd_payload_path(payload: &str) -> Option<PathBuf> {
    let native = PathBuf::from(payload);
    if native.is_absolute() {
        return Some(native);
    }
    #[cfg(windows)]
    {
        msys_path_to_native(payload)
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Convert an MSYS shell path such as `/c/Users/...` to a native drive path.
#[cfg(windows)]
fn msys_path_to_native(payload: &str) -> Option<PathBuf> {
    let path = payload.replace('\\', "/");
    if path.starts_with("//") {
        return Some(PathBuf::from(path));
    }
    let mut segments = path.split('/');
    if !segments.next()?.is_empty() {
        return None;
    }
    let first = segments.next()?;
    if first.eq_ignore_ascii_case("cygdrive") {
        return drive_letter_path(segments.next()?, segments);
    }
    drive_letter_path(first, segments)
}

/// Build `C:/tail` from an MSYS drive segment and the remaining segments.
#[cfg(windows)]
fn drive_letter_path<'a>(drive: &str, tail: impl Iterator<Item = &'a str>) -> Option<PathBuf> {
    if drive.len() != 1 || !drive.as_bytes()[0].is_ascii_alphabetic() {
        return None;
    }
    let tail: Vec<&str> = tail.collect();
    Some(PathBuf::from(format!(
        "{}:/{}",
        drive.to_ascii_uppercase(),
        tail.join("/")
    )))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use tempfile::tempdir;

    use super::*;

    #[derive(Debug)]
    struct FakeBackend {
        prefix: Mutex<Option<Vec<String>>>,
        closes: AtomicUsize,
        accepts: AtomicBool,
        background: bool,
        events: Mutex<Vec<String>>,
    }

    impl FakeBackend {
        fn env() -> Self {
            Self {
                prefix: Mutex::new(Some(vec!["env".to_owned()])),
                closes: AtomicUsize::new(0),
                accepts: AtomicBool::new(true),
                background: true,
                events: Mutex::new(Vec::new()),
            }
        }

        fn stopped() -> Self {
            Self {
                prefix: Mutex::new(None),
                ..Self::env()
            }
        }
    }

    impl ShellBackend for FakeBackend {
        fn exec_prefix(
            &self,
            _user: Option<&str>,
            _interactive: bool,
        ) -> HermesResult<Option<Vec<String>>> {
            self.events.lock().unwrap().push("prefix".to_owned());
            Ok(self.prefix.lock().unwrap().clone())
        }

        fn accept_cwd(&self, _cwd: &Path) -> bool {
            self.accepts.load(Ordering::Acquire)
        }

        fn supports_background(&self) -> bool {
            self.background
        }

        fn background_refusal(&self) -> String {
            "one-shot box".to_owned()
        }

        fn close(&self) {
            self.closes.fetch_add(1, Ordering::SeqCst);
            self.events.lock().unwrap().push("close".to_owned());
        }
    }

    fn options(directory: &Path) -> ShellOpenOptions {
        let mut options = ShellOpenOptions::new(directory, directory);
        options.timeout_secs = 10;
        options.max_output_bytes = 4096;
        options
    }

    fn request(command: &str) -> ExecRequest {
        ExecRequest {
            command: command.to_owned(),
            ..ExecRequest::default()
        }
    }

    #[test]
    fn malformed_or_missing_prefix_never_runs_and_closes() {
        let backend = Arc::new(FakeBackend::stopped());
        assert!(PrefixedShell::open(backend.clone(), options(Path::new("/tmp"))).is_err());
        assert_eq!(backend.closes.load(Ordering::Acquire), 1);
        let mut invalid = FakeBackend::env();
        invalid.prefix = Mutex::new(Some(Vec::new()));
        let backend = Arc::new(invalid);
        assert!(PrefixedShell::open(backend.clone(), options(Path::new("/tmp"))).is_err());
        assert_eq!(backend.closes.load(Ordering::Acquire), 1);
    }

    #[test]
    fn one_shot_backend_refuses_only_background_launches() {
        let directory = tempdir().unwrap();
        let backend = Arc::new(FakeBackend {
            background: false,
            ..FakeBackend::env()
        });
        let shell = PrefixedShell::open(backend, options(directory.path())).unwrap();
        let error = futures_lite_block_on(shell.start_process(&request("touch should-not-run")));
        assert!(error.unwrap_err().to_string().contains("one-shot box"));
        assert!(!directory.path().join("should-not-run").exists());
    }

    #[tokio::test]
    async fn persistent_state_stdin_independent_prefix_and_exit_codes_work() {
        let directory = tempdir().unwrap();
        let backend = Arc::new(FakeBackend::env());
        let shell = PrefixedShell::open(backend.clone(), options(directory.path())).unwrap();
        let _ = shell
            .execute(&request("mkdir sub; cd sub; export KEPT=yes"))
            .await
            .unwrap();
        let cwd = shell.current_cwd();
        assert!(cwd.ends_with("sub"), "{cwd:?}");
        let output = shell
            .execute(&request("printf '%s' \"$KEPT\"; exit 3"))
            .await
            .unwrap();
        assert_eq!(output.exit_code, 3);
        assert_eq!(output.stdout.trim(), "yes");
        shell.close().await.unwrap();
        assert_eq!(backend.closes.load(Ordering::Acquire), 1);
        assert!(shell.execute(&request("touch late")).await.is_err());
    }

    #[tokio::test]
    async fn cleanup_kills_running_work_before_backend_close_and_removes_only_own_snapshots() {
        let directory = tempdir().unwrap();
        let backend = Arc::new(FakeBackend::env());
        let shell = PrefixedShell::open(backend.clone(), options(directory.path())).unwrap();
        let orphan = directory
            .path()
            .join(format!("{}.tmp.orphan", shell.snapshot.display()));
        let other = directory.path().join("other-snapshot.sh");
        std::fs::write(&orphan, "secret").unwrap();
        std::fs::write(&other, "other").unwrap();
        let _ = shell
            .execute(&request("export SECRET=synthetic"))
            .await
            .unwrap();
        shell.close().await.unwrap();
        assert_eq!(backend.closes.load(Ordering::Acquire), 1);
        assert!(!shell.snapshot.exists());
        assert!(!orphan.exists());
        assert!(other.exists());
        let error = shell.start_process(&request("sleep 60")).await;
        assert!(error.is_err());
    }

    #[test]
    fn hidden_session_directory_falls_back_but_explicit_workdir_does_not_move() {
        let directory = tempdir().unwrap();
        let work = directory.path().join("work");
        std::fs::create_dir(&work).unwrap();
        let backend = Arc::new(FakeBackend::env());
        let shell = PrefixedShell::open(backend.clone(), options(directory.path())).unwrap();
        std::fs::write(directory.path().join(".placeholder"), "").unwrap();
        *shell.current_cwd.lock().unwrap() = work.clone();
        backend.accepts.store(false, Ordering::Release);
        let moved = shell.working_directory(None).unwrap();
        assert_eq!(moved.used, directory.path());
        assert_eq!(
            moved.fallback,
            Some((work.clone(), directory.path().to_path_buf()))
        );
        let explicit = shell.working_directory(Some(&work)).unwrap();
        assert_eq!(explicit.used, work);
        assert_eq!(explicit.fallback, None);
    }

    #[tokio::test]
    async fn relative_workdir_after_fallback_is_rejected_not_repointed() {
        let directory = tempdir().unwrap();
        let initial = directory.path().join("initial");
        let current = directory.path().join("current");
        std::fs::create_dir(&initial).unwrap();
        std::fs::create_dir(&current).unwrap();
        std::fs::create_dir(current.join("project")).unwrap();
        std::fs::create_dir(initial.join("project")).unwrap();
        let backend = Arc::new(FakeBackend::env());
        let shell = PrefixedShell::open(backend.clone(), options(&initial)).unwrap();
        *shell.current_cwd.lock().unwrap() = current;
        backend.accepts.store(false, Ordering::Release);
        let moved = shell.working_directory(Some(Path::new("project"))).unwrap();
        assert_eq!(moved.used, initial);
        let missing = directory.path().join("missing").join("explicit");
        assert!(shell.working_directory(Some(&missing)).is_err());
    }

    #[test]
    fn declared_secret_scan_covers_case_and_numbered_but_not_suffix_names() {
        let names = BTreeSet::from(["DECLARED_KEY".to_owned()]);
        let scan = declared_exports_scan(&names, "emit");
        assert!(scan.contains("nocasematch"));
        assert!(scan.contains("##*_"));
        assert!(scan.contains("%_*"));
        assert!(scan.contains("__hermes_v"));
        assert!(!scan.contains("KEY_X"));
        let dump = snapshot_dump(&names);
        for marker in [
            "HERMES_SESSION",
            "HERMES_RPC",
            "SHELLOPTS",
            "BASHOPTS",
            "export -n",
        ] {
            assert!(dump.contains(marker));
        }
    }

    fn report(token: &LaunchToken, payload: &str) -> String {
        let (prefix, suffix) = token.cwd_delimiters();
        format!("{prefix}{payload}{suffix}")
    }

    #[test]
    fn cwd_report_is_taken_once_and_only_absolute_payloads_are_accepted() {
        let token = LaunchToken::new();
        #[cfg(unix)]
        let (payload, expected) = ("/tmp/work", PathBuf::from("/tmp/work"));
        #[cfg(windows)]
        let (payload, expected) = ("/c/tmp/work", PathBuf::from("C:/tmp/work"));
        let mut output = format!("before\n{}\n", report(&token, payload));
        assert_eq!(take_cwd_marker(&mut output, &token), Some(expected));
        assert_eq!(output, "before\n");
        let mut no_marker = "ordinary".to_owned();
        assert_eq!(take_cwd_marker(&mut no_marker, &token), None);
        assert_eq!(no_marker, "ordinary");
        // A report that ends the output without a newline still counts.
        let mut last = format!("before\n{}", report(&token, payload));
        assert!(take_cwd_marker(&mut last, &token).is_some());
        assert_eq!(last, "before\n");
    }

    #[test]
    fn cwd_report_cannot_be_forged_or_duplicated() {
        let token = LaunchToken::new();
        assert_ne!(token, LaunchToken::new());
        assert_eq!(token.as_str().len(), 32);
        assert!(token.as_str().bytes().all(|byte| byte.is_ascii_hexdigit()));

        // A report-shaped line under another token is ordinary output.
        let other = LaunchToken::new();
        let forged = format!("{}\n", report(&other, "/c/elsewhere"));
        let mut output = forged.clone();
        assert_eq!(take_cwd_marker(&mut output, &token), None);
        assert_eq!(output, forged);

        // A report placed ahead of the real one leaves two matching lines;
        // neither is trusted and both are dropped.
        let mut duplicated = format!(
            "{}\nafter\n{}\n",
            report(&token, "/c/elsewhere"),
            report(&token, "/c/tmp/work")
        );
        assert_eq!(take_cwd_marker(&mut duplicated, &token), None);
        assert_eq!(duplicated, "after\n");

        // A report embedded in a longer line is not a report.
        let mut inline = format!("log {}\n", report(&token, "/c/tmp/work"));
        assert_eq!(take_cwd_marker(&mut inline, &token), None);
        assert_eq!(inline, format!("log {}\n", report(&token, "/c/tmp/work")));

        for payload in [
            "",
            "relative/path",
            "/tmp/\nwork",
            "/tmp/work\nmore",
            "/tmp/work\u{7f}",
        ] {
            let mut output = format!("{}\n", report(&token, payload));
            assert_eq!(take_cwd_marker(&mut output, &token), None, "{payload:?}");
        }
    }

    #[cfg(target_os = "linux")]
    fn process_exists(pid: u32) -> bool {
        std::fs::metadata(format!("/proc/{pid}/stat")).is_ok()
    }

    #[cfg(all(unix, not(target_os = "linux")))]
    fn process_exists(pid: u32) -> bool {
        use rustix::process::{Pid, test_kill_process};

        let Some(target) = i32::try_from(pid).ok().and_then(Pid::from_raw) else {
            return false;
        };
        test_kill_process(target).is_ok()
    }

    #[cfg(target_os = "linux")]
    fn process_start_time(pid: u32) -> String {
        let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).unwrap();
        stat.rsplit_once(')')
            .and_then(|(_, fields)| fields.split_whitespace().nth(19).map(str::to_owned))
            .unwrap()
    }

    #[cfg(unix)]
    fn wait_until(mut condition: impl FnMut() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !condition() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(condition(), "condition was not met before the deadline");
    }

    #[cfg(unix)]
    fn env_teardown() -> Teardown {
        Teardown {
            prefix: vec!["env".to_owned()],
            client_env: crate::bounded::try_build_clean_env(&BTreeMap::new()).unwrap(),
        }
    }

    #[cfg(unix)]
    fn stop_launch(pidfile: &Path, token: &LaunchToken) {
        stop_launch_with_procfs(pidfile, token, Path::new(PROCFS_ROOT));
    }

    /// Stop the launch recorded in `pidfile` while the script sees `procfs` as
    /// the whole process filesystem.
    #[cfg(unix)]
    fn stop_launch_with_procfs(pidfile: &Path, token: &LaunchToken, procfs: &Path) {
        let script = launch_stop_script_with_procfs(&pidfile.to_string_lossy(), token, procfs);
        run_control_sync(
            &env_teardown(),
            &script,
            Instant::now() + Duration::from_secs(10),
        )
        .unwrap();
    }

    /// Start `script` as a launch in its own process group and return its
    /// child handle and PID.
    #[cfg(unix)]
    fn launch_script(script: &str) -> (std::process::Child, u32) {
        use std::os::unix::process::CommandExt;

        let mut launch = Command::new("bash");
        launch.arg("-c").arg(script);
        launch.process_group(0);
        let launch = launch.spawn().unwrap();
        let pid = launch.id();
        (launch, pid)
    }

    #[cfg(unix)]
    fn recorded_child_pid(record: &Path) -> u32 {
        std::fs::read_to_string(record)
            .unwrap()
            .trim()
            .parse()
            .unwrap()
    }

    /// Whether `ps`, the source of process state on platforms without a
    /// process filesystem, can be run here.
    #[cfg(unix)]
    fn ps_is_available() -> bool {
        Command::new("ps")
            .args(["-o", "pid=", "-p", &std::process::id().to_string()])
            .output()
            .is_ok_and(|output| output.status.success())
    }

    #[cfg(unix)]
    #[test]
    fn stop_script_without_a_process_filesystem_ends_the_launch_it_recorded() {
        if !ps_is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let token = LaunchToken::new();
        let pidfile = directory.path().join(".hermes-exec-noproc.pid");
        let child_record = directory.path().join("child.pid");
        // A directory that is not a process filesystem stands in for a
        // platform without one: no process state can be read from it, so
        // the script has to answer every check with ps.
        let absent = directory.path().join("absent-procfs");
        let command = format!(
            "sleep 30 & builtin printf '%s' \"$!\" > {}; wait",
            child_record.display()
        );
        let script =
            record_exec_group_with_procfs(&command, &pidfile.to_string_lossy(), &token, &absent);
        let (mut launch, launch_pid) = launch_script(&script);
        wait_until(|| pidfile.exists() && child_record.exists());
        // Without a process filesystem the record names no start time.
        assert_eq!(
            std::fs::read_to_string(&pidfile).unwrap().trim(),
            launch_pid.to_string()
        );
        let child_pid = recorded_child_pid(&child_record);

        stop_launch_with_procfs(&pidfile, &token, &absent);

        // The launch and the child in its process group were both ended.
        launch.wait().unwrap();
        wait_until(|| !process_exists(child_pid));
        assert!(!pidfile.exists());
    }

    #[cfg(unix)]
    #[test]
    fn stop_script_without_a_process_filesystem_spares_unrelated_processes() {
        let directory = tempdir().unwrap();
        let token = LaunchToken::new();
        let pidfile = directory.path().join(".hermes-exec-noproc-tampered.pid");
        let absent = directory.path().join("absent-procfs");
        let mut unrelated = Command::new("sleep").arg("30").spawn().unwrap();
        let unrelated_pid = unrelated.id();

        for record in [
            "-1".to_owned(),
            "0".to_owned(),
            "1".to_owned(),
            "abc".to_owned(),
            // A live process that carries no launch token.
            format!("{unrelated_pid}"),
            // A start time no platform without a process filesystem records.
            format!("{unrelated_pid} 12345"),
        ] {
            std::fs::write(&pidfile, &record).unwrap();
            stop_launch_with_procfs(&pidfile, &token, &absent);
            assert!(!pidfile.exists(), "record {record:?} was left behind");
            assert!(
                process_exists(unrelated_pid),
                "record {record:?} stopped an unrelated process"
            );
        }
        unrelated.kill().unwrap();
        unrelated.wait().unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn stop_script_refuses_tampered_records_and_spares_unrelated_processes() {
        let directory = tempdir().unwrap();
        let token = LaunchToken::new();
        let pidfile = directory.path().join(".hermes-exec-tampered.pid");
        let mut unrelated = Command::new("sleep").arg("30").spawn().unwrap();
        let unrelated_pid = unrelated.id();
        let start_time = process_start_time(unrelated_pid);

        for record in [
            "-1".to_owned(),
            "-1 1".to_owned(),
            "0".to_owned(),
            "1".to_owned(),
            "01 5".to_owned(),
            "abc".to_owned(),
            "99999999999999999999999 5".to_owned(),
            "12345 -5".to_owned(),
            // A live process with its true start time, but no launch token.
            format!("{unrelated_pid} {start_time}"),
            format!("{unrelated_pid}"),
        ] {
            std::fs::write(&pidfile, &record).unwrap();
            stop_launch(&pidfile, &token);
            assert!(!pidfile.exists(), "record {record:?} was left behind");
            assert!(
                process_exists(unrelated_pid),
                "record {record:?} stopped an unrelated process"
            );
        }
        unrelated.kill().unwrap();
        unrelated.wait().unwrap();

        // A missing record is nothing to act on.
        stop_launch(&pidfile, &token);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn stop_script_ends_the_launch_it_recorded() {
        use std::os::unix::process::CommandExt;

        let directory = tempdir().unwrap();
        let token = LaunchToken::new();
        let pidfile = directory.path().join(".hermes-exec-live.pid");
        let child_record = directory.path().join("child.pid");
        let command = format!(
            "sleep 30 & builtin printf '%s' \"$!\" > {}; wait",
            child_record.display()
        );
        let script = record_exec_group(&command, &pidfile.to_string_lossy(), &token);
        let mut launch = Command::new("bash");
        launch.arg("-c").arg(&script);
        launch.process_group(0);
        let mut launch = launch.spawn().unwrap();
        let launch_pid = launch.id();
        wait_until(|| pidfile.exists() && child_record.exists());
        let recorded = std::fs::read_to_string(&pidfile).unwrap();
        let mut fields = recorded.split_whitespace();
        assert_eq!(fields.next(), Some(launch_pid.to_string().as_str()));
        assert_eq!(fields.next(), Some(process_start_time(launch_pid).as_str()));
        let child_pid: u32 = std::fs::read_to_string(&child_record)
            .unwrap()
            .trim()
            .parse()
            .unwrap();

        stop_launch(&pidfile, &token);

        launch.wait().unwrap();
        wait_until(|| !process_exists(child_pid));
        assert!(!pidfile.exists());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn stop_script_refuses_a_process_that_reused_the_recorded_pid() {
        use std::os::unix::process::CommandExt;

        let directory = tempdir().unwrap();
        let token = LaunchToken::new();
        let pidfile = directory.path().join(".hermes-exec-reused.pid");
        // The process carries the launch token in its command line, as a
        // real launch does, so only the start time can tell them apart.
        let mut lookalike = Command::new("bash");
        lookalike
            .arg("-c")
            .arg(format!("# hermes-launch {}\nsleep 30", token.as_str()));
        lookalike.process_group(0);
        let mut lookalike = lookalike.spawn().unwrap();
        let lookalike_pid = lookalike.id();
        let start_time: u64 = process_start_time(lookalike_pid).parse().unwrap();

        std::fs::write(&pidfile, format!("{lookalike_pid} {}", start_time + 1)).unwrap();
        stop_launch(&pidfile, &token);
        assert!(
            process_exists(lookalike_pid),
            "a record naming another process's start time stopped that process"
        );

        std::fs::write(&pidfile, format!("{lookalike_pid} {start_time}")).unwrap();
        stop_launch(&pidfile, &token);
        lookalike.wait().unwrap();
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn close_ends_a_running_service_through_its_record() {
        let directory = tempdir().unwrap();
        let backend = Arc::new(FakeBackend::env());
        let shell = PrefixedShell::open(backend, options(directory.path())).unwrap();
        let readiness = shell.start_process(&request("sleep 60")).await.unwrap();
        let pidfile = Path::new(&readiness);
        wait_until(|| pidfile.exists());
        let recorded_pid = std::fs::read_to_string(pidfile)
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .to_owned();

        shell.close().await.unwrap();

        let pid: u32 = recorded_pid.parse().unwrap();
        wait_until(|| !process_exists(pid));
    }

    #[test]
    fn late_launch_refusal_is_fail_closed() {
        let supervisor = Arc::new(Supervisor::new());
        let permit = supervisor.begin().unwrap();
        let _ = permit;
        assert!(supervisor.begin().is_ok());
        let _ = supervisor.start_close().unwrap();
        assert!(supervisor.begin().is_err());
        assert!(supervisor.refuse_if_closing().is_err());
    }

    fn futures_lite_block_on<F: std::future::Future>(future: F) -> F::Output {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(future)
    }
}
