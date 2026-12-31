//! Local shell backend with bounded capture and deadline enforcement.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use hermes_core::{HermesResult, SecretScope, TerminalBackendKind, is_known_env_secret_key};
use hermes_security::boundary::{BoundaryFacts, Knowledge, derive_boundary_facts};
use hermes_security::{Redactor, hide_as_read, join_cut, redact_cut_prefix};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::{Child, Command};
use tokio::sync::Mutex;
use tokio::task::{AbortHandle, JoinHandle};

use crate::bounded::{BoundedBuffer, TRUNCATION_MARKER, try_build_clean_env};
use crate::process_group::{kill_optional_process_group, wait_and_cleanup_group_then};
use crate::types::{ExecOutput, ExecRequest, PinnedCwd, TerminalBackend, TerminalErr};
use crate::worker_limits::{
    MemoryScopeSpawn, worker_oom_score_policy, wrap_with_systemd_memory_scope,
};

/// Default foreground command timeout in seconds.
pub const DEFAULT_TIMEOUT_SECS: u64 = 120;

/// Hard upper bound on command timeouts in seconds (24 hours), matching `TerminalConfig`.
pub const MAX_TIMEOUT_SECS: u64 = 86_400;

/// Default maximum captured bytes combined across `stdout` and `stderr`.
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 256 * 1024;

const MAX_LOCAL_OUTPUT_BYTES: usize = hermes_core::config::MAX_TERMINAL_OUTPUT_BYTES;

const NOOP_GIT_EDITOR: &str = "true|:|*/true";
const NONINTERACTIVE_GIT_EDITOR: &str = r#"no_terminal_for_editor(){ v=; [ "${TERM:-dumb}" = dumb ] || v=${VISUAL-}; case "$(git config core.editor || echo "${v:-${EDITOR-}}")" in true|:|*/true) ;; *) false ;; esac; }; no_terminal_for_editor"#;
const NONINTERACTIVE_GIT_SEQUENCE_EDITOR: &str = r#"no_terminal_for_plan(){ case "$(git config sequence.editor)" in true|:|*/true) ;; '') eval "$GIT_EDITOR" '"$@"' ;; *) false ;; esac; }; no_terminal_for_plan"#;

fn noninteractive_git_exports() -> String {
    let mut exports = String::new();
    for (name, value) in [
        ("GIT_EDITOR", NONINTERACTIVE_GIT_EDITOR),
        ("GIT_SEQUENCE_EDITOR", NONINTERACTIVE_GIT_SEQUENCE_EDITOR),
    ] {
        let _ = write!(
            exports,
            "case \"${{{name}-}}\" in {NOOP_GIT_EDITOR}) ;; *) {name}={} ;; esac; export {name}; ",
            posix_shell_quote(value)
        );
    }
    exports.push_str("export GIT_TERMINAL_PROMPT=0 GCM_INTERACTIVE=Never");
    exports
}

fn posix_shell_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\\''"))
}

pub(crate) fn refuse_git_prompts(command: &str) -> String {
    let setup = format!("{}; (exit ", noninteractive_git_exports());
    format!(
        "{{ eval {}\"$?\"')'; }} && :\n{command}",
        posix_shell_quote(&setup)
    )
}

/// Maximum time spent draining output readers after a child reaches a terminal
/// state. A detached descendant that inherited an output pipe can keep it open
/// indefinitely, so this deadline is enforced before the reader tasks are
/// aborted and the captured output is returned.
const READER_DRAIN_GRACE: Duration = Duration::from_millis(500);

/// Maximum time spent reaping a child after its process group is killed.
const REAP_GRACE: Duration = Duration::from_secs(2);

/// Delay between status checks while a killed child is being reaped.
const REAP_POLL_INTERVAL: Duration = Duration::from_millis(10);

/// Last-resort cleanup for cancellation and early error returns.
///
/// Every confirmed wait must call [`Self::child_reaped`] immediately, before an
/// await or return can drop the guard. Clearing the group then prevents signaling
/// a process group whose numeric identifier could have been reused.
#[derive(Debug)]
pub(crate) struct ChildCleanupGuard {
    pgid: Option<u32>,
    stdout_abort: Option<AbortHandle>,
    stderr_abort: Option<AbortHandle>,
}

impl ChildCleanupGuard {
    pub(crate) fn new(pgid: Option<u32>) -> Self {
        Self {
            pgid,
            stdout_abort: None,
            stderr_abort: None,
        }
    }

    pub(crate) fn track_readers(
        &mut self,
        stdout_task: &JoinHandle<std::io::Result<()>>,
        stderr_task: &JoinHandle<std::io::Result<()>>,
    ) {
        self.stdout_abort = Some(stdout_task.abort_handle());
        self.stderr_abort = Some(stderr_task.abort_handle());
    }

    pub(crate) fn child_reaped(&mut self) {
        self.pgid = None;
    }

    #[cfg(test)]
    fn armed_process_group(&self) -> Option<u32> {
        self.pgid
    }
}

impl Drop for ChildCleanupGuard {
    fn drop(&mut self) {
        // Take the group so a later signal can never target a numeric PGID
        // after the leader has been reaped and the kernel has recycled it.
        kill_optional_process_group(self.pgid.take());
        if let Some(abort) = &self.stdout_abort {
            abort.abort();
        }
        if let Some(abort) = &self.stderr_abort {
            abort.abort();
        }
    }
}

/// Local-host terminal backend executing commands through `sh -c`.
#[allow(clippy::struct_field_names)]
#[derive(Debug, Clone)]
pub struct LocalTerminal {
    default_cwd: PathBuf,
    default_timeout_secs: u64,
    default_max_output_bytes: usize,
    secrets: Option<Arc<SecretScope>>,
    session_cwd_claim: bool,
}

impl LocalTerminal {
    /// Create a local backend with default timeout and output bounds.
    pub fn new(default_cwd: impl Into<PathBuf>) -> Self {
        Self::with_limits(default_cwd, DEFAULT_TIMEOUT_SECS, DEFAULT_MAX_OUTPUT_BYTES)
    }

    /// Create a local backend with explicit defaults.
    ///
    /// Timeouts are clamped to `1..=MAX_TIMEOUT_SECS`; output is capped at the
    /// global terminal ceiling while preserving an explicit zero-output budget.
    #[must_use]
    pub fn with_limits(
        default_cwd: impl Into<PathBuf>,
        default_timeout_secs: u64,
        default_max_output_bytes: usize,
    ) -> Self {
        Self {
            default_cwd: default_cwd.into(),
            default_timeout_secs: default_timeout_secs.clamp(1, MAX_TIMEOUT_SECS),
            default_max_output_bytes: default_max_output_bytes.min(MAX_LOCAL_OUTPUT_BYTES),
            secrets: None,
            session_cwd_claim: false,
        }
    }

    /// Attach a secret scope used when redacting terminal output and diagnostic logs.
    #[must_use]
    pub fn with_secrets(mut self, secrets: Arc<SecretScope>) -> Self {
        self.secrets = Some(secrets);
        self
    }

    /// Follow the process-wide session folder claim when no per-request cwd is
    /// supplied.
    ///
    /// Only a single-session CLI enables this: the claim names the folder its
    /// session chose (`-w`, `/worktree new`, `/resume`, `--in`), and a later
    /// config or `.env` reload must not move the terminal back to the launch
    /// default. A gateway runner never claims a folder, so its backends keep
    /// the configured default.
    #[must_use]
    pub fn with_session_cwd_claim(mut self, enabled: bool) -> Self {
        self.session_cwd_claim = enabled;
        self
    }

    /// Return the configured fallback working directory.
    pub fn default_cwd(&self) -> &Path {
        &self.default_cwd
    }

    /// Boundary facts an approval card shows for this backend.
    ///
    /// The local backend runs in this process, so it sees the whole host
    /// filesystem with unrestricted network and availability is verified unless
    /// the caller explicitly marks a probe unavailable.
    #[must_use]
    pub fn boundary_facts(&self, available: Option<bool>) -> BoundaryFacts {
        let availability = crate::availability_from_probe(available).or(Some(Knowledge::Verified));
        derive_boundary_facts("local", None, false, availability)
    }
}

impl Default for LocalTerminal {
    fn default() -> Self {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        Self::new(cwd)
    }
}

#[async_trait]
impl TerminalBackend for LocalTerminal {
    fn kind(&self) -> TerminalBackendKind {
        TerminalBackendKind::Local
    }

    fn max_timeout_secs(&self) -> u64 {
        self.default_timeout_secs.clamp(1, MAX_TIMEOUT_SECS)
    }

    fn max_output_bytes(&self) -> Option<usize> {
        Some(self.default_max_output_bytes)
    }

    async fn execute(&self, req: &ExecRequest) -> HermesResult<ExecOutput> {
        let guarded = refuse_git_prompts(&req.command);
        #[cfg(not(windows))]
        let argv = crate::agent_job::shell_command_argv("/bin/sh".to_owned(), &guarded);
        #[cfg(windows)]
        let argv = crate::agent_job::shell_command_argv("sh".to_owned(), &guarded);
        // Enforce the per-worker memory bound where the worker starts: on
        // Linux, when a systemd user manager is reachable, the argv below is
        // prefixed with a `systemd-run --user --scope` wrapper carrying
        // `MemoryMax=effective_worker_memory_max` of the request's profile
        // scope. Fail-soft by construction: without a wrapper the direct argv
        // still runs, and the OOM-score marking in `spawn_with_pipes` applies
        // either way. Only the wrapper receives the user-bus coordinates it
        // needs to reach the user manager: `scope_payload_argv` wraps the
        // payload so the command inside the scope cannot observe them.
        let unit_suffix = format!(
            "terminal-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        );
        let memory_scope =
            wrap_with_systemd_memory_scope(&unit_suffix, req.secrets.as_deref()).await;
        let argv = match &memory_scope {
            Some(scope) => scope.wrapped_argv(&scope_payload_argv(&argv)),
            None => argv,
        };
        let claimed = if self.session_cwd_claim {
            hermes_core::config::session_cwd_claim().filter(|claim| claim.is_dir())
        } else {
            None
        };
        let cwd = req
            .cwd
            .as_deref()
            .or(claimed.as_deref())
            .unwrap_or(self.default_cwd.as_path());
        let max_timeout = self.max_timeout_secs();
        let timeout_secs = req
            .timeout_secs
            .map_or(max_timeout, |requested| requested.clamp(1, max_timeout));
        let max_output_bytes = req
            .max_output_bytes
            .map_or(self.default_max_output_bytes, |requested| {
                requested.min(self.default_max_output_bytes)
            });
        let secrets =
            RedactScopes::new(req.secrets.clone(), self.secrets.clone()).with_env_values(&req.env);
        run_argv_with_options(
            &argv,
            RunOptions {
                cwd: Some(cwd),
                cwd_fd: req.cwd_fd.as_ref(),
                env: &req.env,
                timeout_secs,
                max_output_bytes,
                backend_label: "local",
                secrets: &secrets,
                memory_scope: memory_scope.as_ref(),
            },
        )
        .await
    }
}

/// Parameters controlling one foreground `argv` execution.
pub(crate) struct RunOptions<'a> {
    pub(crate) cwd: Option<&'a Path>,
    pub(crate) cwd_fd: Option<&'a PinnedCwd>,
    pub(crate) env: &'a BTreeMap<String, String>,
    pub(crate) timeout_secs: u64,
    pub(crate) max_output_bytes: usize,
    pub(crate) backend_label: &'a str,
    pub(crate) secrets: &'a RedactScopes,
    /// Decided systemd memory scope for this worker, if one is available.
    pub(crate) memory_scope: Option<&'a MemoryScopeSpawn>,
}

/// Run a complete argv with piped, bounded output capture and a hard deadline.
///
/// The first element of `argv` is the executable and the remaining elements are
/// passed without shell interpretation. `timeout_secs` is clamped to
/// `1..=MAX_TIMEOUT_SECS` and `max_output_bytes` is shared across combined
/// `stdout` and `stderr`.
pub(crate) async fn run_argv_with_options(
    argv: &[String],
    options: RunOptions<'_>,
) -> HermesResult<ExecOutput> {
    let (program, program_args) = argv
        .split_first()
        .ok_or_else(|| TerminalErr::InvalidRequest("empty argv".to_owned()))?;

    let joined = argv.join(" ");
    let redacted_command = options.secrets.redact(&joined);
    let cwd_preview = options
        .cwd
        .map_or_else(|| "<default>".to_owned(), |path| path.display().to_string());
    tracing::debug!(
        backend = options.backend_label,
        command = %char_preview(&redacted_command, 256),
        cwd = %options.secrets.redact(&cwd_preview),
        "starting terminal process"
    );

    let mut child = spawn_with_pipes(program, program_args, &options)?;
    #[cfg(unix)]
    let pgid = child.id();
    #[cfg(not(unix))]
    let pgid: Option<u32> = None;
    let mut cleanup = ChildCleanupGuard::new(pgid);

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| TerminalErr::Backend("child stdout pipe was not available".to_owned()))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| TerminalErr::Backend("child stderr pipe was not available".to_owned()))?;

    let capture = Arc::new(Mutex::new(SharedOutput::with_secrets(
        options.max_output_bytes,
        options.secrets.clone(),
    )));
    let stdout_task = tokio::spawn(read_stream(
        stdout,
        Arc::clone(&capture),
        OutputStream::Stdout,
    ));
    let stderr_task = tokio::spawn(read_stream(
        stderr,
        Arc::clone(&capture),
        OutputStream::Stderr,
    ));
    cleanup.track_readers(&stdout_task, &stderr_task);

    let started = Instant::now();
    let timeout_secs = options.timeout_secs.clamp(1, MAX_TIMEOUT_SECS);
    let wait_outcome = tokio::time::timeout(
        Duration::from_secs(timeout_secs),
        wait_and_cleanup_group_then(&mut child, pgid, || {}, || cleanup.child_reaped()),
    )
    .await;
    let (exit_status, timed_out) = match wait_outcome {
        Ok(Ok(status)) => (Some(status), false),
        Ok(Err(error)) => {
            stdout_task.abort();
            stderr_task.abort();
            let reaped = child.id().is_none() || wait_error_confirms_reaped(&error);
            let live_pgid = if reaped {
                cleanup.child_reaped();
                None
            } else {
                child.id().filter(|&id| pgid == Some(id))
            };
            kill_optional_process_group(live_pgid);
            if !reaped {
                let _ = child.start_kill();
            }
            // Secret-bearing paths or arguments echoed by the OS error must
            // never travel back to the caller or into the logs.
            let redacted = options.secrets.redact(&error.to_string());
            tracing::warn!(
                backend = options.backend_label,
                error = %redacted,
                "failed while waiting for terminal process"
            );
            return Err(TerminalErr::Io(std::io::Error::new(error.kind(), redacted)).into());
        }
        Err(_) => {
            tracing::warn!(
                backend = options.backend_label,
                timeout_secs,
                "terminal process exceeded its deadline and is being killed"
            );
            let live_pgid = child.id().filter(|&id| pgid == Some(id));
            kill_optional_process_group(live_pgid);
            if let Err(error) = child.start_kill() {
                tracing::debug!(
                    backend = options.backend_label,
                    error = %options.secrets.redact(&error.to_string()),
                    "failed to signal timed-out terminal process"
                );
            }
            // Disarm inside the wait future as soon as the child is reaped,
            // before a cancellation point can leave a stale PGID armed. The
            // child was just killed, so its status is polled: a child that
            // has already exited is reaped at once, whether or not its exit
            // notification has been delivered yet, and the captured output
            // is not held back behind a late one.
            let wait_result = tokio::time::timeout(REAP_GRACE, async {
                loop {
                    match child.try_wait() {
                        Ok(Some(status)) => {
                            cleanup.child_reaped();
                            break Ok(status);
                        }
                        Ok(None) => tokio::time::sleep(REAP_POLL_INTERVAL).await,
                        Err(error) => break Err(error),
                    }
                }
            })
            .await;
            let reaped = wait_result.as_ref().is_ok_and(wait_result_confirms_reaped);
            if child.id().is_none() || reaped {
                cleanup.child_reaped();
            }
            tokio::task::yield_now().await;
            (None, true)
        }
    };

    let duration_ms = duration_millis(started.elapsed());
    drain_readers(stdout_task, stderr_task).await;

    let (stdout, stderr, truncated) = {
        let mut sink = capture.lock().await;
        sink.finish()
    };
    let exit_code = exit_status
        .as_ref()
        .and_then(std::process::ExitStatus::code)
        .unwrap_or(-1);

    tracing::debug!(
        backend = options.backend_label,
        exit_code,
        timed_out,
        duration_ms,
        truncated,
        "terminal process finished"
    );

    Ok(ExecOutput {
        exit_code,
        stdout,
        stderr,
        truncated,
        timed_out,
        duration_ms,
    })
}

fn wait_error_confirms_reaped(error: &std::io::Error) -> bool {
    #[cfg(unix)]
    {
        error.raw_os_error() == Some(rustix::io::Errno::CHILD.raw_os_error())
    }
    #[cfg(not(unix))]
    {
        let _ = error;
        false
    }
}

fn wait_result_confirms_reaped(result: &std::io::Result<std::process::ExitStatus>) -> bool {
    match result {
        Ok(_) => true,
        Err(error) => wait_error_confirms_reaped(error),
    }
}

/// Environment variables naming this user's session-bus coordinates.
///
/// `systemd-run --user` needs both to reach the user manager, which is exactly
/// why a spawned command must never observe them: a confined child holding
/// them could contact the user's D-Bus session or start its own
/// `systemd-run --user` units outside the `MemoryMax` scope this backend wraps
/// workers in. Matching is ASCII case-insensitive, like
/// `hermes_security::is_dangerous_env_key`, so a differently-cased spelling
/// cannot smuggle the same variable through on hosts where environment lookup
/// ignores case.
const SESSION_BUS_ENV_KEYS: &[&str] = &["XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS"];

/// Whether `key` names one of [`SESSION_BUS_ENV_KEYS`].
fn is_session_bus_env_key(key: &str) -> bool {
    SESSION_BUS_ENV_KEYS
        .iter()
        .any(|candidate| candidate.eq_ignore_ascii_case(key))
}

/// Build the environment a spawned child command runs with.
///
/// Starts from the [`try_build_clean_env`] allowlist (host basics plus the
/// request's explicit entries) and then removes [`SESSION_BUS_ENV_KEYS`]
/// fail-closed, explicit user-configured overrides included. The one consumer
/// that legitimately needs the bus coordinates - the `systemd-run` wrapper of
/// a memory scope - receives them only for itself in [`spawn_with_pipes`], and
/// [`scope_payload_argv`] strips them again inside the scope before the
/// payload runs, so no spawned command can ever inherit them. Shared by every
/// spawn site in this crate, foreground and background, so no path can
/// reintroduce the coordinates the wrapper alone needs.
pub(crate) fn child_spawn_env(
    extra: &BTreeMap<String, String>,
) -> HermesResult<Vec<(String, String)>> {
    let mut entries = try_build_clean_env(extra)?;
    let inherited = entries.len();
    entries.retain(|(key, _)| !is_session_bus_env_key(key));
    if entries.len() != inherited {
        tracing::debug!("stripped session-bus coordinates from the child environment");
    }
    Ok(entries)
}

/// Wrap the payload of a `systemd-run` memory scope so the command inside the
/// scope cannot observe the user-bus coordinates the wrapper itself needs.
///
/// `systemd-run` execs the payload with its own environment, which
/// [`spawn_with_pipes`] extends with [`SESSION_BUS_ENV_KEYS`] so the wrapper
/// can reach the user manager; without this wrap the confined payload would
/// inherit them. The payload argv is never re-parsed or re-quoted: it becomes
/// the positional parameters of a `/bin/sh` relay whose script unsets the two
/// variables and then `exec`s `"$@"`, preserving the payload's argv, exit
/// status, and process group exactly. `/bin/sh` is absolute, so the relay never
/// depends on the request's `PATH`.
///
/// The dispatch on the payload's first element guards `exec` option parsing,
/// which is not portable: bash's `exec -a NAME CMD` would silently rebrand the
/// payload while dash would look for a program named `-a`. A first element
/// starting with `-` plus more characters is therefore re-dispatched through
/// `env --`, which takes it as a plain command name; an element that is
/// exactly `-` stays on the plain `exec` path, because `env` reads that lone
/// spelling as its obsolete ignore-environment option. The detour uses a
/// trusted absolute `env` path (never a `PATH` lookup) and costs one process
/// only in that leading-dash case; the normal `sh -c` payload still execs
/// directly.
pub(crate) fn scope_payload_argv(payload: &[String]) -> Vec<String> {
    let env_program = trusted_env_program();
    let relay = format!(
        "unset {}; case \"$1\" in -?*) exec {env_program} -- \"$@\" ;; *) exec \"$@\" ;; esac",
        SESSION_BUS_ENV_KEYS.join(" ")
    );
    let mut wrapped = vec![
        "/bin/sh".to_owned(),
        "-c".to_owned(),
        relay,
        "sh".to_owned(),
    ];
    wrapped.extend(payload.iter().cloned());
    wrapped
}

/// Absolute locations considered trustworthy for the `env` relay.
#[cfg(not(windows))]
const TRUSTED_ENV_PROGRAMS: &[&str] = &["/usr/bin/env", "/bin/env"];
/// Absolute fail-closed fallback when no trusted `env` installation exists.
#[cfg(not(windows))]
const FALLBACK_ENV_PROGRAM: &str = "/usr/bin/env";
/// Windows has no `env` relay target; use an absolute fail-closed path.
#[cfg(windows)]
const TRUSTED_ENV_PROGRAMS: &[&str] = &[r"C:\Windows\System32\env.exe"];
/// Absolute fail-closed fallback for platforms without the `env` relay.
#[cfg(windows)]
const FALLBACK_ENV_PROGRAM: &str = r"C:\Windows\System32\env.exe";

/// Pick an absolute, root-owned, non-group/world-writable `env` executable.
///
/// Returns the first trusted absolute path, or [`FALLBACK_ENV_PROGRAM`] so the
/// relay fails closed instead of falling back to a `PATH` lookup when no
/// trusted installation is present.
fn trusted_env_program() -> &'static str {
    TRUSTED_ENV_PROGRAMS
        .iter()
        .copied()
        .find(|candidate| trusted_absolute_program(Path::new(candidate)))
        .unwrap_or(FALLBACK_ENV_PROGRAM)
}

/// Whether `path` is a regular file that only the administrator can replace.
///
/// On Unix the file must be owned by root and carry no group or world write
/// bit. [`std::fs::metadata`] follows symlinks, so the target of a link
/// planted in a trusted directory is what gets judged. Platforms without
/// ownership bits accept any regular file.
pub(crate) fn trusted_absolute_program(path: &Path) -> bool {
    let Ok(metadata) = std::fs::metadata(path) else {
        return false;
    };
    if !metadata.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;

        metadata.uid() == 0 && metadata.mode() & 0o022 == 0 && metadata.mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Spawn an argv with null stdin, piped output, a clean environment, and
/// kill-on-drop semantics.
///
/// The clean environment never carries [`SESSION_BUS_ENV_KEYS`]: the
/// coordinates only a memory-scope wrapper needs are re-added for that
/// wrapper alone, and the relay [`scope_payload_argv`] installs strips them
/// again before the payload runs.
fn spawn_with_pipes(
    program: &str,
    program_args: &[String],
    options: &RunOptions<'_>,
) -> HermesResult<Child> {
    let spawn_cwd = resolve_spawn_cwd(options.cwd, options.cwd_fd)?;
    let child_env = child_spawn_env(options.env)?;
    let mut command = Command::new(program);
    command
        .args(program_args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .env_clear()
        .envs(child_env);
    if let Some(scope) = options.memory_scope {
        // The systemd-run wrapper reaches the user manager through the bus
        // environment derived when the scope was built. Only the wrapper sees
        // it: the payload was wrapped with `scope_payload_argv` before the
        // scope wrapped it, so the command inside the scope unsets exactly
        // these variables before it runs.
        command.envs(scope.env().iter().cloned());
    }
    if let Some(directory) = spawn_cwd.as_ref() {
        command.current_dir(directory.path());
    }
    #[cfg(unix)]
    command.process_group(0);

    let child = command.spawn().map_err(|error| {
        // Secret-bearing paths or arguments echoed by the OS error must never
        // travel back to the caller or into the logs.
        let redacted = options.secrets.redact(&error.to_string());
        tracing::warn!(
            backend = options.backend_label,
            error = %redacted,
            "failed to spawn terminal process"
        );
        TerminalErr::Io(std::io::Error::new(error.kind(), redacted))
    })?;
    // Kill-first marking, foreground commands included: without it the child
    // inherits this process's OOM score, so a runaway command could get the
    // server killed in its place when the whole host runs out of memory.
    if let Some(pid) = child.id() {
        worker_oom_score_policy().raise_child_score(pid);
    }
    Ok(child)
}

/// Working-directory path passed to [`Command::current_dir`], owning any
/// `O_CLOEXEC` duplicate descriptor that must remain open until `spawn()` finishes.
pub(crate) struct SpawnCwd {
    path: PathBuf,
    #[cfg(target_os = "linux")]
    _guard: Option<std::os::fd::OwnedFd>,
}

impl SpawnCwd {
    fn from_path(path: PathBuf) -> Self {
        Self {
            path,
            #[cfg(target_os = "linux")]
            _guard: None,
        }
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

/// Resolve the path passed to [`Command::current_dir`] while pinning any open
/// descriptor on Linux via `/proc/self/fd/<fd>`.
///
/// The caller must keep the returned [`SpawnCwd`] alive across `Command::spawn()`:
/// on Linux, the duplicate descriptor is required to carry `O_CLOEXEC`, whose
/// `/proc/self/fd/<fd>` magic link jumps directly to the open directory's kernel
/// dentry before `execve` closes it. This pins the directory without `unsafe`
/// `pre_exec` code or leaking the duplicate into the child.
///
/// Without a descriptor, visible symlink components are refused but a concurrent
/// rename or symlink replacement after inspection and before `spawn()` remains
/// possible on every platform. Callers requiring confinement against that race
/// must supply `cwd_fd`. When a descriptor is pinned on a non-Linux platform the
/// spawn is refused rather than silently accepting this residual window.
pub(crate) fn resolve_spawn_cwd(
    cwd: Option<&Path>,
    cwd_fd: Option<&PinnedCwd>,
) -> HermesResult<Option<SpawnCwd>> {
    let Some(pinned) = cwd_fd else {
        let checked = cwd.map(reject_symlink_cwd).transpose()?;
        return Ok(checked.map(SpawnCwd::from_path));
    };
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::{AsRawFd, OwnedFd};
        use std::os::unix::fs::MetadataExt;

        require_cloexec(pinned.fd().as_raw_fd())?;
        let cloned = pinned.fd().try_clone().map_err(TerminalErr::Io)?;
        require_cloexec(cloned.as_raw_fd())?;
        let file = std::fs::File::from(cloned);
        let fd_meta = file.metadata().map_err(TerminalErr::Io)?;
        if !fd_meta.is_dir() {
            return Err(hermes_core::HermesError::Security(
                "pinned working directory descriptor is not a directory".to_owned(),
            ));
        }
        let cloned_fd = OwnedFd::from(file);
        let proc_path = PathBuf::from(format!("/proc/self/fd/{}", cloned_fd.as_raw_fd()));
        let proc_meta = std::fs::metadata(&proc_path).map_err(TerminalErr::Io)?;
        if !proc_meta.is_dir()
            || proc_meta.dev() != fd_meta.dev()
            || proc_meta.ino() != fd_meta.ino()
        {
            return Err(hermes_core::HermesError::Security(
                "pinned working directory descriptor no longer matches /proc/self/fd".to_owned(),
            ));
        }
        Ok(Some(SpawnCwd {
            path: proc_path,
            _guard: Some(cloned_fd),
        }))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pinned;
        Err(pinned_cwd_unsupported_platform_error())
    }
}

/// Match only Apple's two verified SIP-sealed root aliases.
///
/// This is the pure, cross-platform half of [`is_macos_system_root_alias`] so
/// the exact-match policy can be unit tested on every host OS.
#[cfg(any(target_os = "macos", test))]
pub(crate) fn macos_system_root_alias_is_verified(ancestor: &Path, target: Option<&Path>) -> bool {
    let Some(target) = target.and_then(Path::to_str) else {
        return false;
    };
    matches!(
        (ancestor.to_str(), target),
        (Some("/var"), "private/var" | "/private/var")
            | (Some("/tmp"), "private/tmp" | "/private/tmp")
    )
}

/// Return whether `ancestor` is one of Apple's verified SIP-sealed root aliases.
///
/// Only `/var -> private/var` and `/tmp -> private/tmp` qualify. Any other
/// symlink, including one nested under those roots, is rejected by callers.
#[cfg(target_os = "macos")]
fn is_macos_system_root_alias(ancestor: &Path) -> bool {
    let target = std::fs::read_link(ancestor).ok();
    macos_system_root_alias_is_verified(ancestor, target.as_deref())
}

/// Reject symlinked or parent-traversing working directories and return the
/// absolute, lexically checked path that will be handed to `current_dir`.
pub(crate) fn reject_symlink_cwd(path: &Path) -> HermesResult<PathBuf> {
    // Anchor every check to an absolute path and refuse parent-directory
    // traversal outright: a lexical `..` can otherwise skip a component whose
    // symlink status was never inspected, or move the check to a different
    // directory than the one `Command::current_dir` resolves later.
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::ParentDir => {
                return Err(hermes_core::HermesError::Security(
                    "working directory must not contain parent-directory traversal".to_owned(),
                ));
            }
            Component::CurDir => {}
            Component::RootDir | Component::Prefix(_) | Component::Normal(_) => {
                normalized.push(component.as_os_str());
            }
        }
    }
    if !normalized.is_absolute() {
        let current = std::env::current_dir().map_err(|_| {
            hermes_core::HermesError::Security(
                "relative working directory could not be anchored to the current directory"
                    .to_owned(),
            )
        })?;
        normalized = current.join(normalized);
        if !normalized.is_absolute() {
            return Err(hermes_core::HermesError::Security(
                "relative working directory could not be anchored to an absolute path".to_owned(),
            ));
        }
    }
    for ancestor in normalized.ancestors() {
        match std::fs::symlink_metadata(ancestor) {
            Ok(metadata) => {
                let is_symlink = metadata.file_type().is_symlink();
                #[cfg(windows)]
                let is_symlink = {
                    use std::os::windows::fs::MetadataExt;

                    is_symlink || metadata.file_attributes() & 0x0400 != 0
                };
                if !is_symlink {
                    continue;
                }
                #[cfg(target_os = "macos")]
                {
                    // Apple seals `/var -> private/var` and `/tmp -> private/tmp`
                    // in the SIP root; tempdirs legitimately traverse those two
                    // aliases. Every other symlink still fails closed.
                    if is_macos_system_root_alias(ancestor) {
                        continue;
                    }
                }
                return Err(hermes_core::HermesError::Security(
                    "working directory must not contain symlink components".to_owned(),
                ));
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => {
                return Err(hermes_core::HermesError::Security(
                    "working directory could not be inspected without following symlinks"
                        .to_owned(),
                ));
            }
        }
    }
    Ok(normalized)
}

#[cfg(target_os = "linux")]
fn require_cloexec(fd: std::os::fd::RawFd) -> HermesResult<()> {
    let o_cloexec = u64::from(rustix::fs::OFlags::CLOEXEC.bits());

    let flags = std::fs::read_to_string(format!("/proc/self/fdinfo/{fd}"))
        .ok()
        .and_then(|info| {
            info.lines()
                .find_map(|line| line.strip_prefix("flags:"))
                .and_then(|value| u64::from_str_radix(value.trim(), 8).ok())
        })
        .ok_or_else(|| {
            hermes_core::HermesError::Security(
                "pinned working directory descriptor flags could not be verified".to_owned(),
            )
        })?;
    if flags & o_cloexec == 0 {
        return Err(hermes_core::HermesError::Security(
            "pinned working directory descriptor is missing O_CLOEXEC".to_owned(),
        ));
    }
    Ok(())
}

/// Fail-closed refusal for pinned working directories on platforms that cannot
/// pin `spawn()` to the opened descriptor without `/proc/self/fd` magic links.
///
/// Mirrors the descriptor-pinned execution contract already enforced by the
/// exec harness in `hermes-browser`: never silently fall back to an unpinned
/// path or the parent process's working directory.
#[cfg(any(not(target_os = "linux"), test))]
pub(crate) fn pinned_cwd_unsupported_platform_error() -> hermes_core::HermesError {
    hermes_core::HermesError::Security(
        "pinned working directory execution is unsupported on this platform without /proc/self/fd"
            .to_owned(),
    )
}

/// Which child pipe produced an incoming chunk of bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OutputStream {
    Stdout,
    Stderr,
}

/// Per-stream reservation of the shared capture budget.
///
/// `claimed` includes raw input grants and any actual post-redaction expansion;
/// `written` counts emitted bytes charged against that reservation. Both streams
/// draw expansion from the same `remaining` pool, so their combined retained
/// payload cannot exceed the configured raw-input-derived ceiling.
#[derive(Debug)]
struct StreamBudget {
    buffer: BoundedBuffer,
    claimed: usize,
    written: usize,
    budget_truncated: bool,
}

impl StreamBudget {
    fn new(max_bytes: usize) -> Self {
        Self {
            buffer: BoundedBuffer::new(max_bytes),
            claimed: 0,
            written: 0,
            budget_truncated: false,
        }
    }

    const fn is_closed(&self, remaining: usize, max_bytes: usize) -> bool {
        self.claimed < max_bytes
            && remaining == 0
            && (self.budget_truncated || self.written >= self.claimed)
    }

    fn write_redacted(&mut self, remaining: &mut usize, max_bytes: usize, emitted: &[u8]) {
        if emitted.is_empty() {
            return;
        }
        if self.claimed == max_bytes {
            self.buffer.push(emitted);
            return;
        }
        if self.budget_truncated {
            return;
        }
        let headroom = self.claimed.saturating_sub(self.written);
        if emitted.len() > headroom {
            let extra_needed = emitted.len().saturating_sub(headroom);
            let extra = (*remaining).min(extra_needed);
            *remaining = remaining.saturating_sub(extra);
            self.claimed = self.claimed.saturating_add(extra);
            if self.claimed == max_bytes {
                self.buffer.push(emitted);
                return;
            }
        }
        let available = self.claimed.saturating_sub(self.written);
        if emitted.len() <= available {
            self.buffer.push(emitted);
            self.written = self.written.saturating_add(emitted.len());
        } else {
            if available > 0 {
                let prefix = trim_trailing_incomplete_utf8(&emitted[..available]);
                self.buffer.push(prefix);
                self.written = self.written.saturating_add(prefix.len());
            }
            self.budget_truncated = true;
        }
    }

    fn finish(&self) -> (String, bool) {
        let mut rendered = self.buffer.finish();
        let buffer_truncated = self.buffer.is_truncated();
        if self.budget_truncated && !buffer_truncated {
            rendered.push_str(TRUNCATION_MARKER);
        }
        (rendered, buffer_truncated || self.budget_truncated)
    }
}

#[derive(Debug)]
struct StreamSlot {
    budget: StreamBudget,
    redactor: RedactingStream,
}

impl StreamSlot {
    fn new(max_bytes: usize, secrets: RedactScopes) -> Self {
        Self {
            budget: StreamBudget::new(max_bytes),
            redactor: RedactingStream::new(secrets),
        }
    }

    fn finish(&mut self, remaining: &mut usize, max_bytes: usize) -> (String, bool) {
        let budget = &mut self.budget;
        self.redactor.finish(|emitted| {
            budget.write_redacted(remaining, max_bytes, emitted.as_bytes());
        });
        let (rendered, truncated) = self.budget.finish();
        // The buffer strips escape sequences as it renders. A credential the
        // child split with escape codes is whole again afterwards, so the
        // bounded result passes through redaction one final time.
        (self.redactor.redact_complete(&rendered), truncated)
    }
}

/// Combined byte-budgeted capture shared across `stdout` and `stderr`.
///
/// Incoming chunks are streamed through a bounded [`RedactingStream`] *before*
/// truncation so secrets straddling pipe-read or `max_bytes` boundaries are
/// replaced prior to dropping excess bytes.
///
/// When only one stream writes, it may claim the full `max_bytes` budget and
/// preserve both head and tail. When both streams write, the sum of retained
/// payload bytes across both streams never exceeds `max_bytes`.
#[derive(Debug)]
pub(crate) struct SharedOutput {
    max_bytes: usize,
    remaining: usize,
    stdout: StreamSlot,
    stderr: StreamSlot,
}

impl SharedOutput {
    #[cfg(test)]
    pub(crate) fn new(max_bytes: usize) -> Self {
        Self::with_secrets(max_bytes, RedactScopes::default())
    }

    pub(crate) fn with_secrets(max_bytes: usize, secrets: RedactScopes) -> Self {
        Self {
            max_bytes,
            remaining: max_bytes,
            stdout: StreamSlot::new(max_bytes, secrets.clone()),
            stderr: StreamSlot::new(max_bytes, secrets),
        }
    }

    pub(crate) fn push(&mut self, stream: OutputStream, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let slot = match stream {
            OutputStream::Stdout => &mut self.stdout,
            OutputStream::Stderr => &mut self.stderr,
        };
        if self.max_bytes == 0 {
            slot.budget.budget_truncated = true;
            return;
        }
        let granted = self.remaining.min(bytes.len());
        self.remaining = self.remaining.saturating_sub(granted);
        slot.budget.claimed = slot.budget.claimed.saturating_add(granted);
        // Once the shared budget is exhausted a slot either closes here (it
        // claimed less than the whole budget and has written everything it
        // claimed) - draining its redactor immediately so unbounded new bytes
        // never accumulate in `pending` - or it owns the whole budget, in
        // which case it must keep feeding the head-and-tail buffer while
        // `RedactingStream::flush_overflow` bounds its pending window.
        if slot.budget.is_closed(self.remaining, self.max_bytes) {
            slot.budget.budget_truncated = true;
            slot.redactor.clear();
            return;
        }
        let budget = &mut slot.budget;
        let remaining = &mut self.remaining;
        let max_bytes = self.max_bytes;
        slot.redactor.push(bytes, |emitted| {
            budget.write_redacted(remaining, max_bytes, emitted.as_bytes());
            !budget.is_closed(*remaining, max_bytes)
        });
    }

    pub(crate) fn finish(&mut self) -> (String, String, bool) {
        let (stdout, stdout_truncated) = self.stdout.finish(&mut self.remaining, self.max_bytes);
        let (stderr, stderr_truncated) = self.stderr.finish(&mut self.remaining, self.max_bytes);
        (stdout, stderr, stdout_truncated || stderr_truncated)
    }
}

pub(crate) fn trim_trailing_incomplete_utf8(bytes: &[u8]) -> &[u8] {
    let len = bytes.len();
    let start = len.saturating_sub(4);
    for index in (start..len).rev() {
        let Some(&byte) = bytes.get(index) else {
            continue;
        };
        if byte & 0b1100_0000 == 0b1000_0000 {
            continue;
        }
        let expected = match byte {
            0x00..=0x7f => 1,
            0xc2..=0xdf => 2,
            0xe0..=0xef => 3,
            0xf0..=0xf4 => 4,
            _ => 0,
        };
        if expected == 0 {
            return bytes;
        }
        if index + expected > len {
            return bytes.get(..index).unwrap_or_default();
        }
        return bytes;
    }
    bytes
}

/// Read a child output pipe into a shared bounded capture buffer.
pub(crate) async fn read_stream<R>(
    mut reader: R,
    capture: Arc<Mutex<SharedOutput>>,
    stream: OutputStream,
) -> std::io::Result<()>
where
    R: AsyncRead + Unpin + Send + 'static,
{
    let mut buffer = [0_u8; 8192];
    loop {
        match reader.read(&mut buffer).await {
            Ok(0) => return Ok(()),
            Ok(read) => {
                let mut sink = capture.lock().await;
                sink.push(stream, &buffer[..read]);
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
}

#[derive(Clone)]
struct ShortEnvironmentValues(Vec<String>);

impl std::fmt::Debug for ShortEnvironmentValues {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("ShortEnvironmentValues([REDACTED])")
    }
}

/// Secret scopes and explicit environment values applied to terminal records.
///
/// The merged view is computed once per execution and shared across clones:
/// readers for both output streams and every line redaction reuse the snapshot
/// instead of rescanning the process environment or rebuilding secret values
/// for each line.
#[derive(Debug, Clone, Default)]
pub(crate) struct RedactScopes {
    primary: Option<Arc<SecretScope>>,
    secondary: Option<Arc<SecretScope>>,
    environment: Option<Arc<SecretScope>>,
    short_environment: Option<Arc<ShortEnvironmentValues>>,
    merged: Arc<OnceLock<Option<SecretScope>>>,
}

impl RedactScopes {
    pub(crate) fn new(
        primary: Option<Arc<SecretScope>>,
        secondary: Option<Arc<SecretScope>>,
    ) -> Self {
        let secondary = match (&primary, secondary) {
            (Some(first), Some(second)) if Arc::ptr_eq(first, &second) => None,
            (_, other) => other,
        };
        let mut scopes = Self {
            primary,
            secondary,
            environment: None,
            short_environment: None,
            merged: Arc::new(OnceLock::new()),
        };
        scopes.collect_short_scope_values();
        scopes
    }

    /// The request's attached secret scope, when one was provided.
    ///
    /// This is the active profile's `.env` scope as far as the terminal is
    /// concerned: worker-limits resolution and redaction both treat it as the
    /// request's own configuration.
    pub(crate) fn request_scope(&self) -> Option<&SecretScope> {
        self.primary.as_deref()
    }

    /// Attach the request's explicit environment values as redaction sources.
    ///
    /// Only sensitive keys and sensitive values are retained, and 4-5 byte
    /// values under sensitive keys are merged into the short-value set. This
    /// must be called before `self` (or any scope built from it) is cloned:
    /// clones share the merged-scope snapshot, so a clone taken first would
    /// keep the empty-environment view and never see these values.
    pub(crate) fn with_env_values(mut self, env: &BTreeMap<String, String>) -> Self {
        let mut environment = SecretScope::in_memory();
        let mut short_values = Vec::new();
        let mut has_values = false;
        for (index, (key, value)) in env.iter().enumerate() {
            if !is_sensitive_env_key(key) && !has_sensitive_env_value(value) {
                continue;
            }
            if (4..6).contains(&value.len()) && !value.contains('\0') {
                short_values.push(value.clone());
            } else {
                has_values |= insert_redaction_value(&mut environment, index, value);
            }
        }
        if has_values {
            self.environment = Some(Arc::new(environment));
        }
        self.merged = Arc::new(OnceLock::new());
        self.merge_short_environment(short_values);
        self
    }

    /// Collect 4-5 byte values stored under sensitive keys in the attached
    /// secret scopes.
    ///
    /// Values this short are too brief for value-based redaction, so a `PIN`
    /// or `OTP` configured through `req.secrets` or
    /// [`LocalTerminal::with_secrets`] would otherwise survive unredacted even
    /// though the same key in `req.env` is replaced. Sensitive keys use the
    /// same classifier as [`Self::with_env_values`].
    fn collect_short_scope_values(&mut self) {
        let mut short_values = Vec::new();
        for scope in [&self.primary, &self.secondary].into_iter().flatten() {
            for key in scope.keys() {
                if !is_sensitive_env_key(&key) {
                    continue;
                }
                if let Some(value) = scope.get_respecting_empty(&key)
                    && (4..6).contains(&value.len())
                    && !value.contains('\0')
                {
                    short_values.push(value.as_str().to_owned());
                }
            }
        }
        self.merge_short_environment(short_values);
    }

    /// Merge additional 4-5 byte sensitive values into `short_environment`,
    /// keeping the longest-first ordering that prevents a short value from
    /// chopping a longer one mid-run.
    fn merge_short_environment(&mut self, additional: Vec<String>) {
        if additional.is_empty() && self.short_environment.is_none() {
            return;
        }
        let mut merged = self
            .short_environment
            .iter()
            .flat_map(|values| values.0.iter().cloned())
            .collect::<Vec<_>>();
        merged.extend(additional);
        if merged.is_empty() {
            return;
        }
        merged.sort_by(|left, right| right.len().cmp(&left.len()).then_with(|| left.cmp(right)));
        merged.dedup();
        self.short_environment = Some(Arc::new(ShortEnvironmentValues(merged)));
    }

    pub(crate) fn redact(&self, text: &str) -> String {
        hide_as_read(text, |part| {
            let redacted = Redactor::redact_text(part, self.merged_scope());
            self.redact_short_environment(redacted)
        })
    }

    fn redact_configured(&self, text: &str) -> String {
        let redacted = self
            .merged_scope()
            .map_or_else(|| text.to_owned(), |scope| scope.redact(text));
        self.redact_short_environment(redacted)
    }

    fn redact_short_environment(&self, mut text: String) -> String {
        for value in self
            .short_environment
            .iter()
            .flat_map(|values| values.0.iter())
        {
            if value.is_empty() {
                continue;
            }
            let placeholders = text
                .match_indices(REDACTED_PLACEHOLDER)
                .map(|(start, placeholder)| (start, start.saturating_add(placeholder.len())))
                .collect::<Vec<_>>();
            let mut replacements = Vec::new();
            for (match_start, matched) in text.match_indices(value.as_str()) {
                let match_end = match_start.saturating_add(matched.len());
                if placeholders
                    .iter()
                    .any(|&(start, end)| match_start >= start && match_end <= end)
                {
                    continue;
                }
                let mut start = match_start;
                let mut end = match_end;
                for &(placeholder_start, placeholder_end) in &placeholders {
                    if start < placeholder_end && placeholder_start < end {
                        start = start.min(placeholder_start);
                        end = end.max(placeholder_end);
                    }
                }
                replacements.push((start, end));
            }
            replacements.sort_unstable();
            let mut merged: Vec<(usize, usize)> = Vec::new();
            for (start, end) in replacements {
                if let Some((_, previous_end)) = merged.last_mut()
                    && start < *previous_end
                {
                    *previous_end = (*previous_end).max(end);
                } else {
                    merged.push((start, end));
                }
            }
            if merged.is_empty() {
                continue;
            }
            let mut redacted = String::with_capacity(text.len());
            let mut cursor = 0_usize;
            for (start, end) in merged {
                let Some(prefix) = text.get(cursor..start) else {
                    continue;
                };
                redacted.push_str(prefix);
                redacted.push_str(REDACTED_PLACEHOLDER);
                cursor = end;
            }
            if let Some(tail) = text.get(cursor..) {
                redacted.push_str(tail);
            }
            text = redacted;
        }
        text
    }

    fn scopes(&self) -> impl Iterator<Item = &Arc<SecretScope>> {
        [&self.primary, &self.secondary, &self.environment]
            .into_iter()
            .flatten()
    }

    fn merged_scope(&self) -> Option<&SecretScope> {
        self.merged
            .get_or_init(|| self.build_merged_scope())
            .as_ref()
    }

    /// Snapshot every attached scope and the process-environment fallback
    /// exactly once. The merged scope is an isolated in-memory scope, so later
    /// redaction calls cannot rescan `std::env` per output line.
    fn build_merged_scope(&self) -> Option<SecretScope> {
        let mut merged = SecretScope::in_memory();
        let mut index = 0_usize;
        let mut has_values = false;
        for scope in self.scopes() {
            for key in scope.keys() {
                if let Some(value) = scope.get_respecting_empty(&key) {
                    has_values |= insert_redaction_value(&mut merged, index, value.as_str());
                    index = index.saturating_add(1);
                }
            }
        }
        if self
            .scopes()
            .any(|scope| scope.allows_process_env_fallback())
        {
            for (key, value) in std::env::vars_os() {
                let key = key.to_string_lossy();
                let value = value.to_string_lossy();
                if is_known_env_secret_key(&key)
                    || is_sensitive_env_key(&key)
                    || has_sensitive_env_value(&value)
                {
                    has_values |= insert_redaction_value(&mut merged, index, &value);
                    index = index.saturating_add(1);
                }
            }
        }
        has_values.then_some(merged)
    }

    fn clamp_split(&self, text: &str, split: usize) -> usize {
        let mut clamped = self.merged_scope().map_or_else(
            || text.floor_char_boundary(split.min(text.len())),
            |scope| scope.clamp_split_for_secrets(text, split),
        );
        loop {
            let previous = clamped;
            for secret in self
                .short_environment
                .iter()
                .flat_map(|values| values.0.iter())
                .filter(|secret| !secret.is_empty())
            {
                for (start, _) in text.match_indices(secret.as_str()) {
                    let end = start.saturating_add(secret.len());
                    if start < clamped && end > clamped {
                        clamped = text.floor_char_boundary(start);
                    }
                }
                if clamped == 0 {
                    break;
                }
            }
            if clamped == previous {
                return clamped;
            }
        }
    }

    fn scan_properties(&self) -> SecretScanProperties {
        let mut props = SecretScanProperties::default();
        if let Some(scope) = self.merged_scope() {
            props.max_len = scope.max_secret_len();
            for key in scope.keys() {
                let Some(value) = scope.get(&key) else {
                    continue;
                };
                props.has_multiline |= value.contains('\n');
                props.has_whitespace |= value.bytes().any(|byte| byte.is_ascii_whitespace());
            }
        }
        for value in self
            .short_environment
            .iter()
            .flat_map(|values| values.0.iter())
        {
            props.max_len = props.max_len.max(value.len());
            props.has_multiline |= value.contains('\n');
            props.has_whitespace |= value.bytes().any(|byte| byte.is_ascii_whitespace());
        }
        props
    }
}

fn is_sensitive_env_key(key: &str) -> bool {
    const MARKERS: &[&str] = &[
        "SECRET",
        "TOKEN",
        "KEY",
        "PASS",
        "PWD",
        "AUTH",
        "CRED",
        "COOKIE",
        "BEARER",
        "PRIVATE",
        "SIGNING",
        "ENCRYPT",
        "JWT",
        "DSN",
        "CERT",
        "WEBHOOK",
        "OAUTH",
        "SESSION",
        "DATABASE_URL",
        "DB_URL",
        "REDIS_URL",
        "MONGO",
        "POSTGRES",
        "MYSQL",
        "AMQP",
        "CONN_STR",
        "CONNECTION_STRING",
        "PIN",
        "OTP",
        "SEED",
        "MNEMONIC",
        "RECOVERY",
        "LICENSE",
        "SIGNATURE",
        "HMAC",
        "SALT",
        "PEPPER",
    ];

    let normalized = key.to_ascii_uppercase();
    if matches!(normalized.as_str(), "PWD" | "OLDPWD") {
        return false;
    }
    is_known_env_secret_key(key) || MARKERS.iter().any(|marker| normalized.contains(marker))
}

fn has_sensitive_env_value(value: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "sk-",
        "ghp_",
        "github_pat_",
        "gho_",
        "ghu_",
        "ghs_",
        "ghr_",
        "glpat-",
        "xox",
        "akia",
        "asia",
        "aiza",
        "eyj",
        "bearer ",
        "-----begin ",
    ];
    let value = value.trim_start().to_ascii_lowercase();
    PREFIXES.iter().any(|prefix| value.starts_with(prefix))
        || (value.contains("://") && value.contains('@'))
}

fn insert_redaction_value(scope: &mut SecretScope, index: usize, value: &str) -> bool {
    value.len() >= 6
        && !value.contains('\0')
        && scope
            .set(&format!("HERMES_REDACTION_{index}"), value)
            .is_ok()
}

/// Default trailing overlap retained across forced single-line redaction flushes.
///
/// Covers built-in credential shapes, long JWTs, RSA PEM keys, and process-env
/// fallback secrets even when a line carries no newline or whitespace boundary.
const DEFAULT_REDACT_OVERLAP: usize = 8 * 1024;

/// Maximum per-stream trailing overlap regardless of configured secret lengths.
const MAX_REDACT_OVERLAP: usize = 256 * 1024;

/// Minimum pending bytes before a single incomplete line triggers an overflow flush.
const DEFAULT_REDACT_FLUSH_THRESHOLD: usize = 32 * 1024;

/// Hard ceiling for the pending-line flush threshold, independent of how large
/// a configured secret value claims to be. A secret longer than this window is
/// never buffered whole: its arriving prefix is discarded with a single
/// `[REDACTED]` emission and its continuation bytes are dropped on arrival.
const MAX_REDACT_FLUSH_THRESHOLD: usize = 2 * MAX_REDACT_OVERLAP;

/// Maximum raw slice appended per iteration so oversized pushes stay bounded.
const REDACT_CHUNK_SIZE: usize = 8192;

/// Bytes retained while looking for the end of an oversized incomplete PEM block.
const PEM_END_LOOKBEHIND: usize = 128;

/// Placeholder emitted by [`Redactor`] and [`SecretScope`].
const REDACTED_PLACEHOLDER: &str = "[REDACTED]";

/// Whether the facing edges of a capture cut contain only part of a mask.
pub(crate) fn redaction_mask_crosses_cut(head: &str, tail: &str) -> bool {
    (2..REDACTED_PLACEHOLDER.len()).any(|length| {
        REDACTED_PLACEHOLDER
            .get(..length)
            .is_some_and(|prefix| head.ends_with(prefix))
            || REDACTED_PLACEHOLDER
                .get(REDACTED_PLACEHOLDER.len().saturating_sub(length)..)
                .is_some_and(|suffix| tail.starts_with(suffix))
    })
}

#[derive(Debug, Default, Clone, Copy)]
struct SecretScanProperties {
    max_len: usize,
    has_multiline: bool,
    has_whitespace: bool,
}

/// Discard state for spans that must never reach the output as raw bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
enum DiscardState {
    /// Pending bytes are redacted normally.
    Idle,
    /// Raw bytes are dropped until the full LIFO PEM stack closes, or EOF when
    /// an incomplete, malformed, or over-deep marker makes recovery unsafe.
    Discarding { stack: Option<Vec<Vec<u8>>> },
    /// Raw bytes are dropped until a pinned number of continuation bytes of an
    /// oversized configured secret has been consumed. The pinned count is an
    /// upper bound on the secret's remaining bytes, so the discard never stops
    /// short of the secret's end and no fragment can surface.
    DiscardingSecret { remaining: usize },
}

/// Bounded-memory streaming redactor applied *before* output truncation.
///
/// Complete lines are redacted as units (holding open PEM blocks and dangling
/// assignment/bearer prefixes until closed when possible). Single lines that
/// exceed the flush threshold are flushed in bounded steps while retaining a
/// trailing overlap window sized to the longest configured secret, bounded below
/// by [`DEFAULT_REDACT_OVERLAP`] and above by [`MAX_REDACT_OVERLAP`]. Split points
/// are additionally clamped by active secret values so chunk or byte-budget
/// boundaries cannot leak secret fragments. When the whole pending text is a
/// proper prefix of a configured secret longer than the flush window, the
/// secret is still arriving: the stream then emits `[REDACTED]` once and
/// discards the pinned continuation bytes instead of emitting any raw prefix.
pub(crate) struct RedactingStream {
    secrets: RedactScopes,
    overlap_bytes: usize,
    flush_threshold: usize,
    max_secret_len: usize,
    has_multiline_secret: bool,
    has_whitespace_secret: bool,
    pending: Vec<u8>,
    line_context: Option<String>,
    in_redacted_token: bool,
    discard_state: DiscardState,
}

impl std::fmt::Debug for RedactingStream {
    /// Pending bytes can hold uncleared secret material, so they are rendered
    /// as a placeholder that reports only their count.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RedactingStream")
            .field("secrets", &self.secrets)
            .field("overlap_bytes", &self.overlap_bytes)
            .field("flush_threshold", &self.flush_threshold)
            .field("max_secret_len", &self.max_secret_len)
            .field("has_multiline_secret", &self.has_multiline_secret)
            .field("has_whitespace_secret", &self.has_whitespace_secret)
            .field(
                "pending",
                &format_args!("[REDACTED; {} bytes]", self.pending.len()),
            )
            .field("line_context", &self.line_context.as_ref().map(String::len))
            .field("in_redacted_token", &self.in_redacted_token)
            .field("discard_state", &self.discard_state)
            .finish()
    }
}

impl RedactingStream {
    pub(crate) fn new(secrets: RedactScopes) -> Self {
        let props = secrets.scan_properties();
        let overlap_bytes = DEFAULT_REDACT_OVERLAP
            .max(props.max_len)
            .min(MAX_REDACT_OVERLAP);
        // The threshold must also exceed the longest configured secret
        // (including its encoded variants): while a still-arriving secret
        // streams in, the whole pending buffer can be a proper prefix of that
        // secret, so flushing any earlier would force a split inside secret
        // material. Pending memory is capped so an arbitrarily large configured
        // value cannot force unbounded retention, and a secret longer than the
        // cap is handled by discarding its continuation instead of buffering.
        let flush_threshold = overlap_bytes
            .saturating_mul(2)
            .max(DEFAULT_REDACT_FLUSH_THRESHOLD)
            .max(props.max_len.saturating_add(REDACT_CHUNK_SIZE))
            .min(MAX_REDACT_FLUSH_THRESHOLD);
        Self {
            secrets,
            overlap_bytes,
            flush_threshold,
            max_secret_len: props.max_len,
            has_multiline_secret: props.has_multiline,
            has_whitespace_secret: props.has_whitespace,
            pending: Vec::new(),
            line_context: None,
            in_redacted_token: false,
            discard_state: DiscardState::Idle,
        }
    }

    pub(crate) const fn is_empty(&self) -> bool {
        self.pending.is_empty() && matches!(&self.discard_state, DiscardState::Idle)
    }

    pub(crate) fn clear(&mut self) {
        self.pending.clear();
        self.pending.shrink_to_fit();
        self.line_context = None;
        self.in_redacted_token = false;
        self.discard_state = DiscardState::Idle;
    }

    /// Feed raw bytes into the stream, invoking `emit` with already-redacted
    /// UTF-8 slices. Returning `false` from `emit` stops further processing and
    /// releases the internal staging buffer immediately.
    pub(crate) fn push(&mut self, bytes: &[u8], mut emit: impl FnMut(&str) -> bool) {
        for mut sub in bytes.chunks(REDACT_CHUNK_SIZE) {
            sub = self.take_discarding_secret_bytes(sub);
            if sub.is_empty() {
                continue;
            }
            if matches!(self.discard_state, DiscardState::Discarding { .. }) {
                if !self.discard_pem_bytes(sub) {
                    continue;
                }
                if !self.pending.is_empty()
                    && (!self.flush_newline(&mut emit) || !self.flush_overflow(&mut emit))
                {
                    self.clear();
                    return;
                }
                continue;
            }
            if self.in_redacted_token {
                let Some(delim) = sub
                    .iter()
                    .position(|byte| is_redacted_token_delimiter(*byte))
                else {
                    continue;
                };
                self.in_redacted_token = false;
                sub = &sub[delim..];
            }
            self.pending.extend_from_slice(sub);
            if !self.flush_newline(&mut emit) || !self.flush_overflow(&mut emit) {
                self.clear();
                return;
            }
        }
    }

    /// Redact and emit any remaining buffered bytes at end-of-stream.
    pub(crate) fn finish(&mut self, mut emit: impl FnMut(&str)) {
        if !matches!(self.discard_state, DiscardState::Idle) {
            self.clear();
            return;
        }
        if self.pending.is_empty() {
            self.in_redacted_token = false;
            return;
        }
        let redacted = self.finish_preview();
        self.clear();
        if !redacted.is_empty() {
            emit(&redacted);
        }
    }

    /// Redact already rendered output once more with this stream's scopes.
    ///
    /// Used on the final bounded text after the capture buffer has removed
    /// terminal escape sequences, which can join a credential the child had
    /// split across those sequences back into one matching value.
    pub(crate) fn redact_complete(&self, text: &str) -> String {
        let redacted = self.secrets.redact(text);
        if let Some(at) = redacted.find(TRUNCATION_MARKER) {
            let tail_start = at.saturating_add(TRUNCATION_MARKER.len());
            let head = redacted.get(..at).unwrap_or_default();
            let tail = redacted.get(tail_start..).unwrap_or_default();
            if redaction_mask_crosses_cut(head, tail) {
                return join_cut(head, TRUNCATION_MARKER, tail, true, str::to_owned);
            }
        }
        redacted
    }

    /// Redact any remaining buffered bytes without consuming them.
    pub(crate) fn finish_preview(&self) -> String {
        if self.pending.is_empty() || !matches!(self.discard_state, DiscardState::Idle) {
            return String::new();
        }
        let raw = String::from_utf8_lossy(&self.pending);
        match pem_status(raw.as_bytes()) {
            PemStatus::ClearAbove(_) => self.redact_with_pem(&raw),
            PemStatus::Unclosed { begin, .. } | PemStatus::UnclosedFailClosed { begin } => {
                let mut redacted = self.redact_with_pem(&raw[..begin]);
                redacted.push_str(REDACTED_PLACEHOLDER);
                redacted
            }
        }
    }

    /// Redact a continuation under a syntactically complete artificial prefix.
    /// Cookie continuations may begin in the middle of a value, so `a=` keeps
    /// both that value and every later pair inside the header redaction span.
    fn redact_current_with_context(&self, text: &str, use_line_context: bool) -> String {
        if text.is_empty() {
            return String::new();
        }
        if !use_line_context {
            return self.secrets.redact(text);
        }
        let Some(context) = self.line_context.as_deref() else {
            return self.secrets.redact(text);
        };
        // An overflow tail can retain the prefix that supplied `line_context`.
        // Seeding it again can consume the repeated scheme or assignment instead
        // of the real value, and can strip an already-redacted header's mask.
        if text
            .get(..context.len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(context))
        {
            return self.secrets.redact(text);
        }
        let redaction_context = match context {
            "Cookie: " => "Cookie: a=",
            "Set-Cookie: " => "Set-Cookie: a=",
            _ => context,
        };
        let mut combined =
            String::with_capacity(redaction_context.len().saturating_add(text.len()));
        combined.push_str(redaction_context);
        combined.push_str(text);
        let redacted = self.secrets.redact(&combined);
        let redacted_context = self.secrets.redact(redaction_context);
        redacted.strip_prefix(&redacted_context).map_or_else(
            || REDACTED_PLACEHOLDER.to_owned(),
            |suffix| {
                if suffix.is_empty() && redacted_context != redaction_context {
                    REDACTED_PLACEHOLDER.to_owned()
                } else {
                    suffix.to_owned()
                }
            },
        )
    }

    /// Remember only credential syntax after emitting a fragment. Physical
    /// newlines reset the context, while a long line never needs to be retained
    /// in full merely so a later `sid=` or opaque `api-key` value is recognized.
    fn note_emitted(&mut self, emitted: &str) {
        let last_line = if let Some((_, suffix)) = emitted.rsplit_once('\n') {
            self.line_context = None;
            suffix
        } else {
            emitted
        };
        if self.line_context.is_none() {
            self.line_context = secret_line_context(last_line);
        }
    }

    /// Redact closed LIFO private-key PEM blocks as atomic spans before
    /// delegating non-PEM segments to the regex and scope redactors so nested
    /// or malformed inner `END` markers can never split a private-key block.
    fn redact_with_pem(&self, text: &str) -> String {
        self.redact_with_pem_using_context(text, true)
    }

    /// Variant that can redact the raw first overflow fragment without seeding
    /// it with the context just extracted from that same fragment.
    fn redact_with_pem_using_context(&self, text: &str, use_line_context: bool) -> String {
        let spans = closed_private_pem_spans(text.as_bytes());
        if spans.is_empty() {
            return self.redact_current_with_context(text, use_line_context);
        }
        let mut redacted = String::with_capacity(text.len());
        let mut cursor = 0_usize;
        for (start, end) in spans {
            if let Some(prefix) = text.get(cursor..start) {
                redacted.push_str(&self.redact_current_with_context(prefix, use_line_context));
            }
            redacted.push_str(REDACTED_PLACEHOLDER);
            cursor = end;
        }
        if let Some(tail) = text.get(cursor..) {
            redacted.push_str(&self.redact_current_with_context(tail, use_line_context));
        }
        redacted
    }

    /// Scan a discarded PEM span with the same bounded LIFO marker rules as
    /// `pem_status`. On the outermost close, retain only bytes following the
    /// marker in `pending` and return `true` so normal redaction can resume.
    fn discard_pem_bytes(&mut self, sub: &[u8]) -> bool {
        if matches!(self.discard_state, DiscardState::Discarding { stack: None }) {
            self.pending.clear();
            return false;
        }
        self.pending.extend_from_slice(sub);
        let DiscardState::Discarding { stack: Some(stack) } = &mut self.discard_state else {
            return false;
        };
        match scan_discard_pem(&self.pending, stack) {
            DiscardPemScan::Closed(marker_end) => {
                self.pending.drain(..marker_end);
                self.discard_state = DiscardState::Idle;
                true
            }
            DiscardPemScan::FailClosed => {
                self.pending.clear();
                self.discard_state = DiscardState::Discarding { stack: None };
                false
            }
            DiscardPemScan::Open(retain_from) => {
                let pending_len = self.pending.len();
                let bounded_start = pending_len.saturating_sub(PEM_END_LOOKBEHIND);
                let drain = retain_from.max(bounded_start).min(pending_len);
                self.pending.drain(..drain);
                false
            }
        }
    }

    /// Consume `sub` against an active oversized-secret discard, returning the
    /// residual bytes to process normally once the pinned count expires.
    ///
    /// The count is an upper bound on the arriving secret's remaining bytes, so
    /// every dropped byte is potential secret material and the discard can only
    /// over-shoot, never stop short.
    fn take_discarding_secret_bytes<'sub>(&mut self, sub: &'sub [u8]) -> &'sub [u8] {
        let DiscardState::DiscardingSecret { remaining } = &mut self.discard_state else {
            return sub;
        };
        let taken = (*remaining).min(sub.len());
        *remaining -= taken;
        let residual = &sub[taken..];
        if *remaining == 0 {
            self.discard_state = DiscardState::Idle;
        }
        residual
    }

    /// Return the continuation byte count to discard when `text` is a proper
    /// prefix of a configured secret that is still arriving across the flush
    /// boundary, or `None` when `text` is not secret-bearing.
    ///
    /// A configured secret longer than the flush window cannot be buffered
    /// whole, so its arrival is split across flushes. Redaction only matches
    /// complete occurrences, which would let `flush_overflow` emit the raw
    /// prefix as unchanged text. Detecting the split and pinning the
    /// continuation keeps every fragment out of the output while memory stays
    /// bounded by a single counter.
    fn oversized_secret_continuation(&self, text: &str) -> Option<usize> {
        // Even a threefold percent-encoded expansion cannot cover all of
        // `text`, so no whole-text prefix match is possible and this scan can
        // be skipped entirely.
        if self.max_secret_len.saturating_mul(3) <= text.len() {
            return None;
        }
        // The scope clamp covers raw and encoded variants: a split at the very
        // end of `text` collapses to 0 only when the whole text matches a
        // prefix of one variant.
        if self.secrets.clamp_split(text, text.len()) != 0 {
            return None;
        }
        // A complete occurrence would already have been redacted, so an
        // unchanged redaction proves the text is a proper prefix still awaiting
        // its tail.
        if self.secrets.redact(text) != text {
            return None;
        }
        // Pin the longest continuation among every raw and encoded variant
        // that matches the pending prefix. A percent-encoded form can be
        // longer than the raw secret, so using only raw lengths would stop the
        // discard early and leak its encoded suffix bytes as ordinary output.
        let matching = self
            .secrets
            .merged_scope()
            .and_then(|scope| scope.max_secret_variant_continuation(text));
        Some(matching.unwrap_or_else(|| self.max_secret_len.saturating_sub(text.len())))
    }

    fn flush_newline(&mut self, emit: &mut impl FnMut(&str) -> bool) -> bool {
        if self.has_multiline_secret {
            return true;
        }
        let Some(last_nl) = self.pending.iter().rposition(|&byte| byte == b'\n') else {
            return true;
        };
        let mut cut = last_nl.saturating_add(1);
        let mut pem_clear_above = usize::MAX;
        while cut > 0 {
            if cut < pem_clear_above {
                match pem_status(&self.pending[..cut]) {
                    PemStatus::ClearAbove(floor) => pem_clear_above = floor,
                    PemStatus::Unclosed { begin, .. } | PemStatus::UnclosedFailClosed { begin } => {
                        let Some(prev_nl) = self.pending[..begin]
                            .iter()
                            .rposition(|&byte| byte == b'\n')
                        else {
                            return true;
                        };
                        cut = prev_nl.saturating_add(1);
                        pem_clear_above = usize::MAX;
                        continue;
                    }
                }
            }
            if let Some(prefix_start) = pending_secret_prefix_start(&self.pending[..cut]) {
                let Some(prev_nl) = self.pending[..prefix_start]
                    .iter()
                    .rposition(|&byte| byte == b'\n')
                else {
                    return true;
                };
                cut = prev_nl.saturating_add(1);
                continue;
            }
            let prefix = String::from_utf8_lossy(&self.pending[..cut]);
            let redacted = self.redact_with_pem(&prefix);
            self.note_emitted(&redacted);
            self.pending.drain(..cut);
            return redacted.is_empty() || emit(&redacted);
        }
        true
    }

    fn flush_overflow(&mut self, emit: &mut impl FnMut(&str) -> bool) -> bool {
        if self.pending.len() < self.flush_threshold {
            return true;
        }
        let valid_len = trim_trailing_incomplete_utf8(&self.pending).len();
        if valid_len == 0 {
            return true;
        }
        let trailing_utf8 = self.pending[valid_len..].to_vec();
        let text = String::from_utf8_lossy(&self.pending[..valid_len]).into_owned();
        let continuing_line = self.line_context.is_some();
        if !continuing_line {
            // Capture the raw header before redaction can replace its only copy.
            self.line_context = secret_line_context(&text);
        }
        match pem_status(text.as_bytes()) {
            PemStatus::Unclosed { begin, stack } => {
                let Some(raw_prefix) = text.get(..begin) else {
                    return false;
                };
                let mut redacted = self.redact_with_pem_using_context(raw_prefix, continuing_line);
                redacted.push_str(REDACTED_PLACEHOLDER);
                self.clear();
                self.discard_state = DiscardState::Discarding { stack };
                return emit(&redacted);
            }
            PemStatus::UnclosedFailClosed { begin } => {
                let Some(raw_prefix) = text.get(..begin) else {
                    return false;
                };
                let mut redacted = self.redact_with_pem_using_context(raw_prefix, continuing_line);
                redacted.push_str(REDACTED_PLACEHOLDER);
                self.clear();
                self.discard_state = DiscardState::Discarding { stack: None };
                return emit(&redacted);
            }
            PemStatus::ClearAbove(_) => {}
        }
        // A configured secret longer than the flush window can still be
        // arriving: the whole pending text may be a proper prefix of its raw
        // or encoded form, which every redaction below would leave unchanged
        // and emit raw. Fail closed instead: emit the placeholder once, drop
        // the secret-bearing span, and discard the pinned continuation bytes.
        if let Some(remaining) = self.oversized_secret_continuation(&text) {
            self.clear();
            self.discard_state = DiscardState::DiscardingSecret { remaining };
            return emit(REDACTED_PLACEHOLDER);
        }
        let proposed = text.floor_char_boundary(text.len().saturating_sub(self.overlap_bytes));
        let mut keep_start = self.secrets.clamp_split(&text, proposed);

        // Hard bound on retained bytes for oversized texts: `clamp_split`
        // retreats to 0 when a secret value crossing the proposed split
        // starts at the first byte, which would make the tail-independent
        // path below retain the entire text and let `pending` grow without
        // bound on unbroken output. Floor the split so at most
        // MAX_REDACT_OVERLAP bytes are retained. Splitting there may bisect
        // a secret, but every emission path below then stays redaction-safe:
        // raw emission is rejected because the redacted form no longer
        // starts with the raw prefix, and the whitespace and redacted paths
        // emit only `redact`-ed content.
        if text.len() > MAX_REDACT_OVERLAP && keep_start == 0 {
            keep_start = text.floor_char_boundary(text.len() - MAX_REDACT_OVERLAP);
        }

        if !self.has_whitespace_secret
            && let Some(cut) = find_safe_whitespace_cut(&text, keep_start, self.overlap_bytes)
        {
            let redacted = self.redact_with_pem_using_context(&text[..cut], continuing_line);
            self.note_emitted(&redacted);
            self.replace_pending(&text.as_bytes()[cut..], &trailing_utf8);
            return redacted.is_empty() || emit(&redacted);
        }

        // Roll back before testing tail independence so the separately redacted
        // tail retains the same assignment or authorization context.
        while keep_start > 0 {
            let Some(prefix) = text.as_bytes().get(..keep_start) else {
                break;
            };
            let Some(prefix_start) = pending_secret_prefix_start(prefix) else {
                break;
            };
            if prefix_start >= keep_start {
                break;
            }
            if prefix_start == 0 && text.len() > MAX_REDACT_OVERLAP {
                break;
            }
            keep_start = text.floor_char_boundary(prefix_start);
        }

        let raw_prefix = &text[..keep_start];
        let raw_tail = &text[keep_start..];
        let redacted = self.redact_with_pem_using_context(&text, continuing_line);
        let tail_independent = redacted == text
            || (redacted.starts_with(raw_prefix)
                && redacted.get(keep_start..) == Some(self.redact_with_pem(raw_tail).as_str()));
        if tail_independent {
            self.note_emitted(raw_prefix);
            let keep_going = raw_prefix.is_empty() || emit(raw_prefix);
            self.replace_pending(raw_tail.as_bytes(), &trailing_utf8);
            return keep_going;
        }

        if has_trailing_redaction(&text, &redacted)
            && self.secrets.redact_configured(&text) != redacted
        {
            self.in_redacted_token = true;
        }
        let mut emit_len =
            redacted.floor_char_boundary(redacted.len().saturating_sub(self.overlap_bytes));
        while emit_len > 0 {
            let Some(prefix) = redacted.as_bytes().get(..emit_len) else {
                break;
            };
            let Some(prefix_start) = pending_secret_prefix_start(prefix) else {
                break;
            };
            if prefix_start >= emit_len {
                break;
            }
            if prefix_start == 0 && redacted.len() > MAX_REDACT_OVERLAP {
                break;
            }
            emit_len = redacted.floor_char_boundary(prefix_start);
        }
        if let Some(emitted) = redacted.get(..emit_len) {
            self.note_emitted(emitted);
        }
        let keep_going = emit_len == 0 || emit(&redacted[..emit_len]);
        self.replace_pending(&redacted.as_bytes()[emit_len..], &trailing_utf8);
        keep_going
    }

    fn replace_pending(&mut self, tail: &[u8], trailing_utf8: &[u8]) {
        self.pending.clear();
        self.pending.extend_from_slice(tail);
        self.pending.extend_from_slice(trailing_utf8);
    }
}

fn label_contains_private_key(label: &[u8]) -> bool {
    const NEEDLE: &[u8] = b"PRIVATE KEY";
    label
        .windows(NEEDLE.len())
        .any(|window| window.eq_ignore_ascii_case(NEEDLE))
}

/// Collect top-level LIFO-closed PEM spans containing a private-key label so
/// `RedactingStream` redacts them atomically without being split by nested or
/// malformed inner `END` markers.
fn closed_private_pem_spans(bytes: &[u8]) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut cursor = 0_usize;
    let mut stack: Vec<(usize, &[u8])> = Vec::new();
    let mut has_private_key = false;
    while cursor < bytes.len() {
        let Some(tail) = bytes.get(cursor..) else {
            break;
        };
        let Some(offset) = find_bytes(tail, PEM_DASHES) else {
            break;
        };
        let marker = cursor.saturating_add(offset);
        let Some(marker_tail) = bytes.get(marker..) else {
            break;
        };
        if marker_tail.starts_with(PEM_BEGIN) {
            match pem_marker_label(bytes, marker.saturating_add(PEM_BEGIN.len())) {
                PemLabelScan::Complete(label, marker_end) => {
                    if stack.len() >= MAX_PEM_NESTING {
                        break;
                    }
                    if label_contains_private_key(label) {
                        has_private_key = true;
                    }
                    stack.push((marker, label));
                    cursor = marker_end;
                }
                PemLabelScan::Overlong => break,
                PemLabelScan::Incomplete => {
                    if let Some(next) = incomplete_pem_marker_resume(bytes, marker) {
                        cursor = next;
                    } else {
                        break;
                    }
                }
            }
        } else if marker_tail.starts_with(PEM_END) {
            match pem_marker_label(bytes, marker.saturating_add(PEM_END.len())) {
                PemLabelScan::Complete(label, marker_end) => {
                    if stack
                        .last()
                        .is_some_and(|&(_, top_label)| top_label == label)
                        && let Some((begin, _)) = stack.pop()
                        && stack.is_empty()
                    {
                        if has_private_key {
                            spans.push((begin, marker_end));
                        }
                        has_private_key = false;
                    }
                    cursor = marker_end;
                }
                PemLabelScan::Overlong | PemLabelScan::Incomplete => {
                    if let Some(next) = incomplete_pem_marker_resume(bytes, marker) {
                        cursor = next;
                    } else {
                        break;
                    }
                }
            }
        } else if bytes
            .get(marker.saturating_add(PEM_DASHES.len()))
            .is_some_and(|&byte| byte == b'-')
        {
            cursor = marker.saturating_add(1);
        } else {
            cursor = marker.saturating_add(PEM_DASHES.len());
        }
    }
    spans
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|win| win == needle)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DiscardPemScan {
    Open(usize),
    Closed(usize),
    FailClosed,
}

/// Continue a LIFO PEM scan after overflow, returning either the suffix to
/// retain, the end of the outermost close, or a fail-closed transition.
fn scan_discard_pem(bytes: &[u8], stack: &mut Vec<Vec<u8>>) -> DiscardPemScan {
    let mut cursor = 0_usize;
    while cursor < bytes.len() {
        let Some(tail) = bytes.get(cursor..) else {
            return DiscardPemScan::Open(bytes.len());
        };
        let Some(offset) = find_bytes(tail, PEM_DASHES) else {
            let trailing_dashes = tail
                .iter()
                .rev()
                .take(PEM_DASHES.len().saturating_sub(1))
                .take_while(|&&byte| byte == b'-')
                .count();
            return DiscardPemScan::Open(
                cursor.saturating_add(tail.len().saturating_sub(trailing_dashes)),
            );
        };
        let marker = cursor.saturating_add(offset);
        let Some(marker_tail) = bytes.get(marker..) else {
            return DiscardPemScan::Open(marker.min(bytes.len()));
        };
        if marker_tail.starts_with(PEM_BEGIN) {
            match pem_marker_label(bytes, marker.saturating_add(PEM_BEGIN.len())) {
                PemLabelScan::Complete(label, marker_end) => {
                    if stack.len() >= MAX_PEM_NESTING {
                        return DiscardPemScan::FailClosed;
                    }
                    stack.push(label.to_vec());
                    cursor = marker_end;
                }
                PemLabelScan::Overlong => return DiscardPemScan::FailClosed,
                PemLabelScan::Incomplete => {
                    if let Some(next) = incomplete_pem_marker_resume(bytes, marker) {
                        cursor = next;
                    } else {
                        return DiscardPemScan::Open(marker);
                    }
                }
            }
        } else if marker_tail.starts_with(PEM_END) {
            match pem_marker_label(bytes, marker.saturating_add(PEM_END.len())) {
                PemLabelScan::Complete(label, marker_end) => {
                    if stack.last().is_some_and(|top| top.as_slice() == label) {
                        let _ = stack.pop();
                        if stack.is_empty() {
                            return DiscardPemScan::Closed(marker_end);
                        }
                    }
                    cursor = marker_end;
                }
                PemLabelScan::Overlong | PemLabelScan::Incomplete => {
                    if let Some(next) = incomplete_pem_marker_resume(bytes, marker) {
                        cursor = next;
                    } else {
                        return DiscardPemScan::Open(marker);
                    }
                }
            }
        } else if is_partial_pem_begin_prefix(marker_tail) || is_partial_pem_end_prefix(marker_tail)
        {
            return DiscardPemScan::Open(marker);
        } else if bytes
            .get(marker.saturating_add(PEM_DASHES.len()))
            .is_some_and(|&byte| byte == b'-')
        {
            cursor = marker.saturating_add(1);
        } else {
            cursor = marker.saturating_add(PEM_DASHES.len());
        }
    }
    DiscardPemScan::Open(bytes.len())
}

/// Return whether a byte ends a redacted run so following text can be emitted.
fn is_redacted_token_delimiter(byte: u8) -> bool {
    byte.is_ascii_whitespace()
        || matches!(
            byte,
            b'\'' | b'"' | b',' | b';' | b'(' | b')' | b'[' | b']' | b'{' | b'}' | b'<' | b'>'
        )
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PemStatus {
    /// Every `-----BEGIN` marker in the slice is closed at or before the
    /// returned byte offset.
    ClearAbove(usize),
    /// The earliest unclosed `-----BEGIN` marker at the returned byte offset
    /// has no matching `-----END <label>-----` close. A closed non-private
    /// block that appears later (for example a certificate) never clears an
    /// earlier unclosed private-key block, and a second unclosed block never
    /// shadows the earliest one, so no bytes of an unclosed private-key body
    /// may be emitted raw. The stack carries every complete open label from
    /// outermost to innermost; `None` means the earliest BEGIN is incomplete or
    /// an incomplete nested BEGIN makes overflow recovery fail closed.
    Unclosed {
        begin: usize,
        stack: Option<Vec<Vec<u8>>>,
    },
    /// A malformed or over-deep marker makes the remainder unsafe to classify,
    /// so overflow handling must discard every byte through EOF.
    UnclosedFailClosed { begin: usize },
}

impl PemStatus {
    fn unclosed(begin: usize, stack: &[(usize, &[u8])]) -> Self {
        let stack =
            (!stack.is_empty()).then(|| stack.iter().map(|&(_, label)| label.to_vec()).collect());
        Self::Unclosed { begin, stack }
    }

    const fn incomplete(begin: usize) -> Self {
        Self::Unclosed { begin, stack: None }
    }
}

/// Marker prefix opening a PEM block, before its label.
const PEM_BEGIN: &[u8] = b"-----BEGIN ";
/// Marker prefix closing a PEM block, before its label.
const PEM_END: &[u8] = b"-----END ";
/// Five-dash delimiter terminating every PEM marker form.
const PEM_DASHES: &[u8] = b"-----";
/// Maximum label size accepted before a BEGIN marker fails closed.
const PEM_MAX_LABEL_BYTES: usize = 112;
/// Maximum number of simultaneously open PEM markers tracked during a scan.
const MAX_PEM_NESTING: usize = 32;

/// Track every `-----BEGIN <label>-----` marker from left to right with strict
/// last-in, first-out nesting.
///
/// An `-----END <label>-----` marker closes only the innermost open block and
/// only when its label matches exactly, so a closed certificate block can never
/// clear an earlier unclosed private-key block (RSA / EC / DSA / OPENSSH /
/// ENCRYPTED / PGP, or any other label carrying `PRIVATE KEY`, matching the
/// shapes [`hermes_security::redact`] replaces), and a mismatched `-----END`
/// leaves the whole stack open. The earliest open block remains the redaction
/// boundary. A `-----BEGIN` marker that is still incomplete at the end of the
/// buffer - including a bare trailing prefix of `-----BEGIN` - is reported as
/// unclosed because its label may still arrive and name a private-key block.
fn pem_status(bytes: &[u8]) -> PemStatus {
    let mut stack: Vec<(usize, &[u8])> = Vec::new();
    let mut clear_above = 0_usize;
    let mut cursor = 0_usize;
    while cursor < bytes.len() {
        let Some(tail) = bytes.get(cursor..) else {
            break;
        };
        let Some(offset) = find_bytes(tail, PEM_DASHES) else {
            break;
        };
        let marker = cursor + offset;
        let Some(marker_tail) = bytes.get(marker..) else {
            break;
        };
        if marker_tail.starts_with(PEM_BEGIN) {
            match pem_marker_label(bytes, marker + PEM_BEGIN.len()) {
                PemLabelScan::Complete(label, marker_end) => {
                    if stack.len() >= MAX_PEM_NESTING {
                        return PemStatus::UnclosedFailClosed {
                            begin: stack.first().map_or(marker, |&(pos, _)| pos),
                        };
                    }
                    stack.push((marker, label));
                    cursor = marker_end;
                }
                PemLabelScan::Overlong => {
                    return PemStatus::UnclosedFailClosed {
                        begin: stack.first().map_or(marker, |&(pos, _)| pos),
                    };
                }
                PemLabelScan::Incomplete => {
                    if let Some(next) = incomplete_pem_marker_resume(bytes, marker) {
                        cursor = next;
                        continue;
                    }
                    let begin = stack.first().map_or(marker, |&(begin, _)| begin);
                    return PemStatus::incomplete(begin);
                }
            }
        } else if marker_tail.starts_with(PEM_END) {
            match pem_marker_label(bytes, marker + PEM_END.len()) {
                PemLabelScan::Complete(label, marker_end) => {
                    if stack
                        .last()
                        .is_some_and(|&(_, top_label)| top_label == label)
                        && stack.pop().is_some()
                        && stack.is_empty()
                    {
                        clear_above = clear_above.max(marker_end);
                    }
                    cursor = marker_end;
                }
                PemLabelScan::Overlong | PemLabelScan::Incomplete => {
                    // A complete newline proves that this marker is malformed,
                    // not split across a read boundary. A nested BEGIN on the
                    // same line takes precedence over skipping past its label.
                    if let Some(next) = incomplete_pem_marker_resume(bytes, marker) {
                        cursor = next;
                        continue;
                    }
                    // An incomplete or overlong `-----END` marker cannot close
                    // anything, so any open block stays open.
                    break;
                }
            }
        } else if is_partial_pem_begin_prefix(marker_tail) {
            let begin = stack.first().map_or(marker, |&(begin, _)| begin);
            return PemStatus::incomplete(begin);
        } else if bytes
            .get(marker + PEM_DASHES.len())
            .is_some_and(|&byte| byte == b'-')
        {
            // The dash run continues, so a marker may still begin one byte in.
            cursor = marker + 1;
        } else {
            cursor = marker + PEM_DASHES.len();
        }
    }
    if let Some(&(begin, _)) = stack.first() {
        return PemStatus::unclosed(begin, &stack);
    }
    PemStatus::ClearAbove(clear_above)
}

/// Resume at a nested BEGIN on the malformed marker's line, or after that line.
/// Return `None` while no nested marker or complete line boundary is available.
fn incomplete_pem_marker_resume(bytes: &[u8], marker: usize) -> Option<usize> {
    let tail = bytes.get(marker..)?;
    let line_len = tail
        .iter()
        .position(|byte| matches!(byte, b'\n' | b'\r'))
        .unwrap_or(tail.len());
    let same_line = tail.get(..line_len)?;
    let after_initial_dashes = same_line.get(PEM_DASHES.len()..)?;
    if let Some(offset) = find_bytes(after_initial_dashes, PEM_BEGIN) {
        return Some(
            marker
                .saturating_add(PEM_DASHES.len())
                .saturating_add(offset),
        );
    }
    let newline = tail.iter().position(|byte| matches!(byte, b'\n' | b'\r'))?;
    Some(marker.saturating_add(newline).saturating_add(1))
}

enum PemLabelScan<'a> {
    Complete(&'a [u8], usize),
    Overlong,
    Incomplete,
}

/// Scan a `-----BEGIN `/`-----END ` label and its closing dashes on one line.
/// Opening dashes for another marker are never consumed as a closing delimiter.
fn pem_marker_label(bytes: &[u8], label_start: usize) -> PemLabelScan<'_> {
    let Some(tail) = bytes.get(label_start..) else {
        return PemLabelScan::Incomplete;
    };
    let Some(same_line) = tail.split(|byte| matches!(byte, b'\n' | b'\r')).next() else {
        return PemLabelScan::Incomplete;
    };
    let Some(offset) = find_bytes(same_line, PEM_DASHES) else {
        if same_line.len() > PEM_MAX_LABEL_BYTES {
            return PemLabelScan::Overlong;
        }
        return PemLabelScan::Incomplete;
    };
    let Some(rest) = same_line.get(offset..) else {
        return PemLabelScan::Incomplete;
    };
    if rest.starts_with(PEM_BEGIN)
        || rest.starts_with(PEM_END)
        || (rest.len() > PEM_DASHES.len()
            && (is_partial_pem_begin_prefix(rest) || is_partial_pem_end_prefix(rest)))
    {
        if same_line.len() > PEM_MAX_LABEL_BYTES {
            return PemLabelScan::Overlong;
        }
        return PemLabelScan::Incomplete;
    }
    if same_line.len() == tail.len()
        && (is_partial_pem_begin_prefix(rest) || is_partial_pem_end_prefix(rest))
    {
        if same_line.len() > PEM_MAX_LABEL_BYTES {
            return PemLabelScan::Overlong;
        }
        return PemLabelScan::Incomplete;
    }
    if offset > PEM_MAX_LABEL_BYTES {
        return PemLabelScan::Overlong;
    }
    let Some(label) = tail.get(..offset) else {
        return PemLabelScan::Incomplete;
    };
    PemLabelScan::Complete(
        label,
        label_start
            .saturating_add(offset)
            .saturating_add(PEM_DASHES.len()),
    )
}

/// Whether `tail` is a proper prefix of `-----BEGIN ` long enough to be the
/// start of a marker split across a chunk boundary.
fn is_partial_pem_begin_prefix(tail: &[u8]) -> bool {
    (PEM_DASHES.len()..PEM_BEGIN.len()).contains(&tail.len()) && PEM_BEGIN.starts_with(tail)
}

/// Whether `tail` is a proper prefix of `-----END ` split at a buffer edge.
fn is_partial_pem_end_prefix(tail: &[u8]) -> bool {
    !tail.is_empty() && tail.len() < PEM_END.len() && PEM_END.starts_with(tail)
}

fn trim_end_ws_bytes(bytes: &[u8]) -> usize {
    let mut end = bytes.len();
    while end > 0 {
        let last = bytes[end - 1];
        if last.is_ascii() {
            if last.is_ascii_whitespace() {
                end -= 1;
                continue;
            }
            break;
        }
        let min_start = end.saturating_sub(4);
        let mut start = end - 1;
        while start > min_start && bytes[start] & 0b1100_0000 == 0b1000_0000 {
            start -= 1;
        }
        let Some(ch) = std::str::from_utf8(&bytes[start..end])
            .ok()
            .and_then(|slice| slice.chars().next_back())
        else {
            break;
        };
        if ch.is_whitespace() {
            end = start;
        } else {
            break;
        }
    }
    end
}

/// Extract bounded redaction syntax from the unfinished part of an emitted line.
fn secret_line_context(line: &str) -> Option<String> {
    let folded = line.to_ascii_lowercase();
    if folded.contains("set-cookie:") {
        return Some("Set-Cookie: ".to_owned());
    }
    if folded.contains("cookie:") {
        return Some("Cookie: ".to_owned());
    }
    let bytes = line.as_bytes();
    let folded_bytes = folded.as_bytes();
    let mut cursor = 0_usize;
    while cursor < bytes.len() {
        if !bytes[cursor].is_ascii_alphabetic() && bytes[cursor] != b'_' {
            cursor = cursor.saturating_add(1);
            continue;
        }
        let word_start = cursor;
        cursor = cursor.saturating_add(1);
        while cursor < bytes.len()
            && (bytes[cursor].is_ascii_alphanumeric() || matches!(bytes[cursor], b'_' | b'-'))
        {
            cursor = cursor.saturating_add(1);
        }
        let word = &folded_bytes[word_start..cursor];
        let compound = [
            &b"_token"[..],
            b"-token",
            b"_secret",
            b"-secret",
            b"_key",
            b"-key",
        ]
        .iter()
        .any(|suffix| ends_with_ascii_case_insensitive(word, suffix));
        let named = [
            &b"password"[..],
            b"passwd",
            b"pwd",
            b"pw",
            b"secret",
            b"token",
            b"api_key",
            b"api-key",
            b"credential",
            b"passphrase",
            b"cookie",
            b"set-cookie",
            b"authorization",
        ]
        .contains(&word);
        if !named && !compound {
            continue;
        }
        let mut separator_end = cursor;
        while separator_end < bytes.len() && bytes[separator_end].is_ascii_whitespace() {
            separator_end = separator_end.saturating_add(1);
        }
        if separator_end < bytes.len() && matches!(bytes[separator_end], b'\'' | b'"') {
            separator_end = separator_end.saturating_add(1);
            while separator_end < bytes.len() && bytes[separator_end].is_ascii_whitespace() {
                separator_end = separator_end.saturating_add(1);
            }
        }
        if bytes
            .get(separator_end)
            .is_none_or(|byte| !matches!(byte, b'=' | b':'))
        {
            continue;
        }
        separator_end = separator_end.saturating_add(1);
        while separator_end < bytes.len() && matches!(bytes[separator_end], b' ' | b'\t') {
            separator_end = separator_end.saturating_add(1);
        }
        if word == b"authorization" {
            let scheme = folded.get(cursor..).unwrap_or_default();
            if scheme.contains("bearer") {
                return Some("Authorization: Bearer ".to_owned());
            }
            if scheme.contains("basic") {
                return Some("Authorization: Basic ".to_owned());
            }
            return Some("Authorization: ".to_owned());
        }
        if separator_end.saturating_sub(word_start) <= 128 {
            return line.get(word_start..separator_end).map(str::to_owned);
        }
    }
    None
}

/// Return the starting byte offset of a trailing assignment/bearer prefix if
/// `bytes` ends with one that could continue onto the next chunk, without
/// allocating. A trailing `basic`/`bearer` scheme also reaches back to its
/// `Authorization` header name so the whole credential stays in one chunk.
fn pending_secret_prefix_start(bytes: &[u8]) -> Option<usize> {
    const KEYWORDS: &[&[u8]] = &[
        b"password",
        b"passwd",
        b"pwd",
        b"secret",
        b"token",
        b"api_key",
        b"api-key",
        b"credential",
        b"passphrase",
        b"cookie",
        b"set-cookie",
        b"bearer",
        b"basic",
        b"authorization",
    ];
    const COMPOUND_SUFFIXES: &[&[u8]] = &[
        b"_token",
        b"-token",
        b"_secret",
        b"-secret",
        b"_password",
        b"-password",
        b"_key",
        b"-key",
    ];

    let trimmed_end = trim_end_ws_bytes(bytes);
    if trimmed_end == 0 {
        return None;
    }
    if matches!(bytes[trimmed_end - 1], b'=' | b':') {
        return Some(trimmed_end - 1);
    }
    let unquoted_end = if matches!(bytes[trimmed_end - 1], b'"' | b'\'') {
        trim_end_ws_bytes(&bytes[..trimmed_end - 1])
    } else {
        trimmed_end
    };
    if unquoted_end == 0 {
        return None;
    }
    if matches!(bytes[unquoted_end - 1], b'=' | b':') {
        return Some(unquoted_end - 1);
    }
    // Leave room for a descriptive prefix on a compound credential name.
    let min_start = unquoted_end.saturating_sub(128);
    let mut word_start = unquoted_end;
    while word_start > min_start {
        let byte = bytes[word_start - 1];
        if byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-') {
            word_start -= 1;
        } else {
            break;
        }
    }
    let word = &bytes[word_start..unquoted_end];
    if !KEYWORDS
        .iter()
        .any(|keyword| word.eq_ignore_ascii_case(keyword))
        && !COMPOUND_SUFFIXES
            .iter()
            .any(|suffix| ends_with_ascii_case_insensitive(word, suffix))
    {
        return None;
    }
    if (word.eq_ignore_ascii_case(b"basic") || word.eq_ignore_ascii_case(b"bearer"))
        && let Some(header_start) = authorization_header_start(bytes, word_start)
    {
        return Some(header_start);
    }
    Some(word_start)
}

fn ends_with_ascii_case_insensitive(value: &[u8], suffix: &[u8]) -> bool {
    let Some(start) = value.len().checked_sub(suffix.len()) else {
        return false;
    };
    value
        .get(start..)
        .is_some_and(|tail| tail.eq_ignore_ascii_case(suffix))
}

/// Walk backward from the start offset of a `basic`/`bearer` scheme word
/// across optional whitespace, an optional `:` separator, more optional
/// whitespace, and an immediately preceding `authorization` token, returning
/// the start offset of that token so `Authorization: Basic <credential>` is
/// never split from its scheme across chunk boundaries.
fn authorization_header_start(bytes: &[u8], scheme_start: usize) -> Option<usize> {
    let mut cursor = scheme_start;
    while cursor > 0 && bytes[cursor - 1].is_ascii_whitespace() {
        cursor -= 1;
    }
    if cursor > 0 && bytes[cursor - 1] == b':' {
        cursor -= 1;
        while cursor > 0 && bytes[cursor - 1].is_ascii_whitespace() {
            cursor -= 1;
        }
    }
    // "authorization" is 13 bytes; scanning up to 14 distinguishes longer words.
    let min_start = cursor.saturating_sub(14);
    let mut word_start = cursor;
    while word_start > min_start {
        let byte = bytes[word_start - 1];
        if byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-') {
            word_start -= 1;
        } else {
            break;
        }
    }
    bytes[word_start..cursor]
        .eq_ignore_ascii_case(b"authorization")
        .then_some(word_start)
}

#[cfg(test)]
fn ends_with_pending_secret_prefix(text: &str) -> bool {
    pending_secret_prefix_start(text.as_bytes()).is_some()
}

fn find_safe_whitespace_cut(text: &str, keep_start: usize, overlap_bytes: usize) -> Option<usize> {
    let max_retained = overlap_bytes.saturating_add(overlap_bytes / 2);
    let min_cut = text.len().saturating_sub(max_retained).max(1);
    let bytes = text.as_bytes();
    let mut cut = keep_start.min(bytes.len());
    let mut pem_clear_above = usize::MAX;
    while cut >= min_cut {
        if cut < pem_clear_above {
            match pem_status(&bytes[..cut]) {
                PemStatus::ClearAbove(floor) => pem_clear_above = floor,
                PemStatus::Unclosed { begin, .. } | PemStatus::UnclosedFailClosed { begin } => {
                    cut = begin;
                    pem_clear_above = usize::MAX;
                    continue;
                }
            }
        }
        if !bytes[cut - 1].is_ascii_whitespace() {
            cut -= 1;
            continue;
        }
        if let Some(prefix_start) = pending_secret_prefix_start(&bytes[..cut]) {
            cut = prefix_start;
            continue;
        }
        return Some(cut);
    }
    None
}

fn has_trailing_redaction(raw: &str, redacted: &str) -> bool {
    redacted.ends_with(REDACTED_PLACEHOLDER)
        && !raw.ends_with(REDACTED_PLACEHOLDER)
        && !raw.ends_with(['"', '\''])
}

/// Drain reader tasks for a bounded grace period, aborting any stragglers.
async fn drain_readers(
    stdout_task: JoinHandle<std::io::Result<()>>,
    stderr_task: JoinHandle<std::io::Result<()>>,
) {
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
}

/// Retain at most `max_chars` Unicode scalar values from a string.
pub(crate) fn char_preview(text: &str, max_chars: usize) -> String {
    let Some((byte_limit, _)) = text.char_indices().nth(max_chars) else {
        return text.to_owned();
    };
    redact_cut_prefix(text, byte_limit, str::to_owned)
}

/// Convert a duration to milliseconds without wrapping on 32-bit targets.
pub(crate) fn duration_millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;

    use hermes_core::{HermesError, SecretScope};
    use hermes_security::boundary::{Knowledge, NetworkPolicy};
    use tempfile::tempdir;

    use super::{
        ChildCleanupGuard, DEFAULT_REDACT_OVERLAP, LocalTerminal, MAX_LOCAL_OUTPUT_BYTES,
        MAX_PEM_NESTING, MAX_REDACT_FLUSH_THRESHOLD, MAX_REDACT_OVERLAP, MAX_TIMEOUT_SECS,
        NONINTERACTIVE_GIT_EDITOR, NONINTERACTIVE_GIT_SEQUENCE_EDITOR, OutputStream, PemStatus,
        REDACT_CHUNK_SIZE, REDACTED_PLACEHOLDER, RedactScopes, RedactingStream, RunOptions,
        SharedOutput, char_preview, ends_with_pending_secret_prefix, has_sensitive_env_value,
        macos_system_root_alias_is_verified, pem_status, pinned_cwd_unsupported_platform_error,
        redaction_mask_crosses_cut, refuse_git_prompts, resolve_spawn_cwd, run_argv_with_options,
    };
    #[cfg(unix)]
    use super::{wait_error_confirms_reaped, wait_result_confirms_reaped};
    use crate::bounded::TRUNCATION_MARKER;
    #[cfg(unix)]
    use crate::process_group::wait_and_cleanup_group_then;
    #[cfg(unix)]
    use crate::types::PinnedCwd;
    use crate::types::{ExecRequest, TerminalBackend};

    fn scope_with(key: &str, value: &str) -> RedactScopes {
        let mut scope = SecretScope::in_memory();
        scope.set(key, value).unwrap();
        RedactScopes::new(Some(Arc::new(scope)), None)
    }

    #[test]
    fn git_prompt_guard_refuses_editors_and_credentials_after_the_profile() {
        let wrapped = refuse_git_prompts("exit 23");
        assert!(wrapped.starts_with("{ eval 'case "));
        assert!(wrapped.contains("GIT_TERMINAL_PROMPT=0 GCM_INTERACTIVE=Never"));
        assert!(wrapped.contains("$(git config core.editor || echo \"${v:-${EDITOR-}}\")"));
        assert!(wrapped.contains("$(git config sequence.editor)"));
        assert!(wrapped.ends_with("\nexit 23"));
    }

    #[test]
    fn git_prompt_guard_preserves_noop_editors_and_command_assignments() {
        let wrapped = refuse_git_prompts("GIT_EDITOR=true git rebase --continue");
        assert!(wrapped.contains("true|:|*/true) ;; *) GIT_EDITOR="));
        assert!(wrapped.contains("[ \"${TERM:-dumb}\" = dumb ] || v=${VISUAL-}"));
        assert!(wrapped.ends_with("\nGIT_EDITOR=true git rebase --continue"));
        let quoted = refuse_git_prompts("printf '%s' done");
        assert!(quoted.ends_with("\nprintf '%s' done"));
    }

    #[cfg(unix)]
    #[test]
    fn git_prompt_guard_executes_under_posix_sh_with_quoted_editor_exports() {
        let command = "echo ok\nprintf '%s\\n' \"$GIT_TERMINAL_PROMPT\"\nprintf '%s\\n' \"$GIT_EDITOR\"\nprintf '%s\\n' \"$GIT_SEQUENCE_EDITOR\"";
        let wrapped = refuse_git_prompts(command);
        let output = std::process::Command::new("/bin/sh")
            .arg("-c")
            .arg(&wrapped)
            .env_remove("GIT_EDITOR")
            .env_remove("GIT_SEQUENCE_EDITOR")
            .env_remove("GIT_TERMINAL_PROMPT")
            .env_remove("GCM_INTERACTIVE")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "guarded script failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        let expected =
            format!("ok\n0\n{NONINTERACTIVE_GIT_EDITOR}\n{NONINTERACTIVE_GIT_SEQUENCE_EDITOR}\n");
        assert_eq!(stdout, expected);
    }

    fn assert_no_secret_fragment(output: &str, secret: &str) {
        let without_masks = output.replace(REDACTED_PLACEHOLDER, "");
        assert!(!without_masks.contains("[REDACTED"), "{output:?}");
        assert!(!without_masks.contains("REDACTED]"), "{output:?}");
        for start in 0..=secret.len().saturating_sub(4) {
            let fragment = &secret[start..start + 4];
            assert!(
                !without_masks.contains(fragment),
                "fragment {fragment:?} at {start} survived: {without_masks:?}"
            );
        }
    }

    #[test]
    fn redact_scopes_remove_overlapping_values_in_one_pass() {
        let mut short = SecretScope::in_memory();
        short.set("SHORT", "alpha-secret").unwrap();
        let mut long = SecretScope::in_memory();
        long.set("LONG", "alpha-secret-long-tail-917").unwrap();
        let short = Arc::new(short);
        let long = Arc::new(long);

        for (primary, secondary) in [
            (Some(Arc::clone(&short)), Some(Arc::clone(&long))),
            (Some(Arc::clone(&long)), Some(Arc::clone(&short))),
        ] {
            let output = RedactScopes::new(primary, secondary)
                .redact("alpha-secret|alpha-secret-long-tail-917");
            assert!(!output.contains("alpha-secret"), "{output}");
            assert!(!output.contains("long-tail"), "{output}");
            assert!(output.contains("[REDACTED]"), "{output}");
        }
    }

    #[tokio::test]
    async fn local_execute_redacts_sensitive_env_values_and_overlapping_scope_values() {
        let directory = tempdir().unwrap();
        let mut request_scope = SecretScope::in_memory();
        request_scope
            .set("REQUEST_LONG", "alpha-secret-long-tail-917")
            .unwrap();
        let mut backend_scope = SecretScope::in_memory();
        backend_scope
            .set("BACKEND_SECRET", "backend-secret-628")
            .unwrap();
        let terminal = LocalTerminal::with_limits(directory.path().to_path_buf(), 5, 4096)
            .with_secrets(Arc::new(backend_scope));
        let mut req = ExecRequest {
            command: concat!(
                "printf '%s\\n%s\\n%s\\n' \"$SHORT_KEY\" \"$LONG_SECRET_KEY\" \"$APP_SECRET\"; ",
                "printf '%s\\n%s\\n' \"$SHORT_KEY\" \"$APP_SECRET\" >&2"
            )
            .to_owned(),
            ..ExecRequest::default()
        }
        .with_secrets(Arc::new(request_scope));
        req.env
            .insert("SHORT_KEY".to_owned(), "alpha-secret".to_owned());
        req.env.insert(
            "LONG_SECRET_KEY".to_owned(),
            "alpha-secret-long-tail-917".to_owned(),
        );
        req.env
            .insert("APP_SECRET".to_owned(), "backend-secret-628".to_owned());

        let output = terminal.execute(&req).await.unwrap();
        assert_eq!(output.exit_code, 0);
        for fragment in ["alpha-secret", "long-tail", "backend-secret", "628"] {
            assert!(
                !output.stdout.contains(fragment) && !output.stderr.contains(fragment),
                "leaked {fragment}: {output:?}"
            );
        }
        assert!(output.stdout.contains("[REDACTED]"));
        assert!(output.stderr.contains("[REDACTED]"));
    }

    #[tokio::test]
    async fn local_execute_redacts_control_split_configured_values_before_stripping() {
        let directory = tempdir().unwrap();
        let secret = concat!("local-", "as-read-value-731");
        let mut scope = SecretScope::in_memory();
        scope.set("LOCAL_AS_READ_SECRET", secret).unwrap();
        let terminal = LocalTerminal::with_limits(directory.path().to_path_buf(), 5, 4096)
            .with_secrets(Arc::new(scope));

        for code in ["\\033[0m", "\u{200b}", "q\\033[1D"] {
            let command = format!("printf '{}{code}{}'", &secret[..6], &secret[6..]);
            let request = ExecRequest {
                command,
                ..ExecRequest::default()
            };
            let output = terminal.execute(&request).await.unwrap();
            assert_eq!(output.exit_code, 0);
            assert_no_secret_fragment(&output.stdout, secret);
            assert!(!output.stdout.contains('\u{1b}'), "{output:?}");
        }
    }

    #[test]
    fn redact_scopes_filters_explicit_environment_values() {
        let database_url = "postgres://user:pass@host/db";
        let service_url = "redis://service-user:service-pass@cache/0";
        let env = std::collections::BTreeMap::from([
            ("SAFE_TEST_VALUE".to_owned(), "env-ok".to_owned()),
            ("LANG".to_owned(), "en_US.UTF-8".to_owned()),
            ("PWD".to_owned(), "/workspace/project".to_owned()),
            ("API_TOKEN".to_owned(), "api-token-value-731".to_owned()),
            ("DATABASE_URL".to_owned(), database_url.to_owned()),
            ("SERVICE_ENDPOINT".to_owned(), service_url.to_owned()),
            ("PIN".to_owned(), "1234".to_owned()),
            ("OTP".to_owned(), "123456".to_owned()),
            (
                "GENERIC_VALUE".to_owned(),
                "ghp_example_token_123456".to_owned(),
            ),
        ]);
        let scopes = RedactScopes::default().with_env_values(&env);

        let benign = "env-ok|en_US.UTF-8|/workspace/project";
        assert_eq!(scopes.redact(benign), benign);
        assert_eq!(
            scopes.redact("SAFE_TEST_VALUE=env-ok"),
            "SAFE_TEST_VALUE=env-ok"
        );
        assert_eq!(scopes.redact("api-token-value-731"), "[REDACTED]");
        assert_eq!(scopes.redact("ghp_example_token_123456"), "[REDACTED]");
        assert_eq!(scopes.redact(database_url), "[REDACTED]");
        assert_eq!(scopes.redact(service_url), "[REDACTED]");
        assert_eq!(scopes.redact("PIN=1234"), "PIN=[REDACTED]");
        assert_eq!(scopes.redact("OTP=123456"), "OTP=[REDACTED]");
    }

    #[tokio::test]
    async fn local_execute_redacts_database_urls_and_short_sensitive_env_values() {
        let directory = tempdir().unwrap();
        let terminal = LocalTerminal::with_limits(directory.path().to_path_buf(), 5, 4096);
        let mut req = ExecRequest {
            command: "printf '%s\\n%s\\n%s\\n' \"$DATABASE_URL\" \"$PIN\" \"$SAFE_TEST_VALUE\""
                .to_owned(),
            ..ExecRequest::default()
        };
        req.env.insert(
            "DATABASE_URL".to_owned(),
            "postgres://user:pass@host/db".to_owned(),
        );
        req.env.insert("PIN".to_owned(), "1234".to_owned());
        req.env
            .insert("SAFE_TEST_VALUE".to_owned(), "env-ok".to_owned());

        let output = terminal.execute(&req).await.unwrap();
        assert_eq!(output.exit_code, 0);
        assert_eq!(output.stdout, "[REDACTED]\n[REDACTED]\nenv-ok\n");
        assert!(!output.stdout.contains("user:pass"));
        assert!(!output.stdout.contains("1234"));
        assert_eq!(output.stderr, "");
    }

    #[test]
    fn redact_scopes_collect_short_sensitive_values_from_attached_scopes() {
        let mut scope = SecretScope::in_memory();
        scope.set("PIN", "1234").unwrap();
        scope.set("OTP", "56789").unwrap();
        scope.set("SAFE_SETTING", "value").unwrap();
        let scopes = RedactScopes::new(Some(Arc::new(scope)), None);

        assert_eq!(scopes.redact("PIN=1234"), "PIN=[REDACTED]");
        assert_eq!(scopes.redact("otp code 56789"), "otp code [REDACTED]");
        assert_eq!(scopes.redact("SAFE_SETTING=value"), "SAFE_SETTING=value");

        // Scope-derived short values merge with `req.env` short values.
        let env = std::collections::BTreeMap::from([("TOKEN".to_owned(), "9876".to_owned())]);
        let merged = scopes.with_env_values(&env);
        assert_eq!(merged.redact("TOKEN=9876"), "TOKEN=[REDACTED]");
        assert_eq!(merged.redact("PIN=1234"), "PIN=[REDACTED]");
    }

    #[tokio::test]
    async fn local_execute_redacts_short_secrets_from_secret_scopes() {
        let directory = tempdir().unwrap();

        // Short value configured through `req.secrets`.
        let mut request_scope = SecretScope::in_memory();
        request_scope.set("PIN", "1234").unwrap();
        let request_terminal = LocalTerminal::with_limits(directory.path().to_path_buf(), 5, 4096);
        let req = ExecRequest {
            command: "printf 'PIN=%s\\n' 1234".to_owned(),
            ..ExecRequest::default()
        }
        .with_secrets(Arc::new(request_scope));
        let output = request_terminal.execute(&req).await.unwrap();
        assert_eq!(output.exit_code, 0);
        assert_eq!(output.stdout, "PIN=[REDACTED]\n");
        assert!(!output.stdout.contains("1234"));

        // Short value configured through `LocalTerminal::with_secrets`.
        let mut backend_scope = SecretScope::in_memory();
        backend_scope.set("OTP", "56789").unwrap();
        let backend_terminal = LocalTerminal::with_limits(directory.path().to_path_buf(), 5, 4096)
            .with_secrets(Arc::new(backend_scope));
        let req = ExecRequest {
            command: "printf 'OTP=%s\\n' 56789".to_owned(),
            ..ExecRequest::default()
        };
        let output = backend_terminal.execute(&req).await.unwrap();
        assert_eq!(output.exit_code, 0);
        assert_eq!(output.stdout, "OTP=[REDACTED]\n");
        assert!(!output.stdout.contains("56789"));
    }

    #[test]
    fn short_environment_redaction_preserves_existing_placeholders() {
        for secret in ["EDAC", "[RED"] {
            let scopes = scope_with("PIN", secret);
            let output = scopes.redact(&format!("prefix {secret}; existing [REDACTED]"));
            assert_eq!(output, "prefix [REDACTED]; existing [REDACTED]");
        }
    }

    #[test]
    fn short_environment_redaction_spans_existing_placeholder_boundaries() {
        let scopes = scope_with("PIN", "ED]X");
        let output = scopes.redact("[REDACTED]X");
        assert_eq!(output, "[REDACTED]");
        assert!(!output.contains("ED]X"));
    }

    #[test]
    fn sensitive_environment_prefixes_and_pending_assignments_are_hardened() {
        for value in [
            " \tBearer example-token-value",
            " \n-----BEGIN RSA PRIVATE KEY-----",
            "github_pat_example_1234567890",
            "AKIAEXAMPLE1234567890",
            "eyJhbGciOiJIUzI1NiJ9.example.signature",
            "postgres://user:pass@example.invalid/db",
        ] {
            assert!(has_sensitive_env_value(value), "missed {value:?}");
        }
        assert!(!has_sensitive_env_value("-----BEGINNING OF LOG-----"));

        for prefix in [
            "access_token=",
            "client_secret=",
            "passwd=",
            "pwd:",
            "access_token",
            "client_secret",
            "service_password",
            "private_key",
        ] {
            assert!(
                ends_with_pending_secret_prefix(prefix),
                "did not retain {prefix:?}"
            );
        }
        assert!(!ends_with_pending_secret_prefix("ordinary"));
    }

    #[test]
    fn redacting_stream_keeps_short_secret_whole_at_overflow_split() {
        let secret = "2345";
        let scopes = scope_with("PIN", secret);
        let mut stream = RedactingStream::new(scopes.clone());
        let split = stream.flush_threshold - stream.overlap_bytes;
        let secret_start = split - 2;
        let payload = format!(
            "{}{secret}{}",
            "A".repeat(secret_start),
            "B".repeat(stream.flush_threshold - secret_start - secret.len())
        );
        assert_eq!(scopes.clamp_split(&payload, split), secret_start);

        let mut output = String::new();
        stream.push(payload.as_bytes(), |part| {
            output.push_str(part);
            true
        });
        assert!(stream.pending.starts_with(secret.as_bytes()));
        assert!(
            !output.contains("23"),
            "short secret was bisected: {output}"
        );

        stream.finish(|part| output.push_str(part));
        assert!(!output.contains(secret));
        assert!(output.contains("[REDACTED]"));
    }

    #[test]
    fn redacting_stream_keeps_assignment_prefix_with_value_at_overflow_split() {
        let secret = "example-secret-value-731";
        for prefix in ["token=", "Authorization: Bearer "] {
            let scopes = scope_with("SPLIT_SECRET", secret);
            let mut stream = RedactingStream::new(scopes);
            let split = stream.flush_threshold - stream.overlap_bytes;
            let filler_len = split - prefix.len();
            let payload = format!(
                "{}&{prefix}{secret}{}",
                "A".repeat(filler_len - 1),
                "B".repeat(stream.flush_threshold - split - secret.len())
            );
            let mut output = String::new();
            stream.push(payload.as_bytes(), |part| {
                output.push_str(part);
                true
            });

            assert!(
                stream.pending.starts_with(prefix.as_bytes()),
                "detached {prefix:?} from its value"
            );
            assert!(!output.contains(prefix), "emitted dangling {prefix:?}");
            stream.finish(|part| output.push_str(part));
            assert!(!output.contains(secret), "leaked value after {prefix:?}");
            assert!(output.contains(prefix));
            assert!(output.contains("[REDACTED]"));
        }
    }

    #[test]
    fn redacting_stream_preserves_utf8_and_benign_text_at_every_chunk_boundary() {
        let secret = "é密钥-scope-secret-🙂-917";
        let payload = format!(
            "{}{secret}BENIGN-MARKER",
            "A".repeat(DEFAULT_REDACT_OVERLAP + 137)
        );
        for chunk_size in [1, 2, 3, 4, 5, 7, 31, 4096, 8192] {
            let mut stream = RedactingStream::new(scope_with("UNICODE", secret));
            let mut output = String::new();
            for chunk in payload.as_bytes().chunks(chunk_size) {
                stream.push(chunk, |part| {
                    output.push_str(part);
                    true
                });
            }
            stream.finish(|part| output.push_str(part));
            assert!(!output.contains('�'), "corrupted UTF-8 at {chunk_size}");
            for fragment in ["é密钥", "scope-secret", "🙂", "917"] {
                assert!(
                    !output.contains(fragment),
                    "leaked {fragment} with chunk size {chunk_size}: {output}"
                );
            }
            assert!(output.contains("[REDACTED]"));
            assert!(
                output.ends_with("BENIGN-MARKER"),
                "lost benign suffix with chunk size {chunk_size}: {output}"
            );
        }
    }

    #[test]
    fn redacting_stream_handles_secrets_larger_than_the_legacy_overlap_cap() {
        let secret = format!("UNIQUE_LONG_PREFIX_{}", "K".repeat(70 * 1024));
        let payload = format!("{secret}BENIGN-AFTER-LONG-SECRET");
        let mut stream = RedactingStream::new(scope_with("LONG", &secret));
        let mut output = String::new();
        for chunk in payload.as_bytes().chunks(997) {
            stream.push(chunk, |part| {
                output.push_str(part);
                true
            });
        }
        stream.finish(|part| output.push_str(part));
        assert!(!output.contains("UNIQUE_LONG_PREFIX_"));
        assert!(output.contains("[REDACTED]"));
        assert!(output.ends_with("BENIGN-AFTER-LONG-SECRET"));
    }

    #[test]
    fn redacting_stream_does_not_consume_benign_text_after_an_exact_overflow_secret() {
        let secret = "exact-overflow-secret-731";
        let mut stream = RedactingStream::new(scope_with("EXACT", secret));
        let first = format!(
            "{secret}{}{secret}",
            "F".repeat(stream.flush_threshold - (2 * secret.len()))
        );
        let mut output = String::new();
        stream.push(first.as_bytes(), |part| {
            output.push_str(part);
            true
        });
        stream.push(b"FOLLOWING-BENIGN", |part| {
            output.push_str(part);
            true
        });
        stream.finish(|part| output.push_str(part));
        assert!(!output.contains(secret));
        assert!(output.contains("[REDACTED]"));
        assert!(
            output.ends_with("FOLLOWING-BENIGN"),
            "benign continuation was discarded: {output}"
        );
    }

    #[test]
    fn redacting_stream_tail_preview_and_finish_redact_split_secrets() {
        let secret = "tail-buffer-secret-é-628";
        for preview_only in [false, true] {
            let mut stream = RedactingStream::new(scope_with("TAIL", secret));
            for chunk in secret.as_bytes().chunks(3) {
                stream.push(chunk, |_| true);
            }
            let output = if preview_only {
                stream.finish_preview()
            } else {
                let mut output = String::new();
                stream.finish(|part| output.push_str(part));
                output
            };
            assert!(!output.contains("tail-buffer"));
            assert!(!output.contains('�'));
            assert_eq!(output, "[REDACTED]");
        }
    }

    #[test]
    fn redacting_stream_debug_never_exposes_pending_bytes() {
        let secret = "debug-pending-secret-628";
        let mut stream = RedactingStream::new(scope_with("DEBUG_PENDING", secret));
        stream.push(secret.as_bytes(), |_| true);
        let rendered = format!("{stream:?}");
        assert!(!rendered.contains(secret), "{rendered}");
        assert!(!rendered.contains("debug-pending"), "{rendered}");
        assert!(rendered.contains("[REDACTED; "), "{rendered}");
        assert!(rendered.contains("24 bytes"), "{rendered}");
    }

    #[test]
    fn shared_output_counts_redacted_expansion_against_the_combined_budget() {
        let max_bytes = 16;
        let scopes = scope_with("BUDGET", "value-731");
        let mut output = SharedOutput::with_secrets(max_bytes, scopes);
        for chunk in b"123456value-731AA".chunks(3) {
            output.push(OutputStream::Stdout, chunk);
        }
        for chunk in b"error-value-731-tail".chunks(4) {
            output.push(OutputStream::Stderr, chunk);
        }
        let (stdout, stderr, truncated) = output.finish();
        assert!(truncated);
        assert!(!stdout.contains("value-731"));
        assert!(!stderr.contains("value-731"));
        assert!(
            stdout.replace(TRUNCATION_MARKER, "").len()
                + stderr.replace(TRUNCATION_MARKER, "").len()
                <= max_bytes,
            "combined redacted output exceeded the budget: stdout={stdout:?} stderr={stderr:?}"
        );
    }

    #[test]
    fn local_limits_are_bounded_without_changing_zero_output_budgets() {
        let capped = LocalTerminal::with_limits("/tmp", u64::MAX, usize::MAX);
        assert_eq!(capped.max_timeout_secs(), MAX_TIMEOUT_SECS);
        assert_eq!(capped.max_output_bytes(), Some(MAX_LOCAL_OUTPUT_BYTES));

        let zero_output = LocalTerminal::with_limits("/tmp", 0, 0);
        assert_eq!(zero_output.max_timeout_secs(), 1);
        assert_eq!(zero_output.max_output_bytes(), Some(0));
    }

    #[test]
    fn cleanup_guard_disarms_after_reaping_and_echild_confirms_reaping() {
        let mut guard = ChildCleanupGuard::new(Some(42_424));
        assert_eq!(guard.armed_process_group(), Some(42_424));
        guard.child_reaped();
        assert_eq!(guard.armed_process_group(), None);
        drop(guard);

        #[cfg(unix)]
        {
            let reaped = std::io::Error::from_raw_os_error(rustix::io::Errno::CHILD.raw_os_error());
            assert!(wait_error_confirms_reaped(&reaped));
            let timeout_wait: std::io::Result<std::process::ExitStatus> = Err(reaped);
            assert!(wait_result_confirms_reaped(&timeout_wait));
            let mut timeout_guard = ChildCleanupGuard::new(Some(42_425));
            if wait_result_confirms_reaped(&timeout_wait) {
                timeout_guard.child_reaped();
            }
            assert_eq!(timeout_guard.armed_process_group(), None);
            drop(timeout_guard);

            let transient = std::io::Error::from_raw_os_error(rustix::io::Errno::IO.raw_os_error());
            assert!(!wait_error_confirms_reaped(&transient));
            let transient_wait: std::io::Result<std::process::ExitStatus> = Err(transient);
            assert!(!wait_result_confirms_reaped(&transient_wait));
        }
    }

    #[test]
    fn local_boundary_facts_are_in_process_and_unrestricted() {
        let terminal = LocalTerminal::new("/host/proj");

        let facts = terminal.boundary_facts(None);
        assert_eq!(facts.env_type, "local");
        assert_eq!(facts.availability, Knowledge::Verified);
        assert_eq!(facts.network, NetworkPolicy::Unrestricted);
        assert_eq!(facts.mounts.len(), 1);
        assert_eq!(facts.mounts[0].target, "/");
        assert!(!facts.host_access);

        assert_eq!(
            terminal.boundary_facts(Some(true)).availability,
            Knowledge::Verified
        );
        let unavailable = terminal.boundary_facts(Some(false));
        assert_eq!(unavailable.availability, Knowledge::Unavailable);
        assert!(
            unavailable
                .notes
                .iter()
                .any(|note| note.contains("will not run elsewhere"))
        );
    }

    #[test]
    fn shared_output_redacts_secret_straddling_budget_and_chunks() {
        let secret = "Z9q-super-secret-token-7741";
        let scopes = scope_with("API_SECRET", secret);

        // Single-stream head+tail: secret straddles max_bytes (20) and chunks.
        let mut single = SharedOutput::with_secrets(20, scopes.clone());
        single.push(OutputStream::Stdout, b"012345678901234Z9q-super");
        single.push(OutputStream::Stdout, b"-secret-token-7741");
        let (stdout, stderr, truncated) = single.finish();
        assert!(truncated);
        assert_eq!(stderr.len(), 0);
        assert!(!stdout.contains("Z9q"));
        assert!(!stdout.contains("super"));
        assert!(!stdout.contains("7741"));
        assert!(stdout.contains("[REDACTED]"));
        assert!(stdout.replace(TRUNCATION_MARKER, "").len() <= 20);

        // Interleaved stdout + stderr: secret straddles stdout's claimed 10-byte cap.
        let mut interleaved = SharedOutput::with_secrets(14, scopes);
        interleaved.push(OutputStream::Stdout, b"123456Z9q-");
        interleaved.push(OutputStream::Stderr, b"ERR!");
        interleaved.push(OutputStream::Stdout, b"super-secret-token-7741");
        let (stdout, stderr, truncated) = interleaved.finish();
        assert!(truncated);
        assert!(!stdout.contains("Z9q"));
        assert!(!stdout.contains("super"));
        assert!(!stdout.contains("7741"));
        assert_eq!(stderr, "ERR!");
        assert!(
            stdout.replace(TRUNCATION_MARKER, "").len()
                + stderr.replace(TRUNCATION_MARKER, "").len()
                <= 14
        );
    }

    #[test]
    fn shared_output_redacts_secrets_spanning_head_and_tail_capture_splits() {
        let secret = "Z9q-super-secret-token-7741";

        // First layout puts the secret prefix in the retained head and the rest
        // in the dropped middle. The second puts its start in the dropped
        // middle and its suffix in the retained tail.
        for (prefix_len, suffix_len) in [(12_usize, 20_usize), (20, 10)] {
            let payload = format!(
                "{}{}{}",
                "A".repeat(prefix_len),
                secret,
                "B".repeat(suffix_len)
            );
            let mut output = SharedOutput::with_secrets(32, scope_with("HEAD_TAIL_SPLIT", secret));
            for chunk in payload.as_bytes().chunks(3) {
                output.push(OutputStream::Stdout, chunk);
            }
            let (stdout, stderr, truncated) = output.finish();

            assert!(truncated);
            assert_eq!(stderr, "");
            assert!(
                !stdout.contains("Z9q"),
                "leaked secret prefix at head boundary: {stdout:?}"
            );
            assert!(
                !stdout.contains("7741"),
                "leaked secret suffix at tail boundary: {stdout:?}"
            );
            assert!(
                !stdout.contains("super-secret"),
                "leaked secret body around the dropped middle: {stdout:?}"
            );
            assert!(stdout.contains(TRUNCATION_MARKER));
            assert!(stdout.replace(TRUNCATION_MARKER, "").len() <= 32);
        }
    }

    #[test]
    fn redacting_stream_preserves_benign_text_after_chunked_redacted_token() {
        let filler = "A".repeat(21_000);
        let token = format!("sk-{}", "x".repeat(12_000));
        let first = format!("{filler}{token}");
        let mut stream = RedactingStream::new(RedactScopes::default());
        let mut out = String::new();
        stream.push(first.as_bytes(), |part| {
            out.push_str(part);
            true
        });
        stream.push(b",BENIGN-MARKER\n", |part| {
            out.push_str(part);
            true
        });
        stream.finish(|part| out.push_str(part));

        assert!(out.contains(",BENIGN-MARKER"), "{out:?}");
        assert!(out.contains("[REDACTED]"), "{out:?}");
        assert!(!out.contains("sk-"), "leaked token prefix in {out:?}");
        assert!(
            !out.contains(&"x".repeat(64)),
            "leaked token body in {out:?}"
        );
    }

    #[test]
    fn redacting_stream_never_splits_a_long_basic_credential_from_its_scheme() {
        for token in ["Q".repeat(11_747), "Q".repeat(20_000)] {
            let payload = format!("{} Authorization: Basic {}", "A".repeat(20_999), token);
            let mut stream = RedactingStream::new(RedactScopes::default());
            let mut output = String::new();
            stream.push(payload.as_bytes(), |part| {
                output.push_str(part);
                true
            });
            stream.finish(|part| output.push_str(part));

            assert!(output.contains("[REDACTED]"));
            assert!(!output.contains('Q'));
        }
    }

    #[test]
    fn redacting_stream_redacts_unclosed_pem_at_eof_and_overflow() {
        for header in [
            concat!("-----BEGIN ", "RSA PRIVATE KEY-----"),
            "-----BEGIN CERTIFICATE-----",
            concat!("-----BEGIN ", "OPENSSH PRIVATE KEY-----"),
        ] {
            for oversized in [false, true] {
                let body = if oversized {
                    format!("raw-body-marker-{}", "P".repeat(40 * 1024))
                } else {
                    "raw-body-marker-short-private-body".to_owned()
                };
                let payload = format!("safe-prefix\n{header}\n{body}");
                for chunk_size in [13, 4096] {
                    let mut stream = RedactingStream::new(RedactScopes::default());
                    let mut output = String::new();
                    for chunk in payload.as_bytes().chunks(chunk_size) {
                        stream.push(chunk, |part| {
                            output.push_str(part);
                            true
                        });
                    }
                    stream.finish(|part| output.push_str(part));

                    assert_eq!(output, "safe-prefix\n[REDACTED]");
                    assert!(!output.contains("-----BEGIN"));
                    assert!(!output.contains("raw-body-marker"));
                    assert!(!output.contains(&"P".repeat(64)));
                }
            }
        }
    }

    #[test]
    fn redacting_stream_overlong_begin_label_fails_closed_through_eof() {
        let header = format!(
            concat!("-----BEGIN ", "PRIVATE KEY{}-----"),
            " ".repeat(102)
        );
        let payload = format!("{header}\nBASE64-KEY-BODY\n");
        assert_eq!(
            pem_status(payload.as_bytes()),
            PemStatus::UnclosedFailClosed { begin: 0 }
        );
        for chunk_size in [1, 7, 31, 4096] {
            let mut stream = RedactingStream::new(RedactScopes::default());
            let mut output = String::new();
            for chunk in payload.as_bytes().chunks(chunk_size) {
                stream.push(chunk, |part| {
                    output.push_str(part);
                    true
                });
            }
            stream.finish(|part| output.push_str(part));

            assert_eq!(output, "[REDACTED]", "chunk size {chunk_size}");
            assert!(!output.contains("BASE64-KEY-BODY"));
        }

        // A safe prefix and an oversized body force the overflow path with a
        // nonzero redaction boundary; the overlong header must not be retained
        // as an ordinary incomplete marker while its body escapes downstream.
        let payload = format!(
            "safe-prefix\n{header}\nBASE64-KEY-BODY{}\n",
            "K".repeat(40 * 1024)
        );
        for chunk_size in [509, 8192] {
            let mut stream = RedactingStream::new(RedactScopes::default());
            let mut output = String::new();
            for chunk in payload.as_bytes().chunks(chunk_size) {
                stream.push(chunk, |part| {
                    output.push_str(part);
                    true
                });
            }
            stream.finish(|part| output.push_str(part));

            assert_eq!(output, "safe-prefix\n[REDACTED]", "chunk size {chunk_size}");
            assert!(!output.contains("BASE64-KEY-BODY"));
            assert!(!output.contains(&"K".repeat(64)));
        }
    }

    #[test]
    fn redacting_stream_undelimited_overlong_begin_fails_closed() {
        let header = format!("-----BEGIN RSA PRIVATE KEY{}\n", " ".repeat(120));
        let exact = format!("{header}BASE64-SECRET-BODY\n-----END RSA PRIVATE KEY-----\n");
        let oversized = format!(
            "{header}BASE64-SECRET-BODY\n{}\n-----END RSA PRIVATE KEY-----\n",
            "B".repeat(40 * 1024)
        );
        for payload in [&exact, &oversized] {
            assert_eq!(
                pem_status(payload.as_bytes()),
                PemStatus::UnclosedFailClosed { begin: 0 }
            );
            for chunk_size in [1, 7, 31, 4096] {
                let mut stream = RedactingStream::new(RedactScopes::default());
                let mut output = String::new();
                for chunk in payload.as_bytes().chunks(chunk_size) {
                    stream.push(chunk, |part| {
                        output.push_str(part);
                        true
                    });
                }
                stream.finish(|part| output.push_str(part));

                assert_eq!(output, "[REDACTED]", "chunk size {chunk_size}");
                assert!(!output.contains("BASE64-SECRET-BODY"));
            }
        }

        let benign = "-----BEGIN note\nvisible-after-short-header\n";
        for chunk_size in [1, 7, 31, 4096] {
            let mut stream = RedactingStream::new(RedactScopes::default());
            let mut output = String::new();
            for chunk in benign.as_bytes().chunks(chunk_size) {
                stream.push(chunk, |part| {
                    output.push_str(part);
                    true
                });
            }
            stream.finish(|part| output.push_str(part));
            assert_eq!(output, benign, "chunk size {chunk_size}");
        }
    }

    #[test]
    fn redacting_stream_discards_oversized_pem_until_its_close() {
        let payload = format!(
            concat!(
                "-----BEGIN ",
                "PRIVATE KEY-----\n{}\n-----END PRIVATE KEY-----tail-after-pem"
            ),
            "R".repeat(40 * 1024)
        );
        let mut stream = RedactingStream::new(RedactScopes::default());
        let mut output = String::new();
        for chunk in payload.as_bytes().chunks(509) {
            stream.push(chunk, |part| {
                output.push_str(part);
                true
            });
        }
        stream.finish(|part| output.push_str(part));

        assert_eq!(output, "[REDACTED]tail-after-pem");
        assert!(!output.contains("-----BEGIN"));
        assert!(!output.contains("-----END"));
        assert!(!output.contains(&"R".repeat(64)));
    }

    #[test]
    fn redacting_stream_ignores_malformed_cross_line_end_before_private_key() {
        let payload = concat!(
            "-----END OF PREVIOUS\n",
            "-----BEGIN ",
            "RSA PRIVATE KEY-----\n",
            "PRIVATE-BODY-DO-NOT-EMIT\n",
            "-----END ",
            "RSA PRIVATE KEY-----\n"
        );
        for chunk_size in [1, 7, 31, 4096] {
            let mut stream = RedactingStream::new(RedactScopes::default());
            let mut output = String::new();
            for chunk in payload.as_bytes().chunks(chunk_size) {
                stream.push(chunk, |part| {
                    output.push_str(part);
                    true
                });
            }
            stream.finish(|part| output.push_str(part));

            assert!(output.starts_with("-----END OF PREVIOUS\n"), "{output:?}");
            assert!(output.contains("[REDACTED]"), "{output:?}");
            for fragment in [
                "PRIVATE-BODY",
                "BEGIN RSA PRIVATE KEY",
                "END RSA PRIVATE KEY",
            ] {
                assert!(
                    !output.contains(fragment),
                    "leaked {fragment:?} with chunk size {chunk_size}: {output:?}"
                );
            }
        }
    }

    #[test]
    fn redacting_stream_recovers_nested_begin_on_a_malformed_end_line() {
        let payload = concat!(
            "-----END OF PREVIOUS ",
            "-----BEGIN ",
            "RSA PRIVATE KEY-----\n",
            "PRIVATE-KEY-BODY-DO-NOT-EMIT\n",
            "-----END ",
            "RSA PRIVATE KEY-----\n"
        );
        assert!(
            matches!(
                pem_status(payload.as_bytes()),
                PemStatus::ClearAbove(floor) if floor > 0
            ),
            "nested BEGIN was not recovered from the malformed END line"
        );
        for chunk_size in [1, 7, 31, 4096] {
            let mut stream = RedactingStream::new(RedactScopes::default());
            let mut output = String::new();
            for chunk in payload.as_bytes().chunks(chunk_size) {
                stream.push(chunk, |part| {
                    output.push_str(part);
                    true
                });
            }
            stream.finish(|part| output.push_str(part));

            assert!(
                output.starts_with("-----END OF PREVIOUS "),
                "chunk size {chunk_size}: {output:?}"
            );
            assert!(output.contains("[REDACTED]"), "{output:?}");
            for fragment in [
                "PRIVATE-KEY-BODY-DO-NOT-EMIT",
                "BEGIN RSA PRIVATE KEY",
                "END RSA PRIVATE KEY",
            ] {
                assert!(
                    !output.contains(fragment),
                    "leaked {fragment:?} with chunk size {chunk_size}: {output:?}"
                );
            }
        }
    }

    #[test]
    fn redacting_stream_waits_for_split_nested_begin_in_malformed_end() {
        for oversized in [false, true] {
            let body = if oversized {
                "P".repeat(40 * 1024)
            } else {
                "short-body".to_owned()
            };
            let payload = format!(
                concat!(
                    "-----END MALFORMED -----BEGIN ",
                    "RSA PRIVATE KEY-----\n",
                    "{}\n",
                    "SPLIT-BEGIN-PRIVATE-BODY\n",
                    "-----END ",
                    "RSA PRIVATE KEY-----\n",
                    "AFTER-SPLIT-BEGIN\n"
                ),
                body
            );
            for chunk_size in [1, 7, 31, 4096] {
                let mut stream = RedactingStream::new(RedactScopes::default());
                let mut output = String::new();
                for chunk in payload.as_bytes().chunks(chunk_size) {
                    stream.push(chunk, |part| {
                        output.push_str(part);
                        true
                    });
                }
                stream.finish(|part| output.push_str(part));

                assert!(
                    output.ends_with("AFTER-SPLIT-BEGIN\n"),
                    "chunk size {chunk_size}, oversized {oversized}: {output:?}"
                );
                assert!(!output.contains("SPLIT-BEGIN-PRIVATE-BODY"));
                assert!(!output.contains(&"P".repeat(64)));
            }
        }
    }

    #[test]
    fn redacting_stream_waits_for_split_nested_end_in_malformed_begin() {
        for oversized in [false, true] {
            let body = if oversized {
                "P".repeat(40 * 1024)
            } else {
                "short-body".to_owned()
            };
            let payload = format!(
                concat!(
                    "-----BEGIN ",
                    "RSA PRIVATE KEY-----\n",
                    "{}\n",
                    "SPLIT-END-PRIVATE-BODY\n",
                    "-----BEGIN MALFORMED -----END CERTIFICATE-----\n",
                    "MALFORMED-LINE-BODY\n",
                    "-----END ",
                    "RSA PRIVATE KEY-----\n",
                    "AFTER-SPLIT-END\n"
                ),
                body
            );
            for chunk_size in [1, 7, 31, 4096] {
                let mut stream = RedactingStream::new(RedactScopes::default());
                let mut output = String::new();
                for chunk in payload.as_bytes().chunks(chunk_size) {
                    stream.push(chunk, |part| {
                        output.push_str(part);
                        true
                    });
                }
                stream.finish(|part| output.push_str(part));

                assert!(
                    output.ends_with("AFTER-SPLIT-END\n"),
                    "chunk size {chunk_size}, oversized {oversized}: {output:?}"
                );
                assert!(!output.contains("SPLIT-END-PRIVATE-BODY"));
                assert!(!output.contains("MALFORMED-LINE-BODY"));
                assert!(!output.contains(&"P".repeat(64)));
            }
        }
    }

    #[test]
    fn redacting_stream_treats_beginning_of_log_as_benign_through_overflow() {
        let payload = format!(
            "-----BEGINNING OF LOG-----\n{}\nAFTER-BENIGN-LOG\n",
            "L".repeat(40 * 1024)
        );
        let mut stream = RedactingStream::new(RedactScopes::default());
        let mut output = String::new();
        for chunk in payload.as_bytes().chunks(509) {
            stream.push(chunk, |part| {
                output.push_str(part);
                true
            });
        }
        stream.finish(|part| output.push_str(part));

        assert_eq!(output, payload);
    }

    #[test]
    fn redacting_stream_incomplete_pem_at_overflow_fails_closed() {
        let mut stream = RedactingStream::new(RedactScopes::default());
        let partial = "-----BEGIN RSA";
        let filler = "A".repeat(stream.flush_threshold - partial.len());
        let first = format!("{filler}{partial}");
        let mut output = String::new();
        stream.push(first.as_bytes(), |part| {
            output.push_str(part);
            true
        });
        assert_eq!(stream.pending, [] as [u8; 0]);

        stream.push(
            b" PRIVATE KEY-----\nPRIVATE-BODY-AFTER-SPLIT\n-----END RSA PRIVATE KEY-----\nafter-split\n",
            |part| {
                output.push_str(part);
                true
            },
        );
        stream.finish(|part| output.push_str(part));

        assert_eq!(output, format!("{filler}[REDACTED]"));
        assert!(!output.contains("PRIVATE-BODY-AFTER-SPLIT"));
        assert!(!output.contains("after-split"));
    }

    #[test]
    fn redacting_stream_nested_begin_does_not_pin_closed_outer_block() {
        let payload = concat!(
            "before\n",
            "-----BEGIN ",
            "RSA PRIVATE KEY-----\n",
            "OUTER-PRIVATE-BODY\n",
            "-----BEGIN CERTIFICATE-----\n",
            "NESTED-CERTIFICATE\n",
            "-----END CERTIFICATE-----\n",
            "-----END ",
            "RSA PRIVATE KEY-----\n",
            "after-nested\n"
        );
        for chunk_size in [7, 4096] {
            let mut stream = RedactingStream::new(RedactScopes::default());
            let mut output = String::new();
            for chunk in payload.as_bytes().chunks(chunk_size) {
                stream.push(chunk, |part| {
                    output.push_str(part);
                    true
                });
            }
            stream.finish(|part| output.push_str(part));

            assert_eq!(output, "before\n[REDACTED]\nafter-nested\n");
            assert!(!output.contains("OUTER-PRIVATE-BODY"));
        }
    }

    #[test]
    fn redacting_stream_requires_lifo_pem_closes() {
        for (payload, private_body, outer_label, inner_label) in [
            (
                concat!(
                    "safe\n",
                    "-----BEGIN CERTIFICATE-----\n",
                    "CERT-OUTER-BODY\n",
                    "-----BEGIN ",
                    "RSA PRIVATE KEY-----\n",
                    "RSA-DEPTH-THREE-DO-NOT-EMIT\n",
                    "-----BEGIN CERTIFICATE-----\n",
                    "CERT-INNER-BODY\n",
                    "-----END CERTIFICATE-----\n",
                    "-----END CERTIFICATE-----\n"
                ),
                "RSA-DEPTH-THREE-DO-NOT-EMIT",
                "CERTIFICATE",
                "RSA PRIVATE KEY",
            ),
            (
                concat!(
                    "safe\n",
                    "-----BEGIN ",
                    "RSA PRIVATE KEY-----\n",
                    "RSA-OUTER-CLOSE-FIRST-DO-NOT-EMIT\n",
                    "-----BEGIN CERTIFICATE-----\n",
                    "CERT-INNER-BODY\n",
                    "-----END ",
                    "RSA PRIVATE KEY-----\n"
                ),
                "RSA-OUTER-CLOSE-FIRST-DO-NOT-EMIT",
                "RSA PRIVATE KEY",
                "CERTIFICATE",
            ),
        ] {
            assert_eq!(
                pem_status(payload.as_bytes()),
                PemStatus::Unclosed {
                    begin: 5,
                    stack: Some(vec![
                        outer_label.as_bytes().to_vec(),
                        inner_label.as_bytes().to_vec(),
                    ]),
                }
            );
            for chunk_size in [1, 7, 31, 4096] {
                let mut stream = RedactingStream::new(RedactScopes::default());
                let mut output = String::new();
                for chunk in payload.as_bytes().chunks(chunk_size) {
                    stream.push(chunk, |part| {
                        output.push_str(part);
                        true
                    });
                }
                stream.finish(|part| output.push_str(part));

                assert_eq!(output, "safe\n[REDACTED]", "chunk size {chunk_size}");
                assert!(!output.contains(private_body), "{output:?}");
                assert!(!output.contains("BEGIN RSA PRIVATE KEY"));
                assert!(!output.contains("END RSA PRIVATE KEY"));
            }
        }
    }

    #[test]
    fn redacting_stream_discarding_ignores_a_certificate_close() {
        for has_private_close in [false, true] {
            let mut payload = format!(
                concat!(
                    "-----BEGIN ",
                    "PRIVATE KEY-----\n{}\n",
                    "-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n",
                    "SECRET-REMAINDER-999\n"
                ),
                "P".repeat(40 * 1024)
            );
            if has_private_close {
                payload.push_str(concat!("-----END ", "PRIVATE KEY-----tail"));
            }

            let mut stream = RedactingStream::new(RedactScopes::default());
            let mut output = String::new();
            for chunk in payload.as_bytes().chunks(509) {
                stream.push(chunk, |part| {
                    output.push_str(part);
                    true
                });
            }
            stream.finish(|part| output.push_str(part));

            assert!(output.contains("[REDACTED]"));
            assert!(!output.contains("SECRET-REMAINDER-999"), "{output:?}");
            if has_private_close {
                assert_eq!(output, "[REDACTED]tail");
            } else {
                assert_eq!(output, "[REDACTED]");
            }
        }
    }

    #[test]
    fn redacting_stream_overflow_discard_keeps_lifo_on_out_of_order_close() {
        let payload = format!(
            concat!(
                "-----BEGIN ",
                "RSA PRIVATE KEY-----\n",
                "{}\n",
                "-----BEGIN CERTIFICATE-----\n",
                "-----END ",
                "RSA PRIVATE KEY-----\n",
                "LEAK-ME\n",
                "-----END CERTIFICATE-----\n"
            ),
            "O".repeat(40 * 1024)
        );
        for chunk_size in [1, 509, 4096] {
            let mut stream = RedactingStream::new(RedactScopes::default());
            let mut output = String::new();
            for chunk in payload.as_bytes().chunks(chunk_size) {
                stream.push(chunk, |part| {
                    output.push_str(part);
                    true
                });
            }
            stream.finish(|part| output.push_str(part));

            assert_eq!(output, "[REDACTED]", "chunk size {chunk_size}");
            assert!(!output.contains("LEAK-ME"), "chunk size {chunk_size}");
        }
    }

    #[test]
    fn redacting_stream_overflow_discard_preserves_same_label_nesting() {
        let payload = format!(
            concat!(
                "-----BEGIN CERTIFICATE-----\n",
                "{}\n",
                "-----BEGIN CERTIFICATE-----\n",
                "INNER-BODY\n",
                "-----END CERTIFICATE-----\n",
                "OUTER-AFTER-INNER\n",
                "-----END CERTIFICATE-----\n",
                "AFTER-OUTER\n"
            ),
            "O".repeat(40 * 1024)
        );
        for chunk_size in [1, 509, 4096] {
            let mut stream = RedactingStream::new(RedactScopes::default());
            let mut output = String::new();
            for chunk in payload.as_bytes().chunks(chunk_size) {
                stream.push(chunk, |part| {
                    output.push_str(part);
                    true
                });
            }
            stream.finish(|part| output.push_str(part));

            assert_eq!(
                output, "[REDACTED]\nAFTER-OUTER\n",
                "chunk size {chunk_size}"
            );
            assert!(!output.contains("INNER-BODY"));
            assert!(!output.contains("OUTER-AFTER-INNER"));
        }
    }

    #[test]
    fn redacting_stream_preserves_exact_pem_labels_across_overflow() {
        let payload = format!(
            concat!(
                "safe\n",
                "-----BEGIN  PRIVATE KEY-----\n",
                "{}\n",
                "-----END PRIVATE KEY-----\n",
                "LEAK-AFTER-DOUBLE-SPACE-BEGIN\n"
            ),
            "K".repeat(40 * 1024)
        );
        for chunk_size in [1, 31, 4096] {
            let mut stream = RedactingStream::new(RedactScopes::default());
            let mut output = String::new();
            for chunk in payload.as_bytes().chunks(chunk_size) {
                stream.push(chunk, |part| {
                    output.push_str(part);
                    true
                });
            }
            stream.finish(|part| output.push_str(part));
            assert!(
                !output.contains("LEAK-AFTER-DOUBLE-SPACE-BEGIN"),
                "{output:?}"
            );
            assert!(!output.contains(&"K".repeat(64)), "{output:?}");
            assert!(output.starts_with("safe\n[REDACTED]"), "{output:?}");
        }
    }

    #[test]
    fn redacting_stream_rejects_partial_nested_marker_at_newline_end() {
        for oversized in [false, true] {
            let padding = if oversized {
                "B".repeat(40 * 1024)
            } else {
                "body".to_owned()
            };
            let payload = format!(
                concat!(
                    "safe\n",
                    "-----BEGIN PRIVATE KEY-----\n",
                    "{}\n",
                    "-----END PRIVATE KEY-----BEGIN\n",
                    "LEAK-SECRET-AFTER-PARTIAL-NESTED\n",
                    "-----END PRIVATE KEY-----\n",
                    "AFTER-REAL-END\n"
                ),
                padding
            );
            for chunk_size in [1, 7, 31, 4096] {
                let mut stream = RedactingStream::new(RedactScopes::default());
                let mut output = String::new();
                for chunk in payload.as_bytes().chunks(chunk_size) {
                    stream.push(chunk, |part| {
                        output.push_str(part);
                        true
                    });
                }
                stream.finish(|part| output.push_str(part));
                assert!(
                    !output.contains("LEAK-SECRET-AFTER-PARTIAL-NESTED"),
                    "oversized={oversized} chunk={chunk_size}: {output:?}"
                );
                assert!(
                    output.ends_with("AFTER-REAL-END\n"),
                    "oversized={oversized} chunk={chunk_size}: {output:?}"
                );
            }
        }
    }

    #[test]
    fn pem_status_fails_closed_beyond_the_nesting_limit() {
        let payload = concat!("-----BEGIN ", "PRIVATE KEY-----\n").repeat(MAX_PEM_NESTING + 1);
        assert_eq!(
            pem_status(payload.as_bytes()),
            PemStatus::UnclosedFailClosed { begin: 0 }
        );
    }

    #[test]
    fn pem_status_tracks_every_block_and_partial_markers() {
        // A closed certificate block must never clear an earlier unclosed
        // private-key block.
        let bypass = concat!(
            "safe\n-----BEGIN ",
            "RSA PRIVATE KEY-----\nSECRET\n-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----tail"
        )
        .as_bytes();
        assert_eq!(
            pem_status(bypass),
            PemStatus::Unclosed {
                begin: 5,
                stack: Some(vec![b"RSA PRIVATE KEY".to_vec()]),
            }
        );

        // The earliest of several unclosed private-key blocks is reported.
        let two_private = concat!(
            "-----BEGIN ",
            "RSA PRIVATE KEY-----\nFIRST\n-----BEGIN ",
            "OPENSSH PRIVATE KEY-----\nSECOND"
        )
        .as_bytes();
        assert_eq!(
            pem_status(two_private),
            PemStatus::Unclosed {
                begin: 0,
                stack: Some(vec![
                    b"RSA PRIVATE KEY".to_vec(),
                    b"OPENSSH PRIVATE KEY".to_vec(),
                ]),
            }
        );

        // An END marker whose label does not match the open block never closes it.
        let mismatched = concat!(
            "-----BEGIN ",
            "RSA PRIVATE KEY-----\nX\n-----END CERTIFICATE-----"
        )
        .as_bytes();
        assert_eq!(
            pem_status(mismatched),
            PemStatus::Unclosed {
                begin: 0,
                stack: Some(vec![b"RSA PRIVATE KEY".to_vec()]),
            }
        );

        // Properly label-matched blocks clear the region above their close.
        let closed = concat!(
            "pre\n-----BEGIN ",
            "PRIVATE KEY-----\nX\n-----END PRIVATE KEY-----tail"
        )
        .as_bytes();
        assert!(matches!(pem_status(closed), PemStatus::ClearAbove(_)));

        // Incomplete and partial BEGIN markers at the buffer end stay unclosed.
        for (bytes, begin) in [
            (&b"safe\n-----BEGIN PRIV"[..], 5),
            (&b"safe\n-----BEGIN "[..], 5),
            (&b"safe\n-----BEGIN"[..], 5),
            (&b"safe-----"[..], 4),
            (&b"safe-----B"[..], 4),
        ] {
            assert_eq!(
                pem_status(bytes),
                PemStatus::Unclosed { begin, stack: None }
            );
        }

        // Benign dash runs that cannot begin a marker stay clear.
        assert_eq!(pem_status(b"safe-----X"), PemStatus::ClearAbove(0));
        assert_eq!(pem_status(b"no markers here"), PemStatus::ClearAbove(0));
    }

    #[test]
    fn redacting_stream_never_clears_an_unclosed_private_key_with_a_closed_certificate() {
        let cert_block = "-----BEGIN CERTIFICATE-----\nCERT-BODY-731\n-----END CERTIFICATE-----";
        let rsa_begin = concat!("-----BEGIN ", "RSA PRIVATE KEY-----");
        // With newlines between every block and entirely at EOF: the closed
        // certificate block must not clear the earlier unclosed private key.
        for payload in [
            format!("safe-prefix\n{rsa_begin}\nPRIVATE-BODY-917\n{cert_block}\n"),
            format!("safe-prefix\n{rsa_begin}\nPRIVATE-BODY-917\n{cert_block}"),
        ] {
            for chunk_size in [13, 4096] {
                let mut stream = RedactingStream::new(RedactScopes::default());
                let mut output = String::new();
                for chunk in payload.as_bytes().chunks(chunk_size) {
                    stream.push(chunk, |part| {
                        output.push_str(part);
                        true
                    });
                }
                stream.finish(|part| output.push_str(part));

                assert_eq!(output, "safe-prefix\n[REDACTED]", "chunk size {chunk_size}");
                assert!(!output.contains("PRIVATE-BODY"), "{output:?}");
                assert!(!output.contains("CERT-BODY"), "{output:?}");
                assert!(!output.contains("-----BEGIN"), "{output:?}");
                assert!(!output.contains("-----END"), "{output:?}");
            }
        }
    }

    #[test]
    fn redacting_stream_holds_the_earliest_of_two_unclosed_private_keys() {
        let payload = concat!(
            "safe\n",
            "-----BEGIN ",
            "RSA PRIVATE KEY-----\n",
            "FIRST-PRIVATE-BODY-628\n",
            "-----BEGIN ",
            "OPENSSH PRIVATE KEY-----\n",
            "SECOND-PRIVATE-BODY-917"
        );
        for chunk_size in [7, 4096] {
            let mut stream = RedactingStream::new(RedactScopes::default());
            let mut output = String::new();
            for chunk in payload.as_bytes().chunks(chunk_size) {
                stream.push(chunk, |part| {
                    output.push_str(part);
                    true
                });
            }
            stream.finish(|part| output.push_str(part));

            assert_eq!(output, "safe\n[REDACTED]", "chunk size {chunk_size}");
            assert!(!output.contains("FIRST-PRIVATE"), "{output:?}");
            assert!(!output.contains("SECOND-PRIVATE"), "{output:?}");
            assert!(!output.contains("-----BEGIN"), "{output:?}");
        }
    }

    #[test]
    fn redacting_stream_caps_overlap_for_very_large_secret_values() {
        let secret = "S".repeat(MAX_REDACT_OVERLAP + 1024);
        let stream = RedactingStream::new(scope_with("LARGE_SECRET", &secret));
        assert_eq!(stream.overlap_bytes, MAX_REDACT_OVERLAP);
        assert_eq!(stream.flush_threshold, 2 * MAX_REDACT_OVERLAP);
    }

    #[test]
    fn redacting_stream_bounds_pending_for_secrets_beyond_the_overlap_ceiling() {
        // A 300 KiB configured secret inside 900 KiB of unbroken output: the
        // forced overflow flush must never retain the whole oversized text,
        // so `pending` stays bounded by the flush threshold (twice
        // MAX_REDACT_OVERLAP plus one chunk) instead of growing with the
        // output, and the stream still completes with the secret redacted.
        let secret = format!("OVERSIZED-{}", "S".repeat(300 * 1024));
        let payload = format!(
            "{}{secret}{}",
            "A".repeat(300 * 1024),
            "B".repeat(300 * 1024)
        );
        let mut stream = RedactingStream::new(scope_with("OVERSIZED", &secret));
        let mut output = String::new();
        let mut peak_pending = 0_usize;
        for chunk in payload.as_bytes().chunks(REDACT_CHUNK_SIZE) {
            stream.push(chunk, |part| {
                output.push_str(part);
                true
            });
            peak_pending = peak_pending.max(stream.pending.len());
        }
        stream.finish(|part| output.push_str(part));

        assert!(
            peak_pending <= 2 * MAX_REDACT_OVERLAP + REDACT_CHUNK_SIZE,
            "pending grew to {peak_pending} bytes"
        );
        assert!(!output.contains("OVERSIZED-"), "{output:?}");
        assert!(!output.contains(&"S".repeat(64)), "{output:?}");
        assert!(output.contains("[REDACTED]"));
        assert!(output.contains(&"A".repeat(1024)));
        assert!(
            output.ends_with(&"B".repeat(1024)),
            "benign tail was lost: {} bytes",
            output.len()
        );
    }

    #[test]
    fn shared_output_stays_bounded_and_redacts_once_the_budget_is_exhausted() {
        // A 300 KiB secret streamed through a 24-byte budget: once the budget
        // is exhausted the owning slot keeps feeding the head-and-tail buffer
        // while its redactor pending stays bounded, and the captured output
        // never contains the secret.
        let secret = format!("DRAIN-{}", "U".repeat(300 * 1024));
        let mut output = SharedOutput::with_secrets(24, scope_with("DRAIN", &secret));
        let mut payload = vec![b'A'; 300 * 1024];
        payload.extend_from_slice(secret.as_bytes());
        payload.extend_from_slice(&vec![b'B'; 300 * 1024]);
        for chunk in payload.chunks(REDACT_CHUNK_SIZE) {
            output.push(OutputStream::Stdout, chunk);
            assert!(
                output.stdout.redactor.pending.len() <= 2 * MAX_REDACT_OVERLAP + REDACT_CHUNK_SIZE,
                "pending grew to {} bytes",
                output.stdout.redactor.pending.len()
            );
        }
        let (stdout, stderr, truncated) = output.finish();
        assert!(truncated);
        assert_eq!(stderr.len(), 0);
        assert!(!stdout.contains("DRAIN-"), "{stdout:?}");
        assert!(!stdout.contains(&"U".repeat(16)), "{stdout:?}");
        assert!(stdout.replace(TRUNCATION_MARKER, "").len() <= 24);
    }

    #[test]
    fn redacting_stream_continuations_never_emit_raw_secret_tails() {
        // `password=` followed by a 40 KiB unbroken value: the forced overflow
        // flush must keep the whole redacted form and never re-emit the value
        // without its syntactic prefix.
        let mut assignment = RedactingStream::new(RedactScopes::default());
        let mut assignment_out = String::new();
        let assignment_payload = format!("password={}\nbenign after", "V".repeat(40 * 1024));
        assignment.push(assignment_payload.as_bytes(), |part| {
            assignment_out.push_str(part);
            true
        });
        assignment.finish(|part| assignment_out.push_str(part));
        assert!(
            assignment_out.contains("password=[REDACTED]"),
            "{assignment_out:?}"
        );
        assert!(
            assignment_out.contains("benign after"),
            "{assignment_out:?}"
        );
        assert!(
            !assignment_out.contains(&"V".repeat(8)),
            "leaked assignment value in {assignment_out:?}"
        );

        // `Authorization: Bearer ` followed by a 40 KiB unbroken token.
        let mut bearer = RedactingStream::new(RedactScopes::default());
        let mut bearer_out = String::new();
        let bearer_payload = format!(
            "Authorization: Bearer {} trailing_ok",
            "q".repeat(40 * 1024)
        );
        bearer.push(bearer_payload.as_bytes(), |part| {
            bearer_out.push_str(part);
            true
        });
        bearer.finish(|part| bearer_out.push_str(part));
        assert!(bearer_out.contains("[REDACTED]"), "{bearer_out:?}");
        assert!(bearer_out.contains("trailing_ok"), "{bearer_out:?}");
        assert!(
            !bearer_out.contains(&"q".repeat(8)),
            "leaked bearer token in {bearer_out:?}"
        );

        // `Authorization: Basic ` followed by a 40 KiB unbroken credential.
        let mut basic = RedactingStream::new(RedactScopes::default());
        let mut basic_out = String::new();
        let basic_payload = format!(
            "Authorization: Basic {} trailing_basic",
            "Q".repeat(40 * 1024)
        );
        basic.push(basic_payload.as_bytes(), |part| {
            basic_out.push_str(part);
            true
        });
        basic.finish(|part| basic_out.push_str(part));
        assert!(basic_out.contains("[REDACTED]"), "{basic_out:?}");
        assert!(basic_out.contains("trailing_basic"), "{basic_out:?}");
        assert!(
            !basic_out.contains(&"Q".repeat(8)),
            "leaked basic credential in {basic_out:?}"
        );

        // `sk-` followed by a 40 KiB unbroken key.
        let mut api_key = RedactingStream::new(RedactScopes::default());
        let mut api_key_out = String::new();
        let api_key_payload = format!("sk-{} done", "z".repeat(40 * 1024));
        api_key.push(api_key_payload.as_bytes(), |part| {
            api_key_out.push_str(part);
            true
        });
        api_key.finish(|part| api_key_out.push_str(part));
        assert!(api_key_out.contains("[REDACTED]"), "{api_key_out:?}");
        assert!(api_key_out.contains("done"), "{api_key_out:?}");
        assert!(
            !api_key_out.contains(&"z".repeat(8)),
            "leaked api key in {api_key_out:?}"
        );
    }

    #[test]
    fn mask_detection_does_not_consume_single_json_array_brackets() {
        assert!(!redaction_mask_crosses_cut(r#"{"items": ["#, "]}"));
        assert!(redaction_mask_crosses_cut("prefix [R", "EDACTED] suffix"));
    }

    #[test]
    fn cookie_overflow_seeds_mid_value_and_later_pair_continuations() {
        let secret = format!("syn{}_{}", "theticOpaque", "SessionValue431Q7wE9rT2yU5");
        for header in ["Cookie", "Set-Cookie"] {
            let payload = format!(
                "{header}: preferences={}; sid={secret}\n",
                "p".repeat(8 * 1024)
            );
            let secret_start = payload.find(&secret).unwrap();
            for split in [
                secret_start.saturating_sub(2),
                secret_start,
                secret_start + secret.len() / 2,
                secret_start + secret.len(),
            ] {
                let mut stream = RedactingStream::new(scope_with("COOKIE_OVERFLOW", &secret));
                stream.flush_threshold = 8 * 1024;
                let mut output = String::new();
                stream.push(&payload.as_bytes()[..split], |part| {
                    output.push_str(part);
                    true
                });
                stream.push(&payload.as_bytes()[split..], |part| {
                    output.push_str(part);
                    true
                });
                stream.finish(|part| output.push_str(part));
                assert_no_secret_fragment(&output, &secret);
                assert!(output.contains(REDACTED_PLACEHOLDER), "{output:?}");
                assert!(!output.contains("Cookie: a="), "{output:?}");
                assert!(!output.contains("; sid="), "{output:?}");
            }
        }
    }

    #[test]
    fn long_single_line_cookie_and_compound_keys_keep_redaction_context() {
        let secret = format!("syn{}_{}", "theticOpaque", "SessionValue431Q7wE9rT2yU5");
        let payloads = [
            (
                "cookie",
                format!(
                    "Cookie: preferences={}; sid={secret}; token={secret}; theme=dark\n",
                    "prefs".repeat(12_000)
                ),
            ),
            (
                "api-key",
                format!("{}api-key={secret} done\n", "p".repeat(40 * 1024)),
            ),
            ("credential", format!("credential={secret} done\n")),
            ("passphrase", format!("passphrase={secret} done\n")),
            ("service-token", format!("service-token={secret} done\n")),
        ];
        for (name, payload) in payloads {
            for chunk_size in [1, 7, 31, 509, 4096, 8192] {
                let mut stream = RedactingStream::new(RedactScopes::default());
                let mut output = String::new();
                for chunk in payload.as_bytes().chunks(chunk_size) {
                    stream.push(chunk, |part| {
                        output.push_str(part);
                        true
                    });
                }
                stream.finish(|part| output.push_str(part));
                assert_no_secret_fragment(&output, &secret);
                assert!(
                    output.contains(REDACTED_PLACEHOLDER),
                    "{name} at chunk size {chunk_size}: no mask in {output:?}"
                );
            }

            let mut shared = SharedOutput::new(4096);
            for chunk in payload.as_bytes().chunks(509) {
                shared.push(OutputStream::Stdout, chunk);
            }
            let (stdout, stderr, _) = shared.finish();
            assert_no_secret_fragment(&format!("{stdout}{stderr}"), &secret);
        }
    }

    #[test]
    fn redacted_capture_previews_never_split_masks() {
        let secret = format!("Q7wE{}", "9rT2yU5iO8pA3sD6fG1hJ4kL0zXcVbNm");
        for offset in 0..=secret.len() {
            let payload = format!("{}{secret}{}", "a".repeat(12), "b".repeat(48));
            let mut shared = SharedOutput::with_secrets(24, scope_with("MASK_CUT", &secret));
            shared.push(OutputStream::Stdout, payload.as_bytes());
            let (stdout, _, _) = shared.finish();
            assert_no_secret_fragment(&stdout, &secret);
            assert_no_secret_fragment(&char_preview(&stdout, 4 + offset), &secret);
        }
    }

    #[test]
    fn redacting_stream_handles_regex_patterns_unicode_and_oversized_lines() {
        let secret = "K8m-boundary-secret-99123";
        let mut stream = RedactingStream::new(scope_with("BOUNDARY", secret));
        let mut emitted = String::new();
        let mut payload = vec![b'A'; 32 * 1024 - 8];
        payload.extend_from_slice(secret.as_bytes());
        payload.extend_from_slice(b" ");
        payload.extend_from_slice(&vec![b'B'; 40 * 1024]);
        payload.extend_from_slice(b"password=hunter2_secret_value");
        payload.extend_from_slice(&vec![b'C'; 4 * 1024]);
        payload.push(b'\n');

        let mut peak_pending = 0_usize;
        for chunk in payload.chunks(4096) {
            stream.push(chunk, |part| {
                emitted.push_str(part);
                true
            });
            peak_pending = peak_pending.max(stream.pending.len());
        }
        stream.finish(|part| emitted.push_str(part));

        assert!(
            peak_pending < stream.flush_threshold,
            "pending buffer exceeded threshold: {peak_pending} >= {}",
            stream.flush_threshold
        );
        assert!(!emitted.contains("K8m"));
        assert!(!emitted.contains("99123"));
        assert!(!emitted.contains("hunter2_secret_value"));
        assert!(emitted.contains("password=[REDACTED]"));

        // Long unbroken `sk-` token across forced overflow flushes does not leak tail.
        let mut token_stream = RedactingStream::new(RedactScopes::default());
        let mut token_out = String::new();
        token_stream.push(b"sk-", |part| {
            token_out.push_str(part);
            true
        });
        let body = vec![b'x'; 70 * 1024];
        token_stream.push(&body, |part| {
            token_out.push_str(part);
            true
        });
        token_stream.push(b" tail-marker\n", |part| {
            token_out.push_str(part);
            true
        });
        token_stream.finish(|part| token_out.push_str(part));
        assert_eq!(token_out, "[REDACTED] tail-marker\n");

        // Secret longer than DEFAULT_REDACT_OVERLAP scales overlap dynamically.
        let long_secret = format!("LONGSECRET_{}", "S".repeat(DEFAULT_REDACT_OVERLAP + 2048));
        let mut long_stream = RedactingStream::new(scope_with("LONG", &long_secret));
        let mut long_out = String::new();
        let mut long_payload = vec![b'Z'; 40 * 1024];
        long_payload.extend_from_slice(long_secret.as_bytes());
        long_payload.extend_from_slice(b"Z");
        long_stream.push(&long_payload, |part| {
            long_out.push_str(part);
            true
        });
        long_stream.finish(|part| long_out.push_str(part));
        assert!(!long_out.contains("LONGSECRET_"));
        assert!(long_out.contains("[REDACTED]"));

        // Non-ASCII character and quote-with-space before a keyword stay safe.
        assert!(ends_with_pending_secret_prefix("cléépassword\n"));
        assert!(ends_with_pending_secret_prefix("password:\n"));
        assert!(ends_with_pending_secret_prefix("\"password \"\n"));
        assert!(ends_with_pending_secret_prefix("password = \"  \n"));
        assert!(!ends_with_pending_secret_prefix("clééok\n"));
    }

    #[test]
    fn redacting_stream_stays_linear_on_adversarial_colons_and_unclosed_pem() {
        use std::time::{Duration, Instant};

        // Quoted keyword with trailing space before newline stays held and redacts.
        let mut quoted = RedactingStream::new(RedactScopes::default());
        let mut quoted_out = String::new();
        quoted.push(b"\"password \"\n", |part| {
            quoted_out.push_str(part);
            true
        });
        assert_eq!(quoted_out.len(), 0);
        quoted.push(b": hunter2_secret\n", |part| {
            quoted_out.push_str(part);
            true
        });
        quoted.finish(|part| quoted_out.push_str(part));
        assert!(!quoted_out.contains("hunter2_secret"));
        assert!(quoted_out.contains("[REDACTED]"));

        // Invalid UTF-8 prefix + 16,384 `:\n` lines must not trigger quadratic copies.
        let started = Instant::now();
        let mut colons = Vec::with_capacity(1 + 2 * 16_384 + 32);
        colons.push(0xff);
        for _ in 0..16_384 {
            colons.extend_from_slice(b":\n");
        }
        colons.extend_from_slice(b"sk-colon-secret-1234567890\n");
        let mut colon_stream = RedactingStream::new(RedactScopes::default());
        let mut colon_out = String::new();
        let mut peak_pending = 0_usize;
        for chunk in colons.chunks(4096) {
            colon_stream.push(chunk, |part| {
                colon_out.push_str(part);
                true
            });
            peak_pending = peak_pending.max(colon_stream.pending.len());
        }
        colon_stream.finish(|part| colon_out.push_str(part));
        assert!(peak_pending < colon_stream.flush_threshold);
        assert!(colon_out.contains('\u{fffd}'));
        assert!(!colon_out.contains("sk-colon-secret-1234567890"));
        assert!(colon_out.contains("[REDACTED]"));
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "colon stress took {:?}",
            started.elapsed()
        );

        // Unclosed PEM header followed by 16,384 `a ` tokens must stay linear and bounded.
        let started = Instant::now();
        let mut pem = b"-----BEGIN PRIVATE KEY-----\n".to_vec();
        for _ in 0..16_384 {
            pem.extend_from_slice(b"a ");
        }
        pem.extend_from_slice(b"sk-1234567890123456\n");
        let mut pem_stream = RedactingStream::new(RedactScopes::default());
        let mut pem_out = String::new();
        let mut pem_peak = 0_usize;
        for chunk in pem.chunks(4096) {
            pem_stream.push(chunk, |part| {
                pem_out.push_str(part);
                true
            });
            pem_peak = pem_peak.max(pem_stream.pending.len());
        }
        pem_stream.finish(|part| pem_out.push_str(part));
        assert!(pem_peak < pem_stream.flush_threshold);
        assert!(!pem_out.contains("sk-1234567890123456"));
        assert!(pem_out.contains("[REDACTED]"));
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "unclosed PEM stress took {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn redacting_stream_holds_pem_and_multiline_and_handles_zero_budget() {
        let mut stream = RedactingStream::new(RedactScopes::default());
        let mut out = String::new();
        let pem = concat!(
            "before\n",
            "-----BEGIN RSA PRIVATE KEY-----\n",
            "MIIEowIBAAKCAQEAsecretlineone\n",
            "MIIEowIBAAKCAQEAsecretlinetwo\n",
            "-----END RSA PRIVATE KEY-----\n",
            "after\n",
        );
        for chunk in pem.as_bytes().chunks(13) {
            stream.push(chunk, |part| {
                out.push_str(part);
                true
            });
        }
        stream.finish(|part| out.push_str(part));
        assert_eq!(out, "before\n[REDACTED]\nafter\n");

        let mut zero = SharedOutput::with_secrets(0, RedactScopes::default());
        zero.push(OutputStream::Stdout, b"sk-1234567890123456");
        let (stdout, stderr, truncated) = zero.finish();
        assert!(truncated);
        assert_eq!(stdout, TRUNCATION_MARKER);
        assert_eq!(stderr.len(), 0);
    }

    #[tokio::test]
    async fn local_execute_redacts_secrets_before_truncation() {
        let directory = tempdir().unwrap();
        let mut scope = SecretScope::in_memory();
        scope
            .set("LOCAL_API_KEY", "Q7x-local-secret-88210")
            .unwrap();
        let terminal = LocalTerminal::with_limits(directory.path().to_path_buf(), 5, 24)
            .with_secrets(Arc::new(scope));
        let req = ExecRequest {
            command: "printf '01234567890123456789Q7x-local-secret-88210'".to_owned(),
            ..ExecRequest::default()
        };
        let output = terminal.execute(&req).await.unwrap();
        assert_eq!(output.exit_code, 0);
        assert!(output.truncated);
        assert!(!output.stdout.contains("Q7x"));
        assert!(!output.stdout.contains("88210"));
        assert!(output.stdout.contains("[REDACTED]"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn local_normal_exit_kills_orphaned_grandchildren_without_reap_race() {
        use std::time::{Duration, Instant};

        let directory = tempdir().unwrap();
        let terminal = LocalTerminal::with_limits(directory.path().to_path_buf(), 5, 4096);
        let req = ExecRequest {
            command: "sleep 30 & echo $!; sleep 0.05; exit 0".to_owned(),
            ..ExecRequest::default()
        };
        let started = Instant::now();
        let output = tokio::time::timeout(Duration::from_secs(5), terminal.execute(&req))
            .await
            .expect("normal exit with grandchild holding stdout hung")
            .unwrap();
        let elapsed = started.elapsed();
        assert_eq!(output.exit_code, 0);
        assert!(!output.timed_out);
        assert!(
            elapsed < Duration::from_secs(2),
            "expected prompt EOF after killing grandchild, took {elapsed:?}"
        );
        let pid = output.stdout.trim().parse::<u32>().unwrap();
        assert_pid_gone(pid).await;
    }

    #[cfg(unix)]
    async fn assert_pid_gone(pid: u32) {
        use std::time::Duration;

        let raw = i32::try_from(pid).unwrap();
        let target = rustix::process::Pid::from_raw(raw).unwrap();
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
        panic!("grandchild process {pid} survived leader exit");
    }

    #[tokio::test]
    async fn spawn_errors_redact_secret_bearing_program_paths() {
        let secret = "spawn-redaction-fixture-value";
        let scopes = scope_with("SPAWN_PATH_SECRET", secret);
        let argv = vec![format!("/definitely/missing/bin/{secret}")];
        let env = std::collections::BTreeMap::new();
        let error = run_argv_with_options(
            &argv,
            RunOptions {
                cwd: None,
                cwd_fd: None,
                env: &env,
                timeout_secs: 5,
                max_output_bytes: 1024,
                backend_label: "local",
                secrets: &scopes,
                memory_scope: None,
            },
        )
        .await
        .unwrap_err();
        let HermesError::Io(io_error) = &error else {
            panic!("spawn failure must surface as an I/O error, got {error}");
        };
        assert_eq!(io_error.kind(), std::io::ErrorKind::NotFound);
        let message = error.to_string();
        assert!(!message.contains(secret), "leaked secret in {message}");
    }

    #[test]
    fn child_spawn_env_strips_session_bus_coordinates_fail_closed() {
        let mut extra = std::collections::BTreeMap::new();
        extra.insert("XDG_RUNTIME_DIR".to_owned(), "/run/user/1000".to_owned());
        extra.insert(
            "DBUS_SESSION_BUS_ADDRESS".to_owned(),
            "unix:path=/run/user/1000/bus".to_owned(),
        );
        extra.insert("xdg_runtime_dir".to_owned(), "/run/user/1000".to_owned());
        extra.insert("KEEP".to_owned(), "value".to_owned());
        let env = super::child_spawn_env(&extra).unwrap();
        let keys: Vec<&str> = env.iter().map(|(key, _)| key.as_str()).collect();
        assert!(
            keys.contains(&"KEEP"),
            "harmless explicit entries must survive"
        );
        for (key, value) in &env {
            assert!(
                !super::is_session_bus_env_key(key),
                "session-bus coordinate {key}={value} leaked into the child environment"
            );
        }
    }

    #[test]
    fn child_spawn_env_strips_known_terminal_identity_vars_only() {
        let mut extra = std::collections::BTreeMap::new();
        for key in [
            "TERM_PROGRAM",
            "TERM_PROGRAM_VERSION",
            "KITTY_WINDOW_ID",
            "WEZTERM_PANE",
            "WT_SESSION",
            "ITERM_SESSION_ID",
            "TMUX",
            "TMUX_PANE",
            "VTE_VERSION",
            "ZELLIJ_SESSION_NAME",
        ] {
            extra.insert(key.to_owned(), "launching-terminal".to_owned());
        }
        for (key, value) in [
            ("TERM", "xterm-256color"),
            ("KITTY_CONFIG_DIRECTORY", "/home/user/.config/kitty"),
            ("ZELLIJ_CONFIG_DIR", "/home/user/.config/zellij"),
            ("VSCODE_GIT_IPC_HANDLE", "/tmp/vscode-git.sock"),
            ("UNRELATED_SETTING", "kept"),
        ] {
            extra.insert(key.to_owned(), value.to_owned());
        }

        let env = super::child_spawn_env(&extra).unwrap();
        for (key, _) in &env {
            assert!(
                !crate::bounded::TERMINAL_IDENTITY_ENV_KEYS.contains(&key.as_str()),
                "terminal identity variable {key} leaked into the child environment"
            );
        }
        for (key, value) in [
            ("TERM", "xterm-256color"),
            ("KITTY_CONFIG_DIRECTORY", "/home/user/.config/kitty"),
            ("ZELLIJ_CONFIG_DIR", "/home/user/.config/zellij"),
            ("VSCODE_GIT_IPC_HANDLE", "/tmp/vscode-git.sock"),
            ("UNRELATED_SETTING", "kept"),
        ] {
            assert!(
                env.iter()
                    .any(|(candidate, actual)| candidate == key && actual == value),
                "user setting {key} was stripped"
            );
        }
    }

    #[test]
    fn scope_payload_relay_strips_session_bus_coordinates_before_the_payload() {
        let payload = vec![
            "sh".to_owned(),
            "-c".to_owned(),
            "printf payload-ran".to_owned(),
        ];
        let relayed = super::scope_payload_argv(&payload);
        assert_eq!(relayed[0], "/bin/sh");
        assert_eq!(relayed[1], "-c");
        let env_program = super::trusted_env_program();
        assert!(Path::new(env_program).is_absolute());
        assert_eq!(
            relayed[2],
            format!(
                "unset XDG_RUNTIME_DIR DBUS_SESSION_BUS_ADDRESS; case \"$1\" in -?*) exec {env_program} -- \"$@\" ;; *) exec \"$@\" ;; esac"
            )
        );
        assert!(!relayed[2].contains(" exec env --"));
        for key in super::SESSION_BUS_ENV_KEYS {
            assert!(
                relayed[2].contains(*key),
                "relay script dropped the session-bus coordinate {key}"
            );
        }
        // The payload argv survives untouched as the relay's positional
        // parameters: the fourth element is the $0 placeholder, and $@ is
        // exactly the payload.
        assert_eq!(relayed[3], "sh");
        assert_eq!(&relayed[4..], payload.as_slice());
    }

    #[cfg(unix)]
    #[test]
    fn scope_payload_relay_executes_leading_dash_programs() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir().unwrap();
        let probe = directory.path().join("-relay-probe");
        std::fs::write(
            &probe,
            "#!/bin/sh\nif [ -n \"${XDG_RUNTIME_DIR:-}\" ] || [ -n \"${DBUS_SESSION_BUS_ADDRESS:-}\" ]; then printf leak; elif [ \"${RELAY_KEEP:-}\" != kept ]; then printf missing; else printf clean; fi\n",
        )
        .unwrap();
        let mut permissions = std::fs::metadata(&probe).unwrap().permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(&probe, permissions).unwrap();
        // The `env --` detour resolves the leading-dash program through
        // PATH, so the probe directory must lead the inherited one.
        let probe_path = format!(
            "{}:{}",
            directory.path().display(),
            std::env::var("PATH").unwrap_or_default()
        );
        let payload = vec!["-relay-probe".to_owned()];
        let relayed = super::scope_payload_argv(&payload);
        let output = std::process::Command::new(&relayed[0])
            .args(&relayed[1..])
            .env_clear()
            .env("PATH", &probe_path)
            .env("XDG_RUNTIME_DIR", "/run/user/1000")
            .env("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/1000/bus")
            .env("RELAY_KEEP", "kept")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "relay did not run the leading-dash probe: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        assert_eq!(stdout, "clean");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn spawned_child_environment_never_carries_session_bus_coordinates() {
        let mut env = std::collections::BTreeMap::new();
        env.insert("XDG_RUNTIME_DIR".to_owned(), "/run/user/1000".to_owned());
        env.insert(
            "DBUS_SESSION_BUS_ADDRESS".to_owned(),
            "unix:path=/run/user/1000/bus".to_owned(),
        );
        env.insert("CUSTOM_MARKER".to_owned(), "kept-value".to_owned());
        let secrets = RedactScopes::default();
        let output = run_argv_with_options(
            &[
                "sh".to_owned(),
                "-c".to_owned(),
                "if [ -n \"${XDG_RUNTIME_DIR:-}\" ] || [ -n \"${DBUS_SESSION_BUS_ADDRESS:-}\" ]; then printf leak; elif [ \"${CUSTOM_MARKER:-}\" != \"kept-value\" ]; then printf missing; else printf clean; fi".to_owned(),
            ],
            RunOptions {
                cwd: None,
                cwd_fd: None,
                env: &env,
                timeout_secs: 30,
                max_output_bytes: 4096,
                backend_label: "local",
                secrets: &secrets,
                memory_scope: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(output.exit_code, 0, "child failed: {}", output.stderr);
        assert_eq!(output.stdout, "clean");
    }

    #[test]
    fn resolve_spawn_cwd_without_descriptor_keeps_unpinned_path_fallback() {
        #[cfg(windows)]
        let path = Path::new(r"C:\resolve-spawn-cwd-unpinned-probe");
        #[cfg(not(windows))]
        let path = Path::new("/resolve-spawn-cwd-unpinned-probe");
        let Some(resolved) =
            resolve_spawn_cwd(Some(path), None).expect("unpinned resolution must not fail")
        else {
            panic!("unpinned resolution must keep the explicit path");
        };
        assert_eq!(resolved.path(), path);
    }

    #[test]
    fn macos_system_root_alias_predicate_only_accepts_the_two_verified_links() {
        for (ancestor, target) in [
            ("/var", "private/var"),
            ("/var", "/private/var"),
            ("/tmp", "private/tmp"),
            ("/tmp", "/private/tmp"),
        ] {
            assert!(
                macos_system_root_alias_is_verified(Path::new(ancestor), Some(Path::new(target))),
                "verified SIP alias must be accepted: {ancestor} -> {target}"
            );
        }

        for (ancestor, target) in [
            ("/var", "/evil"),
            ("/tmp", "private/var"),
            ("/var/folders/link", "private/var"),
            ("/private/var", "private/var"),
            ("/var", "private/var/../evil"),
        ] {
            assert!(
                !macos_system_root_alias_is_verified(Path::new(ancestor), Some(Path::new(target))),
                "unverified symlink must be rejected: {ancestor} -> {target}"
            );
        }
        assert!(!macos_system_root_alias_is_verified(
            Path::new("/var"),
            None
        ));
    }

    #[cfg(unix)]
    #[test]
    fn resolve_spawn_cwd_rejects_direct_and_ancestor_symlinks() {
        use std::os::unix::fs::symlink;

        let root = tempdir().unwrap();
        let target = tempdir().unwrap();
        let nested = target.path().join("nested");
        std::fs::create_dir(&nested).unwrap();
        let direct = root.path().join("direct");
        symlink(target.path(), &direct).unwrap();
        for path in [
            direct.clone(),
            direct.join("nested"),
            direct.join("nested/.."),
        ] {
            assert!(
                matches!(
                    resolve_spawn_cwd(Some(&path), None),
                    Err(HermesError::Security(_))
                ),
                "accepted symlinked working directory: {}",
                path.display()
            );
        }

        let trailing = std::path::PathBuf::from(format!("{}/", direct.display()));
        assert!(matches!(
            resolve_spawn_cwd(Some(&trailing), None),
            Err(HermesError::Security(_))
        ));
    }

    #[test]
    fn pinned_cwd_unsupported_platform_error_is_a_security_refusal() {
        let HermesError::Security(message) = pinned_cwd_unsupported_platform_error() else {
            panic!("pinned working directories must refuse with a security error");
        };
        assert_eq!(
            message,
            "pinned working directory execution is unsupported on this platform without /proc/self/fd"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[allow(clippy::used_underscore_binding)]
    fn resolve_spawn_cwd_pins_descriptor_even_without_explicit_path() {
        use std::os::fd::{AsRawFd, OwnedFd};
        use std::os::unix::fs::MetadataExt;

        let directory = tempdir().unwrap();
        let descriptor = OwnedFd::from(std::fs::File::open(directory.path()).unwrap());
        let pinned = PinnedCwd::from_fd(descriptor);

        let Some(resolved) = resolve_spawn_cwd(None, Some(&pinned))
            .expect("Linux must resolve pinned descriptors via /proc/self/fd")
        else {
            panic!("pinned descriptor must not fall back to the parent working directory");
        };

        let Some(guard) = resolved._guard.as_ref() else {
            panic!("cloned descriptor guard must stay alive across spawn()");
        };
        let proc_path = resolved.path();
        assert_eq!(
            proc_path,
            Path::new(&format!("/proc/self/fd/{}", guard.as_raw_fd()))
        );

        assert!(super::require_cloexec(pinned.fd().as_raw_fd()).is_ok());
        assert!(super::require_cloexec(guard.as_raw_fd()).is_ok());
        let proc_meta = std::fs::metadata(proc_path).unwrap();
        let dir_meta = std::fs::metadata(directory.path()).unwrap();
        assert_eq!(proc_meta.dev(), dir_meta.dev());
        assert_eq!(proc_meta.ino(), dir_meta.ino());
    }

    #[cfg(all(unix, not(target_os = "linux")))]
    #[test]
    fn resolve_spawn_cwd_fails_closed_when_pinning_is_unsupported() {
        use std::os::fd::OwnedFd;

        let directory = tempdir().unwrap();
        let descriptor = OwnedFd::from(std::fs::File::open(directory.path()).unwrap());
        let pinned = PinnedCwd::from_fd(descriptor);

        for cwd in [None, Some(directory.path())] {
            let Err(HermesError::Security(message)) = resolve_spawn_cwd(cwd, Some(&pinned)) else {
                panic!("pinned descriptor must fail closed instead of spawning unpinned");
            };
            assert_eq!(
                message,
                "pinned working directory execution is unsupported on this platform without /proc/self/fd"
            );
        }
    }

    #[test]
    fn redact_scopes_cache_merged_scope_across_redactions_and_clones() {
        let scopes = scope_with("CACHED_SCOPE", "cached-secret-value-731");
        let first = scopes.merged_scope().map(std::ptr::from_ref::<SecretScope>);
        let second = scopes.merged_scope().map(std::ptr::from_ref::<SecretScope>);
        assert_eq!(first, second);
        let clone = scopes.clone();
        let third = clone.merged_scope().map(std::ptr::from_ref::<SecretScope>);
        assert_eq!(first, third);
        assert_eq!(scopes.redact("cached-secret-value-731"), "[REDACTED]");
    }

    #[test]
    fn redacting_stream_caps_flush_threshold_for_oversized_secret_values() {
        let secret = format!(
            "HUGE-{}",
            "H".repeat(MAX_REDACT_FLUSH_THRESHOLD.saturating_add(1024))
        );
        let stream = RedactingStream::new(scope_with("HUGE_SECRET", &secret));
        assert_eq!(stream.flush_threshold, MAX_REDACT_FLUSH_THRESHOLD);
        assert!(stream.overlap_bytes <= MAX_REDACT_OVERLAP);
    }

    #[test]
    fn redacting_stream_never_emits_raw_prefix_of_an_oversized_arriving_secret() {
        // A secret longer than the flush window arrives on one line: the forced
        // overflow flush only ever sees a proper prefix, which redaction cannot
        // match yet. Every path must fail closed: one `[REDACTED]`, zero raw
        // prefix bytes, bounded pending memory, and the following output kept.
        let secret = format!(
            "OVERSIZED-{}",
            "S".repeat(MAX_REDACT_FLUSH_THRESHOLD + 4096)
        );
        let mut stream = RedactingStream::new(scope_with("OVERSIZED_SECRET", &secret));
        let mut output = String::new();
        let mut peak_pending = 0_usize;
        for chunk in secret.as_bytes().chunks(1024) {
            stream.push(chunk, |part| {
                output.push_str(part);
                true
            });
            peak_pending = peak_pending.max(stream.pending.len());
        }
        stream.push(b"\n", |part| {
            output.push_str(part);
            true
        });
        stream.push(b"after-secret-output\n", |part| {
            output.push_str(part);
            true
        });
        stream.finish(|part| output.push_str(part));

        assert_eq!(output, "[REDACTED]\nafter-secret-output\n");
        assert!(!output.contains(&secret[..64]));
        assert!(
            peak_pending <= MAX_REDACT_FLUSH_THRESHOLD + REDACT_CHUNK_SIZE,
            "pending grew to {peak_pending} bytes"
        );
    }

    #[test]
    fn redacting_stream_never_emits_raw_prefix_of_an_oversized_encoded_secret() {
        // The percent-encoded form of an oversized secret arrives instead of
        // the raw value: detection must cover encoded variants, and the pinned
        // continuation must still end exactly at the encoded secret's end so
        // the following line survives.
        let secret = format!(
            "OVERSIZED&{}",
            "&".repeat(MAX_REDACT_FLUSH_THRESHOLD + 4096)
        );
        let encoded = secret.replace('&', "%26");
        let mut stream = RedactingStream::new(scope_with("OVERSIZED_SECRET", &secret));
        let mut output = String::new();
        let mut peak_pending = 0_usize;
        for chunk in encoded.as_bytes().chunks(1024) {
            stream.push(chunk, |part| {
                output.push_str(part);
                true
            });
            peak_pending = peak_pending.max(stream.pending.len());
        }
        stream.push(b"\n", |part| {
            output.push_str(part);
            true
        });
        stream.push(b"after-secret-output\n", |part| {
            output.push_str(part);
            true
        });
        stream.finish(|part| output.push_str(part));

        assert_eq!(output, "[REDACTED]\nafter-secret-output\n");
        assert!(!output.contains(&encoded[..64]));
        assert!(!output.contains(&secret[..64]));
        assert!(
            peak_pending <= MAX_REDACT_FLUSH_THRESHOLD + REDACT_CHUNK_SIZE,
            "pending grew to {peak_pending} bytes"
        );
    }

    #[test]
    fn redacting_stream_detects_threefold_encoded_prefix_at_overflow_boundary() {
        let secret = "&".repeat(4096);
        let encoded = secret.replace('&', "%26");
        let scopes = scope_with("ENCODED_OVERFLOW", &secret);
        let mut stream = RedactingStream::new(scopes);
        // Keep the fixture small while modeling raw-length metadata at an
        // overflow boundary beyond one raw length but below 3x expansion.
        stream.max_secret_len = secret.len();
        stream.flush_threshold = secret.len() + secret.len() / 2;
        stream.overlap_bytes = 256;
        let mut output = String::new();
        for chunk in encoded.as_bytes().chunks(509) {
            stream.push(chunk, |part| {
                output.push_str(part);
                true
            });
        }
        stream.push(b"\nafter-threefold-encoding\n", |part| {
            output.push_str(part);
            true
        });
        stream.finish(|part| output.push_str(part));

        assert_eq!(output, "[REDACTED]\nafter-threefold-encoding\n");
        assert!(!output.contains("%26"));
        assert!(!output.contains(secret.as_str()));
    }

    #[test]
    fn redacting_stream_discards_full_encoded_tail_of_oversized_secret() {
        // The raw secret and its percent-encoded form share the same long
        // prefix, but the encoded form is longer. The pinned discard must use
        // the longest matching variant, otherwise the final encoded bytes
        // ("26") would be emitted as ordinary output.
        let body = "A".repeat(MAX_REDACT_FLUSH_THRESHOLD + 10);
        let secret = format!("{body}&");
        let encoded = format!("{body}%26");
        let mut stream = RedactingStream::new(scope_with("OVERSIZED_SECRET", &secret));
        let mut output = String::new();
        let mut peak_pending = 0_usize;
        for chunk in encoded.as_bytes().chunks(1024) {
            stream.push(chunk, |part| {
                output.push_str(part);
                true
            });
            peak_pending = peak_pending.max(stream.pending.len());
        }
        stream.push(b"\n", |part| {
            output.push_str(part);
            true
        });
        stream.push(b"after-secret-output\n", |part| {
            output.push_str(part);
            true
        });
        stream.finish(|part| output.push_str(part));

        assert_eq!(output, "[REDACTED]\nafter-secret-output\n");
        assert!(!output.contains('%'));
        assert!(!output.contains('&'));
        assert!(
            peak_pending <= MAX_REDACT_FLUSH_THRESHOLD + REDACT_CHUNK_SIZE,
            "pending grew to {peak_pending} bytes"
        );
    }

    #[test]
    fn redacting_stream_finish_discards_an_incomplete_oversized_secret() {
        // The stream ends mid-secret with no newline: the pinned continuation
        // is still active, so `finish` must emit nothing rather than flush the
        // unmatched tail as raw text.
        let secret = format!(
            "OVERSIZED-{}",
            "S".repeat(MAX_REDACT_FLUSH_THRESHOLD + 4096)
        );
        let mut stream = RedactingStream::new(scope_with("OVERSIZED_SECRET", &secret));
        let mut output = String::new();
        let arriving = &secret[..secret.len() - 4096];
        for chunk in arriving.as_bytes().chunks(1024) {
            stream.push(chunk, |part| {
                output.push_str(part);
                true
            });
        }
        stream.finish(|part| output.push_str(part));

        assert_eq!(output, "[REDACTED]");
        assert!(!output.contains("OVERSIZED-"));
        assert!(stream.is_empty());
    }

    #[test]
    fn resolve_spawn_cwd_rejects_parent_directory_traversal() {
        for path in [
            Path::new("../escape"),
            Path::new("nested/../escape"),
            Path::new("/tmp/../escape"),
        ] {
            assert!(
                matches!(
                    resolve_spawn_cwd(Some(path), None),
                    Err(HermesError::Security(_))
                ),
                "accepted traversing working directory: {}",
                path.display()
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn cleanup_guard_disarms_when_wait_callback_observes_reap() {
        let mut command = tokio::process::Command::new("sh");
        command
            .arg("-c")
            .arg("exit 0")
            .kill_on_drop(true)
            .process_group(0);
        let mut child = command.spawn().unwrap();
        let pgid = child.id().unwrap();
        let mut guard = ChildCleanupGuard::new(Some(pgid));
        let status = wait_and_cleanup_group_then(
            &mut child,
            Some(pgid),
            || {},
            || {
                guard.child_reaped();
            },
        )
        .await
        .unwrap();
        assert!(status.success());
        assert_eq!(guard.armed_process_group(), None);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn cleanup_guard_drop_kills_an_unreaped_process_group() {
        use std::time::Duration;

        let mut command = tokio::process::Command::new("sh");
        command
            .arg("-c")
            .arg("sleep 30")
            .kill_on_drop(true)
            .process_group(0);
        let mut child = command.spawn().unwrap();
        let pgid = child.id().unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
        drop(ChildCleanupGuard::new(Some(pgid)));
        let status = tokio::time::timeout(Duration::from_secs(3), child.wait())
            .await
            .expect("guard drop did not kill the child")
            .unwrap();
        assert!(!status.success());
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn timed_out_command_with_detached_grandchild_returns_promptly() {
        use std::time::{Duration, Instant};

        let directory = tempdir().unwrap();
        let pid_file = directory.path().join("detached.pid");
        let pid_file_arg = pid_file.display().to_string();
        let terminal = LocalTerminal::with_limits(directory.path().to_path_buf(), 1, 4096);
        let command = format!(
            "/usr/bin/setsid sh -c 'echo $$ > \"{pid_file_arg}\"; exec sleep 30' & while [ ! -s \"{pid_file_arg}\" ]; do sleep 0.01; done; printf 'detached-started\\n'; sleep 30"
        );
        let request = ExecRequest {
            command,
            ..ExecRequest::default()
        };
        let started = Instant::now();
        let output = tokio::time::timeout(Duration::from_secs(10), terminal.execute(&request))
            .await
            .expect("timed-out command with a detached pipe holder hung")
            .unwrap();
        let elapsed = started.elapsed();
        assert!(output.timed_out);
        assert!(output.stdout.contains("detached-started"));
        assert!(
            elapsed < Duration::from_secs(5),
            "detached grandchild stalled execute for {elapsed:?}"
        );
        if let Ok(pid_text) = std::fs::read_to_string(&pid_file)
            && let Ok(pid) = pid_text.trim().parse::<i32>()
            && let Some(pid) = rustix::process::Pid::from_raw(pid)
        {
            let _ = rustix::process::kill_process_group(pid, rustix::process::Signal::KILL);
        }
    }

    static SESSION_CWD_CLAIM_TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    #[tokio::test]
    async fn local_execute_follows_the_session_cwd_claim_only_when_enabled() {
        let _guard = SESSION_CWD_CLAIM_TEST_LOCK.lock().await;
        hermes_core::config::clear_session_cwd_claim();
        let claimed = tempdir().unwrap();
        let launch = tempdir().unwrap();
        std::fs::write(claimed.path().join("marker.txt"), "claimed-folder").unwrap();
        hermes_core::config::claim_session_cwd(claimed.path());

        let terminal = LocalTerminal::with_limits(launch.path().to_path_buf(), 5, 4096)
            .with_session_cwd_claim(true);
        let request = ExecRequest {
            command: "cat marker.txt".to_owned(),
            ..ExecRequest::default()
        };
        let output = terminal.execute(&request).await.unwrap();
        assert_eq!(output.exit_code, 0);
        assert_eq!(output.stdout.trim(), "claimed-folder");

        // A backend without the claim keeps its configured default.
        let plain = LocalTerminal::with_limits(launch.path().to_path_buf(), 5, 4096);
        let output = plain.execute(&request).await.unwrap();
        assert_ne!(output.exit_code, 0);

        hermes_core::config::clear_session_cwd_claim();
    }
}
