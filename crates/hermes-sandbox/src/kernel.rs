//! Bounded multi-language code-execution kernel.
//!
//! [`CodeExecutionKernel`] executes untrusted snippets written in any
//! [`CodeLanguage`] inside an ephemeral session directory confined to a
//! workspace root. Every execution:
//!
//! - writes the snippet to a fresh per-session directory and invokes the
//!   language interpreter through argv only, never through `sh -c` string
//!   concatenation;
//! - launches the interpreter under the configured agent-job CPU priority
//!   (`nice -n <level> --` on Unix, honoring `HERMES_AGENT_JOB_NICE`), so
//!   untrusted snippet work cannot starve the agent's own processes;
//! - gates execution on interpreter availability: a language whose
//!   interpreter does not resolve to an executable regular file on the
//!   effective `PATH` (an injected search list when the kernel was built
//!   with one, otherwise the ambient `PATH`) is rejected with a validation
//!   error naming both the language and the missing interpreter binary,
//!   before any session directory is created;
//! - rebuilds the child environment with
//!   [`hermes_terminal::build_clean_env`], additionally stripping caller
//!   supplied `PATH` overrides so environment entries cannot hijack
//!   interpreter or loader resolution;
//! - enforces a hard deadline, killing the interpreter on expiry;
//! - captures output through [`hermes_terminal::capture_bounded`] with a
//!   head-and-tail split and a strict raw-byte ceiling, saving a full copy
//!   for later paging only within per-file and per-directory bounds; and
//! - redacts secrets from both returned streams with
//!   [`hermes_security::Redactor`].
//!
//! Network isolation is declarative unless OS-level sandboxing is active:
//! [`KernelLimits::allow_network`] is surfaced to operators and
//! orchestration layers, while the kernel itself never injects proxy or
//! credential variables.
//!
//! OS-level isolation is opt-in and honest about its limits. On Linux,
//! executions are wrapped in a `bwrap` (bubblewrap) namespace whenever the
//! sandbox binary is resolvable, enforcing PID, IPC, UTS, and (when the
//! host allows it) cgroup namespaces, a network namespace whenever
//! [`KernelLimits::allow_network`] is disabled, dropped capabilities,
//! read-only system mounts, a writable `/work` session mount, a
//! size-bounded `/tmp` tmpfs, and `--die-with-parent` orphan termination.
//! Automatic `bwrap` discovery never trusts an arbitrary `PATH` entry: only
//! the standard system binary directories (`/usr/bin`, `/bin`, `/usr/sbin`,
//! `/sbin`, `/usr/local/bin`) that appear on the ambient system `PATH` -
//! never the injected interpreter search list, and never user-writable
//! entries such as `/tmp` or `$HOME/.local/bin` - are searched, and a
//! candidate is accepted only when every ancestor directory up to `/` and
//! the binary itself are root-owned, non-symlinked, and not group- or
//! world-writable. Restricting interpreter lookup to a custom bin directory
//! therefore never silently disables isolation. The interpreter always spawns
//! through its resolved absolute path; its search-list directory, every
//! intermediate symlink parent, and the canonical directory of the final
//! executable are bind-mounted read-only inside the sandbox for both ambient
//! and injected search lists. Narrow optional mounts expose `/etc/alternatives`
//! and, only when networking is enabled, resolver and CA paths. Surviving
//! injected child `PATH` entries carry normalized/canonical mount spellings;
//! `/work` and the active session tree are excluded, as are `/tmp` entries
//! other than exact interpreter bind destinations emitted by the same
//! invocation. Inside the sandbox the interpreter's environment holds only
//! the search path, locale, time zone, terminal type, and the request's own
//! entries: the host user's identity and directories are dropped and the
//! session mount serves as the home directory.
//! [`KernelLimits::require_os_isolation`] fails closed with a security
//! error before the interpreter spawns when no supported sandbox binary is
//! available. An explicitly pinned binary is honored only when it passes the
//! pinned-binary trust verification - absolute, a real executable regular
//! file that is not a symlink, and a fully checked non-symlinked ownership and
//! permission chain from `/` - and otherwise fails closed instead of falling
//! back to discovery. When
//! automatic discovery finds no
//! `bwrap` (and with `require_os_isolation` disabled), local execution
//! provides process-group cleanup and scratch-directory
//! confinement only - no PID, mount, or network namespaces - and actual
//! egress isolation must be provided by the host sandbox runtime
//! (container or namespace) executing the kernel.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{OsStr, OsString};
use std::fmt;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[cfg(unix)]
use rustix::fs::{
    AtFlags, CWD, Dir, FileType as RustixFileType, Mode, OFlags, chmodat, fchmod, fstat, mkdirat,
    openat, statat,
};
#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;
#[cfg(unix)]
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;

#[cfg(not(unix))]
use hermes_core::ensure_private_dir;
#[cfg(unix)]
use hermes_core::paths::split_trusted_os_prefix;
use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_security::{Redactor, strip_codes_as_read};
use hermes_terminal::{
    agent_job_priority_argv, build_clean_env, capture_bounded, kill_optional_process_group,
    wait_and_cleanup_group,
};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::{ChildStdin, Command};
use tokio::task::{AbortHandle, JoinHandle};
use uuid::Uuid;

/// Maximum accepted snippet source size in bytes.
pub const MAX_CODE_BYTES: usize = 256 * 1024;

/// Maximum accepted standard input size in bytes.
pub const MAX_STDIN_BYTES: usize = MAX_CODE_BYTES;

/// Default per-stream output capture bound in bytes.
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 256 * 1024;

/// Default execution deadline in seconds.
pub const DEFAULT_TIMEOUT_SECS: u64 = 120;

/// Absolute ceiling on any effective execution deadline in seconds (one
/// day), so an extreme `KernelLimits::timeout_secs` can never overflow the
/// deadline arithmetic that schedules the execution timeout.
const MAX_TIMEOUT_SECS: u64 = 86_400;

/// Absolute ceiling on raw bytes retained per output stream before bounded
/// capture; bytes past the ceiling are drained but discarded so a snippet can
/// never wedge the kernel in an unbounded read loop.
const RAW_CAPTURE_CEILING: usize = 8 * 1024 * 1024;

/// Minimum trailing guard band (in bytes) dropped after redaction when a stream
/// overflowed [`RAW_CAPTURE_CEILING`], so a credential split across the raw
/// ceiling cannot leak an unredacted prefix.
const RAW_OVERFLOW_GUARD_BYTES: usize = 4096;

/// Directory created under the workspace root to hold per-session scratch
/// directories.
const SCRATCH_DIR_NAME: &str = "hermes-kernel-sessions";

/// Directory created under the workspace root to keep full outputs that were
/// too large for one inline result.
const SPILL_DIR_NAME: &str = ".hermes-kernel-spills";

/// Suffix shared by every published stdout spill.
const SPILL_FILE_SUFFIX: &str = "-stdout.txt";

/// Largest stdout spill published for one execution. Twice the raw capture
/// ceiling, which leaves room for the expansion redaction can add.
const MAX_SPILL_BYTES: usize = RAW_CAPTURE_CEILING * 2;

/// Combined size of every retained stdout spill.
const MAX_SPILL_DIRECTORY_BYTES: usize = 64 * 1024 * 1024;

/// Most stdout spills retained at once.
const MAX_SPILL_FILES: usize = 64;

/// Lock file inside the spill directory that serializes publication.
///
/// Its name deliberately lacks [`SPILL_FILE_SUFFIX`], so it is never taken
/// for a spill, never counted against the bounds, and never evicted.
const SPILL_LOCK_NAME: &str = ".spill.lock";

/// How long a publisher waits for the spill publication lock.
///
/// Publishing is best-effort, so a publisher that cannot take the lock in
/// time publishes nothing rather than blocking its caller for long.
const SPILL_LOCK_WAIT: Duration = Duration::from_secs(1);

/// Interval between attempts to take the spill publication lock.
const SPILL_LOCK_POLL: Duration = Duration::from_millis(5);

/// Width at or above which `read_file` cuts one physical line.
const SAVED_OUTPUT_LINE_WIDTH: usize = 2_000;

/// Characters returned by the suggested `execute_code` paging slice.
const SAVED_OUTPUT_SLICE_CHARS: usize = 12_000;

/// Grace period for draining stream readers after a child reaches a terminal
/// state; readers still live afterwards (for example when the snippet left a
/// grandchild holding the pipe) are aborted.
const READER_DRAIN_GRACE: Duration = Duration::from_secs(1);

/// Languages the kernel can execute.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CodeLanguage {
    /// Python 3 snippets executed with `python3`.
    #[default]
    Python,
    /// JavaScript snippets executed with `node`.
    #[serde(rename = "javascript")]
    JavaScript,
    /// Bash snippets executed with `bash`.
    Bash,
    /// POSIX shell snippets executed with `sh`.
    Sh,
    /// Single-file Rust snippets executed with `rust-script`.
    RustScript,
}

impl CodeLanguage {
    /// Every language supported by the kernel, in declaration order.
    pub const ALL: [CodeLanguage; 5] = [
        CodeLanguage::Python,
        CodeLanguage::JavaScript,
        CodeLanguage::Bash,
        CodeLanguage::Sh,
        CodeLanguage::RustScript,
    ];

    /// Interpreter executable used to run snippets of this language.
    #[must_use]
    pub const fn interpreter(self) -> &'static str {
        match self {
            CodeLanguage::Python => "python3",
            CodeLanguage::JavaScript => "node",
            CodeLanguage::Bash => "bash",
            CodeLanguage::Sh => "sh",
            CodeLanguage::RustScript => "rust-script",
        }
    }

    /// Snippet file extension (without leading dot) written into the session
    /// directory.
    #[must_use]
    pub const fn file_extension(self) -> &'static str {
        match self {
            CodeLanguage::Python => "py",
            CodeLanguage::JavaScript => "js",
            CodeLanguage::Bash | CodeLanguage::Sh => "sh",
            CodeLanguage::RustScript => "rs",
        }
    }

    /// Stable snake-case identifier matching the serde representation and the
    /// tool schema enum.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            CodeLanguage::Python => "python",
            CodeLanguage::JavaScript => "javascript",
            CodeLanguage::Bash => "bash",
            CodeLanguage::Sh => "sh",
            CodeLanguage::RustScript => "rust_script",
        }
    }

    /// Whether the interpreter for this language is present on the ambient
    /// `PATH`.
    #[must_use]
    pub fn is_available(self) -> bool {
        let path_value = std::env::var_os("PATH");
        self.is_available_on(path_value.as_deref())
    }

    /// Whether the interpreter for this language resolves to an existing
    /// executable regular file on `path_value`, a `PATH`-style search list.
    ///
    /// Passing `None` (no `PATH` to search) fails closed and reports every
    /// language as unavailable.
    #[must_use]
    pub fn is_available_on(self, path_value: Option<&OsStr>) -> bool {
        interpreter_available_on(self.interpreter(), path_value)
    }

    /// Validation error for invoking this language while its interpreter is
    /// unavailable, naming both the language and the missing binary.
    #[must_use]
    pub(crate) fn unavailable_interpreter_error(self) -> HermesError {
        HermesError::Validation(format!(
            "code execution for language '{}' is unavailable: interpreter binary '{}' \
             was not found as an executable file on PATH",
            self.slug(),
            self.interpreter()
        ))
    }
}

impl fmt::Display for CodeLanguage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.slug())
    }
}

impl FromStr for CodeLanguage {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let trimmed = value.trim();
        for language in Self::ALL {
            if trimmed.eq_ignore_ascii_case(language.slug()) {
                return Ok(language);
            }
        }
        let expected: Vec<&str> = Self::ALL.iter().map(|language| language.slug()).collect();
        Err(format!(
            "unknown code language '{trimmed}'; expected one of {}",
            expected.join(", ")
        ))
    }
}

/// Resource and safety limits applied to every kernel execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelLimits {
    /// Execution deadline ceiling in seconds; per-request values may only lower it.
    ///
    /// A configured value of zero is treated as one second so
    /// `KernelLimits { timeout_secs: 0, .. }` cannot turn every execution
    /// into an immediate timeout, and every effective deadline is
    /// additionally clamped to `MAX_TIMEOUT_SECS` (86_400 seconds, one
    /// day).
    pub timeout_secs: u64,
    /// Maximum captured bytes per output stream before head-and-tail
    /// truncation; per-request values may only lower this ceiling.
    ///
    /// A configured value of zero is treated as one byte so the ceiling
    /// cannot disable capture outright.
    pub max_output_bytes: usize,
    /// Maximum accepted snippet size in bytes.
    pub max_code_bytes: usize,
    /// Whether snippets may reach the network. Enforced as a network
    /// namespace by the OS-level sandbox when one is active; otherwise
    /// declarative, with egress isolation provided by the host sandbox
    /// runtime executing the kernel.
    pub allow_network: bool,
    /// Whether executions must run inside an OS-level sandbox (Linux
    /// `bwrap`). When true, execution fails closed with a security error
    /// before the interpreter spawns unless a supported sandbox binary is
    /// available; when false, OS-level isolation is applied opportunistically
    /// whenever an unpinned binary is resolvable or a valid pin is supplied.
    pub require_os_isolation: bool,
}

impl Default for KernelLimits {
    fn default() -> Self {
        Self {
            timeout_secs: DEFAULT_TIMEOUT_SECS,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            max_code_bytes: MAX_CODE_BYTES,
            allow_network: false,
            require_os_isolation: false,
        }
    }
}

/// One snippet execution submitted to [`CodeExecutionKernel`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeExecutionRequest {
    /// Language the snippet is written in.
    pub language: CodeLanguage,
    /// Snippet source code written into the ephemeral session directory.
    pub code: String,
    /// Optional standard input delivered to the interpreter.
    pub stdin: Option<String>,
    /// Optional per-request deadline override in seconds.
    pub timeout_secs: Option<u64>,
    /// Optional per-request capture bound override in bytes.
    pub max_output_bytes: Option<usize>,
    /// Additional environment variables for the child. Loader hooks, shell
    /// startup hooks, and `PATH` overrides are always stripped.
    pub env: BTreeMap<String, String>,
}

/// Captured result of one kernel execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeExecutionOutput {
    /// Captured standard output after bounded head-and-tail capture and
    /// secret redaction.
    pub stdout: String,
    /// Captured standard error after bounded capture and redaction; timeout
    /// and termination markers are appended here.
    pub stderr: String,
    /// Interpreter exit code, or `-1` when the process was killed or timed
    /// out.
    pub exit_code: i32,
    /// Wall-clock execution duration in milliseconds.
    pub duration_ms: u64,
    /// Whether either output stream exceeded the configured capture bound.
    pub truncated: bool,
    /// Language the snippet was executed as.
    pub language: CodeLanguage,
    /// Path where the full redacted standard output was saved when capture
    /// truncated it and the spill could be published.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stdout_spill_path: Option<String>,
    /// Human-readable notice explaining where the full output went and how to
    /// page lines that `read_file` would cut.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warning: Option<String>,
    /// Nested tool call that had not answered when this execution ended.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_in_flight: Option<String>,
    /// Warning that the tool named by [`Self::tool_in_flight`] may already
    /// have taken effect and may still be running.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_in_flight_note: Option<String>,
}

/// Tracks one nested tool call so teardown can name a call it left unanswered.
///
/// Call [`Self::start`] before dispatching the nested tool and
/// [`Self::finish`] only after the answer is recorded. A snapshot taken before
/// teardown therefore still names a call whose answer raced the teardown,
/// which is exactly when re-running it could duplicate an effect.
#[derive(Debug, Default)]
pub struct NestedToolCalls {
    in_flight: Option<String>,
}

impl NestedToolCalls {
    /// Create an empty tracker.
    #[must_use]
    pub const fn new() -> Self {
        Self { in_flight: None }
    }

    /// Record that `tool` was dispatched and has not answered yet.
    pub fn start(&mut self, tool: impl Into<String>) {
        self.in_flight = Some(tool.into());
    }

    /// Clear the tracked call after its answer has been recorded.
    pub fn finish(&mut self) {
        self.in_flight = None;
    }

    /// The unanswered call as of this read, if any.
    #[must_use]
    pub fn snapshot(&self) -> Option<String> {
        self.in_flight.clone()
    }

    /// Snapshot the unanswered call before teardown and shape its result
    /// fields. Successful executions never report a call in flight.
    #[must_use]
    pub fn take_fields(&self, succeeded: bool) -> BTreeMap<&'static str, String> {
        if succeeded {
            return BTreeMap::new();
        }
        in_flight_fields(self.in_flight.as_deref())
    }
}

/// Result fields naming a nested tool call a torn-down cell left unanswered.
///
/// `tool_calls_made` counts answered calls only; this helper supplies the
/// separate name and effect warning for a dispatched call whose answer never
/// arrived.
#[must_use]
pub fn in_flight_fields(tool: Option<&str>) -> BTreeMap<&'static str, String> {
    let Some(tool) = tool.filter(|tool| !tool.is_empty()) else {
        return BTreeMap::new();
    };
    let mut fields = BTreeMap::new();
    fields.insert("tool_in_flight", tool.to_owned());
    fields.insert(
        "tool_in_flight_note",
        format!(
            "A {tool} call had not returned when this cell ended. It may have taken effect and may still be running; check its effects before repeating it."
        ),
    );
    fields
}

#[derive(Default)]
struct SessionRegistry {
    active: BTreeSet<PathBuf>,
    deferred: BTreeSet<PathBuf>,
}

/// FNV-1a over a path's platform bytes, used only as a namespace label.
fn stable_path_key(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut index = 0;
    while index < bytes.len() {
        hash ^= u64::from(bytes[index]);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        index += 1;
    }
    hash
}

/// Ephemeral multi-language code-execution kernel.
///
/// Sessions are created inside `<workspace_root>/hermes-kernel-sessions` and
/// removed as soon as the execution returns; [`CodeExecutionKernel::shutdown`]
/// sweeps the session directories this kernel left behind.
pub struct CodeExecutionKernel {
    workspace_root: PathBuf,
    scratch_root: PathBuf,
    limits: KernelLimits,
    interpreter_path: Option<OsString>,
    sandbox_binary: Option<PathBuf>,
    /// Profile whose variables and home a kept kernel would belong to.
    ///
    /// Two profiles can hold the same session id after a restore, so the
    /// profile is part of a session namespace even when the workspace is
    /// shared. No profile means the kernel was built without one and keeps the
    /// plain random session names.
    profile_home: Option<PathBuf>,
    active_sessions: Arc<Mutex<SessionRegistry>>,
    shutting_down: AtomicBool,
}

impl CodeExecutionKernel {
    /// Create a kernel operating inside `workspace_root`.
    ///
    /// The session scratch directory is created eagerly so a misconfigured
    /// root fails at construction time instead of during the first snippet.
    pub fn new(workspace_root: impl Into<PathBuf>, limits: KernelLimits) -> HermesResult<Self> {
        let workspace_root = workspace_root.into();
        if workspace_root.as_os_str().is_empty() {
            return Err(HermesError::Validation(
                "kernel workspace root must not be an empty path".to_owned(),
            ));
        }
        let scratch_root = workspace_root.join(SCRATCH_DIR_NAME);
        ensure_private_kernel_dir(&scratch_root)?;
        let scratch_root = std::fs::canonicalize(&scratch_root)?;
        Ok(Self {
            workspace_root,
            scratch_root,
            limits,
            interpreter_path: None,
            sandbox_binary: None,
            profile_home: None,
            active_sessions: Arc::new(Mutex::new(SessionRegistry::default())),
            shutting_down: AtomicBool::new(false),
        })
    }

    /// Restrict interpreter availability checks to `path`, a `PATH`-style
    /// search list, instead of the ambient `PATH` read at call time.
    ///
    /// The kernel and every tool sharing it gate snippet execution on this
    /// exact search list, so the advertised languages, tool validation, and
    /// kernel validation can never disagree. Spawned snippet processes use
    /// its safety-filtered form on top of the rebuilt child environment from
    /// [`hermes_terminal::build_clean_env`], dropping empty, relative,
    /// root-escaping, sandbox-mount, and session-tree entries.
    #[must_use]
    pub fn with_interpreter_path(mut self, path: Option<OsString>) -> Self {
        self.interpreter_path = path;
        self
    }

    /// Pin the OS-level sandbox binary (Linux `bwrap`) instead of automatic
    /// discovery through the trusted system binary directories.
    ///
    /// The pinned binary is used only when it passes the pinned-binary trust
    /// verification: it must be an absolute path resolving through
    /// `symlink_metadata` to an executable regular file (never a symlink or
    /// directory), and the file and every ancestor must be owned by root or
    /// the process's effective UID. A root-owned binary below a non-root-owned
    /// parent is rejected. The immediate parent must not be group- or
    /// world-writable; ancestors have the same restriction except for
    /// root-owned sticky shared directories above the parent. Otherwise
    /// execution fails closed with a security error, regardless of
    /// [`KernelLimits::require_os_isolation`], and never falls back to
    /// automatic discovery.
    #[must_use]
    pub fn with_sandbox_binary(mut self, binary: Option<PathBuf>) -> Self {
        self.sandbox_binary = binary;
        self
    }

    /// Bind this kernel to a profile home.
    ///
    /// The profile becomes part of every session directory name. Two profiles
    /// can hold the same session id after a restore, and the code they run
    /// keeps that profile's variables and home, so one profile's scratch
    /// namespace can never be mistaken for the other's.
    #[must_use]
    pub fn with_profile_home(mut self, home: impl Into<PathBuf>) -> Self {
        self.profile_home = Some(home.into());
        self
    }

    /// Stable session-directory prefix of the bound profile, when one was set.
    ///
    /// The path is canonicalized first so two spellings of the same profile
    /// share one namespace. The digest is a small deterministic hash, not a
    /// credential: it only distinguishes profiles in a directory listing.
    #[must_use]
    pub fn profile_namespace(&self) -> Option<String> {
        self.profile_home.as_deref().map(|home| {
            let canonical = std::fs::canonicalize(home).unwrap_or_else(|_| home.to_path_buf());
            format!(
                "profile-{:016x}",
                stable_path_key(canonical.as_os_str().as_encoded_bytes())
            )
        })
    }

    /// Effective `PATH` for interpreter availability: the value injected
    /// with [`CodeExecutionKernel::with_interpreter_path`] when present,
    /// otherwise the ambient `PATH` read at call time.
    #[must_use]
    pub fn effective_path(&self) -> Option<OsString> {
        self.interpreter_path
            .clone()
            .or_else(|| std::env::var_os("PATH"))
    }

    /// Inspect OS-level isolation with this kernel's configured binary,
    /// without spawning a process.
    ///
    /// Automatic `bwrap` discovery searches only the ambient system `PATH`
    /// entries that name trusted standard system binary directories - exactly
    /// the list [`CodeExecutionKernel::execute_with_secrets`] resolves
    /// against, never the injected interpreter search list - and accepts a
    /// candidate only when its full ancestor chain is root-owned,
    /// non-symlinked, and not group- or world-writable, so the reported
    /// status always matches the isolation execution would actually apply.
    #[must_use]
    pub fn os_isolation_status(&self) -> crate::OsIsolationStatus {
        let path = std::env::var_os("PATH");
        os_isolation_status_on(self.sandbox_binary.as_deref(), path.as_deref())
    }

    /// Workspace root confining all session directories.
    #[must_use]
    pub fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }

    /// Limits applied to executions that do not carry per-request overrides.
    #[must_use]
    pub fn limits(&self) -> &KernelLimits {
        &self.limits
    }

    fn lock_active_sessions(&self) -> std::sync::MutexGuard<'_, SessionRegistry> {
        let sessions = self
            .active_sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.active_sessions.clear_poison();
        sessions
    }

    /// Number of session directories currently registered as active.
    #[must_use]
    pub fn active_session_count(&self) -> usize {
        self.lock_active_sessions().active.len()
    }

    /// Validate and execute `request`, returning bounded output with built-in redaction.
    ///
    /// The snippet runs as `/absolute/resolved/interpreter snippet.<ext>` inside
    /// a fresh session directory with a rebuilt environment and a hard deadline. On timeout
    /// the interpreter is killed, `exit_code` is `-1`, and a marker line is
    /// appended to `stderr`.
    pub async fn execute(
        &self,
        request: CodeExecutionRequest,
    ) -> HermesResult<CodeExecutionOutput> {
        self.execute_with_secrets(request, None).await
    }

    fn ensure_interpreter_available(&self, language: CodeLanguage) -> HermesResult<()> {
        let path = self.effective_path();
        if !language.is_available_on(path.as_deref()) {
            return Err(language.unavailable_interpreter_error());
        }
        Ok(())
    }

    /// Execute `request` and additionally redact values from `secrets` in captured output.
    pub async fn execute_with_secrets(
        &self,
        request: CodeExecutionRequest,
        secrets: Option<&SecretScope>,
    ) -> HermesResult<CodeExecutionOutput> {
        let language = request.language;
        self.ensure_interpreter_available(language)?;
        let (timeout_secs, max_output_bytes) = self.resolve_limits(&request)?;
        // Automatic `bwrap` discovery searches only ambient `PATH` entries
        // that name trusted standard system binary directories, never the
        // injected interpreter search list, so restricting interpreter
        // lookup to a custom bin directory cannot silently disable OS-level
        // isolation. An attacker-writable entry such as `/tmp` or
        // `$HOME/.local/bin` can never supply the wrapper. An explicitly
        // pinned binary ignores the search list entirely and fails closed
        // when invalid.
        let ambient_path = std::env::var_os("PATH");
        let sandbox = resolve_os_sandbox_binary(
            self.limits.require_os_isolation,
            self.sandbox_binary.as_deref(),
            ambient_path.as_deref(),
            self.limits.allow_network,
        )?;
        let (session_dir, session) = self.create_session()?;
        let mut session = Some(session);

        let result = async {
            let file_name = format!("snippet.{}", language.file_extension());
            write_private_snippet(&session_dir.join(&file_name), request.code.as_bytes())?;

            let stdin_bytes = match request.stdin.as_deref() {
                Some(text) => text.as_bytes().to_vec(),
                None => Vec::new(),
            };
            let mut command = build_interpreter_command(
                language,
                &file_name,
                &session_dir,
                &request.env,
                self.interpreter_path.as_deref(),
                !stdin_bytes.is_empty(),
                sandbox.as_ref(),
            )?;

            tracing::debug!(
                interpreter = language.interpreter(),
                timeout_secs,
                code_bytes = request.code.len(),
                allow_network = self.limits.allow_network,
                os_isolated = sandbox.is_some(),
                "starting code execution"
            );

            let captured = spawn_and_capture(
                &mut command,
                language,
                timeout_secs,
                stdin_bytes,
                session.take(),
            )
            .await?;
            let (stdout, stdout_truncated, stdout_full) =
                finish_stream_with_full(&captured.stdout_sink, max_output_bytes, secrets);
            let (stderr_text, stderr_truncated) =
                finish_stream(&captured.stderr_sink, max_output_bytes, secrets);
            let (stdout_spill_path, warning) = stdout_full.map_or((None, None), |full| {
                publish_stdout_spill(&self.workspace_root, &session_dir, &full).map_or(
                    (None, None),
                    |path| {
                        let warning = saved_output_warning(&path, &full);
                        (Some(path), Some(warning))
                    },
                )
            });
            let mut stderr = stderr_text;
            if captured.timed_out {
                let marker = format!(
                    "[code execution timed out after {timeout_secs}s and the interpreter was killed]"
                );
                if !stderr.is_empty() && !stderr.ends_with('\n') {
                    stderr.push('\n');
                }
                stderr.push_str(&marker);
            }
            let exit_code = captured
                .exit_status
                .as_ref()
                .and_then(std::process::ExitStatus::code)
                .unwrap_or(-1);

            tracing::debug!(
                interpreter = language.interpreter(),
                exit_code,
                timed_out = captured.timed_out,
                duration_ms = captured.duration_ms,
                truncated = stdout_truncated || stderr_truncated,
                "code execution finished"
            );

            Ok(CodeExecutionOutput {
                stdout,
                stderr,
                exit_code,
                duration_ms: captured.duration_ms,
                truncated: stdout_truncated || stderr_truncated,
                language,
                stdout_spill_path,
                warning,
                tool_in_flight: None,
                tool_in_flight_note: None,
            })
        }
        .await;
        if let Some(session) = session {
            session.cleanup().await;
        }
        result
    }

    /// Validate the request and resolve its effective `(timeout, output bound)`.
    ///
    /// Zero-valued kernel limits are clamped to one before per-request
    /// overrides are applied, so a misconfigured
    /// `KernelLimits { timeout_secs: 0, .. }` degrades to a one-second
    /// deadline instead of an instant timeout, and an explicit per-request
    /// output bound of zero is rejected.
    fn resolve_limits(&self, request: &CodeExecutionRequest) -> HermesResult<(u64, usize)> {
        if request.code.trim().is_empty() {
            return Err(HermesError::Validation(
                "code execution 'code' must not be empty".to_owned(),
            ));
        }
        if request.code.len() > self.limits.max_code_bytes {
            return Err(HermesError::Validation(format!(
                "code execution 'code' is {} bytes, exceeding the {} byte limit",
                request.code.len(),
                self.limits.max_code_bytes
            )));
        }
        if let Some(stdin) = request.stdin.as_deref()
            && stdin.len() > MAX_STDIN_BYTES
        {
            return Err(HermesError::Validation(format!(
                "code execution 'stdin' is {} bytes, exceeding the {MAX_STDIN_BYTES} byte limit",
                stdin.len()
            )));
        }
        // Kernel limits of zero clamp to one so `KernelLimits { timeout_secs:
        // 0, .. }` cannot become an always-zero deadline (an instant
        // timeout) and `max_output_bytes: 0` cannot disable capture. The
        // timeout ceiling itself clamps to one day so an extreme
        // `timeout_secs` (for example `u64::MAX`) can never overflow the
        // deadline arithmetic inside `tokio::time::timeout`.
        let max_timeout_secs = self.limits.timeout_secs.clamp(1, MAX_TIMEOUT_SECS);
        let timeout_secs = request
            .timeout_secs
            .unwrap_or(max_timeout_secs)
            .clamp(1, max_timeout_secs);
        let max_output_bytes_ceiling = self.limits.max_output_bytes.max(1);
        let max_output_bytes = request
            .max_output_bytes
            .unwrap_or(max_output_bytes_ceiling)
            .min(max_output_bytes_ceiling);
        if max_output_bytes == 0 {
            return Err(HermesError::Validation(
                "code execution output bound must be greater than zero".to_owned(),
            ));
        }
        Ok((timeout_secs, max_output_bytes))
    }

    /// Create and register a fresh ephemeral session directory.
    ///
    /// Fails closed with [`kernel_shutdown_error`] once
    /// [`CodeExecutionKernel::shutdown`] has begun: the registry lock is
    /// held across the flag check and the insert, and `shutdown` raises the
    /// flag before taking the same lock, so a session can never be
    /// registered after the shutdown sweep has cleared the registry.
    fn create_session(&self) -> HermesResult<(PathBuf, ScratchGuard)> {
        let profile_namespace = self.profile_namespace();
        let mut sessions = self.lock_active_sessions();
        if self.shutting_down.load(Ordering::SeqCst) {
            return Err(kernel_shutdown_error());
        }
        ensure_private_kernel_dir(&self.scratch_root)?;
        let session_name = profile_namespace.map_or_else(
            || Uuid::new_v4().to_string(),
            |namespace| format!("{namespace}-{}", Uuid::new_v4()),
        );
        let session_dir = self.scratch_root.join(session_name);
        ensure_private_kernel_dir(&session_dir)?;
        sessions.active.insert(session_dir.clone());
        drop(sessions);
        let guard = ScratchGuard {
            path: session_dir.clone(),
            sessions: Arc::clone(&self.active_sessions),
        };
        Ok((session_dir, guard))
    }

    /// Remove every session directory this kernel owns and, when the shared
    /// scratch root holds no entries owned by another kernel, the scratch root
    /// itself.
    ///
    /// Intended for a quiesced kernel (no executions in flight); returns the
    /// number of leftover session directories removed. Once shutdown has
    /// begun, further session creation fails closed instead of racing the
    /// sweep. A session whose removal fails stays registered so
    /// [`CodeExecutionKernel::active_session_count`] continues to report it
    /// and a later [`CodeExecutionKernel::shutdown`] can retry it; only
    /// successful removals and already-absent paths are unregistered. Sessions
    /// with running or cancelled children are retained untouched until reaping
    /// and their deferred cleanup finish.
    ///
    /// Every kernel constructed for the same workspace shares one canonical
    /// scratch root. That root is never removed recursively: a sibling kernel
    /// could create a session between any ownership check and a recursive
    /// delete, destroying the sibling's live session. Only an atomic,
    /// non-recursive removal of the now-empty root is attempted, tolerating
    /// `NotFound` and `DirectoryNotEmpty` when another kernel's live session
    /// or a retained failed session still occupies it.
    pub fn shutdown(&self) -> HermesResult<usize> {
        // Raise the flag before taking the registry lock so a concurrent
        // `create_session` either observes it under the lock and fails
        // closed, or finishes its insert before this sweep takes the lock
        // and is swept too.
        self.shutting_down.store(true, Ordering::SeqCst);
        let mut removed = 0_usize;
        let mut failure: Option<std::io::Error> = None;
        let mut sessions = self.lock_active_sessions();
        let mut retained = BTreeSet::new();
        for path in &sessions.active {
            if sessions.deferred.contains(path) {
                retained.insert(path.clone());
                continue;
            }
            match remove_session_tree(path) {
                Ok(()) => removed += 1,
                Err(error) => {
                    tracing::warn!(
                        path = %path.display(),
                        error = %error,
                        "failed to remove kernel session directory during shutdown; \
                         retaining it for retry"
                    );
                    retained.insert(path.clone());
                    failure = failure.or(Some(error));
                }
            }
        }
        sessions.active = retained;
        drop(sessions);
        // The root is shared by every kernel for this workspace, so only an
        // atomic, non-recursive removal is safe. It succeeds when the root is
        // now empty, and stays nonfatal when another kernel's live session or
        // a retained failed session still occupies it. Any other error is
        // recorded for the caller.
        match std::fs::remove_dir(&self.scratch_root) {
            Ok(()) => {}
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::NotFound | std::io::ErrorKind::DirectoryNotEmpty
                ) => {}
            Err(error) => {
                tracing::warn!(
                    path = %self.scratch_root.display(),
                    error = %error,
                    "failed to remove shared kernel scratch root during shutdown"
                );
                failure = failure.or(Some(error));
            }
        }
        match failure {
            Some(error) => Err(HermesError::Io(error)),
            None => Ok(removed),
        }
    }
}

/// Error returned when a session is requested after
/// [`CodeExecutionKernel::shutdown`] has begun, so a racing execution fails
/// closed instead of registering a session the shutdown sweep would never
/// observe.
fn kernel_shutdown_error() -> HermesError {
    HermesError::Cancelled(
        "code execution kernel is shutting down and refuses new sessions".to_owned(),
    )
}

struct ExecutionCapture {
    exit_status: Option<std::process::ExitStatus>,
    timed_out: bool,
    duration_ms: u64,
    stdout_sink: Arc<Mutex<CapturedStream>>,
    stderr_sink: Arc<Mutex<CapturedStream>>,
}

async fn spawn_and_capture(
    command: &mut Command,
    language: CodeLanguage,
    timeout_secs: u64,
    stdin_bytes: Vec<u8>,
    scratch: Option<ScratchGuard>,
) -> HermesResult<ExecutionCapture> {
    let started = Instant::now();
    if let Some(scratch) = scratch.as_ref() {
        scratch.defer_until_child_reaped();
    }
    let child = command.spawn().map_err(|error| {
        tracing::warn!(
            interpreter = language.interpreter(),
            error = %error,
            "failed to spawn code execution interpreter"
        );
        HermesError::Io(std::io::Error::other(format!(
            "failed to spawn interpreter '{}' for {} snippets: {error}",
            language.interpreter(),
            language.slug()
        )))
    })?;
    let pgid = child
        .id()
        .filter(|&pid| i32::try_from(pid).is_ok_and(|raw| raw > 0));
    let mut cleanup = ChildCleanupGuard::new(pgid);
    cleanup.child = Some(child);
    cleanup.scratch = scratch;

    let stdout_pipe = cleanup
        .child_mut()?
        .stdout
        .take()
        .ok_or_else(|| HermesError::Tool("child stdout pipe was not available".to_owned()))?;
    let stderr_pipe = cleanup
        .child_mut()?
        .stderr
        .take()
        .ok_or_else(|| HermesError::Tool("child stderr pipe was not available".to_owned()))?;
    let stdout_sink = Arc::new(Mutex::new(CapturedStream::default()));
    let stderr_sink = Arc::new(Mutex::new(CapturedStream::default()));
    let stdout_task = tokio::spawn(read_capped(
        stdout_pipe,
        RAW_CAPTURE_CEILING,
        Arc::clone(&stdout_sink),
    ));
    let stderr_task = tokio::spawn(read_capped(
        stderr_pipe,
        RAW_CAPTURE_CEILING,
        Arc::clone(&stderr_sink),
    ));
    let stdin_task = cleanup
        .child_mut()?
        .stdin
        .take()
        .map(|pipe| tokio::spawn(write_stdin(pipe, stdin_bytes)));
    cleanup.track_tasks(&stdout_task, &stderr_task, stdin_task.as_ref());

    let wait_result = {
        let child = cleanup.child_mut()?;
        tokio::time::timeout(
            Duration::from_secs(timeout_secs),
            wait_and_cleanup_group(child, pgid, || {}),
        )
        .await
    };
    let (exit_status, timed_out) = match wait_result {
        Ok(Ok(status)) => {
            cleanup.child_reaped();
            (Some(status), false)
        }
        Ok(Err(error)) => {
            if wait_error_child_is_reaped(cleanup.child_mut()?, &error) {
                cleanup.child_reaped();
            } else {
                cleanup.kill_group();
                let reaped = {
                    let child = cleanup.child_mut()?;
                    let _ = child.start_kill();
                    reap_killed_child(child).await
                };
                if reaped {
                    cleanup.child_reaped();
                }
            }
            tracing::warn!(error = %error, "failed while waiting for code execution child");
            return Err(HermesError::Io(error));
        }
        Err(_deadline_elapsed) => {
            tracing::warn!(
                interpreter = language.interpreter(),
                timeout_secs,
                "code execution exceeded its deadline and is being killed"
            );
            cleanup.kill_group();
            let reaped = {
                let child = cleanup.child_mut()?;
                if let Err(error) = child.start_kill() {
                    tracing::debug!(error = %error, "failed to kill timed-out interpreter");
                }
                reap_killed_child(child).await
            };
            if reaped {
                cleanup.child_reaped();
            }
            (None, true)
        }
    };

    let duration_ms = duration_millis(started.elapsed());
    drain_readers(stdout_task, stderr_task, stdin_task).await;
    if cleanup.reaped
        && let Some(session) = cleanup.scratch.take()
    {
        session.cleanup().await;
    }
    Ok(ExecutionCapture {
        exit_status,
        timed_out,
        duration_ms,
        stdout_sink,
        stderr_sink,
    })
}

fn wait_error_child_is_reaped(child: &mut tokio::process::Child, error: &std::io::Error) -> bool {
    if child.id().is_none() || wait_error_confirms_reaped(error) {
        return true;
    }
    match child.try_wait() {
        Ok(Some(_)) => true,
        Ok(None) => false,
        Err(probe_error) => child.id().is_none() || wait_error_confirms_reaped(&probe_error),
    }
}

#[cfg(unix)]
fn wait_error_confirms_reaped(error: &std::io::Error) -> bool {
    error.raw_os_error() == Some(rustix::io::Errno::CHILD.raw_os_error())
}

#[cfg(not(unix))]
fn wait_error_confirms_reaped(_error: &std::io::Error) -> bool {
    false
}

async fn reap_killed_child(child: &mut tokio::process::Child) -> bool {
    match tokio::time::timeout(READER_DRAIN_GRACE, child.wait()).await {
        Ok(Ok(_)) => true,
        Ok(Err(error)) => wait_error_child_is_reaped(child, &error),
        Err(_) => match child.try_wait() {
            Ok(Some(_)) => true,
            Ok(None) => false,
            Err(error) => child.id().is_none() || wait_error_confirms_reaped(&error),
        },
    }
}

/// Removes the session directory and unregisters it when an execution scope
/// ends, whether it returned, errored, or was aborted.
struct ScratchGuard {
    path: PathBuf,
    sessions: Arc<Mutex<SessionRegistry>>,
}

impl ScratchGuard {
    fn defer_until_child_reaped(&self) {
        let mut sessions = self
            .sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.sessions.clear_poison();
        if sessions.active.contains(&self.path) {
            sessions.deferred.insert(self.path.clone());
        }
    }

    async fn cleanup(mut self) {
        let path = std::mem::take(&mut self.path);
        if path.as_os_str().is_empty() {
            return;
        }
        let sessions = Arc::clone(&self.sessions);
        let cleanup_path = path.clone();
        if let Err(error) = tokio::task::spawn_blocking(move || {
            remove_registered_session(&path, &sessions);
        })
        .await
        {
            tracing::warn!(
                path = %cleanup_path.display(),
                error = %error,
                "kernel session cleanup worker failed; the session stays registered for retry"
            );
        }
    }

    fn cleanup_blocking(mut self) {
        let path = std::mem::take(&mut self.path);
        if !path.as_os_str().is_empty() {
            remove_registered_session(&path, &self.sessions);
        }
    }
}

impl Drop for ScratchGuard {
    fn drop(&mut self) {
        if self.path.as_os_str().is_empty() {
            return;
        }
        let path = std::mem::take(&mut self.path);
        let sessions = Arc::clone(&self.sessions);
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                let _cleanup_task = handle.spawn_blocking(move || {
                    remove_registered_session(&path, &sessions);
                });
            }
            Err(_) => remove_registered_session(&path, &sessions),
        }
    }
}

fn remove_registered_session(path: &Path, sessions: &Mutex<SessionRegistry>) {
    // A snippet can revoke permissions on a directory it created, so cleanup
    // restores owner permissions before removing the tree.
    let result = remove_session_tree(path);
    let mut registry = sessions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    sessions.clear_poison();
    registry.deferred.remove(path);
    match result {
        Ok(()) => {
            registry.active.remove(path);
        }
        Err(error) => {
            // Keep the session registered so `shutdown()` retries its removal.
            tracing::warn!(
                path = %path.display(),
                error = %error,
                "failed to remove kernel session directory; it stays registered \
                 for shutdown to retry"
            );
        }
    }
}

/// Maximum number of directories visited when restoring owner permissions on
/// a scratch tree before removal, including the root itself. The walk runs
/// iteratively over an explicit worklist backed by an arena of shared directory
/// descriptors, so neither recursion nor descriptor usage grows with width.
#[cfg(unix)]
const MAX_CLEANUP_ENTRIES: usize = 65_536;

/// Maximum number of directory entries inspected per restoration pass. This
/// independent bound stops flat hostile trees from causing unbounded scans
/// without consuming the directory-restoration budget above.
#[cfg(unix)]
const MAX_CLEANUP_SCAN_ENTRIES: usize = 4 * MAX_CLEANUP_ENTRIES;

/// Open `parent/name` as a directory without following a final symlink and
/// restore owner-only `0700` permissions through the returned descriptor.
///
/// The fast path opens the directory for reading, which requires the caller
/// to already hold read and search permission. That is not true for a
/// directory a snippet chmod'ed to `0o000`: on a non-root runner `openat`
/// fails with `EACCES` before `fchmod` could repair it. The recovery path
/// therefore pins the exact directory inode without requiring any permission
/// on the directory itself, restores `0700`, and only then reopens it for
/// reading:
///
/// - Linux opens the directory with `O_PATH | O_DIRECTORY | O_NOFOLLOW`,
///   which succeeds on a `0o000` directory while still rejecting files and
///   symlinks atomically at `parent/name`. It then changes the pinned inode
///   through the stable `/proc/self/fd/<fd>` magic link with
///   `chmodat(CWD, ..., AtFlags::empty())` (`AT_SYMLINK_NOFOLLOW` is not
///   supported for `chmodat` on Linux) and reopens that same link for
///   reading. The `O_PATH` descriptor stays alive across both calls, so its
///   fd number cannot be recycled while `/proc` is being resolved.
/// - Other Unix platforms verify `parent/name` is a directory with
///   `statat(..., AT_SYMLINK_NOFOLLOW)`, call
///   `chmodat(..., AT_SYMLINK_NOFOLLOW)` (supported and symlink-refusing
///   there), reopen with `O_NOFOLLOW | O_DIRECTORY`, and require the
///   reopened descriptor's `(st_dev, st_ino)` to match the inspected entry
///   before returning it.
#[cfg(unix)]
fn open_dir_and_restore_owner_perms(
    parent: BorrowedFd<'_>,
    name: impl rustix::path::Arg + Copy,
) -> Option<OwnedFd> {
    let flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
    let owner_mode = Mode::from_raw_mode(0o700);
    if let Ok(fd) = openat(parent, name, flags, Mode::empty()) {
        let _ = fchmod(&fd, owner_mode);
        Some(fd)
    } else {
        open_unreadable_dir_and_restore_owner_perms(parent, name, owner_mode)
    }
}

/// Linux recovery path for [`open_dir_and_restore_owner_perms`]: pin the
/// directory with `O_PATH`, restore `0700` through `/proc/self/fd`, then
/// reopen it for reading while the pinned descriptor is still alive. When
/// `/proc` is unavailable, the non-Linux inode-verified repair runs instead so
/// a `0o000` directory is still restored.
#[cfg(target_os = "linux")]
fn open_unreadable_dir_and_restore_owner_perms(
    parent: BorrowedFd<'_>,
    name: impl rustix::path::Arg + Copy,
    owner_mode: Mode,
) -> Option<OwnedFd> {
    let pinned = openat(
        parent,
        name,
        OFlags::PATH | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .ok()?;
    let raw_fd = pinned.as_raw_fd();
    let proc_path = format!("/proc/self/fd/{raw_fd}");
    if chmodat(CWD, proc_path.as_str(), owner_mode, AtFlags::empty()).is_ok()
        && let Ok(fd) = openat(
            CWD,
            proc_path.as_str(),
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )
    {
        let _ = fchmod(&fd, owner_mode);
        return Some(fd);
    }
    open_unreadable_dir_without_proc(parent, name, owner_mode)
}

/// Non-Linux Unix recovery path for [`open_dir_and_restore_owner_perms`] (the
/// same repair the Linux path falls back to when `/proc` is unavailable):
/// verify the entry is a real directory, chmod it without following symlinks,
/// reopen it without following symlinks, and require the reopened descriptor
/// to resolve to the exact inode that was inspected.
#[cfg(all(unix, not(target_os = "linux")))]
fn open_unreadable_dir_and_restore_owner_perms(
    parent: BorrowedFd<'_>,
    name: impl rustix::path::Arg + Copy,
    owner_mode: Mode,
) -> Option<OwnedFd> {
    let before = statat(parent, name, AtFlags::SYMLINK_NOFOLLOW).ok()?;
    if RustixFileType::from_raw_mode(before.st_mode) != RustixFileType::Directory {
        return None;
    }
    chmodat(parent, name, owner_mode, AtFlags::SYMLINK_NOFOLLOW).ok()?;
    let fd = openat(
        parent,
        name,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .ok()?;
    let after = fstat(&fd).ok()?;
    if before.st_dev != after.st_dev || before.st_ino != after.st_ino {
        return None;
    }
    let _ = fchmod(&fd, owner_mode);
    Some(fd)
}

/// Linux fallback when `/proc` is unavailable: require a private parent,
/// inspect the entry without following symlinks, and restore its mode. Kernels
/// older than 6.6 can reject `AT_SYMLINK_NOFOLLOW` for `fchmodat`; only then,
/// after repeating the private-parent and directory checks, use the ordinary
/// chmod operation before opening with `O_NOFOLLOW` and verifying the inode.
#[cfg(target_os = "linux")]
fn open_unreadable_dir_without_proc(
    parent: BorrowedFd<'_>,
    name: impl rustix::path::Arg + Copy,
    owner_mode: Mode,
) -> Option<OwnedFd> {
    let parent_stat = fstat(parent).ok()?;
    if parent_stat.st_mode & 0o077 != 0 {
        return None;
    }
    let mut before = statat(parent, name, AtFlags::SYMLINK_NOFOLLOW).ok()?;
    if RustixFileType::from_raw_mode(before.st_mode) != RustixFileType::Directory {
        return None;
    }
    match chmodat(parent, name, owner_mode, AtFlags::SYMLINK_NOFOLLOW) {
        Ok(()) => {}
        Err(rustix::io::Errno::OPNOTSUPP | rustix::io::Errno::NOSYS) => {
            let parent_stat = fstat(parent).ok()?;
            if parent_stat.st_mode & 0o077 != 0 {
                return None;
            }
            before = statat(parent, name, AtFlags::SYMLINK_NOFOLLOW).ok()?;
            if RustixFileType::from_raw_mode(before.st_mode) != RustixFileType::Directory {
                return None;
            }
            chmodat(parent, name, owner_mode, AtFlags::empty()).ok()?;
        }
        Err(_) => return None,
    }
    let fd = openat(
        parent,
        name,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .ok()?;
    let after = fstat(&fd).ok()?;
    if before.st_dev != after.st_dev || before.st_ino != after.st_ino {
        return None;
    }
    let _ = fchmod(&fd, owner_mode);
    Some(fd)
}

/// Open the real parent of an absolute cleanup root one component at a time.
/// Only a trusted OS prefix may be canonicalized first; every component below
/// it is pinned without following symlinks. Linux uses `O_PATH`, so an
/// unreadable ancestor can still be pinned; other Unix platforms use a
/// read-only directory fd.
#[cfg(unix)]
fn open_absolute_root_parent(root: &Path) -> Option<(OwnedFd, OsString)> {
    use std::path::Component;

    if !root.is_absolute() || !matches!(root.components().next_back(), Some(Component::Normal(_))) {
        return None;
    }
    let (anchor, tail) = split_trusted_os_prefix(root);
    open_root_parent_below_anchor(&anchor, &tail)
}

#[cfg(unix)]
fn open_root_parent_below_anchor(anchor: &Path, tail: &Path) -> Option<(OwnedFd, OsString)> {
    use std::path::Component;

    // A trusted OS anchor may itself be a symlink (for example `/var` or
    // `/tmp`). Resolve only that anchor before opening it with `NOFOLLOW`;
    // every component of the untrusted tail still takes the strict path below.
    let anchor = std::fs::canonicalize(anchor).ok()?;
    if !anchor.is_dir() {
        return None;
    }
    let name = tail.file_name()?.to_os_string();
    let parent = tail.parent()?;
    #[cfg(target_os = "linux")]
    let flags = OFlags::PATH | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
    #[cfg(all(unix, not(target_os = "linux")))]
    let flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC;

    let mut directory = openat(CWD, anchor.as_path(), flags, Mode::empty()).ok()?;
    for component in parent.components() {
        match component {
            Component::RootDir | Component::CurDir => {}
            Component::Normal(component) => {
                let next = openat(directory.as_fd(), component, flags, Mode::empty()).ok()?;
                directory = next;
            }
            Component::ParentDir | Component::Prefix(_) => return None,
        }
    }
    Some((directory, name))
}

/// Restore owner-only `0700` permissions on `root` and every nested
/// subdirectory so a snippet that revoked permissions on a directory it
/// created cannot permanently orphan the scratch tree.
///
/// The root is opened once with `O_NOFOLLOW | O_DIRECTORY`, changed through
/// that descriptor, and every child directory is opened relative to its
/// already-open parent with `openat(..., O_NOFOLLOW | O_DIRECTORY)`.
/// Directory entries are enumerated from the pinned descriptors themselves;
/// no path is ever re-resolved between metadata inspection and permission
/// mutation, so a concurrent symlink swap cannot redirect the walk outside
/// the scratch tree. Entries are inspected with
/// `statat(..., AT_SYMLINK_NOFOLLOW)`, so symlinks are never followed or
/// traversed. Inspected entries count against [`MAX_CLEANUP_SCAN_ENTRIES`],
/// while only restored directories count against [`MAX_CLEANUP_ENTRIES`], so
/// flat files cannot starve directories of repair work. A parent is always
/// restored before it is queued and before its children are read, so traversal
/// stays possible all the way down even when a snippet revoked `0o000` on every
/// level.
///
/// No-op on non-Unix platforms where directory permission bits do not gate
/// directory traversal and removal.
#[cfg(unix)]
fn restore_owner_permissions_no_follow(root: &Path) -> usize {
    restore_owner_permissions_no_follow_bounded(root, MAX_CLEANUP_ENTRIES, MAX_CLEANUP_SCAN_ENTRIES)
}

/// Bounded implementation of [`restore_owner_permissions_no_follow`] that
/// returns the number of directories visited, including the root when it opens.
/// Scanned entries and restored directories have independent global budgets.
#[cfg(unix)]
fn restore_owner_permissions_no_follow_bounded(
    root: &Path,
    max_entries: usize,
    max_scanned_entries: usize,
) -> usize {
    if max_entries == 0 || root.as_os_str().as_encoded_bytes().ends_with(b"/") {
        return 0;
    }

    // Pending subdirectories are queued as `(descriptor, name)` pairs where
    // `descriptor` indexes an arena of shared open directory descriptors and
    // `None` names the root path itself. Sharing one descriptor per level
    // keeps the number of simultaneously open descriptors independent of a
    // directory's width - a snippet can neither exhaust the descriptor limit
    // to skip the permission restoration its `0o000` subdirectories need nor
    // force unbounded recursion - and a descriptor is closed as soon as no
    // queued name references it, so deep trees hold only a constant number
    // open.
    let mut descriptors: Vec<(Option<OwnedFd>, usize)> = Vec::new();
    let mut pending: Vec<(Option<usize>, OsString)> = vec![(None, root.as_os_str().to_owned())];
    let mut visited = 0_usize;
    let mut scanned = 0_usize;
    let mut discovery_stopped = false;
    while let Some((parent, name)) = pending.pop() {
        let opened = match parent {
            None => {
                if visited >= max_entries {
                    return visited;
                }
                let opened = if root.is_absolute() {
                    let Some((root_parent, root_name)) = open_absolute_root_parent(root) else {
                        return visited;
                    };
                    open_dir_and_restore_owner_perms(root_parent.as_fd(), root_name.as_os_str())
                } else {
                    open_dir_and_restore_owner_perms(CWD, name.as_os_str())
                };
                // Only an opened root counts as visited, matching the
                // documented "including the root when it opens" contract.
                if opened.is_some() {
                    visited += 1;
                }
                opened
            }
            Some(index) => {
                let Some(parent_fd) = descriptors.get(index).and_then(|slot| slot.0.as_ref())
                else {
                    // The shared descriptor was already released; skip this
                    // queued name without touching the slot again.
                    continue;
                };
                open_dir_and_restore_owner_perms(parent_fd.as_fd(), name.as_os_str())
            }
        };
        release_descriptor(&mut descriptors, parent);
        let Some(fd) = opened else {
            continue;
        };

        // Reaching either budget stops further discovery, but every child
        // already counted during the capped scan must still be opened and
        // restored. Discarding them here would repeat the same truncated scan
        // on every retry, so a wide tree of revoked directories would never
        // make progress. Once either bound is reached, queued descriptors are
        // restored without reading any further entries.
        let (child_names, cap_hit) = if discovery_stopped {
            (Vec::new(), true)
        } else {
            scan_directory_entries(
                &fd,
                max_entries,
                max_scanned_entries,
                &mut visited,
                &mut scanned,
            )
        };
        discovery_stopped = discovery_stopped || cap_hit;
        if child_names.is_empty() {
            // Nothing references this descriptor; close it immediately.
            drop(fd);
        } else {
            let index = descriptors.len();
            descriptors.push((Some(fd), child_names.len()));
            for name in child_names {
                pending.push((Some(index), name));
            }
        }
    }
    visited
}

/// Enumerate subdirectory names beneath one opened directory. Every inspected
/// entry consumes the independent scan budget, but only directories consume
/// the permission-restoration budget. Non-directory entries are unlinked in
/// place through the pinned parent so each capped pass makes durable progress,
/// while a flat hostile directory still has a hard scan ceiling.
#[cfg(unix)]
fn scan_directory_entries(
    fd: &OwnedFd,
    max_entries: usize,
    max_scanned_entries: usize,
    visited: &mut usize,
    scanned: &mut usize,
) -> (Vec<OsString>, bool) {
    let mut child_names: Vec<OsString> = Vec::new();
    let Ok(mut entries) = Dir::read_from(fd) else {
        return (child_names, false);
    };
    while let Some(entry) = entries.read() {
        let Ok(entry) = entry else {
            break;
        };
        let name_bytes = entry.file_name().to_bytes();
        if name_bytes == b"." || name_bytes == b".." {
            continue;
        }
        if *scanned >= max_scanned_entries {
            return (child_names, true);
        }
        *scanned += 1;
        let name = OsStr::from_bytes(name_bytes);
        let Ok(metadata) = statat(fd, name, AtFlags::SYMLINK_NOFOLLOW) else {
            continue;
        };
        if RustixFileType::from_raw_mode(metadata.st_mode) != RustixFileType::Directory {
            // Unlink flat entries through their pinned parent immediately so a
            // later locked directory cannot make the next bounded pass rescan
            // this exact batch forever. Removal failures remain visible to the
            // subsequent `remove_dir_all` attempt.
            let _ = rustix::fs::unlinkat(fd, name, AtFlags::empty());
            continue;
        }
        if *visited >= max_entries {
            return (child_names, true);
        }
        *visited += 1;
        child_names.push(name.to_os_string());
    }
    (child_names, false)
}

/// Drop one queued reference to a shared directory descriptor, closing the
/// descriptor when the last reference is gone.
#[cfg(unix)]
fn release_descriptor(descriptors: &mut [(Option<OwnedFd>, usize)], index: Option<usize>) {
    if let Some(index) = index
        && let Some(slot) = descriptors.get_mut(index)
    {
        slot.1 = slot.1.saturating_sub(1);
        if slot.1 == 0 {
            slot.0 = None;
        }
    }
}

/// Maximum number of restoration-plus-removal attempts for one scratch tree.
/// A failed `remove_dir_all` still deletes every subtree it fully traversed,
/// so a later attempt's bounded restoration walk reaches directories the
/// previous attempt could not within its entry budget; the bound keeps the
/// total work finite and the final failure explicit.
const MAX_REMOVAL_ATTEMPTS: usize = 8;

/// Restore owner permissions on `path` and remove the tree, retrying while
/// the bounded restoration keeps uncovering removable content.
///
/// A snippet that revoked permissions on a nested directory (or created more
/// entries than `MAX_CLEANUP_ENTRIES`) can make a single pass insufficient;
/// each retry either finishes the removal or returns the explicit error that
/// leaves the session registered for a later
/// [`CodeExecutionKernel::shutdown`] retry. An already-absent path counts as
/// removed.
fn remove_session_tree(path: &Path) -> std::io::Result<()> {
    let mut attempts = 0_usize;
    loop {
        let visited = restore_owner_permissions_no_follow(path);
        match std::fs::remove_dir_all(path) {
            Ok(()) => return Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(error) => {
                attempts += 1;
                if attempts >= MAX_REMOVAL_ATTEMPTS || visited == 0 {
                    return Err(error);
                }
            }
        }
    }
}

/// Non-Unix platforms have no directory permission bits to restore.
#[cfg(not(unix))]
fn restore_owner_permissions_no_follow(_root: &Path) -> usize {
    0
}

/// Validate that one snippet name is exactly one normal path component and
/// cannot be parsed as an interpreter option or redirected through a path
/// separator, platform prefix, or Windows alternate stream.
fn validate_snippet_file_name(file_name: &str) -> HermesResult<()> {
    let mut components = Path::new(file_name).components();
    let single_normal = matches!(components.next(), Some(std::path::Component::Normal(_)))
        && components.next().is_none();
    if !single_normal
        || file_name.is_empty()
        || file_name.starts_with('-')
        || file_name.contains(':')
        || file_name.contains('/')
        || file_name.contains('\\')
        || file_name.contains('\0')
    {
        return Err(HermesError::Validation(
            "code execution snippet file name must be one non-empty normal path component that does not start with '-'"
                .to_owned(),
        ));
    }
    Ok(())
}

/// Build the child [`Command`] from one full argv.
///
/// The first element names the program to spawn and the rest become its
/// arguments verbatim. An empty argv is a caller bug and fails closed with a
/// validation error instead of panicking.
fn argv_command(argv: &[OsString]) -> HermesResult<Command> {
    let (program, arguments) = argv
        .split_first()
        .ok_or_else(|| HermesError::Validation("child argv must not be empty".to_owned()))?;
    let mut command = Command::new(program);
    command.args(arguments);
    Ok(command)
}

/// Build the interpreter [`Command`] with a cleaned environment, piped I/O, and
/// (on Unix) its own process group so timeouts and cancellations can terminate
/// grandchildren.
///
/// When `interpreter_path` is set via
/// [`CodeExecutionKernel::with_interpreter_path`], the child `PATH` is
/// overridden with its safety-filtered form rather than the ambient `PATH`.
/// Inside an OS-level sandbox, the resolved interpreter and every directory
/// needed to follow its symlink chain are bind-mounted read-only. Surviving
/// child `PATH` entries carry the normalized/canonical spelling of those
/// mounts, so a `..` component cannot name a directory the sandbox never
/// creates.
///
/// When a supported OS-level sandbox (Linux `bwrap`) was resolved for this
/// execution, the command instead invokes that binary with the pure-argv
/// wrapper from [`build_bwrap_args_and_bound_tmp_dirs`] and the working
/// directory is taken from the wrapper's `--chdir /work` inside the sandbox. Building the
/// wrapper fails closed when the session directory cannot be canonicalized.
///
/// Both launch branches run under the configured agent-job CPU priority (see
/// [`hermes_terminal::agent_job_priority_argv`]): on Unix the child launches
/// through `nice -n <level> --`, so untrusted snippet work cannot starve the
/// agent's own processes, and the priority wrapper never changes how the
/// child's argv is constructed.
fn build_interpreter_command(
    language: CodeLanguage,
    file_name: &str,
    session_dir: &Path,
    extra_env: &BTreeMap<String, String>,
    interpreter_path: Option<&OsStr>,
    has_stdin: bool,
    sandbox: Option<&SandboxSpec>,
) -> HermesResult<Command> {
    validate_snippet_file_name(file_name)?;
    let effective_path = interpreter_path
        .map(OsString::from)
        .or_else(|| std::env::var_os("PATH"));
    let executable = resolve_executable_on(language.interpreter(), effective_path.as_deref())
        .and_then(|path| normalized_absolute_path(&path))
        .ok_or_else(|| language.unavailable_interpreter_error())?;
    let (mut command, bound_tmp_dirs) = if let Some(spec) = sandbox {
        let (args, bound_tmp_dirs) = build_bwrap_args_and_bound_tmp_dirs(
            session_dir,
            spec.allow_network,
            &executable,
            file_name,
        )?;
        let command_argv = agent_job_priority_argv(spec.binary.as_os_str().to_owned(), args);
        (argv_command(&command_argv)?, bound_tmp_dirs)
    } else {
        let argv =
            agent_job_priority_argv(executable.into_os_string(), vec![OsString::from(file_name)]);
        let mut command = argv_command(&argv)?;
        command.current_dir(session_dir);
        (command, Vec::new())
    };
    let request_env = kernel_env(extra_env);
    let child_env = build_clean_env(&request_env);
    // Inside the OS-level sandbox the interpreter is a different principal
    // from the host user running the agent, so it receives only the host
    // basics a program needs to run and the entries the request named. The
    // request map is narrowed to exactly the entries `build_clean_env`
    // accepts, so the sandbox merge cannot resurrect a key the clean env
    // already rejected.
    let child_env = if sandbox.is_some() {
        let sandbox_request: BTreeMap<String, String> = request_env
            .iter()
            .filter(|(key, value)| {
                hermes_security::validate_env_entry(key, value).is_ok()
                    && !hermes_security::is_dangerous_env_key(key)
            })
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        sandbox_child_env(child_env, &sandbox_request)
    } else {
        child_env
    };
    command.env_clear().envs(child_env);
    if let Some(path) = interpreter_path {
        if let Some(gated) = gated_child_path(path, session_dir, &bound_tmp_dirs) {
            command.env("PATH", gated);
        } else {
            command.env_remove("PATH");
        }
    }
    command
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(if has_stdin {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .kill_on_drop(true);
    #[cfg(unix)]
    command.process_group(0);
    Ok(command)
}

/// The `PATH` value handed to a spawned snippet when
/// [`CodeExecutionKernel::with_interpreter_path`] injected a search list.
///
/// Only non-empty absolute entries survive, and entries that would resolve in
/// the session cwd or sandbox mount namespaces are dropped. Canonicalization
/// resolves symlinks and `..` components the way the kernel would; entries
/// that no longer resolve fall back to lexical normalization. An entry whose
/// lexical `..` components escape `/` is discarded rather than preserved.
/// `/work`, the session directory, and their descendants are excluded.
/// Temporary directories are excluded too, except for an exact `/tmp/...`
/// interpreter bind destination supplied by the same bwrap invocation. An
/// empty filtered list or a rejoining failure removes `PATH` from the child
/// environment (fail-closed).
fn gated_child_path(
    path_value: &OsStr,
    session_dir: &Path,
    bound_tmp_dirs: &[PathBuf],
) -> Option<OsString> {
    let absolute: Vec<PathBuf> = std::env::split_paths(path_value)
        .filter(|dir| !dir.as_os_str().is_empty() && dir.is_absolute())
        .collect();
    if absolute
        .iter()
        .any(|dir| dir.as_os_str().as_encoded_bytes().contains(&0))
    {
        return None;
    }
    let canonical_session_dir = std::fs::canonicalize(session_dir).ok();
    let mut normalized: Vec<PathBuf> = Vec::with_capacity(absolute.len());
    for directory in absolute {
        let Some(lexical) = normalized_absolute_path(&directory) else {
            continue;
        };
        if is_forbidden_child_path(
            &lexical,
            session_dir,
            canonical_session_dir.as_deref(),
            bound_tmp_dirs,
        ) {
            continue;
        }
        let directory = std::fs::canonicalize(&directory).unwrap_or(lexical);
        if is_forbidden_child_path(
            &directory,
            session_dir,
            canonical_session_dir.as_deref(),
            bound_tmp_dirs,
        ) {
            continue;
        }
        if !normalized.contains(&directory) {
            normalized.push(directory);
        }
    }
    if normalized.is_empty() {
        return None;
    }
    std::env::join_paths(normalized).ok()
}

fn is_forbidden_child_path(
    directory: &Path,
    session_dir: &Path,
    canonical_session_dir: Option<&Path>,
    bound_tmp_dirs: &[PathBuf],
) -> bool {
    directory.starts_with("/work")
        || (directory.starts_with("/tmp") && !is_exact_bound_tmp_dir(directory, bound_tmp_dirs))
        || directory.starts_with(session_dir)
        || canonical_session_dir.is_some_and(|session| directory.starts_with(session))
}

fn is_exact_bound_tmp_dir(directory: &Path, bound_tmp_dirs: &[PathBuf]) -> bool {
    directory != Path::new("/tmp")
        && directory.starts_with("/tmp")
        && bound_tmp_dirs.iter().any(|bound| bound == directory)
}

/// Name of the OS-level sandbox executable discovered in trusted system
/// binary directories.
#[cfg(target_os = "linux")]
const SANDBOX_BINARY_NAME: &str = "bwrap";

/// Filesystem uid that must own every component of a trusted `bwrap`
/// resolution chain, from `/` down to the binary itself.
#[cfg(target_os = "linux")]
const TRUSTED_SYSTEM_OWNER_UID: u32 = 0;

/// Standard system binary directories eligible for automatic `bwrap`
/// discovery, matched component-wise against ambient `PATH` entries.
///
/// No other `PATH` entry is ever searched, so an attacker-writable entry
/// such as `/tmp` or `$HOME/.local/bin` can never supply the sandbox
/// wrapper. Each candidate directory is additionally verified through
/// [`is_trusted_system_file_for_uid`], which requires the full ancestor
/// chain up to `/` - and the binary itself - to be non-symlinked,
/// root-owned, and not group- or world-writable.
#[cfg(target_os = "linux")]
const TRUSTED_SYSTEM_BIN_DIRS: &[&str] =
    &["/usr/bin", "/bin", "/usr/sbin", "/sbin", "/usr/local/bin"];

/// Resolve `program` by automatic discovery on `path_value`, trusting no
/// `PATH` entry further than the verified standard system binary
/// directories.
///
/// Empty and relative entries (which resolve against the process cwd) are
/// discarded, an entry must component-wise equal one of
/// [`TRUSTED_SYSTEM_BIN_DIRS`], and the resulting candidate must pass the
/// full [`is_trusted_system_file_for_uid`] chain verification. `None` (no
/// `PATH` to search) fails closed. The lookup never mutates the process
/// environment; callers pass the effective `PATH` explicitly.
#[cfg(target_os = "linux")]
fn resolve_trusted_system_binary(program: &str, path_value: Option<&OsStr>) -> Option<PathBuf> {
    let path_value = path_value?;
    std::env::split_paths(path_value)
        .filter(|entry| !entry.as_os_str().is_empty() && entry.is_absolute())
        .filter(|entry| {
            TRUSTED_SYSTEM_BIN_DIRS
                .iter()
                .any(|trusted| entry == Path::new(trusted))
        })
        .map(|entry| entry.join(program))
        .find(|binary| is_trusted_system_file(binary))
}

/// Whether `path` is an executable regular file trusted for sandbox use:
/// every entry from the filesystem root down to `path` itself - including
/// `/` and the binary - is a real, non-symlinked entry owned by
/// [`TRUSTED_SYSTEM_OWNER_UID`] with no group or world write permission,
/// every ancestor is a directory, and `path` is an executable regular file.
#[cfg(target_os = "linux")]
fn is_trusted_system_file(path: &Path) -> bool {
    is_trusted_system_file_for_uid(Path::new("/"), path, TRUSTED_SYSTEM_OWNER_UID)
}

/// Chain-verification core of [`is_trusted_system_file`], parameterized on
/// the chain root and required owner uid so tests can verify the walk on
/// unprivileged fixtures.
///
/// Every entry from `chain_root` (inclusive) down to `path` is inspected
/// with `symlink_metadata` - never following a symlink - and must be owned
/// by `owner_uid` with mode `& 0o022 == 0`. Intermediate entries must be
/// directories; `path` itself must be an executable regular file. `path`
/// must lie component-wise below `chain_root`, and any missing entry fails
/// closed.
#[cfg(target_os = "linux")]
fn is_trusted_system_file_for_uid(chain_root: &Path, path: &Path, owner_uid: u32) -> bool {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    if !path.is_absolute() || !path.starts_with(chain_root) {
        return false;
    }
    for ancestor in path.ancestors() {
        let Ok(metadata) = std::fs::symlink_metadata(ancestor) else {
            return false;
        };
        if metadata.file_type().is_symlink()
            || metadata.uid() != owner_uid
            || metadata.permissions().mode() & 0o022 != 0
        {
            return false;
        }
        if ancestor == path {
            if !metadata.is_file() || !is_executable(&metadata) {
                return false;
            }
        } else if !metadata.is_dir() {
            return false;
        }
        if ancestor == chain_root {
            return true;
        }
    }
    false
}

/// Size bound in bytes for the sandbox `/tmp` tmpfs (64 MiB), so a snippet
/// filling `/tmp` cannot exhaust host memory backed by the tmpfs.
const SANDBOX_TMPFS_MAX_BYTES: u64 = 64 * 1024 * 1024;

/// Build the pure-argv `bwrap` wrapper for one interpreter execution.
///
/// The wrapper:
///
/// - dies with the kernel process (`--die-with-parent`) and starts a fresh
///   terminal session and PID, IPC, UTS, and (when the host allows it)
///   cgroup namespaces, attempts a user namespace so unprivileged callers
///   keep the full namespace set, and drops every ambient Linux capability
///   (`--cap-drop ALL`);
/// - unshares the network namespace whenever `allow_network` is false;
/// - binds the system interpreter prefixes (`/usr`, `/bin`, `/lib`,
///   `/lib64`, only those present) read-only at their original paths, offers
///   `/etc/alternatives` as an optional read-only mount, and offers only the
///   listed resolver and CA paths when networking is allowed;
/// - exposes the session directory as a writable `/work` mount, changes
///   into it, and provides fresh `/tmp` (a tmpfs size-bounded at
///   [`SANDBOX_TMPFS_MAX_BYTES`]), `/proc`, and `/dev` mounts;
/// - binds the canonicalized directories holding the resolved interpreter and
///   its symlink parents read-only for every effective search list, after the
///   `/tmp` tmpfs so a temporary bin directory survives; and
/// - terminates its argv with `--` before the absolute interpreter path and
///   snippet file name, so they can never be parsed as sandbox flags.
///
/// The session directory is canonicalized for the bind source so the mount
/// never depends on the kernel process's working directory; a session
/// directory, interpreter directory, or resolved interpreter
/// executable that cannot be canonicalized fails closed with an error
/// instead of binding an unverifiable path.
fn build_bwrap_args_and_bound_tmp_dirs(
    session_dir: &Path,
    allow_network: bool,
    interpreter: &Path,
    snippet_file: &str,
) -> HermesResult<(Vec<OsString>, Vec<PathBuf>)> {
    validate_snippet_file_name(snippet_file)?;
    let mut args: Vec<OsString> = [
        "--die-with-parent",
        // Attempt a user namespace first so the remaining namespaces and the
        // identity mapping work for unprivileged callers too; hosts without
        // user-namespace support fall back to the plain process below.
        "--unshare-user-try",
        "--unshare-pid",
        "--new-session",
        "--unshare-ipc",
        "--unshare-uts",
        "--unshare-cgroup-try",
        "--cap-drop",
        "ALL",
    ]
    .into_iter()
    .map(OsString::from)
    .collect();
    if !allow_network {
        args.push(OsString::from("--unshare-net"));
    }
    for prefix in ["/usr", "/bin", "/lib", "/lib64"] {
        if Path::new(prefix).exists() {
            args.extend([
                OsString::from("--ro-bind"),
                OsString::from(prefix),
                OsString::from(prefix),
            ]);
        }
    }
    append_ro_bind_try(&mut args, Path::new("/etc/alternatives"));
    if allow_network {
        for path in NETWORK_READ_ONLY_MOUNTS {
            append_ro_bind_try(&mut args, Path::new(path));
        }
    }
    let work_source = std::fs::canonicalize(session_dir)?;
    args.extend([
        OsString::from("--bind"),
        work_source.as_os_str().to_os_string(),
        OsString::from("/work"),
        OsString::from("--chdir"),
        OsString::from("/work"),
        // `--size` applies to the next `--tmpfs` only, bounding `/tmp` so a
        // snippet cannot exhaust host memory through the tmpfs.
        OsString::from("--size"),
        OsString::from(SANDBOX_TMPFS_MAX_BYTES.to_string()),
        OsString::from("--tmpfs"),
        OsString::from("/tmp"),
    ]);
    // Interpreter mounts must follow the `/tmp` tmpfs: a temporary interpreter
    // directory would otherwise be masked by the fresh tmpfs.
    let mut bound_tmp_dirs = Vec::new();
    for (source, destination) in interpreter_bind_dirs(interpreter, &work_source)? {
        if destination != Path::new("/tmp") && destination.starts_with("/tmp") {
            bound_tmp_dirs.push(destination.clone());
        }
        args.extend([
            OsString::from("--ro-bind"),
            source.into_os_string(),
            destination.into_os_string(),
        ]);
    }
    args.extend([
        OsString::from("--proc"),
        OsString::from("/proc"),
        OsString::from("--dev"),
        OsString::from("/dev"),
        OsString::from("--"),
        interpreter.as_os_str().to_os_string(),
        OsString::from(snippet_file),
    ]);
    Ok((args, bound_tmp_dirs))
}

const NETWORK_READ_ONLY_MOUNTS: &[&str] = &[
    "/etc/resolv.conf",
    "/etc/nsswitch.conf",
    "/etc/hosts",
    "/etc/ssl/certs",
];

fn append_ro_bind_try(args: &mut Vec<OsString>, path: &Path) {
    args.extend([
        OsString::from("--ro-bind-try"),
        path.as_os_str().to_os_string(),
        path.as_os_str().to_os_string(),
    ]);
}

#[cfg(test)]
fn build_bwrap_args(
    session_dir: &Path,
    allow_network: bool,
    interpreter: &str,
    snippet_file: &str,
    interpreter_path: Option<&OsStr>,
) -> HermesResult<Vec<OsString>> {
    let effective_path = interpreter_path
        .map(OsString::from)
        .or_else(|| std::env::var_os("PATH"));
    let executable = resolve_executable_on(interpreter, effective_path.as_deref())
        .and_then(|path| normalized_absolute_path(&path))
        .ok_or_else(|| {
            HermesError::Validation(format!(
                "sandbox test interpreter '{interpreter}' is unavailable"
            ))
        })?;
    build_bwrap_args_and_bound_tmp_dirs(session_dir, allow_network, &executable, snippet_file)
        .map(|(args, _)| args)
}

/// Return read-only bind pairs `(source, destination)` for the directories
/// needed to execute the resolved interpreter.
///
/// The canonical directory of the final executable and the canonical search-
/// list directory are bound, together with every intermediate symlink's parent
/// across at most 40 `read_link` hops. For example, binding only `<custom-bin>`
/// for `<custom-bin>/sh -> /opt/runtime/sh` would leave the target absent;
/// multi-hop interpreters similarly need every parent through which the next
/// link is resolved. Normalized original search-list spellings are included
/// when they differ from their canonical directories.
///
/// Every bound directory must be safe to expose to the sandbox: never `/`,
/// never a special or sensitive host tree ([`SENSITIVE_INTERPRETER_BIND_ROOTS`]),
/// never the sandbox's own `/tmp` or `/work` mount points, never the session
/// directory or anything beneath it, and never an ancestor of the session
/// directory (the scratch root, the workspace root, and every directory above
/// the workspace, which can hold private material unrelated to the mounted
/// interpreters). Because every candidate is canonicalized first, a symlinked
/// interpreter target is judged by its real location, so a symlink can never
/// steer a bind into a sensitive tree. A temporary subdirectory beneath
/// `/tmp` is allowed; its mount is emitted after the fresh `/tmp` tmpfs so it
/// remains visible. System interpreter prefixes are already covered by the
/// read-only `/usr`, `/bin`, `/lib`, and `/lib64` binds. Bind destinations are
/// deduplicated, and an executable or directory that cannot be canonicalized
/// fails closed instead of mounting an unverifiable path.
fn interpreter_bind_dirs(
    executable: &Path,
    session_dir: &Path,
) -> HermesResult<Vec<(PathBuf, PathBuf)>> {
    let parent = executable
        .parent()
        .filter(|directory| !directory.as_os_str().is_empty())
        .ok_or_else(|| {
            HermesError::Security(format!(
                "interpreter '{}' has no bindable parent directory",
                executable.display()
            ))
        })?;
    let canonical = std::fs::canonicalize(parent).map_err(|error| {
        HermesError::Security(format!(
            "interpreter directory '{}' cannot be canonicalized: {error}",
            parent.display()
        ))
    })?;
    if !canonical.is_dir() || !is_bindable_interpreter_dir(&canonical, session_dir) {
        return Err(HermesError::Security(format!(
            "refusing to bind unsafe interpreter directory '{}'",
            canonical.display()
        )));
    }
    // Resolve the executable itself, not only its search-list directory: a
    // symlinked interpreter such as `<custom-bin>/sh -> /opt/runtime/sh`
    // executes its target, so the target's directory must be visible inside
    // the sandbox too. An executable that cannot be canonicalized fails
    // closed rather than running against an unverifiable mount.
    let canonical_executable = std::fs::canonicalize(executable).map_err(|error| {
        HermesError::Security(format!(
            "interpreter executable '{}' cannot be canonicalized: {error}",
            executable.display()
        ))
    })?;
    let executable_parent = canonical_executable
        .parent()
        .filter(|directory| !directory.as_os_str().is_empty())
        .ok_or_else(|| {
            HermesError::Security(format!(
                "interpreter '{}' has no bindable parent directory",
                canonical_executable.display()
            ))
        })?;
    if !executable_parent.is_dir() || !is_bindable_interpreter_dir(executable_parent, session_dir) {
        return Err(HermesError::Security(format!(
            "refusing to bind unsafe canonical interpreter directory '{}'",
            executable_parent.display()
        )));
    }

    let mut binds: Vec<(PathBuf, PathBuf)> = Vec::new();
    for directory in [executable_parent, canonical.as_path()] {
        if !is_system_interpreter_dir(directory)
            && binds.iter().all(|(_, existing)| existing != directory)
        {
            binds.push((directory.to_path_buf(), directory.to_path_buf()));
        }
    }
    if let Some(destination) = normalized_absolute_path(parent)
        && destination != canonical
        && !is_system_interpreter_dir(&destination)
        && is_bindable_interpreter_dir(&destination, session_dir)
        && binds.iter().all(|(_, existing)| existing != &destination)
    {
        binds.push((canonical, destination));
    }

    append_interpreter_symlink_binds(executable.to_path_buf(), session_dir, &mut binds)?;
    Ok(binds)
}

fn append_interpreter_symlink_binds(
    executable: PathBuf,
    session_dir: &Path,
    binds: &mut Vec<(PathBuf, PathBuf)>,
) -> HermesResult<()> {
    const MAX_INTERPRETER_SYMLINK_HOPS: usize = 40;

    let mut current = executable;
    let mut hops = 0_usize;
    loop {
        let metadata = std::fs::symlink_metadata(&current).map_err(|error| {
            HermesError::Security(format!(
                "interpreter symlink '{}' cannot be inspected: {error}",
                current.display()
            ))
        })?;
        if !metadata.file_type().is_symlink() {
            break;
        }
        if hops >= MAX_INTERPRETER_SYMLINK_HOPS {
            return Err(HermesError::Security(
                "interpreter exceeds the 40-hop symlink resolution limit".to_owned(),
            ));
        }
        let intermediate_parent = current
            .parent()
            .filter(|directory| !directory.as_os_str().is_empty())
            .ok_or_else(|| {
                HermesError::Security(format!(
                    "interpreter symlink '{}' has no bindable parent directory",
                    current.display()
                ))
            })?;
        let canonical_parent = std::fs::canonicalize(intermediate_parent).map_err(|error| {
            HermesError::Security(format!(
                "intermediate interpreter directory '{}' cannot be canonicalized: {error}",
                intermediate_parent.display()
            ))
        })?;
        if !canonical_parent.is_dir()
            || !is_bindable_interpreter_dir(&canonical_parent, session_dir)
        {
            return Err(HermesError::Security(format!(
                "refusing to bind unsafe intermediate interpreter directory '{}'",
                canonical_parent.display()
            )));
        }
        if !is_system_interpreter_dir(&canonical_parent)
            && binds
                .iter()
                .all(|(_, existing)| existing != &canonical_parent)
        {
            binds.push((canonical_parent.clone(), canonical_parent.clone()));
        }
        if let Some(destination) = normalized_absolute_path(intermediate_parent)
            && destination != canonical_parent
            && !is_system_interpreter_dir(&destination)
            && is_bindable_interpreter_dir(&destination, session_dir)
            && binds.iter().all(|(_, existing)| existing != &destination)
        {
            binds.push((canonical_parent, destination));
        }
        let target = std::fs::read_link(&current).map_err(|error| {
            HermesError::Security(format!(
                "interpreter symlink '{}' cannot be read: {error}",
                current.display()
            ))
        })?;
        if target.as_os_str().is_empty() {
            return Err(HermesError::Security(format!(
                "interpreter symlink '{}' has an empty target",
                current.display()
            )));
        }
        let next = if target.is_absolute() {
            target
        } else {
            intermediate_parent.join(target)
        };
        current = normalized_absolute_path(&next).ok_or_else(|| {
            HermesError::Security(format!(
                "interpreter symlink target '{}' is not normalizable",
                next.display()
            ))
        })?;
        hops += 1;
    }
    Ok(())
}

/// Whether `path` is covered by one of the read-only system interpreter
/// binds that [`build_bwrap_args_and_bound_tmp_dirs`] always emits.
fn is_system_interpreter_dir(path: &Path) -> bool {
    ["/usr", "/bin", "/lib", "/lib64", "/etc/alternatives"]
        .into_iter()
        .any(|prefix| path.starts_with(prefix))
}

/// Host trees whose contents must never be exposed inside the sandbox as a
/// interpreter bind, matched component-wise against the canonicalized
/// candidate (so `/etc` refuses `/etc/nginx` but not a sibling spelling such
/// as `/etc-alternatives`). `/etc/alternatives` is the single deliberate
/// exception and has its own narrow read-only mount.
const SENSITIVE_INTERPRETER_BIND_ROOTS: &[&str] = &[
    "/etc", "/root", "/home", "/var", "/run", "/proc", "/sys", "/dev",
];

/// Whether `path` is safe to expose read-only inside the sandbox as a custom
/// interpreter directory.
///
/// Callers canonicalize every candidate first, so `path` is judged by its
/// real location: a symlinked interpreter whose target lives under a
/// sensitive tree is refused exactly like a direct spelling. `path` must
/// never be the filesystem root, the sandbox's own `/tmp` tmpfs or `/work`
/// mount, a special or sensitive host tree, the session directory or
/// anything beneath it, or any ancestor of the session directory - the
/// ancestors include the scratch root, the workspace root, and every
/// directory above the workspace, which can hold private material unrelated
/// to the mounted interpreters. The pre-bound `/etc/alternatives` tree is
/// accepted without making any other `/etc` entry bindable.
fn is_bindable_interpreter_dir(path: &Path, session_dir: &Path) -> bool {
    if path.starts_with(session_dir) || session_dir.starts_with(path) {
        return false;
    }
    if path.starts_with("/etc/alternatives") {
        return true;
    }
    if !path.is_absolute()
        || path == Path::new("/")
        || path == Path::new("/tmp")
        || path.starts_with("/work")
        || SENSITIVE_INTERPRETER_BIND_ROOTS
            .iter()
            .any(|root| path.starts_with(root))
    {
        return false;
    }
    true
}

/// Lexically normalize an absolute path without resolving symlinks or touching
/// the filesystem. Returns `None` for relative paths, empty paths, and paths
/// whose `..` components escape the filesystem root.
fn normalized_absolute_path(path: &Path) -> Option<PathBuf> {
    use std::path::Component;

    if !path.is_absolute() {
        return None;
    }
    let mut normalized = PathBuf::new();
    let mut anchor_components = 0_usize;
    for component in path.components() {
        match component {
            Component::Prefix(prefix) => {
                normalized.push(prefix.as_os_str());
                anchor_components += 1;
            }
            Component::RootDir => {
                normalized.push(component.as_os_str());
                anchor_components += 1;
            }
            Component::CurDir => {}
            Component::ParentDir => {
                if normalized.components().count() <= anchor_components || !normalized.pop() {
                    return None;
                }
            }
            Component::Normal(name) => normalized.push(name),
        }
    }
    (normalized.components().count() > anchor_components).then_some(normalized)
}

/// Resolve the OS-level sandbox wrapper for one execution.
///
/// Returns the wrapper the interpreter must run inside when OS-level
/// isolation is available on this host, `None` when it is not required, no
/// binary was pinned, and no supported binary exists. Resolution fails closed
/// with a security error before the interpreter spawns when
/// [`KernelLimits::require_os_isolation`] is set or an explicitly pinned
/// binary is unavailable.
fn resolve_os_sandbox_binary(
    require_os_isolation: bool,
    configured: Option<&Path>,
    path_value: Option<&OsStr>,
    allow_network: bool,
) -> HermesResult<Option<SandboxSpec>> {
    match resolve_supported_sandbox_binary(configured, path_value) {
        Some(binary) => Ok(Some(SandboxSpec {
            binary,
            allow_network,
        })),
        None if require_os_isolation => Err(HermesError::Security(format!(
            "OS-level sandbox isolation requested but {}",
            sandbox_unavailable_reason(configured)
        ))),
        None if configured.is_some() => Err(HermesError::Security(
            "configured OS-level sandbox binary failed the trusted sandbox binary verification"
                .to_owned(),
        )),
        None => {
            // Unisolated execution is a deliberate fallback, never a silent
            // one: every platform reports it, naming the reason that applies.
            if cfg!(target_os = "linux") {
                tracing::warn!(
                    allow_network,
                    "no verified bwrap binary is available; falling back to unisolated host execution"
                );
            } else {
                tracing::warn!(
                    platform = std::env::consts::OS,
                    allow_network,
                    "OS-level sandbox isolation is supported only on Linux; falling back to unisolated host execution"
                );
            }
            Ok(None)
        }
    }
}

/// Why no OS-level sandbox is available for an execution that requires one.
fn sandbox_unavailable_reason(configured: Option<&Path>) -> String {
    if !cfg!(target_os = "linux") {
        return "bwrap OS isolation is supported only on Linux".to_owned();
    }
    if configured.is_some() {
        return "the configured OS-level sandbox binary failed the trusted sandbox binary verification"
            .to_owned();
    }
    "no supported sandbox binary is available in a trusted system binary directory".to_owned()
}

/// OS-level sandbox wrapper resolved for one execution: the binary to wrap
/// the interpreter with and the network posture to enforce inside it.
struct SandboxSpec {
    binary: PathBuf,
    allow_network: bool,
}

/// Resolve the configured or auto-discovered OS-level sandbox binary.
///
/// Only Linux `bwrap` is supported. An explicitly configured binary is
/// honored only when it passes the full pinned-binary trust verification
/// ([`is_trusted_pinned_sandbox_binary`]); it never falls back to automatic
/// discovery when it does not. Automatic discovery searches only the ambient
/// `PATH` entries that name trusted standard system binary directories and
/// pass full ancestor-chain verification ([`resolve_trusted_system_binary`]);
/// callers pass the ambient system `PATH`.
#[cfg(target_os = "linux")]
fn resolve_supported_sandbox_binary(
    configured: Option<&Path>,
    path_value: Option<&OsStr>,
) -> Option<PathBuf> {
    match configured {
        Some(path) => is_trusted_pinned_sandbox_binary(path).then(|| path.to_path_buf()),
        None => resolve_trusted_system_binary(SANDBOX_BINARY_NAME, path_value),
    }
}

/// Whether an explicitly configured sandbox binary is trusted for use.
///
/// The wrapper enforces the kernel's namespace isolation, so a pinned path
/// must resolve to exactly what was configured, and nothing along the way may
/// let another principal redirect or replace it:
///
/// - `path` is absolute, contains no `..` component, and resolves through
///   `symlink_metadata` - the final component must be a real, executable
///   regular file, never a symlink, directory, or missing entry;
/// - the file and its immediate parent are not group- or world-writable and
///   are owned by root or the process's effective UID. A root-owned binary is
///   rejected below a non-root-owned parent;
/// - the immediate parent directory is real and non-symlinked, while shared
///   system spool directories above it (which do not gate replacement of the
///   file itself) stay eligible pin targets;
/// - every ancestor up to `/` is a real directory through
///   `symlink_metadata` - never a symlink - owned by root or the effective
///   UID. Ancestors must not be group- or world-writable, except root-owned
///   sticky shared directories such as `/tmp` above the parent, so the pinned
///   spelling cannot be redirected into a different subtree.
#[cfg(target_os = "linux")]
fn is_trusted_pinned_sandbox_binary(path: &Path) -> bool {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    use std::path::Component;

    if !path.is_absolute()
        || path
            .components()
            .any(|component| matches!(component, Component::ParentDir))
    {
        return false;
    }
    let Ok(binary_metadata) = std::fs::symlink_metadata(path) else {
        return false;
    };
    if binary_metadata.file_type().is_symlink()
        || !binary_metadata.is_file()
        || !is_executable(&binary_metadata)
        || binary_metadata.permissions().mode() & 0o022 != 0
    {
        return false;
    }
    let Some(parent) = path.parent() else {
        return false;
    };
    let Ok(parent_metadata) = std::fs::symlink_metadata(parent) else {
        return false;
    };
    if parent_metadata.file_type().is_symlink()
        || !parent_metadata.is_dir()
        || parent_metadata.permissions().mode() & 0o022 != 0
    {
        return false;
    }
    let euid = rustix::process::geteuid().as_raw();
    let binary_uid = binary_metadata.uid();
    let parent_uid = parent_metadata.uid();
    if !pinned_sandbox_owners_are_trusted(binary_uid, parent_uid, euid) {
        return false;
    }
    path.ancestors().skip(1).all(|ancestor| {
        std::fs::symlink_metadata(ancestor).is_ok_and(|metadata| {
            if !metadata.is_dir() || metadata.file_type().is_symlink() {
                return false;
            }
            let owner_uid = metadata.uid();
            if owner_uid != TRUSTED_SYSTEM_OWNER_UID && owner_uid != euid {
                return false;
            }
            let mode = metadata.permissions().mode();
            mode & 0o022 == 0
                || (ancestor != parent
                    && owner_uid == TRUSTED_SYSTEM_OWNER_UID
                    && mode & 0o1000 != 0)
        })
    })
}

#[cfg(target_os = "linux")]
fn pinned_sandbox_owners_are_trusted(binary_uid: u32, parent_uid: u32, euid: u32) -> bool {
    if parent_uid != TRUSTED_SYSTEM_OWNER_UID && parent_uid != euid {
        return false;
    }
    if binary_uid != TRUSTED_SYSTEM_OWNER_UID && binary_uid != euid {
        return false;
    }
    if binary_uid == TRUSTED_SYSTEM_OWNER_UID && parent_uid != TRUSTED_SYSTEM_OWNER_UID {
        return false;
    }
    true
}

/// Non-Linux platforms have no supported OS-level sandbox binary, so strict
/// callers fail closed.
#[cfg(not(target_os = "linux"))]
fn resolve_supported_sandbox_binary(
    _configured: Option<&Path>,
    _path_value: Option<&OsStr>,
) -> Option<PathBuf> {
    None
}

/// Explain OS-isolation resolution without spawning a probe command.
#[cfg(target_os = "linux")]
pub(crate) fn os_isolation_status_on(
    configured: Option<&Path>,
    path_value: Option<&OsStr>,
) -> crate::OsIsolationStatus {
    let binary = resolve_supported_sandbox_binary(configured, path_value);
    let reason = match (&binary, configured, path_value) {
        (Some(_), Some(_), _) => {
            "configured bwrap binary passed the trusted sandbox binary verification"
        }
        (Some(_), None, _) => {
            "bwrap resolved as a root-owned executable in a trusted system binary directory on PATH"
        }
        (None, Some(_), _) => {
            "configured bwrap binary failed the trusted sandbox binary verification"
        }
        (None, None, None) => "PATH is unset, so bwrap cannot be resolved",
        (None, None, Some(_)) => {
            "bwrap was not found as a verified executable in a trusted system binary directory on PATH"
        }
    };
    crate::OsIsolationStatus {
        available: binary.is_some(),
        binary,
        reason: reason.to_owned(),
    }
}

/// Explain why OS-level isolation is unavailable on non-Linux platforms.
#[cfg(not(target_os = "linux"))]
pub(crate) fn os_isolation_status_on(
    _configured: Option<&Path>,
    _path_value: Option<&OsStr>,
) -> crate::OsIsolationStatus {
    crate::OsIsolationStatus {
        available: false,
        binary: None,
        reason: "bwrap OS isolation is supported only on Linux".to_owned(),
    }
}

/// Owns cancellation cleanup for a running child, its stream tasks, and its
/// scratch session. A dropped live execution is always reaped before scratch
/// removal; shutdown retains the deferred session until that ordering finishes.
struct ChildCleanupGuard {
    child: Option<tokio::process::Child>,
    pgid: Option<u32>,
    reaped: bool,
    scratch: Option<ScratchGuard>,
    stdout_abort: Option<AbortHandle>,
    stderr_abort: Option<AbortHandle>,
    stdin_abort: Option<AbortHandle>,
}

impl ChildCleanupGuard {
    fn new(pgid: Option<u32>) -> Self {
        Self {
            child: None,
            pgid,
            reaped: false,
            scratch: None,
            stdout_abort: None,
            stderr_abort: None,
            stdin_abort: None,
        }
    }

    fn child_mut(&mut self) -> HermesResult<&mut tokio::process::Child> {
        self.child
            .as_mut()
            .ok_or_else(|| HermesError::Tool("code execution child is unavailable".to_owned()))
    }

    fn track_tasks(
        &mut self,
        stdout: &JoinHandle<std::io::Result<()>>,
        stderr: &JoinHandle<std::io::Result<()>>,
        stdin: Option<&JoinHandle<std::io::Result<()>>>,
    ) {
        self.stdout_abort = Some(stdout.abort_handle());
        self.stderr_abort = Some(stderr.abort_handle());
        self.stdin_abort = stdin.map(JoinHandle::abort_handle);
    }

    fn kill_group(&mut self) {
        kill_optional_process_group(self.pgid.take());
    }

    fn child_reaped(&mut self) {
        self.pgid = None;
        self.reaped = true;
    }

    fn abort_tracked_tasks(&self) {
        if let Some(handle) = &self.stdout_abort {
            handle.abort();
        }
        if let Some(handle) = &self.stderr_abort {
            handle.abort();
        }
        if let Some(handle) = &self.stdin_abort {
            handle.abort();
        }
    }
}

impl Drop for ChildCleanupGuard {
    fn drop(&mut self) {
        let child_running = self
            .child
            .as_ref()
            .is_some_and(|child| child.id().is_some());
        if !child_running {
            self.pgid = None;
        } else if let Some(scratch) = self.scratch.as_ref() {
            scratch.defer_until_child_reaped();
        }
        self.kill_group();
        if child_running
            && let Some(child) = self.child.as_mut()
            && let Err(error) = child.start_kill()
        {
            tracing::debug!(error = %error, "failed to kill cancelled code execution child");
        }
        self.abort_tracked_tasks();

        match (self.child.take(), self.scratch.take()) {
            (Some(child), Some(scratch)) if child_running => {
                defer_cleanup_until_reaped(child, scratch);
            }
            (_, Some(scratch)) => drop(scratch),
            _ => {}
        }
    }
}

async fn cleanup_cancelled_execution(mut child: tokio::process::Child, scratch: ScratchGuard) {
    loop {
        match child.wait().await {
            Ok(_) => break,
            Err(error) if wait_error_child_is_reaped(&mut child, &error) => break,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => {
                tracing::debug!(error = %error, "retrying cancelled child reap");
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }
    }
    scratch.cleanup().await;
}

fn cleanup_cancelled_execution_blocking(mut child: tokio::process::Child, scratch: ScratchGuard) {
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => std::thread::sleep(Duration::from_millis(10)),
            Err(error) if child.id().is_none() || wait_error_confirms_reaped(&error) => break,
            Err(error) => {
                tracing::debug!(error = %error, "retrying cancelled child reap without a runtime");
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
    scratch.cleanup_blocking();
}

fn defer_cleanup_until_reaped(child: tokio::process::Child, scratch: ScratchGuard) {
    match tokio::runtime::Handle::try_current() {
        Ok(handle) => {
            let _cleanup_task = handle.spawn(cleanup_cancelled_execution(child, scratch));
        }
        Err(_) => cleanup_cancelled_execution_blocking(child, scratch),
    }
}

/// Ensure `path` exists as a non-symlink directory with owner-only `0700`
/// permissions on Unix. Only a trusted OS prefix may be canonicalized; every
/// component below that anchor is opened relative to its pinned parent without
/// following symlinks. Missing entries are created with `mkdirat`, and the
/// final directory is tightened through its own descriptor without
/// re-resolving `path`.
fn ensure_private_kernel_dir(path: &Path) -> HermesResult<()> {
    #[cfg(unix)]
    {
        ensure_private_kernel_dir_unix(path)
    }
    #[cfg(not(unix))]
    {
        ensure_private_dir(path)
    }
}

#[cfg(unix)]
fn ensure_private_kernel_dir_unix(path: &Path) -> HermesResult<()> {
    use std::path::Component;

    use rustix::io::Errno;

    if path.as_os_str().is_empty() {
        return Err(HermesError::Validation(
            "kernel directory path must not be empty".to_owned(),
        ));
    }
    let (anchor, tail) = split_trusted_os_prefix(path);
    let mut names = Vec::new();
    for component in tail.components() {
        match component {
            Component::RootDir | Component::CurDir => {}
            Component::Normal(name) => names.push(name),
            Component::ParentDir => {
                return Err(HermesError::Security(format!(
                    "refusing parent-directory traversal in kernel directory: {}",
                    path.display()
                )));
            }
            Component::Prefix(_) => {
                return Err(HermesError::Validation(format!(
                    "kernel directory path has an unsupported prefix: {}",
                    path.display()
                )));
            }
        }
    }
    if names.is_empty() {
        return Err(HermesError::Validation(
            "kernel directory path must name a directory below its anchor".to_owned(),
        ));
    }

    #[cfg(target_os = "linux")]
    let anchor_flags = OFlags::PATH | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
    #[cfg(all(unix, not(target_os = "linux")))]
    let anchor_flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
    let mut directory = openat(CWD, anchor.as_path(), anchor_flags, Mode::empty())
        .map_err(|error| kernel_dir_security_error(path, error))?;
    let mut components = names.into_iter().peekable();
    while let Some(name) = components.next() {
        let is_leaf = components.peek().is_none();
        directory = match open_private_kernel_component(directory.as_fd(), name, is_leaf) {
            Ok(directory) => directory,
            Err(Errno::NOENT) => {
                match mkdirat(directory.as_fd(), name, Mode::from_raw_mode(0o700)) {
                    Ok(()) | Err(Errno::EXIST) => {}
                    Err(error) => return Err(kernel_dir_security_error(path, error)),
                }
                open_private_kernel_component(directory.as_fd(), name, is_leaf)
                    .map_err(|error| kernel_dir_security_error(path, error))?
            }
            Err(error) => return Err(kernel_dir_security_error(path, error)),
        };
    }
    fchmod(&directory, Mode::from_raw_mode(0o700)).map_err(std::io::Error::from)?;
    let metadata = fstat(&directory).map_err(std::io::Error::from)?;
    if metadata.st_mode & 0o077 != 0 {
        return Err(HermesError::Security(format!(
            "kernel directory '{}' retains group or other permissions",
            path.display()
        )));
    }
    Ok(())
}

#[cfg(unix)]
fn open_private_kernel_component(
    parent: BorrowedFd<'_>,
    name: &OsStr,
    is_leaf: bool,
) -> Result<OwnedFd, rustix::io::Errno> {
    #[cfg(target_os = "linux")]
    let flags = if is_leaf {
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC
    } else {
        OFlags::PATH | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC
    };
    #[cfg(all(unix, not(target_os = "linux")))]
    let flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
    match openat(parent, name, flags, Mode::empty()) {
        Err(rustix::io::Errno::ACCESS) if is_leaf => {
            open_dir_and_restore_owner_perms(parent, name).ok_or(rustix::io::Errno::ACCESS)
        }
        result => result,
    }
}

#[cfg(unix)]
fn kernel_dir_security_error(path: &Path, error: rustix::io::Errno) -> HermesError {
    HermesError::Security(format!(
        "refusing unsafe kernel directory '{}': {error}",
        path.display()
    ))
}

/// Create a brand-new snippet file with owner-only `0600` permissions on Unix,
/// failing closed if the entry already exists.
fn write_private_snippet(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;

    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(path)?;
    file.write_all(bytes)
}

/// Raw bytes retained from one output stream plus an overflow flag.
#[derive(Default)]
struct CapturedStream {
    retained: Vec<u8>,
    overflow: bool,
}

/// Read `reader` into `sink`, retaining at most `cap` bytes and draining the
/// rest so the child can never block on a full pipe.
async fn read_capped<R>(
    mut reader: R,
    cap: usize,
    sink: Arc<Mutex<CapturedStream>>,
) -> std::io::Result<()>
where
    R: AsyncRead + Unpin + Send + 'static,
{
    let mut buffer = [0_u8; 8192];
    loop {
        match reader.read(&mut buffer).await {
            Ok(0) => return Ok(()),
            Ok(read) => {
                let mut capture = sink
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let remaining = cap.saturating_sub(capture.retained.len());
                if read > remaining {
                    // Bytes past `cap` are discarded; `finish_stream` marks
                    // the stream truncated and trims a trailing guard band
                    // after redaction so a secret split across `cap` cannot
                    // leak unredacted.
                    capture.retained.extend_from_slice(&buffer[..remaining]);
                    capture.overflow = true;
                } else {
                    capture.retained.extend_from_slice(&buffer[..read]);
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
}

/// Deliver `bytes` to the interpreter's stdin and close the pipe for EOF.
async fn write_stdin(mut pipe: ChildStdin, bytes: Vec<u8>) -> std::io::Result<()> {
    if bytes.is_empty() {
        return Ok(());
    }
    pipe.write_all(&bytes).await?;
    pipe.shutdown().await?;
    Ok(())
}

/// Drain reader and writer tasks for a bounded grace period, aborting any
/// stragglers so a snippet leaving a live grandchild cannot stall the kernel.
async fn drain_readers(
    stdout_task: tokio::task::JoinHandle<std::io::Result<()>>,
    stderr_task: tokio::task::JoinHandle<std::io::Result<()>>,
    stdin_task: Option<tokio::task::JoinHandle<std::io::Result<()>>>,
) {
    let mut stdout_task = stdout_task;
    let mut stderr_task = stderr_task;
    let mut stdin_task = stdin_task;
    let mut stdin_drained = false;
    let mut stdout_drained = false;
    let mut stderr_drained = false;
    let drained = tokio::time::timeout(READER_DRAIN_GRACE, async {
        let drain_stdin = async {
            if let Some(task) = stdin_task.as_mut() {
                let _ = task.await;
            }
            stdin_drained = true;
        };
        let drain_stdout = async {
            let _ = (&mut stdout_task).await;
            stdout_drained = true;
        };
        let drain_stderr = async {
            let _ = (&mut stderr_task).await;
            stderr_drained = true;
        };
        let _ = tokio::join!(drain_stdin, drain_stdout, drain_stderr);
    })
    .await
    .is_ok();
    if !drained {
        if let Some(task) = stdin_task.as_ref() {
            task.abort();
        }
        stdout_task.abort();
        stderr_task.abort();
        let drain_stdin = async {
            if !stdin_drained && let Some(task) = stdin_task {
                let _ = task.await;
            }
        };
        let drain_stdout = async {
            if !stdout_drained {
                let _ = stdout_task.await;
            }
        };
        let drain_stderr = async {
            if !stderr_drained {
                let _ = stderr_task.await;
            }
        };
        let _ = tokio::join!(drain_stdin, drain_stdout, drain_stderr);
    }
}

/// Apply secret redaction before bounded head-and-tail capture so truncation
/// cannot split a secret across `TRUNCATION_MARKER` and leak its halves.
///
/// When `capture.overflow` is set, a secret may already have been split at
/// [`RAW_CAPTURE_CEILING`] before redaction saw it; after redacting all
/// complete secrets in the retained buffer, [`trim_overflow_tail`] drops a
/// trailing guard band (and any unclosed PEM block) so partial boundary
/// fragments are never surfaced.
fn finish_stream(
    sink: &Mutex<CapturedStream>,
    max_output_bytes: usize,
    secrets: Option<&SecretScope>,
) -> (String, bool) {
    let (effective, overflowed) = redacted_stream(sink, secrets);
    let (captured, truncated) = capture_bounded(effective.as_bytes(), max_output_bytes);
    (captured, truncated || overflowed)
}

/// Redacted stream text before the inline capture bound is applied.
///
/// The returned text is the complete retained stream when it did not overflow
/// the raw ceiling, or the guarded retained window when it did. The bool says
/// whether the raw stream overflowed.
fn redacted_stream(sink: &Mutex<CapturedStream>, secrets: Option<&SecretScope>) -> (String, bool) {
    // A panic in a concurrent stream reader poisons this lock but leaves the
    // already-captured bytes intact; recovering the guard keeps that output
    // from being silently discarded.
    let capture = match sink.lock() {
        Ok(capture) => capture,
        Err(poisoned) => poisoned.into_inner(),
    };
    let raw = String::from_utf8_lossy(&capture.retained);
    let plain = strip_codes_as_read(&raw, |text| Redactor::redact_text(text, secrets));
    let redacted = Redactor::redact_text(&plain, secrets);
    if capture.overflow {
        (
            trim_overflow_tail(&redacted, overflow_guard_bytes(secrets)).to_owned(),
            true,
        )
    } else {
        (redacted, false)
    }
}

/// Capture one stream and retain the full redacted text when the inline bound
/// truncates it, so the caller can publish a spill before teardown.
fn finish_stream_with_full(
    sink: &Mutex<CapturedStream>,
    max_output_bytes: usize,
    secrets: Option<&SecretScope>,
) -> (String, bool, Option<String>) {
    let (effective, overflowed) = redacted_stream(sink, secrets);
    let (captured, truncated) = capture_bounded(effective.as_bytes(), max_output_bytes);
    let truncated = truncated || overflowed;
    let full = truncated.then_some(effective);
    (captured, truncated, full)
}

/// Advice appended to a saved-output notice.
///
/// The usual guidance names `read_file` paging. When any physical line is
/// wider than `read_file` returns, offset paging cannot reach the rest of that
/// line, so the advice switches to an `execute_code` slice that reads the
/// saved file directly and can advance its range. The text is inspected
/// without unescaping anything, so literal Windows paths stay literal.
#[must_use]
pub fn saved_output_advice(path: &str, text: Option<&str>) -> String {
    let advice =
        format!("page it with read_file(path=\"{path}\", offset=...) instead of re-running.");
    let overlong = match text {
        Some(text) => has_overlong_line(text),
        None => file_has_overlong_line(Path::new(path)),
    };
    if !overlong {
        return advice;
    }
    let source = if path.starts_with('~') {
        format!(
            "__import__('os').path.expanduser({})",
            python_string_literal(path)
        )
    } else {
        python_string_literal(path)
    };
    format!(
        "it has lines over {} characters, which read_file cuts and offset cannot reach. Instead of re-running, use execute_code: print(open({source}, encoding=\"utf-8-sig\", newline=\"\").read()[0:{}]) and advance the range.",
        grouped_thousands(SAVED_OUTPUT_LINE_WIDTH),
        SAVED_OUTPUT_SLICE_CHARS
    )
}

/// The warning that accompanies a published stdout spill.
fn saved_output_warning(path: &str, text: &str) -> String {
    format!(
        "execute_code stdout was truncated (head/tail shown); the script did run. FULL output saved to {path} - {}",
        saved_output_advice(path, Some(text))
    )
}

/// Whether any LF-separated line (ignoring a trailing CR) is wider than
/// `read_file` returns.
fn has_overlong_line(text: &str) -> bool {
    text.split('\n').any(|line| {
        line.strip_suffix('\r').unwrap_or(line).chars().count() > SAVED_OUTPUT_LINE_WIDTH
    })
}

/// Whether any line of an on-disk spill is wider than `read_file` returns.
fn file_has_overlong_line(path: &Path) -> bool {
    let Ok(file) = File::open(path) else {
        return false;
    };
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    loop {
        line.clear();
        let Ok(read) = reader.read_line(&mut line) else {
            return false;
        };
        if read == 0 {
            return false;
        }
        let body = line.strip_suffix('\n').unwrap_or(line.as_str());
        let body = body.strip_suffix('\r').unwrap_or(body);
        if body.chars().count() > SAVED_OUTPUT_LINE_WIDTH {
            return true;
        }
    }
}

/// Group an integer with commas for the model-facing notice.
fn grouped_thousands(value: usize) -> String {
    let digits = value.to_string();
    let mut grouped = String::with_capacity(digits.len().saturating_add(digits.len() / 3));
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            grouped.push(',');
        }
        grouped.push(digit);
    }
    grouped
}

/// A single-quoted Python string literal for a spill path.
fn python_string_literal(value: &str) -> String {
    let mut literal = String::with_capacity(value.len().saturating_add(2));
    literal.push('\'');
    for character in value.chars() {
        match character {
            '\\' => literal.push_str("\\\\"),
            '\'' => literal.push_str("\\'"),
            '\n' => literal.push_str("\\n"),
            '\r' => literal.push_str("\\r"),
            '\t' => literal.push_str("\\t"),
            other => literal.push(other),
        }
    }
    literal.push('\'');
    literal
}

/// Publish a full redacted stdout beside the kernel scratch tree and return
/// its path. Publishing is best-effort: a failed write just leaves the inline
/// truncated result without a spill notice.
///
/// The spill is bounded in two directions. A single result larger than
/// [`MAX_SPILL_BYTES`] is not published at all, and the spill directory is
/// kept under [`MAX_SPILL_DIRECTORY_BYTES`] and [`MAX_SPILL_FILES`] by
/// removing the oldest spills first; a spill that still does not fit is not
/// published. Every publisher holds the directory's lock from before it
/// reads the retained spills until its own file is complete and the bounds
/// have been confirmed, so executions running at the same time, in this or
/// in any other process sharing the workspace, can never size the directory
/// against the same state. A long-lived kernel therefore cannot grow the
/// directory without bound.
fn publish_stdout_spill(workspace_root: &Path, session_dir: &Path, full: &str) -> Option<String> {
    publish_stdout_spill_with_limits(
        workspace_root,
        session_dir,
        full,
        MAX_SPILL_BYTES,
        MAX_SPILL_DIRECTORY_BYTES,
        MAX_SPILL_FILES,
    )
}

fn publish_stdout_spill_with_limits(
    workspace_root: &Path,
    session_dir: &Path,
    full: &str,
    max_file_bytes: usize,
    max_directory_bytes: usize,
    max_files: usize,
) -> Option<String> {
    let incoming = u64::try_from(full.len()).ok()?;
    if incoming > u64::try_from(max_file_bytes).unwrap_or(u64::MAX) {
        return None;
    }
    let directory = workspace_root.join(SPILL_DIR_NAME);
    ensure_private_kernel_dir(&directory).ok()?;
    let session = session_dir.file_name()?.to_string_lossy();
    let path = directory.join(format!("{session}{SPILL_FILE_SUFFIX}"));
    // The lock is taken before anything in the directory is read and is
    // held until the new spill is complete and confirmed, so every
    // publisher sees a state no other publisher is changing.
    let _publication = acquire_spill_lock(&directory, SPILL_LOCK_WAIT)?;
    let existing = retained_spills(&directory)?;
    for stale in spill_evictions(&existing, incoming, max_directory_bytes, max_files)? {
        std::fs::remove_file(directory.join(stale)).ok()?;
    }
    if let Err(error) = write_private_snippet(&path, full.as_bytes()) {
        // A spill that could not be written in full is withdrawn, so it
        // never counts against the bounds as a partial file. An entry that
        // was already there was not created by this call and is left alone.
        if error.kind() != std::io::ErrorKind::AlreadyExists {
            let _ = std::fs::remove_file(&path);
        }
        return None;
    }
    // The bounds hold for the directory as it now stands. A publisher that
    // ignores the lock may have added a spill meanwhile; this spill is then
    // withdrawn instead of being left in a directory past its bounds.
    if !matches!(
        spill_directory_within_bounds(&directory, max_directory_bytes, max_files),
        Some(true)
    ) {
        let _ = std::fs::remove_file(&path);
        return None;
    }
    Some(path.display().to_string())
}

/// Take the lock that serializes spill publication in `directory`, waiting
/// up to `wait` for another publisher to release it.
///
/// The lock is the operating system's advisory lock on a file inside the
/// private spill directory, so it excludes publishers across threads and
/// processes alike. It is released when the returned file is dropped. A
/// publisher that cannot take the lock in time, or whose lock file cannot
/// be opened, gets nothing and publishes nothing.
fn acquire_spill_lock(directory: &Path, wait: Duration) -> Option<File> {
    let lock = open_spill_lock(&directory.join(SPILL_LOCK_NAME))?;
    let deadline = Instant::now() + wait;
    loop {
        match lock.try_lock() {
            Ok(()) => return Some(lock),
            Err(std::fs::TryLockError::WouldBlock) => {
                if Instant::now() >= deadline {
                    return None;
                }
                std::thread::sleep(SPILL_LOCK_POLL);
            }
            Err(std::fs::TryLockError::Error(_)) => return None,
        }
    }
}

/// Create or open the spill lock file without following a symbolic link.
#[cfg(unix)]
fn open_spill_lock(path: &Path) -> Option<File> {
    let descriptor = openat(
        CWD,
        path,
        OFlags::RDWR | OFlags::CREATE | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::from_raw_mode(0o600),
    )
    .ok()?;
    Some(File::from(descriptor))
}

/// Create or open the spill lock file.
#[cfg(not(unix))]
fn open_spill_lock(path: &Path) -> Option<File> {
    std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .ok()
}

/// Whether the spills in `directory` fit both bounds.
///
/// `None` when the directory cannot be read in full: a directory that
/// cannot be inspected cannot be shown to fit, so its caller publishes
/// nothing.
fn spill_directory_within_bounds(
    directory: &Path,
    max_directory_bytes: usize,
    max_files: usize,
) -> Option<bool> {
    let retained = retained_spills(directory)?;
    let total: u64 = retained.iter().map(|(_, _, size)| *size).sum();
    Some(
        retained.len() <= max_files
            && total <= u64::try_from(max_directory_bytes).unwrap_or(u64::MAX),
    )
}

/// Existing spill files with their modification time and size.
type RetainedSpill = (std::time::SystemTime, OsString, u64);

/// Spill files currently in `directory`, in directory order.
///
/// `None` when the directory or any entry in it cannot be inspected: a
/// directory that cannot be read in full cannot be sized, so the caller
/// publishes nothing rather than evicting against an incomplete listing.
/// Entries that are not regular files are not spills and are not counted.
fn retained_spills(directory: &Path) -> Option<Vec<RetainedSpill>> {
    let mut retained = Vec::new();
    for entry in std::fs::read_dir(directory).ok()? {
        let entry = entry.ok()?;
        let name = entry.file_name();
        if !name.to_string_lossy().ends_with(SPILL_FILE_SUFFIX) {
            continue;
        }
        let metadata = std::fs::symlink_metadata(entry.path()).ok()?;
        if !metadata.is_file() {
            continue;
        }
        retained.push((
            metadata
                .modified()
                .unwrap_or(std::time::SystemTime::UNIX_EPOCH),
            name,
            metadata.len(),
        ));
    }
    Some(retained)
}

/// Spill files to remove, oldest first, before a spill of `incoming_bytes`
/// fits; `None` when it cannot fit even then.
fn spill_evictions(
    existing: &[RetainedSpill],
    incoming_bytes: u64,
    max_directory_bytes: usize,
    max_files: usize,
) -> Option<Vec<OsString>> {
    let max_bytes = u64::try_from(max_directory_bytes).unwrap_or(u64::MAX);
    if max_files == 0 || incoming_bytes > max_bytes {
        return None;
    }
    let mut ordered = existing.to_vec();
    ordered.sort_by(|left, right| (&left.0, &left.1).cmp(&(&right.0, &right.1)));
    let mut total: u64 = existing.iter().map(|(_, _, size)| *size).sum();
    let mut count = existing.len();
    let mut evictions = Vec::new();
    for (_, name, size) in ordered {
        if total.saturating_add(incoming_bytes) <= max_bytes && count < max_files {
            break;
        }
        total = total.saturating_sub(size);
        count -= 1;
        evictions.push(name);
    }
    (total.saturating_add(incoming_bytes) <= max_bytes && count < max_files).then_some(evictions)
}

/// Compute the trailing byte window dropped after redacting an overflowed
/// stream. Doubling the longest redactable variant covers worst-case expansion
/// when short assignment matches inside a split value are replaced with
/// `[REDACTED]`.
///
/// [`SecretScope::max_secret_len`] reports the longest raw, percent-encoded,
/// and base64-encoded variant this scope can redact, including file-backed
/// values and permitted process-environment fallbacks. Measuring the raw
/// values directly would undercount an encoded form that the redactor would
/// otherwise match in full, leaving a longer unredacted tail at the ceiling.
fn overflow_guard_bytes(secrets: Option<&SecretScope>) -> usize {
    let max_secret_len = secrets.map_or(0, SecretScope::max_secret_len);
    RAW_OVERFLOW_GUARD_BYTES.max(max_secret_len.saturating_mul(2))
}

/// Marker prefix opening a PEM block, before its label.
const PEM_BEGIN: &[u8] = b"-----BEGIN";
/// Marker prefix closing a PEM block, before its label.
const PEM_END: &[u8] = b"-----END";
/// Five-dash delimiter terminating every PEM marker form.
const PEM_DASHES: &[u8] = b"-----";

/// Result of scanning a redacted stream tail for unclosed PEM blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PemScan {
    /// Every `-----BEGIN` marker in the slice is closed at or before the
    /// returned byte offset.
    ClearAbove(usize),
    /// The earliest `-----BEGIN` marker at the returned byte offset has no
    /// matching `-----END <label>-----` close. A closed block that appears
    /// later (for example a certificate) never clears an earlier unclosed
    /// block, and a second unclosed block never shadows the earliest one, so
    /// no bytes of an unclosed block body may be surfaced. A marker still
    /// incomplete at the end of the slice - including a bare trailing prefix
    /// of `-----BEGIN` - is reported as unclosed because its label and its
    /// truncated body may still name a private key whose remainder was
    /// discarded past [`RAW_CAPTURE_CEILING`].
    Unclosed(usize),
}

/// Find the first occurrence of `needle` in `haystack`.
fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

/// Base64url prefix shared by the header segment of every JSON Web Token.
const JWT_HEADER_PREFIX: &[u8] = b"eyJ";

/// Placeholder the redactor substitutes for a complete secret.
const JWT_REDACTED_PLACEHOLDER: &[u8] = b"[REDACTED]";

/// Minimum length of a truncated `eyJ...` header prefix that carries no `.`
/// separator yet but is long enough to be a real token header rather than an
/// ordinary word that merely starts with `eyJ`.
const MIN_TRUNCATED_JWT_HEADER_BYTES: usize = 16;

/// Whether `byte` belongs to the base64url alphabet used by JWT segments.
fn is_jwt_segment_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_')
}

/// Whether `byte` can appear in a JWT segment or in its `.` separator.
fn is_jwt_run_byte(byte: u8) -> bool {
    is_jwt_segment_byte(byte) || byte == b'.'
}

/// Whether `start` sits on a token boundary, so a preceding alphanumeric,
/// `_`, or `-` keeps an embedded `eyJ` (like `noteyJordinary`) from being
/// mistaken for a token header.
fn is_jwt_token_boundary(bytes: &[u8], start: usize) -> bool {
    match start.checked_sub(1).and_then(|index| bytes.get(index)) {
        Some(&byte) => !is_jwt_segment_byte(byte),
        None => true,
    }
}

/// Whether the bytes after the `eyJ` header prefix form a credible truncated
/// token that reaches the overflow cut.
///
/// A token whose `.` separator already arrived accepts any trailing run of
/// base64url bytes, `.` separators, and already-redacted `[REDACTED]`
/// placeholders. A token cut before its first separator is accepted only when
/// its base64url-only header prefix is long enough to be unambiguous.
fn jwt_continuation_reaches_cut(continuation: &[u8]) -> bool {
    let mut index = 0_usize;
    let mut saw_separator = false;
    let mut saw_placeholder = false;
    let mut segment_bytes = 0_usize;
    while let Some(&byte) = continuation.get(index) {
        if continuation
            .get(index..)
            .is_some_and(|tail| tail.starts_with(JWT_REDACTED_PLACEHOLDER))
        {
            saw_placeholder = true;
            index += JWT_REDACTED_PLACEHOLDER.len();
            continue;
        }
        if byte == b'.' {
            saw_separator = true;
        } else if is_jwt_segment_byte(byte) {
            segment_bytes += 1;
        } else {
            return false;
        }
        index += 1;
    }
    if saw_separator {
        segment_bytes > 0
    } else {
        !saw_placeholder
            && JWT_HEADER_PREFIX.len().saturating_add(segment_bytes)
                >= MIN_TRUNCATED_JWT_HEADER_BYTES
    }
}

/// Earliest byte offset of an incomplete JSON Web Token that runs into the
/// end of `bytes`.
///
/// The redaction patterns replace only complete three-segment tokens. When the
/// raw capture ceiling cuts a token before its second dot or before the
/// signature segment ends, the retained header and payload prefix matches no
/// complete pattern and the fixed guard band may be shorter than the token, so
/// that prefix would otherwise be surfaced verbatim. Only the trailing
/// base64url-and-dot run is inspected, stepping back across any already-redacted
/// `[REDACTED]` interstitial, and a candidate `eyJ` must sit on a token
/// boundary. A token followed by any other byte does not reach the cut and
/// stays untouched, as does every already-redacted `[REDACTED]` placeholder.
fn incomplete_trailing_jwt_start(bytes: &[u8]) -> Option<usize> {
    let mut run_start = bytes.len();
    while run_start > 0 {
        if bytes
            .get(..run_start)
            .is_some_and(|head| head.ends_with(JWT_REDACTED_PLACEHOLDER))
        {
            run_start = run_start.saturating_sub(JWT_REDACTED_PLACEHOLDER.len());
            continue;
        }
        match bytes.get(run_start - 1) {
            Some(&byte) if is_jwt_run_byte(byte) => run_start -= 1,
            _ => break,
        }
    }
    let run = bytes.get(run_start..)?;
    let mut search = 0_usize;
    while let Some(relative) = find_bytes(run.get(search..)?, JWT_HEADER_PREFIX) {
        let offset = search.checked_add(relative)?;
        let start = run_start.checked_add(offset)?;
        if is_jwt_token_boundary(bytes, start) {
            let continuation = run.get(offset.saturating_add(JWT_HEADER_PREFIX.len())..)?;
            if jwt_continuation_reaches_cut(continuation) {
                return Some(start);
            }
        }
        search = offset.checked_add(1)?;
    }
    None
}

/// Return the label of a `-----BEGIN`/`-----END` marker whose prefix ends at
/// `label_start`, with the byte offset just past the marker's closing dashes,
/// or `None` when the marker is still incomplete.
fn pem_marker_label(bytes: &[u8], label_start: usize) -> Option<(&[u8], usize)> {
    let tail = bytes.get(label_start..)?;
    let offset = find_bytes(tail, PEM_DASHES)?;
    Some((&tail[..offset], label_start + offset + PEM_DASHES.len()))
}

/// Whether `tail` is a proper prefix of `-----BEGIN` long enough to be the
/// start of a marker split across the raw capture ceiling.
fn is_partial_pem_begin_prefix(tail: &[u8]) -> bool {
    (PEM_DASHES.len()..PEM_BEGIN.len()).contains(&tail.len()) && PEM_BEGIN.starts_with(tail)
}

/// Track every `-----BEGIN <label>-----` marker from left to right.
///
/// An `-----END <label>-----` marker closes the currently open block only when
/// its label matches exactly, so a closed certificate block can never clear an
/// earlier unclosed private-key block (RSA / EC / DSA / OPENSSH / ENCRYPTED /
/// PGP, or any other label carrying `PRIVATE KEY`, matching the shapes
/// [`hermes_security::Redactor`] replaces), and a mismatched `-----END` leaves
/// the block open. When a new `-----BEGIN` arrives while a block is still
/// open, the earliest block is pinned in preference to any later marker. A
/// `-----BEGIN` marker that is still incomplete at the end of the slice -
/// including a bare trailing prefix of `-----BEGIN` - is reported as unclosed
/// because its label may still arrive.
fn pem_status(bytes: &[u8]) -> PemScan {
    let mut open: Option<(usize, &[u8])> = None;
    // Earliest block pinned because a newer `-----BEGIN` opened while it was
    // still unclosed.
    let mut pinned: Option<(usize, &[u8])> = None;
    let mut clear_above = 0_usize;
    let mut cursor = 0_usize;
    while cursor < bytes.len() {
        let Some(offset) = find_bytes(&bytes[cursor..], PEM_DASHES) else {
            break;
        };
        let marker = cursor + offset;
        if bytes[marker..].starts_with(PEM_BEGIN) {
            if let Some((label, marker_end)) = pem_marker_label(bytes, marker + PEM_BEGIN.len()) {
                if open.is_some() && pinned.is_none() {
                    pinned = open;
                }
                open = Some((marker, label));
                cursor = marker_end;
            } else {
                let begin = pinned.or(open).map_or(marker, |(begin, _)| begin);
                return PemScan::Unclosed(begin);
            }
        } else if bytes[marker..].starts_with(PEM_END) {
            if let Some((label, marker_end)) = pem_marker_label(bytes, marker + PEM_END.len()) {
                if open.is_some_and(|(_, open_label)| open_label == label) {
                    open = None;
                    clear_above = clear_above.max(marker_end);
                }
                cursor = marker_end;
            } else {
                // An incomplete `-----END` marker cannot close anything, so
                // any open block stays open; stop scanning.
                break;
            }
        } else if is_partial_pem_begin_prefix(&bytes[marker..]) {
            let begin = pinned.or(open).map_or(marker, |(begin, _)| begin);
            return PemScan::Unclosed(begin);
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
    if let Some((begin, _)) = pinned.or(open) {
        return PemScan::Unclosed(begin);
    }
    PemScan::ClearAbove(clear_above)
}

/// Trim `guard_bytes` from the end of `redacted` on a UTF-8 boundary, plus any
/// trailing unclosed PEM block or incomplete JSON Web Token whose remaining
/// bytes were discarded past [`RAW_CAPTURE_CEILING`].
///
/// The PEM scan follows the earliest unclosed `-----BEGIN` marker from left to
/// right, so a decoy or trailing marker after a truncated private-key block
/// can never coax the trim into keeping that block's body: the cut always
/// lands at the earliest block whose `-----END <label>-----` footer never
/// arrived. The JWT scan independently cuts at the earliest boundary-aligned
/// `eyJ` whose truncated continuation reaches the same cut, so a token
/// truncated before its second dot or signature cannot leave header and
/// payload bytes visible. The earliest of both cuts wins.
fn trim_overflow_tail(redacted: &str, guard_bytes: usize) -> &str {
    let end = redacted.floor_char_boundary(redacted.len().saturating_sub(guard_bytes));
    let prefix = &redacted[..end];
    let bytes = prefix.as_bytes();
    let pem_cut = match pem_status(bytes) {
        PemScan::ClearAbove(_) => prefix.len(),
        PemScan::Unclosed(begin) => begin,
    };
    let jwt_cut = incomplete_trailing_jwt_start(bytes).unwrap_or(prefix.len());
    prefix.get(..pem_cut.min(jwt_cut)).unwrap_or_default()
}

/// Host environment a sandboxed interpreter keeps from the rebuilt child
/// environment.
///
/// The search path, locale, time zone, and terminal type are what a program
/// needs to run normally. The host user's identity and directories are not:
/// inside the OS-level sandbox the session mount stands in for the home
/// directory and the tmpfs for the host's temporary directory, so `HOME`,
/// `USER`, `LOGNAME`, `SHELL`, and `TMPDIR` from the host are dropped.
const SANDBOX_INHERITED_ENV_KEYS: &[&str] = &[
    "PATH",
    "LANG",
    "LANGUAGE",
    "LC_ALL",
    "LC_CTYPE",
    "LC_MESSAGES",
    "LC_NUMERIC",
    "LC_TIME",
    "LC_COLLATE",
    "LC_MONETARY",
    "TZ",
    "TERM",
];

/// Session mount the OS-level sandbox exposes, used as the sandbox home.
const SANDBOX_WORK_MOUNT: &str = "/work";

/// Narrow the rebuilt child environment for an execution inside the
/// OS-level sandbox.
///
/// An entry survives when the request itself named it or when it is one of
/// [`SANDBOX_INHERITED_ENV_KEYS`]; everything else the host supplied is
/// dropped. The request's own values then settle every key it named, adding
/// the entries the rebuilt environment never carried. The session mount then
/// serves as the home directory, so programs that require one keep working
/// without learning the host user's.
fn sandbox_child_env(
    mut entries: Vec<(String, String)>,
    request_env: &BTreeMap<String, String>,
) -> Vec<(String, String)> {
    entries.retain(|(key, _)| {
        SANDBOX_INHERITED_ENV_KEYS.contains(&key.as_str()) || request_env.contains_key(key)
    });
    for (key, value) in request_env {
        match entries.iter_mut().find(|(name, _)| name == key) {
            Some(slot) => slot.1.clone_from(value),
            None => entries.push((key.clone(), value.clone())),
        }
    }
    if !entries.iter().any(|(key, _)| key == "HOME") {
        entries.push(("HOME".to_owned(), SANDBOX_WORK_MOUNT.to_owned()));
    }
    entries
}

/// Filter caller-supplied environment entries before they reach
/// [`build_clean_env`], which additionally drops loader and shell-hook keys.
///
/// `PATH` overrides are stripped here because the clean-env allowlist honors
/// explicit `PATH` values, and a caller-controlled `PATH` could redirect
/// interpreter resolution.
fn kernel_env(extra: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    let mut filtered = BTreeMap::new();
    for (key, value) in extra {
        if key.is_empty()
            || key.contains('=')
            || key.contains('\0')
            || value.contains('\0')
            || is_forbidden_env_key(key)
        {
            tracing::debug!(
                key,
                "dropping forbidden environment variable from code execution request"
            );
            continue;
        }
        filtered.insert(key.clone(), value.clone());
    }
    filtered
}

/// Whether an environment key can alter process loading, command execution,
/// or interpreter resolution, and must never reach a snippet.
///
/// Beyond the loader prefixes (`LD_*`, `DYLD_*`, `GLIBC_*`) and the crypto
/// configuration prefixes (`OPENSSL_*`, `SSL_CERT_*`), every interpreter and
/// shell family prefix is blocked case-insensitively: `PYTHON*`, `NODE_*`,
/// `RUST*`, `CARGO_*`, `LUA_*`, `BASH*`, and `SHELL*` cover startup files, module search
/// paths, wrapper redirections, and shell option injection for every
/// language the kernel executes, and the whole `GIT_*` prefix covers every
/// Git hook, transport, and configuration channel (`GIT_SSH`,
/// `GIT_SSH_COMMAND`, `GIT_PROXY_COMMAND`, `GIT_ASKPASS`,
/// `GIT_CONFIG_PARAMETERS`, `GIT_CONFIG_COUNT`, `GIT_EXEC_PATH`,
/// `GIT_TEMPLATE_DIR`, `GIT_EXTERNAL_DIFF`, and siblings yet to be named).
/// The exact names cover shell startup hooks (`ENV`, `ZDOTDIR`),
/// command hijacking (`IFS`, `PROMPT_COMMAND`, `CDPATH`), SSH credential
/// prompts (`SSH_ASKPASS`, `SSH_ASKPASS_REQUIRE`), interpreter option
/// injection (`PERL5OPT`, `RUBYOPT`, `JAVA_TOOL_OPTIONS`,
/// `JDK_JAVA_OPTIONS`, `_JAVA_OPTIONS`), loader path redirection
/// (`GCONV_PATH`), locale and resolver redirection (`LOCPATH`, `NLSPATH`,
/// `HOSTALIASES`), and TLS key exfiltration (`SSLKEYLOGFILE`).
fn is_forbidden_env_key(key: &str) -> bool {
    let normalized = key.to_ascii_uppercase();
    normalized.starts_with("LD_")
        || normalized.starts_with("DYLD_")
        || normalized.starts_with("GLIBC_")
        || normalized.starts_with("OPENSSL_")
        || normalized.starts_with("LUA_")
        || normalized.starts_with("SSL_CERT_")
        || normalized.starts_with("PYTHON")
        || normalized.starts_with("NODE_")
        || normalized.starts_with("RUST")
        || normalized.starts_with("CARGO_")
        || normalized.starts_with("BASH")
        || normalized.starts_with("SHELL")
        || normalized.starts_with("GIT_")
        || normalized.starts_with("ASAN_")
        || normalized.starts_with("TSAN_")
        || normalized.starts_with("MSAN_")
        || normalized.starts_with("UBSAN_")
        || matches!(
            normalized.as_str(),
            "PATH"
                | "ENV"
                | "IFS"
                | "PROMPT_COMMAND"
                | "CDPATH"
                | "SSH_ASKPASS"
                | "SSH_ASKPASS_REQUIRE"
                | "ZDOTDIR"
                | "JAVA_TOOL_OPTIONS"
                | "JDK_JAVA_OPTIONS"
                | "_JAVA_OPTIONS"
                | "PERL5OPT"
                | "PERL5LIB"
                | "PERLLIB"
                | "RUBYOPT"
                | "RUBYLIB"
                | "PHPRC"
                | "PHP_INI_SCAN_DIR"
                | "LUA_PATH"
                | "LUA_CPATH"
                | "LUA_INIT"
                | "PS4"
                | "FPATH"
                | "SHINIT"
                | "MALLOC_CONF"
                | "SSL_CERT_FILE"
                | "SSL_CERT_DIR"
                | "CURL_CA_BUNDLE"
                | "REQUESTS_CA_BUNDLE"
                | "TZDIR"
                | "TERMINFO_DIRS"
                | "RES_OPTIONS"
                | "HTTP_PROXY"
                | "HTTPS_PROXY"
                | "ALL_PROXY"
                | "GCONV_PATH"
                | "LOCPATH"
                | "NLSPATH"
                | "HOSTALIASES"
                | "SSLKEYLOGFILE"
        )
}

/// Whether `program` resolves to an existing executable regular file on
/// `path_value`, a `PATH`-style search list.
///
/// `None` (no `PATH` to search) fails closed. Empty and relative entries
/// (an empty `PATH`, `.`, `./bin`, or the empty segments of `a::b` and a
/// trailing `:`) also fail closed: they resolve against the process cwd, so
/// an interpreter-named file there could spoof availability. The lookup never
/// mutates the process environment; callers pass the effective `PATH`
/// explicitly.
fn interpreter_available_on(program: &str, path_value: Option<&OsStr>) -> bool {
    resolve_executable_on(program, path_value).is_some()
}

/// Resolve `program` to an existing executable regular file on `path_value`,
/// a `PATH`-style search list, returning its path.
///
/// `None` (no `PATH` to search) fails closed. Empty and relative entries
/// (an empty `PATH`, `.`, `./bin`, or the empty segments of `a::b` and a
/// trailing `:`) also fail closed: they resolve against the process cwd, so
/// an interpreter-named file there could spoof availability. The lookup never
/// mutates the process environment; callers pass the effective `PATH`
/// explicitly.
fn resolve_executable_on(program: &str, path_value: Option<&OsStr>) -> Option<PathBuf> {
    let path_value = path_value?;
    std::env::split_paths(path_value)
        .filter(|directory| !directory.as_os_str().is_empty() && directory.is_absolute())
        .map(|directory| directory.join(program))
        .find(|path| is_executable_file(path))
}

/// Whether `path` resolves to an existing executable regular file,
/// following symlinks on the final component.
fn is_executable_file(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|metadata| metadata.is_file() && is_executable(&metadata))
}

#[cfg(unix)]
fn is_executable(metadata: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::PermissionsExt;
    metadata.permissions().mode() & 0o111 != 0
}

#[cfg(not(unix))]
fn is_executable(metadata: &std::fs::Metadata) -> bool {
    metadata.is_file()
}

/// Convert a duration to milliseconds without wrapping on 32-bit targets.
fn duration_millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::needless_pass_by_value
)]
mod tests {
    use super::*;
    use hermes_terminal::TRUNCATION_MARKER;
    use tempfile::{TempDir, tempdir};

    fn kernel(directory: &TempDir) -> CodeExecutionKernel {
        CodeExecutionKernel::new(directory.path(), KernelLimits::default()).unwrap()
    }

    fn request(language: CodeLanguage, code: &str) -> CodeExecutionRequest {
        CodeExecutionRequest {
            language,
            code: code.to_owned(),
            stdin: None,
            timeout_secs: None,
            max_output_bytes: None,
            env: BTreeMap::new(),
        }
    }

    fn scratch_root(directory: &TempDir) -> PathBuf {
        directory.path().join(SCRATCH_DIR_NAME)
    }

    fn write_interpreter_stub(path: &Path, mode: u32) {
        std::fs::write(path, b"#!/bin/sh\nexit 0\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
        }
        #[cfg(not(unix))]
        let _ = mode;
    }

    static CWD_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Serializes tests that mutate the process cwd and restores the previous
    /// cwd before releasing the lock.
    struct CwdRestore {
        previous: PathBuf,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl CwdRestore {
        fn capture() -> Self {
            let lock = CWD_TEST_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let previous = std::env::current_dir().unwrap();
            Self {
                previous,
                _lock: lock,
            }
        }
    }

    impl Drop for CwdRestore {
        fn drop(&mut self) {
            if let Err(err) = std::env::set_current_dir(&self.previous)
                && !std::thread::panicking()
            {
                panic!("failed to restore cwd: {err}");
            }
        }
    }

    #[test]
    fn kernel_limits_default_to_hardened_values() {
        let limits = KernelLimits::default();
        assert_eq!(limits.timeout_secs, DEFAULT_TIMEOUT_SECS);
        assert_eq!(limits.max_output_bytes, DEFAULT_MAX_OUTPUT_BYTES);
        assert_eq!(limits.max_code_bytes, MAX_CODE_BYTES);
        assert_eq!(limits.max_code_bytes, 256 * 1024);
        assert!(!limits.allow_network);
    }

    #[test]
    fn code_language_slugs_parse_and_serialize_consistently() {
        for language in CodeLanguage::ALL {
            assert_eq!(language.to_string(), language.slug());
            assert_eq!(language.slug().parse::<CodeLanguage>().unwrap(), language);
            assert_eq!(
                serde_json::to_value(language).unwrap(),
                serde_json::json!(language.slug())
            );
        }
        assert!("fortran".parse::<CodeLanguage>().is_err());
        assert_eq!(
            "PYTHON".parse::<CodeLanguage>().unwrap(),
            CodeLanguage::Python
        );
    }

    #[test]
    fn code_language_interpreters_are_probeable() {
        let path_value = std::env::var_os("PATH");
        for language in CodeLanguage::ALL {
            assert_eq!(
                language.is_available(),
                language.is_available_on(path_value.as_deref())
            );
        }
        assert_eq!(CodeLanguage::Python.interpreter(), "python3");
        assert_eq!(CodeLanguage::RustScript.file_extension(), "rs");
        assert_eq!(CodeLanguage::Bash.file_extension(), "sh");
    }

    #[test]
    fn interpreter_availability_fails_closed_without_a_path() {
        for language in CodeLanguage::ALL {
            assert!(!language.is_available_on(None));
        }
    }

    #[cfg(unix)]
    #[test]
    fn interpreter_availability_requires_executable_regular_file_on_injected_path() {
        let directory = tempdir().unwrap();
        let bin = directory.path().join("bin");
        std::fs::create_dir(&bin).unwrap();
        write_interpreter_stub(&bin.join("python3"), 0o755);
        write_interpreter_stub(&bin.join("sh"), 0o755);
        // A regular file without execute permission never resolves.
        write_interpreter_stub(&bin.join("node"), 0o644);
        // A directory named like an interpreter is not a regular file, even
        // though directories carry execute permission bits.
        std::fs::create_dir(bin.join("bash")).unwrap();
        let missing = directory.path().join("missing-bin");
        let path_value =
            std::env::join_paths([missing.as_os_str().to_owned(), bin.as_os_str().to_owned()])
                .unwrap();
        let path = path_value.as_os_str();

        assert!(CodeLanguage::Python.is_available_on(Some(path)));
        assert!(CodeLanguage::Sh.is_available_on(Some(path)));
        assert!(!CodeLanguage::JavaScript.is_available_on(Some(path)));
        assert!(!CodeLanguage::Bash.is_available_on(Some(path)));
        assert!(!CodeLanguage::RustScript.is_available_on(Some(path)));
    }

    #[cfg(unix)]
    #[test]
    fn interpreter_availability_fails_closed_on_empty_or_relative_path_entries() {
        let directory = tempdir().unwrap();
        // An interpreter-named executable in the process cwd is exactly what
        // the empty segments of `a::b` or a trailing `:`, and relative entries
        // like `.` or `./bin`, would resolve against.
        write_interpreter_stub(&directory.path().join("sh"), 0o755);
        let _restore_cwd = CwdRestore::capture();
        std::env::set_current_dir(directory.path()).unwrap();
        for path_value in ["", ":", ":/nonexistent", ".:", "."] {
            assert!(
                !CodeLanguage::Sh.is_available_on(Some(OsStr::new(path_value))),
                "PATH {path_value:?} must fail closed"
            );
        }
        // The same executable resolves when referenced by an absolute entry,
        // proving the failures above come from the entry shape, not the file.
        assert!(CodeLanguage::Sh.is_available_on(Some(directory.path().as_os_str())));
    }

    #[test]
    fn kernel_effective_path_prefers_the_injected_interpreter_path() {
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        assert_eq!(kernel.effective_path(), std::env::var_os("PATH"));
        let injected = OsString::from("/injected/interpreter/bin");
        let kernel = kernel.with_interpreter_path(Some(injected.clone()));
        assert_eq!(kernel.effective_path(), Some(injected));
    }

    #[cfg(unix)]
    #[test]
    fn command_uses_an_absolute_interpreter_and_never_falls_back_on_gating_failure() {
        let directory = tempdir().unwrap();
        let bin = directory.path().join("bin");
        let session = directory.path().join("session");
        std::fs::create_dir(&bin).unwrap();
        std::fs::create_dir(&session).unwrap();
        write_interpreter_stub(&bin.join("sh"), 0o755);
        let path_value = std::env::join_paths([bin.as_os_str()]).unwrap();

        let command = build_interpreter_command(
            CodeLanguage::Sh,
            "snippet.sh",
            &session,
            &BTreeMap::new(),
            Some(path_value.as_os_str()),
            false,
            None,
        )
        .unwrap();
        let resolved = normalized_absolute_path(&bin.join("sh")).unwrap();
        assert!(resolved.is_absolute());
        // The interpreter stays the verbatim payload after the priority
        // wrapper's `--` separator.
        let program = command.as_std().get_program();
        assert_eq!(
            Path::new(program).file_name(),
            Some(OsStr::new("nice")),
            "interpreter must launch under the priority wrapper: {program:?}"
        );
        let arguments: Vec<OsString> = command.as_std().get_args().map(OsString::from).collect();
        let separator = arguments
            .iter()
            .position(|argument| argument == "--")
            .unwrap();
        assert_eq!(arguments[separator + 1].as_os_str(), resolved.as_os_str());
        assert_eq!(
            arguments[separator + 2].as_os_str(),
            OsStr::new("snippet.sh")
        );

        let unnormalizable = Path::new("/..")
            .join(directory.path().strip_prefix("/").unwrap())
            .join("bin");
        assert!(is_executable_file(&unnormalizable.join("sh")));
        assert_eq!(
            gated_child_path(unnormalizable.as_os_str(), &session, &[]),
            None
        );
        let error = build_interpreter_command(
            CodeLanguage::Sh,
            "snippet.sh",
            &session,
            &BTreeMap::new(),
            Some(unnormalizable.as_os_str()),
            false,
            None,
        )
        .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn interpreter_command_applies_the_agent_job_priority_lowering() {
        let directory = tempdir().unwrap();
        let bin = directory.path().join("bin");
        let session = directory.path().join("session");
        std::fs::create_dir(&bin).unwrap();
        std::fs::create_dir(&session).unwrap();
        write_interpreter_stub(&bin.join("sh"), 0o755);
        let path_value = std::env::join_paths([bin.as_os_str()]).unwrap();

        let command = build_interpreter_command(
            CodeLanguage::Sh,
            "snippet.sh",
            &session,
            &BTreeMap::new(),
            Some(path_value.as_os_str()),
            false,
            None,
        )
        .unwrap();
        let resolved = normalized_absolute_path(&bin.join("sh")).unwrap();

        // The child launches through a resolved `nice` with the configured
        // level, and the `--` separator keeps the interpreter argv verbatim.
        let program = command.as_std().get_program();
        assert_eq!(
            Path::new(program).file_name(),
            Some(OsStr::new("nice")),
            "child must launch through nice: {program:?}"
        );
        let arguments: Vec<String> = command
            .as_std()
            .get_args()
            .map(|argument| argument.to_string_lossy().into_owned())
            .collect();
        assert_eq!(arguments.first().map(String::as_str), Some("-n"));
        let level: u8 = arguments
            .get(1)
            .and_then(|value| value.parse().ok())
            .unwrap_or(0);
        assert!(
            (1..=19).contains(&level),
            "unexpected nice level: {arguments:?}"
        );
        assert_eq!(arguments.get(2).map(String::as_str), Some("--"));
        assert_eq!(arguments.get(3).map(String::as_str), resolved.to_str());
        assert_eq!(arguments.get(4).map(String::as_str), Some("snippet.sh"));

        // The OS-level sandbox branch wraps the same way: `bwrap` itself runs
        // under the priority wrapper, and the interpreter argv follows the
        // wrapper's `--` separator unchanged.
        let sandboxed = build_interpreter_command(
            CodeLanguage::Sh,
            "snippet.sh",
            &session,
            &BTreeMap::new(),
            Some(path_value.as_os_str()),
            false,
            Some(&SandboxSpec {
                binary: PathBuf::from("bwrap"),
                allow_network: false,
            }),
        )
        .unwrap();
        let program = sandboxed.as_std().get_program();
        assert_eq!(
            Path::new(program).file_name(),
            Some(OsStr::new("nice")),
            "sandbox wrapper must launch through nice: {program:?}"
        );
        let arguments: Vec<String> = sandboxed
            .as_std()
            .get_args()
            .map(|argument| argument.to_string_lossy().into_owned())
            .collect();
        let separator = arguments
            .iter()
            .position(|argument| argument == "--")
            .unwrap();
        assert_eq!(
            arguments.get(separator + 1).map(String::as_str),
            Some("bwrap")
        );
        assert!(arguments.iter().any(|argument| argument == "snippet.sh"));
    }

    #[cfg(unix)]
    #[test]
    fn gated_child_path_drops_empty_and_relative_entries() {
        let session = Path::new("/opt/hermes-gated-session/session");
        // Only non-empty absolute entries survive, mirroring what the
        // availability gate consults.
        let mixed = std::env::join_paths(["/abs/bin", "", ".", "rel/bin"]).unwrap();
        assert_eq!(
            gated_child_path(mixed.as_os_str(), session, &[]),
            Some(OsString::from("/abs/bin"))
        );
        // An empty filtered list removes PATH rather than exporting PATH="".
        let relative = std::env::join_paths([".", "rel"]).unwrap();
        assert_eq!(gated_child_path(relative.as_os_str(), session, &[]), None);
        // A NUL byte inside an absolute entry cannot become a child PATH.
        let nul = PathBuf::from(<OsStr as std::os::unix::ffi::OsStrExt>::from_bytes(
            b"/abs\0bin",
        ));
        assert_eq!(gated_child_path(nul.as_os_str(), session, &[]), None);
    }

    #[cfg(unix)]
    #[test]
    fn gated_child_path_drops_root_escape_sandbox_tmp_and_session_entries() {
        let session = Path::new("/opt/hermes-gated-session/session");
        let path_value = std::env::join_paths([
            "/opt/hermes-tools/bin",
            "/../work",
            "/work",
            "/work/bin",
            "/tmp",
            "/tmp/bin",
            "/opt/hermes-gated-session/session",
            "/opt/hermes-gated-session/session/bin",
        ])
        .unwrap();

        assert_eq!(
            gated_child_path(path_value.as_os_str(), session, &[]),
            Some(OsString::from("/opt/hermes-tools/bin"))
        );
        assert_eq!(
            gated_child_path(OsStr::new("/tmp"), session, &[]),
            None,
            "a list whose only entry is filtered must fail closed"
        );
    }

    #[cfg(unix)]
    #[test]
    fn gated_child_path_preserves_only_exact_bound_tmp_dirs() {
        let session = Path::new("/opt/hermes-gated-session/session");
        let bound = PathBuf::from("/tmp/hermes-r2-bound-bin");
        let path_value = std::env::join_paths([
            bound.as_os_str().to_owned(),
            OsString::from("/tmp/hermes-r2-bound-bin/nested"),
            OsString::from("/tmp"),
            OsString::from("/tmp/hermes-r2-unbound-bin"),
            OsString::from("/work"),
            session.as_os_str().to_owned(),
            OsString::from("/opt/hermes-tools/bin"),
        ])
        .unwrap();
        let expected = std::env::join_paths([
            bound.as_os_str().to_owned(),
            OsString::from("/opt/hermes-tools/bin"),
        ])
        .unwrap();

        assert_eq!(
            gated_child_path(path_value.as_os_str(), session, &[bound]),
            Some(expected)
        );
    }

    #[cfg(unix)]
    #[test]
    fn normalized_absolute_path_rejects_unix_root_escape() {
        assert_eq!(normalized_absolute_path(Path::new("/../work")), None);
        assert_eq!(
            normalized_absolute_path(Path::new("/bin/../work")),
            Some(PathBuf::from("/work"))
        );
        assert_eq!(
            normalized_absolute_path(Path::new("/bin/./tools")),
            Some(PathBuf::from("/bin/tools"))
        );
        assert_eq!(normalized_absolute_path(Path::new("/")), None);
    }

    #[cfg(windows)]
    #[test]
    fn normalized_absolute_path_preserves_windows_drive_and_unc_anchors() {
        assert_eq!(
            normalized_absolute_path(Path::new(r"C:\bin")),
            Some(PathBuf::from(r"C:\bin"))
        );
        assert_eq!(
            normalized_absolute_path(Path::new(r"\\server\share\bin")),
            Some(PathBuf::from(r"\\server\share\bin"))
        );
        assert_eq!(
            normalized_absolute_path(Path::new(r"C:\bin\..\tools")),
            Some(PathBuf::from(r"C:\tools"))
        );
        assert_eq!(normalized_absolute_path(Path::new(r"C:\..\bin")), None);
        assert_eq!(
            normalized_absolute_path(Path::new(r"\\server\share\..\bin")),
            None
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn kernel_gates_on_the_injected_interpreter_path_not_the_ambient_one() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let bin = directory.path().join("bin");
        std::fs::create_dir(&bin).unwrap();
        let path_value = std::env::join_paths([bin.as_os_str().to_owned()]).unwrap();
        let kernel = kernel(&directory).with_interpreter_path(Some(path_value));

        // `sh` is available on the ambient PATH but not on the injected one,
        // so the request must be rejected before any session is created.
        let error = kernel
            .execute(request(CodeLanguage::Sh, "echo never-runs"))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        let message = error.to_string();
        assert!(message.contains("sh"), "{message}");
        assert_eq!(kernel.active_session_count(), 0);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn kernel_accepts_languages_resolving_only_on_the_injected_interpreter_path() {
        let directory = tempdir().unwrap();
        let bin = directory.path().join("bin");
        std::fs::create_dir(&bin).unwrap();
        write_interpreter_stub(&bin.join("sh"), 0o755);
        let path_value = std::env::join_paths([bin.as_os_str().to_owned()]).unwrap();
        let kernel = kernel(&directory).with_interpreter_path(Some(path_value));

        // The interpreter gate consults the injected path, so an `sh` that
        // resolves only there must not be rejected as unavailable; the
        // spawned child also runs with the injected list as its `PATH`, so
        // the stub in `bin` is the `sh` that runs.
        if let Err(HermesError::Validation(message)) =
            kernel.execute(request(CodeLanguage::Sh, "echo ok")).await
        {
            panic!("kernel gated on the ambient PATH instead of the injected one: {message}");
        }
        assert_eq!(kernel.active_session_count(), 0);
    }

    #[test]
    fn saved_output_advice_switches_only_when_a_line_exceeds_read_file_width() {
        let exact = "x".repeat(SAVED_OUTPUT_LINE_WIDTH);
        let exact_advice = saved_output_advice("/tmp/out.txt", Some(exact.as_str()));
        assert!(
            exact_advice.ends_with(
                "page it with read_file(path=\"/tmp/out.txt\", offset=...) instead of re-running."
            ),
            "{exact_advice}"
        );

        let short = "x\n".repeat(1_000);
        assert!(
            !saved_output_advice("/tmp/out.txt", Some(short.as_str())).contains("lines over"),
            "short lines keep the read_file advice"
        );

        let long = format!("{}\nlast", "x".repeat(SAVED_OUTPUT_LINE_WIDTH + 1));
        let long_advice = saved_output_advice("/tmp/out.txt", Some(long.as_str()));
        assert!(
            long_advice.contains("lines over 2,000 characters"),
            "{long_advice}"
        );
        assert!(
            long_advice.contains("execute_code: print(open('/tmp/out.txt'"),
            "{long_advice}"
        );
        assert!(long_advice.contains("[0:12000]"), "{long_advice}");

        let cjk = format!("{}\nlast", "世界😀 abc".repeat(9_000));
        assert!(
            saved_output_advice("/tmp/cjk.txt", Some(cjk.as_str())).contains("lines over 2,000"),
            "wide characters must count as line width"
        );

        let long_line = "x".repeat(SAVED_OUTPUT_LINE_WIDTH + 1);
        let windows = saved_output_advice(r"C:\reports\out.txt", Some(long_line.as_str()));
        assert!(
            windows.contains(r"'C:\\reports\\out.txt'"),
            "a literal Windows path must stay doubled for Python: {windows}"
        );
        assert!(!windows.contains('\t'), "{windows}");

        let home = saved_output_advice("~/out.txt", Some(long_line.as_str()));
        assert!(
            home.contains("__import__('os').path.expanduser('~/out.txt')"),
            "{home}"
        );
    }

    #[test]
    fn publishing_a_stdout_spill_keeps_the_full_text_and_hides_it_from_the_scratch_tree() {
        let directory = tempdir().unwrap();
        let session = directory.path().join("session-1");
        std::fs::create_dir(&session).unwrap();
        let text = "x".repeat(SAVED_OUTPUT_LINE_WIDTH + 1);
        let path = publish_stdout_spill(directory.path(), &session, &text).unwrap();

        assert!(
            path.ends_with("session-1-stdout.txt"),
            "unexpected spill path: {path}"
        );
        assert!(!path.contains(SCRATCH_DIR_NAME), "{path}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
        assert!(
            saved_output_advice(&path, None).contains("lines over 2,000 characters"),
            "reading the saved file must reach the same advice"
        );
    }

    #[test]
    fn stdout_spill_stays_within_its_size_and_directory_bounds() {
        let directory = tempdir().unwrap();
        let session = directory.path().join("session-1");
        std::fs::create_dir(&session).unwrap();

        // A result above the per-spill bound is not written at all.
        let oversized = "x".repeat(MAX_SPILL_BYTES + 1);
        assert_eq!(
            publish_stdout_spill(directory.path(), &session, &oversized),
            None
        );
        assert!(!directory.path().join(SPILL_DIR_NAME).exists());

        // With a directory budget of four units already full, the single
        // oldest spill makes room for one more unit; ties resolve by name.
        let at = |seconds| std::time::SystemTime::UNIX_EPOCH + Duration::from_secs(seconds);
        let existing = [
            (at(30), OsString::from("d-stdout.txt"), 1_u64),
            (at(10), OsString::from("a-stdout.txt"), 1),
            (at(20), OsString::from("b-stdout.txt"), 1),
            (at(20), OsString::from("c-stdout.txt"), 1),
        ];
        let names = |evictions: Option<Vec<OsString>>| {
            evictions.map(|names| {
                names
                    .iter()
                    .map(OsString::as_os_str)
                    .map(std::ffi::OsStr::to_string_lossy)
                    .map(std::borrow::Cow::into_owned)
                    .collect::<Vec<_>>()
            })
        };
        assert_eq!(
            names(spill_evictions(&existing, 1, 4, 8)),
            Some(vec!["a-stdout.txt".to_owned()])
        );
        assert_eq!(
            names(spill_evictions(&existing, 3, 4, 8)),
            Some(vec![
                "a-stdout.txt".to_owned(),
                "b-stdout.txt".to_owned(),
                "c-stdout.txt".to_owned()
            ])
        );
        // The file count bound evicts independently of the byte budget.
        assert_eq!(
            spill_evictions(&existing, 0, 1_024, 2)
                .as_ref()
                .map(Vec::len),
            Some(3)
        );
        // A spill that cannot fit is refused rather than published.
        assert_eq!(spill_evictions(&existing, 5, 4, 8), None);
        assert_eq!(spill_evictions(&existing, 1, 4, 0), None);

        // On disk, a 900-byte budget holding four 300-byte spills makes room
        // for a fifth by removing the two oldest, in name order here because
        // their modification times tie or rise with their names.
        let spills = directory.path().join(SPILL_DIR_NAME);
        std::fs::create_dir_all(&spills).unwrap();
        for index in 0..4_u8 {
            std::fs::write(
                spills.join(format!("spill-{index}-stdout.txt")),
                "y".repeat(300),
            )
            .unwrap();
        }
        let published = publish_stdout_spill_with_limits(
            directory.path(),
            &PathBuf::from("/session-4"),
            &"z".repeat(300),
            MAX_SPILL_BYTES,
            900,
            64,
        )
        .unwrap();
        assert!(published.ends_with("session-4-stdout.txt"), "{published}");
        let mut names: Vec<String> = retained_spills(&spills)
            .unwrap()
            .into_iter()
            .map(|(_, name, _)| name.to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(
            names,
            vec![
                "session-4-stdout.txt".to_owned(),
                "spill-2-stdout.txt".to_owned(),
                "spill-3-stdout.txt".to_owned(),
            ]
        );
        // The lock file that serialized publication is not a spill.
        assert!(spills.join(SPILL_LOCK_NAME).is_file());
        assert!(!names.iter().any(|name| name == SPILL_LOCK_NAME));
    }

    #[test]
    fn spill_publication_is_serialized_by_the_directory_lock() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        let publish = |session: &str, text: &str| {
            publish_stdout_spill_with_limits(
                root,
                &PathBuf::from(session),
                text,
                MAX_SPILL_BYTES,
                MAX_SPILL_DIRECTORY_BYTES,
                MAX_SPILL_FILES,
            )
        };
        // The first publisher creates the spill directory and its lock file.
        assert_eq!(
            publish("/session-a", "first"),
            Some(
                root.join(SPILL_DIR_NAME)
                    .join("session-a-stdout.txt")
                    .display()
                    .to_string()
            )
        );
        let spills = root.join(SPILL_DIR_NAME);
        assert_eq!(retained_spills(&spills).unwrap().len(), 1);

        // While another publisher holds the lock, a publisher that cannot
        // take it in time publishes nothing and leaves nothing behind.
        let held = acquire_spill_lock(&spills, Duration::from_secs(5)).unwrap();
        assert!(acquire_spill_lock(&spills, Duration::from_millis(20)).is_none());
        assert_eq!(publish("/session-b", "second"), None);
        assert!(!spills.join("session-b-stdout.txt").exists());
        assert_eq!(retained_spills(&spills).unwrap().len(), 1);

        // The lock is released with its file, and the next publisher takes it.
        drop(held);
        assert!(acquire_spill_lock(&spills, Duration::from_secs(5)).is_some());
        assert_eq!(
            publish("/session-c", "third"),
            Some(spills.join("session-c-stdout.txt").display().to_string())
        );
        assert_eq!(retained_spills(&spills).unwrap().len(), 2);
    }

    #[test]
    fn concurrent_spill_publishers_keep_the_directory_within_its_bounds() {
        let directory = tempdir().unwrap();
        let root = directory.path().to_path_buf();
        // A budget of five spills of 300 bytes, so every publisher beyond
        // the fifth has to evict before it can publish.
        let max_bytes = 1_500_usize;
        let max_files = 5_usize;
        let publishers = 24_usize;
        let mut published = 0_usize;
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..publishers)
                .map(|index| {
                    let root = root.clone();
                    scope.spawn(move || {
                        publish_stdout_spill_with_limits(
                            &root,
                            &PathBuf::from(format!("/session-{index}")),
                            &"x".repeat(300),
                            MAX_SPILL_BYTES,
                            max_bytes,
                            max_files,
                        )
                    })
                })
                .collect();
            for handle in handles {
                published += usize::from(handle.join().unwrap().is_some());
            }
        });

        // Every publisher was admitted after the ones before it released
        // the lock, so each found room and the bounds still hold.
        assert_eq!(published, publishers);
        let spills = root.join(SPILL_DIR_NAME);
        let retained = retained_spills(&spills).unwrap();
        assert!(
            retained.len() <= max_files,
            "{} spills were retained, at most {max_files} are allowed",
            retained.len()
        );
        let total: u64 = retained.iter().map(|(_, _, size)| *size).sum();
        assert!(total <= u64::try_from(max_bytes).unwrap(), "{total} bytes");
    }

    #[test]
    fn spill_directory_that_cannot_be_inspected_publishes_nothing() {
        let directory = tempdir().unwrap();
        let root = directory.path();
        // A spill directory path that is a file can be neither listed nor
        // locked, so nothing is published and nothing is written.
        std::fs::write(root.join(SPILL_DIR_NAME), "not a directory").unwrap();
        assert_eq!(
            publish_stdout_spill(root, &PathBuf::from("/session"), "output"),
            None
        );
        assert_eq!(
            std::fs::read_to_string(root.join(SPILL_DIR_NAME)).unwrap(),
            "not a directory"
        );
        assert!(retained_spills(&root.join(SPILL_DIR_NAME)).is_none());
    }

    #[test]
    fn sandbox_environment_drops_host_identity_and_keeps_request_entries() {
        let mut request = BTreeMap::new();
        request.insert("HERMES_VALUE".to_owned(), "kept".to_owned());
        request.insert("HOME".to_owned(), "/requested-home".to_owned());
        let rebuilt = vec![
            ("HOME".to_owned(), "/home/host-user".to_owned()),
            ("USER".to_owned(), "host-user".to_owned()),
            ("LOGNAME".to_owned(), "host-user".to_owned()),
            ("SHELL".to_owned(), "/bin/zsh".to_owned()),
            ("TMPDIR".to_owned(), "/host/tmp".to_owned()),
            ("PATH".to_owned(), "/usr/bin".to_owned()),
            ("LANG".to_owned(), "C.UTF-8".to_owned()),
            ("TZ".to_owned(), "UTC".to_owned()),
        ];

        let sandboxed = sandbox_child_env(rebuilt.clone(), &request);
        let entry = |key: &str| {
            sandboxed
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value.as_str())
        };
        for dropped in ["USER", "LOGNAME", "SHELL", "TMPDIR"] {
            assert_eq!(entry(dropped), None, "{dropped} reached the sandbox");
        }
        assert_eq!(entry("PATH"), Some("/usr/bin"));
        assert_eq!(entry("LANG"), Some("C.UTF-8"));
        assert_eq!(entry("TZ"), Some("UTC"));
        assert_eq!(entry("HERMES_VALUE"), Some("kept"));
        // A home the request named wins; otherwise the session mount serves.
        assert_eq!(entry("HOME"), Some("/requested-home"));

        request.remove("HOME");
        let sandboxed = sandbox_child_env(rebuilt, &request);
        assert_eq!(
            sandboxed
                .iter()
                .find(|(name, _)| name == "HOME")
                .map(|(_, value)| value.as_str()),
            Some(SANDBOX_WORK_MOUNT)
        );
    }

    #[test]
    fn unavailable_isolation_is_explained_for_the_platform() {
        if cfg!(target_os = "linux") {
            assert!(sandbox_unavailable_reason(None).contains("trusted system binary directory"));
            assert!(
                sandbox_unavailable_reason(Some(Path::new("/opt/bwrap"))).contains("configured")
            );
        } else {
            assert_eq!(
                sandbox_unavailable_reason(None),
                "bwrap OS isolation is supported only on Linux"
            );
        }
    }

    #[test]
    fn in_flight_snapshot_names_the_unanswered_call_only_after_success_is_ruled_out() {
        let mut calls = NestedToolCalls::new();
        assert_eq!(calls.snapshot(), None);

        calls.start("terminal");
        assert_eq!(calls.snapshot().as_deref(), Some("terminal"));
        let fields = calls.take_fields(false);
        assert_eq!(
            fields.get("tool_in_flight").map(String::as_str),
            Some("terminal")
        );
        assert!(
            fields
                .get("tool_in_flight_note")
                .is_some_and(|note| note.contains("may have taken effect")),
            "{fields:?}"
        );
        assert!(
            calls.take_fields(true).is_empty(),
            "a successful cell never reports a call in flight"
        );

        calls.finish();
        assert_eq!(calls.snapshot(), None);
        assert!(calls.take_fields(false).is_empty());
    }

    #[test]
    fn request_and_output_roundtrip_through_serde_json() {
        let mut request = request(CodeLanguage::Bash, "echo hi");
        request.stdin = Some("payload".to_owned());
        request.timeout_secs = Some(9);
        request.max_output_bytes = Some(4096);
        request
            .env
            .insert("HERMES_VALUE".to_owned(), "ok".to_owned());
        let encoded = serde_json::to_string(&request).unwrap();
        let decoded: CodeExecutionRequest = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, request);

        let output = CodeExecutionOutput {
            stdout: "out".to_owned(),
            stderr: "err".to_owned(),
            exit_code: 3,
            duration_ms: 12,
            truncated: true,
            language: CodeLanguage::RustScript,
            stdout_spill_path: Some("/tmp/spill.txt".to_owned()),
            warning: Some("saved".to_owned()),
            tool_in_flight: Some("terminal".to_owned()),
            tool_in_flight_note: Some("check its effects".to_owned()),
        };
        let encoded = serde_json::to_string(&output).unwrap();
        let decoded: CodeExecutionOutput = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, output);
        assert_eq!(
            serde_json::to_value(CodeLanguage::RustScript).unwrap(),
            serde_json::json!("rust_script")
        );
    }

    #[tokio::test]
    async fn kernel_executes_bash_snippet() {
        if !CodeLanguage::Bash.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let output = kernel
            .execute(request(
                CodeLanguage::Bash,
                "arr=(one two); printf '%s' \"${arr[1]}\"",
            ))
            .await
            .unwrap();
        assert_eq!(output.exit_code, 0);
        assert_eq!(output.stdout, "two");
        assert_eq!(output.stderr, "");
        assert_eq!(output.language, CodeLanguage::Bash);
        assert!(!output.truncated);
    }

    #[tokio::test]
    async fn kernel_executes_sh_snippet() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let output = kernel
            .execute(request(CodeLanguage::Sh, "printf 'sh-%s' ok"))
            .await
            .unwrap();
        assert_eq!(output.exit_code, 0);
        assert_eq!(output.stdout, "sh-ok");
    }

    #[tokio::test]
    async fn kernel_executes_python_snippet_when_available() {
        if !CodeLanguage::Python.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let output = kernel
            .execute(request(CodeLanguage::Python, "print(f'py-{6 * 7}')"))
            .await
            .unwrap();
        assert_eq!(output.exit_code, 0);
        assert_eq!(output.stdout.trim(), "py-42");
    }

    #[tokio::test]
    async fn kernel_executes_javascript_snippet_when_available() {
        if !CodeLanguage::JavaScript.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let output = kernel
            .execute(request(
                CodeLanguage::JavaScript,
                "console.log(`js-${40 + 2}`);",
            ))
            .await
            .unwrap();
        assert_eq!(output.exit_code, 0);
        assert_eq!(output.stdout.trim(), "js-42");
    }

    #[tokio::test]
    async fn kernel_runs_rust_script_or_reports_missing_interpreter() {
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        if CodeLanguage::RustScript.is_available() {
            let output = kernel
                .execute(request(
                    CodeLanguage::RustScript,
                    "fn main() { println!(\"rs-ok\"); }",
                ))
                .await
                .unwrap();
            assert_eq!(output.exit_code, 0);
            assert_eq!(output.stdout.trim(), "rs-ok");
        } else {
            let error = kernel
                .execute(request(CodeLanguage::RustScript, "fn main() {}"))
                .await
                .unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{error}");
            let message = error.to_string();
            assert!(message.contains("rust_script"), "{message}");
            assert!(message.contains("rust-script"), "{message}");
            assert_eq!(kernel.active_session_count(), 0);
        }
    }

    #[tokio::test]
    async fn kernel_timeout_kills_interpreter_and_cleans_session() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let mut req = request(CodeLanguage::Sh, "sleep 30; echo never");
        req.timeout_secs = Some(1);
        let output = tokio::time::timeout(Duration::from_secs(10), kernel.execute(req))
            .await
            .expect("kernel timeout test hung")
            .unwrap();
        assert_eq!(output.exit_code, -1);
        assert!(output.stderr.contains("timed out after 1s"));
        assert!(!output.stdout.contains("never"));
        assert!(output.duration_ms >= 900);
        assert_eq!(kernel.active_session_count(), 0);
        assert!(
            std::fs::read_dir(scratch_root(&directory))
                .unwrap()
                .next()
                .is_none()
        );
    }

    #[tokio::test]
    async fn kernel_output_truncation_keeps_head_and_tail() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let mut req = request(
            CodeLanguage::Sh,
            "printf 'HEAD-abcdefghijklmnopqrstuvwxyz-TAIL'",
        );
        req.max_output_bytes = Some(16);
        let output = kernel.execute(req).await.unwrap();
        assert!(output.truncated);
        assert!(output.stdout.starts_with("HEAD"));
        assert!(output.stdout.ends_with("TAIL"));
        assert!(output.stdout.contains(TRUNCATION_MARKER));
        assert!(!output.stdout.contains("mnop"));
    }

    #[tokio::test]
    async fn kernel_strips_env_hijack_variables_and_path_overrides() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let mut req = request(CodeLanguage::Sh, "env");
        for (key, value) in [
            ("LD_PRELOAD", "/tmp/evil.so"),
            ("PYTHONPATH", "/tmp/evil-py"),
            ("NODE_OPTIONS", "--require /tmp/hook.js"),
            ("BASH_ENV", "/tmp/bash-env-hook"),
            ("GIT_SSH", "/tmp/evil-ssh"),
            ("GIT_PROXY_COMMAND", "/tmp/evil-proxy"),
            ("SSH_ASKPASS", "/tmp/evil-askpass"),
            ("ZDOTDIR", "/tmp/evil-zsh"),
            ("JAVA_TOOL_OPTIONS", "-javaagent:/tmp/evil.jar"),
            ("PATH", "/attacker/bin"),
        ] {
            req.env.insert(key.to_owned(), value.to_owned());
        }
        req.env
            .insert("HERMES_KERNEL_TEST_VALUE".to_owned(), "stripped".to_owned());
        req.env
            .insert("SANDBOX_KERNEL_TEST_VALUE".to_owned(), "kept".to_owned());
        let output = kernel.execute(req).await.unwrap();
        assert!(output.stdout.contains("SANDBOX_KERNEL_TEST_VALUE=kept"));
        assert!(!output.stdout.contains("HERMES_KERNEL_TEST_VALUE"));
        assert!(!output.stdout.contains("attacker"));
        assert!(!output.stdout.contains("evil.so"));
        assert!(!output.stdout.contains("evil-py"));
        assert!(!output.stdout.contains("hook.js"));
        assert!(!output.stdout.contains("bash-env-hook"));
        assert!(!output.stdout.contains("evil-ssh"));
        assert!(!output.stdout.contains("evil-proxy"));
        assert!(!output.stdout.contains("evil-askpass"));
        assert!(!output.stdout.contains("evil-zsh"));
        assert!(!output.stdout.contains("evil.jar"));
    }

    #[tokio::test]
    async fn kernel_rejects_oversized_and_empty_code() {
        let directory = tempdir().unwrap();
        let limits = KernelLimits {
            max_code_bytes: 32,
            ..KernelLimits::default()
        };
        let kernel = CodeExecutionKernel::new(directory.path(), limits).unwrap();
        let error = kernel
            .execute(request(CodeLanguage::Sh, &"a".repeat(33)))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));

        let empty = kernel
            .execute(request(CodeLanguage::Sh, "   \n "))
            .await
            .unwrap_err();
        assert!(matches!(empty, HermesError::Validation(_)));
    }

    #[tokio::test]
    async fn kernel_rejects_zero_output_bound() {
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let mut req = request(CodeLanguage::Sh, "true");
        req.max_output_bytes = Some(0);
        let error = kernel.execute(req).await.unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));
    }

    #[test]
    fn request_overrides_cannot_raise_kernel_limits() {
        let directory = tempdir().unwrap();
        let kernel = CodeExecutionKernel::new(
            directory.path(),
            KernelLimits {
                timeout_secs: 7,
                max_output_bytes: 64,
                ..KernelLimits::default()
            },
        )
        .unwrap();
        let mut req = request(CodeLanguage::Sh, "true");
        req.timeout_secs = Some(3_600);
        req.max_output_bytes = Some(usize::MAX);
        assert_eq!(kernel.resolve_limits(&req).unwrap(), (7, 64));

        req.timeout_secs = Some(2);
        req.max_output_bytes = Some(16);
        assert_eq!(kernel.resolve_limits(&req).unwrap(), (2, 16));
    }

    #[tokio::test]
    async fn kernel_passes_stdin_to_snippet() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let mut req = request(CodeLanguage::Sh, "cat");
        req.stdin = Some("stdin-payload".to_owned());
        let output = kernel.execute(req).await.unwrap();
        assert_eq!(output.exit_code, 0);
        assert_eq!(output.stdout, "stdin-payload");
    }

    #[tokio::test]
    async fn kernel_captures_stderr_and_exit_code() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let output = kernel
            .execute(request(CodeLanguage::Sh, "printf 'boom' >&2; exit 7"))
            .await
            .unwrap();
        assert_eq!(output.exit_code, 7);
        assert_eq!(output.stderr, "boom");
    }

    #[tokio::test]
    async fn kernel_redacts_secret_shapes_from_output() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let output = kernel
            .execute(request(
                CodeLanguage::Sh,
                "printf 'token=supersecretvalue123\\n'",
            ))
            .await
            .unwrap();
        assert_eq!(output.stdout.trim(), "token=[REDACTED]");
        assert!(!output.stdout.contains("supersecretvalue123"));
    }

    #[tokio::test]
    async fn kernel_runs_inside_ephemeral_confined_directory() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let output = kernel
            .execute(request(CodeLanguage::Sh, "pwd"))
            .await
            .unwrap();
        // `pwd` reports the resolved session directory; the scratch root is
        // canonicalized the same way, and the session itself is already gone.
        let cwd = PathBuf::from(output.stdout.trim());
        let expected_root = std::fs::canonicalize(scratch_root(&directory)).unwrap();
        assert!(
            cwd.starts_with(&expected_root),
            "{cwd:?} vs {expected_root:?}"
        );
        assert!(!cwd.exists());
        assert_eq!(kernel.workspace_root(), directory.path());
    }

    #[tokio::test]
    async fn kernel_removes_session_directory_after_completion() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        kernel
            .execute(request(CodeLanguage::Sh, "printf 'done'"))
            .await
            .unwrap();
        assert_eq!(kernel.active_session_count(), 0);
        assert!(
            std::fs::read_dir(scratch_root(&directory))
                .unwrap()
                .next()
                .is_none()
        );
    }

    #[tokio::test]
    async fn kernel_shutdown_sweeps_leftover_sessions() {
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let leftover = scratch_root(&directory).join("00000000-0000-4000-8000-000000000000");
        std::fs::create_dir_all(&leftover).unwrap();
        std::fs::write(leftover.join("snippet.sh"), "x").unwrap();
        kernel
            .active_sessions
            .lock()
            .unwrap()
            .active
            .insert(leftover.clone());

        assert_eq!(kernel.shutdown().unwrap(), 1);
        assert!(!leftover.exists());
        assert!(!scratch_root(&directory).exists());
        assert_eq!(kernel.shutdown().unwrap(), 0);
    }

    #[tokio::test]
    async fn kernel_shutdown_retains_sessions_whose_removal_fails() {
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        // `remove_dir_all` rejects a regular file with a non-NotFound error,
        // which deterministically exercises the failed-removal branch even
        // when the tests run as root.
        let failed = scratch_root(&directory).join("not-a-directory");
        std::fs::write(&failed, "x").unwrap();
        kernel
            .active_sessions
            .lock()
            .unwrap()
            .active
            .insert(failed.clone());

        let error = kernel.shutdown().unwrap_err();
        assert!(matches!(error, HermesError::Io(_)), "{error}");
        assert_eq!(kernel.active_session_count(), 1);
        assert!(
            kernel
                .active_sessions
                .lock()
                .unwrap()
                .active
                .contains(&failed),
            "failed session path must stay registered for retry"
        );

        // The failed path stays in the shared root, so the non-recursive root
        // removal reports `DirectoryNotEmpty` without clearing it. Once an
        // operator removes the blocking file, a retry observes NotFound,
        // counts it as removed, and unregisters it.
        std::fs::remove_file(&failed).unwrap();
        assert_eq!(kernel.shutdown().unwrap(), 1);
        assert_eq!(kernel.active_session_count(), 0);
    }

    #[tokio::test]
    async fn kernel_shutdown_retains_deferred_sessions_until_cleanup_finishes() {
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let (session_dir, guard) = kernel.create_session().unwrap();
        std::fs::write(session_dir.join("child-cwd"), "x").unwrap();
        guard.defer_until_child_reaped();

        assert_eq!(kernel.shutdown().unwrap(), 0);
        assert!(session_dir.is_dir());
        assert_eq!(kernel.active_session_count(), 1);
        assert!(
            kernel
                .active_sessions
                .lock()
                .unwrap()
                .deferred
                .contains(&session_dir)
        );

        guard.cleanup().await;
        assert!(!session_dir.exists());
        assert_eq!(kernel.active_session_count(), 0);
        assert_eq!(kernel.shutdown().unwrap(), 0);
        assert!(!scratch_root(&directory).exists());
    }

    #[tokio::test]
    async fn kernel_shutdown_preserves_sessions_owned_by_a_sibling_kernel() {
        let directory = tempdir().unwrap();
        let kernel_a = kernel(&directory);
        let kernel_b = kernel(&directory);
        let (session_a, guard_a) = kernel_a.create_session().unwrap();
        let (session_b, guard_b) = kernel_b.create_session().unwrap();
        std::fs::write(session_b.join("kept.txt"), "x").unwrap();

        assert_eq!(kernel_a.shutdown().unwrap(), 1);
        assert!(!session_a.exists());
        assert!(
            session_b.is_dir(),
            "a sibling kernel's live session must survive"
        );
        assert!(session_b.join("kept.txt").is_file());
        assert_eq!(kernel_a.active_session_count(), 0);
        assert_eq!(kernel_b.active_session_count(), 1);

        // The root is shared, but it is removed once its last tracked session
        // is gone and no other kernel's entries remain.
        assert_eq!(kernel_b.shutdown().unwrap(), 1);
        assert!(!session_b.exists());
        assert!(!scratch_root(&directory).exists());

        drop(guard_a);
        drop(guard_b);
    }

    #[tokio::test]
    async fn kernel_refuses_new_sessions_after_shutdown() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        kernel.shutdown().unwrap();

        let error = kernel
            .execute(request(CodeLanguage::Sh, "echo never-runs"))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Cancelled(_)), "{error}");
        let message = error.to_string();
        assert!(message.contains("shutting down"), "{message}");
        // The refusal happened before any session directory was created,
        // and the removed scratch root was not recreated.
        assert_eq!(kernel.active_session_count(), 0);
        assert!(!scratch_root(&directory).exists());
    }

    #[test]
    fn active_session_registry_recovers_from_poison_during_create() {
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = kernel.active_sessions.lock().unwrap();
            panic!("poison the active session registry");
        }));
        assert!(kernel.active_sessions.is_poisoned());

        let (session_dir, guard) = kernel.create_session().unwrap();
        assert!(session_dir.is_dir());
        assert!(!kernel.active_sessions.is_poisoned());
        assert_eq!(kernel.active_session_count(), 1);
        drop(guard);
        assert_eq!(kernel.active_session_count(), 0);
    }

    #[tokio::test]
    async fn kernel_redacts_secrets_before_truncating_and_guards_overflow_tail() {
        let mut secrets = SecretScope::in_memory();
        let secret = "opaque-kernel-split-secret-12345";
        secrets.set("KERNEL_SPLIT_SECRET", secret).unwrap();

        // Place the secret directly across the head/tail truncation boundary.
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        if CodeLanguage::Sh.is_available() {
            let mut req = request(CodeLanguage::Sh, &format!("printf 'HEAD-{secret}-TAIL'"));
            req.max_output_bytes = Some(24);
            let output = kernel
                .execute_with_secrets(req, Some(&secrets))
                .await
                .unwrap();
            assert!(
                !output.stdout.contains("opaque-kernel"),
                "{}",
                output.stdout
            );
            assert!(!output.stdout.contains("secret-12345"), "{}", output.stdout);
            assert!(output.stdout.contains("[REDACTED]"), "{}", output.stdout);
        }

        // When the raw stream overflowed RAW_CAPTURE_CEILING, a partial secret
        // sitting right at the cut point must be dropped via the guard band,
        // while complete secrets earlier in the stream are still redacted.
        let mut retained = Vec::new();
        retained.extend_from_slice(secret.as_bytes());
        retained.extend_from_slice(&vec![b'a'; RAW_OVERFLOW_GUARD_BYTES + 256]);
        retained.extend_from_slice(b"opaque-kernel-split-");
        let sink = Mutex::new(CapturedStream {
            retained,
            overflow: true,
        });
        let (captured, truncated) = finish_stream(&sink, 512, Some(&secrets));
        assert!(truncated);
        assert!(captured.starts_with("[REDACTED]"), "{captured}");
        assert!(!captured.contains("opaque-kernel"), "{captured}");

        // An unclosed PEM private key header left behind before an overflowed
        // ceiling is also stripped.
        let mut pem_retained = Vec::new();
        pem_retained.extend_from_slice(b"safe-prefix\n-----BEGIN RSA PRIVATE KEY-----\n");
        pem_retained.extend_from_slice(&vec![b'M'; RAW_OVERFLOW_GUARD_BYTES + 128]);
        let pem_sink = Mutex::new(CapturedStream {
            retained: pem_retained,
            overflow: true,
        });
        let (pem_captured, pem_truncated) = finish_stream(&pem_sink, 512, None);
        assert!(pem_truncated);
        assert!(!pem_captured.contains("PRIVATE KEY"), "{pem_captured}");
        assert!(!pem_captured.contains("MMMM"), "{pem_captured}");
    }

    #[test]
    fn kernel_stream_and_spill_hide_control_split_configured_values() {
        let secret = concat!("kernel-", "as-read-value-731");
        let mut secrets = SecretScope::in_memory();
        secrets.set("KERNEL_AS_READ_SECRET", secret).unwrap();
        for code in ["\x1b[0m", "\u{200b}", "q\x1b[1D"] {
            let input = format!("{}{code}{}", &secret[..6], &secret[6..]);
            let sink = Mutex::new(CapturedStream {
                retained: input.as_bytes().to_vec(),
                overflow: false,
            });
            let (redacted, overflowed) = redacted_stream(&sink, Some(&secrets));
            assert!(!overflowed);
            assert!(!redacted.contains(secret), "{redacted:?}");
            assert!(redacted.contains("[REDACTED]"), "{redacted:?}");
            assert!(!redacted.contains('\u{1b}'), "{redacted:?}");

            let sink = Mutex::new(CapturedStream {
                retained: format!("prefix-{input}-suffix").into_bytes(),
                overflow: false,
            });
            let (captured, truncated, full) = finish_stream_with_full(&sink, 8, Some(&secrets));
            assert!(truncated);
            assert!(!captured.contains(secret), "{captured:?}");
            let Some(spill) = full else {
                panic!("truncated kernel output did not provide its spill text");
            };
            assert!(!spill.contains(secret), "{spill:?}");
            assert!(spill.contains("[REDACTED]"), "{spill:?}");
            assert!(!spill.contains('\u{1b}'), "{spill:?}");
        }
    }

    #[test]
    fn overflow_guard_covers_a_long_percent_encoded_secret_variant() {
        let mut secrets = SecretScope::in_memory();
        let raw_len = 2048_usize;
        // Every colon expands to three bytes when percent-encoded, so the
        // encoded variant is half again longer than twice the raw value.
        let secret = ":".repeat(raw_len);
        let encoded = "%3A".repeat(raw_len);
        assert!(
            encoded.len() > raw_len.saturating_mul(2),
            "the encoded variant must exceed twice the raw length"
        );
        secrets.set("WIDE_OVERFLOW_SECRET", secret).unwrap();
        assert!(
            secrets.max_secret_len() >= encoded.len(),
            "the scope must measure the longest encoded variant"
        );

        // Only the leading part of the encoded form fits before the raw
        // ceiling; the rest of the value is discarded by the capped reader.
        // The retained part is longer than the old raw-length guard band but
        // shorter than twice the encoded variant, so only the encoded length
        // can remove it completely.
        let tail_len = raw_len.saturating_mul(2).saturating_add(1024);
        let filler_len = RAW_CAPTURE_CEILING.saturating_sub(tail_len);
        let mut retained = vec![b'a'; filler_len];
        retained.extend_from_slice(encoded.as_bytes().get(..tail_len).unwrap());
        assert_eq!(retained.len(), RAW_CAPTURE_CEILING);

        let sink = Mutex::new(CapturedStream {
            retained,
            overflow: true,
        });
        let (captured, truncated) = finish_stream(&sink, 4096, Some(&secrets));
        assert!(truncated);
        assert!(
            !captured.contains('%'),
            "an encoded secret tail survived overflow trimming: {captured}"
        );
        assert!(
            !captured.contains("3A"),
            "encoded secret bytes survived overflow trimming: {captured}"
        );
    }

    #[test]
    fn trim_overflow_tail_cuts_at_the_earliest_unclosed_pem_block() {
        // A closed certificate block after a truncated private-key block is a
        // decoy: the trim must still cut at the private-key marker, not at
        // the later certificate marker.
        let decoy_closed = concat!(
            "safe-prefix\n",
            "-----BEGIN ",
            "RSA PRIVATE KEY-----\n",
            "TRUNCATEDSECRETBODY\n",
            "-----BEGIN CERTIFICATE-----\n",
            "AAAA\n",
            "-----END CERTIFICATE-----\n",
        );
        assert_eq!(
            trim_overflow_tail(decoy_closed, 0),
            "safe-prefix\n",
            "a closed decoy block must not bypass the unclosed private key"
        );

        // A second unclosed block never shadows the earliest one either.
        let decoy_unclosed = concat!(
            "safe-prefix\n",
            "-----BEGIN ",
            "RSA PRIVATE KEY-----\n",
            "TRUNCATEDSECRETBODY\n",
            "-----BEGIN ",
            "EC PRIVATE KEY-----\n",
            "MOREBODY",
        );
        assert_eq!(trim_overflow_tail(decoy_unclosed, 0), "safe-prefix\n");

        // A mismatched `-----END` cannot close the open block: the private
        // key body before it must never survive.
        let mismatched_end = concat!(
            "safe-prefix\n",
            "-----BEGIN ",
            "RSA PRIVATE KEY-----\n",
            "TRUNCATEDSECRETBODY\n",
            "-----END CERTIFICATE-----\n",
            "tail-after-mismatched-close",
        );
        assert_eq!(trim_overflow_tail(mismatched_end, 0), "safe-prefix\n");

        // A fully closed private key block is left untouched.
        let closed = concat!(
            "safe-prefix\n",
            "-----BEGIN ",
            "RSA PRIVATE KEY-----\n",
            "AAAA\n",
            "-----END ",
            "RSA PRIVATE KEY-----\n",
            "kept-tail",
        );
        assert_eq!(trim_overflow_tail(closed, 0), closed);

        // A closed certificate block is not a secret shape and stays.
        let certificate = concat!(
            "safe-prefix\n",
            "-----BEGIN CERTIFICATE-----\n",
            "AAAA\n",
            "-----END CERTIFICATE-----\n",
            "kept-tail",
        );
        assert_eq!(trim_overflow_tail(certificate, 0), certificate);

        // An unclosed certificate body is dropped conservatively.
        let unclosed_certificate =
            concat!("safe-prefix\n", "-----BEGIN CERTIFICATE-----\n", "AAAA",);
        assert_eq!(trim_overflow_tail(unclosed_certificate, 0), "safe-prefix\n");

        // A marker truncated by the raw ceiling - a bare trailing prefix of
        // `-----BEGIN` - is dropped together with its (already guarded) tail.
        let partial_marker = "kept-head\n-----BEG";
        assert_eq!(trim_overflow_tail(partial_marker, 0), "kept-head\n");
        let bare_dashes = "kept-head\n-----";
        assert_eq!(trim_overflow_tail(bare_dashes, 0), "kept-head\n");

        // The guard band is dropped before the PEM scan runs on the remaining
        // prefix, so a fully closed block survives with the band removed.
        let guarded = concat!(
            "-----BEGIN ",
            "RSA PRIVATE KEY-----\n",
            "BODY\n",
            "-----END ",
            "RSA PRIVATE KEY-----\n",
            "TAIL",
        );
        assert_eq!(
            trim_overflow_tail(guarded, 4),
            concat!(
                "-----BEGIN ",
                "RSA PRIVATE KEY-----\n",
                "BODY\n",
                "-----END ",
                "RSA PRIVATE KEY-----\n",
            )
        );
        assert_eq!(
            trim_overflow_tail(guarded, "\nTAIL".len()),
            concat!(
                "-----BEGIN ",
                "RSA PRIVATE KEY-----\n",
                "BODY\n",
                "-----END ",
                "RSA PRIVATE KEY-----",
            )
        );
    }

    #[test]
    fn finish_stream_drops_an_incomplete_jwt_prefix_at_the_overflow_cut() {
        // A token whose first segment separator is visible but whose second
        // dot and signature never arrive before the raw ceiling.
        let token = format!("eyJ{}.eyJ{}", "A".repeat(200), "B".repeat(5 * 1024));
        assert!(token.len() > 5 * 1024);
        let prefix = b"safe-prefix\n";
        let delimiter = b"\n";
        let filler_len = RAW_CAPTURE_CEILING
            .saturating_sub(prefix.len())
            .saturating_sub(delimiter.len())
            .saturating_sub(token.len());
        let mut retained = Vec::with_capacity(RAW_CAPTURE_CEILING);
        retained.extend_from_slice(prefix);
        retained.extend(std::iter::repeat_n(b'x', filler_len));
        retained.extend_from_slice(delimiter);
        retained.extend_from_slice(token.as_bytes());
        assert_eq!(retained.len(), RAW_CAPTURE_CEILING);

        // The fixed guard band is shorter than the token, so only the
        // incomplete-token scan can remove the retained header and payload
        // prefix that runs into the overflow cut.
        let sink = Mutex::new(CapturedStream {
            retained,
            overflow: true,
        });
        let (captured, truncated) = finish_stream(&sink, 4096, None);
        assert!(truncated);
        assert!(
            !captured.contains("eyJ"),
            "a truncated JWT header survived the overflow cut: {captured}"
        );
        assert!(
            !captured.contains("BBBB"),
            "truncated JWT payload bytes survived the overflow cut: {captured}"
        );
        // A complete token has already been replaced by the redaction
        // placeholder, which the overflow trim must leave untouched.
        assert_eq!(trim_overflow_tail("[REDACTED]", 0), "[REDACTED]");

        // A stream that did not overflow is never trimmed, even when it ends
        // with a JWT-shaped text fragment.
        let complete = Mutex::new(CapturedStream {
            retained: b"notice: eyJAAAAAAAA\n".to_vec(),
            overflow: false,
        });
        let (captured, truncated) = finish_stream(&complete, 1024, None);
        assert_eq!(captured, "notice: eyJAAAAAAAA\n");
        assert!(!truncated);
    }

    #[test]
    fn trim_overflow_tail_requires_a_jwt_token_boundary() {
        assert_eq!(
            trim_overflow_tail("safe\nnoteyJordinary", 0),
            "safe\nnoteyJordinary"
        );
    }

    #[test]
    fn trim_overflow_tail_cuts_a_jwt_with_a_redacted_interstitial() {
        let truncated = format!(
            "prefix eyJ{}.eyJ{}[REDACTED]CCCC",
            "A".repeat(20),
            "B".repeat(20),
        );
        assert_eq!(trim_overflow_tail(&truncated, 0), "prefix ");
    }

    #[test]
    fn finish_stream_recovers_captured_output_from_a_poisoned_lock() {
        let sink = Mutex::new(CapturedStream::default());
        sink.lock()
            .unwrap()
            .retained
            .extend_from_slice(b"captured-payload\n");

        // A panic while the capture lock is held poisons the mutex; the
        // captured bytes must still be surfaced instead of silently dropped.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = sink.lock().unwrap();
            panic!("poison the capture lock");
        }));
        assert!(sink.is_poisoned());

        let (captured, truncated) = finish_stream(&sink, 1024, None);
        assert_eq!(captured, "captured-payload\n");
        assert!(!truncated);

        // Redaction still applies to output recovered from a poisoned lock.
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("POISON_SECRET", "poisoned-secret-value")
            .unwrap();
        let scoped = Mutex::new(CapturedStream::default());
        scoped
            .lock()
            .unwrap()
            .retained
            .extend_from_slice(b"token=poisoned-secret-value\n");
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = scoped.lock().unwrap();
            panic!("poison the scoped capture lock");
        }));
        let (redacted, _) = finish_stream(&scoped, 1024, Some(&secrets));
        assert!(redacted.contains("[REDACTED]"), "{redacted}");
        assert!(!redacted.contains("poisoned-secret-value"), "{redacted}");
    }

    #[tokio::test]
    async fn kernel_rejects_oversized_stdin() {
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);

        let mut at_limit = request(CodeLanguage::Sh, "true");
        at_limit.stdin = Some("a".repeat(MAX_STDIN_BYTES));
        assert!(kernel.resolve_limits(&at_limit).is_ok());

        let mut over_limit = request(CodeLanguage::Sh, "true");
        over_limit.stdin = Some("a".repeat(MAX_STDIN_BYTES + 1));
        let error = kernel.resolve_limits(&over_limit).unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert!(error.to_string().contains("stdin"), "{error}");
        // A host without `sh` refuses the run for the missing interpreter first, so only
        // the kind of error is the same everywhere.
        let refused = kernel.execute(over_limit).await.unwrap_err();
        assert!(matches!(refused, HermesError::Validation(_)), "{refused}");
    }

    #[cfg(unix)]
    fn process_is_alive(pid: u32) -> bool {
        #[cfg(target_os = "linux")]
        if let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat"))
            && let Some((_, rest)) = stat.rsplit_once(')')
            && rest.trim_start().starts_with('Z')
        {
            return false;
        }
        std::process::Command::new("sh")
            .args(["-c", &format!("kill -0 {pid} 2>/dev/null")])
            .status()
            .is_ok_and(|status| status.success())
    }

    #[cfg(unix)]
    async fn wait_for_pid_exit(pid: u32) -> bool {
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if !process_is_alive(pid) {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        if process_is_alive(pid) {
            let _ = std::process::Command::new("sh")
                .args(["-c", &format!("kill -9 {pid} 2>/dev/null")])
                .status();
            return false;
        }
        true
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn dropped_child_guard_reaps_before_removing_scratch() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let (session_dir, scratch) = kernel.create_session().unwrap();
        let pid_file = directory.path().join("cancelled-child.pid");
        let mut command = Command::new("sh");
        command
            .args([
                "-c",
                "printf '%s' \"$$\" > \"$1\"; exec sleep 30",
                "fixture",
            ])
            .arg(&pid_file)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        #[cfg(unix)]
        command.process_group(0);
        let child = command.spawn().unwrap();
        let pgid = child
            .id()
            .filter(|&pid| i32::try_from(pid).is_ok_and(|raw| raw > 0));
        let child_pid = child.id().unwrap();

        let ready = async {
            loop {
                if pid_file.is_file() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        };
        tokio::time::timeout(Duration::from_secs(5), ready)
            .await
            .expect("cancel fixture did not start");

        let mut execution = ChildCleanupGuard::new(pgid);
        execution.child = Some(child);
        execution.scratch = Some(scratch);
        drop(execution);
        kernel.shutdown().unwrap();

        let unregistered = async {
            while kernel.active_session_count() != 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        };
        tokio::time::timeout(Duration::from_secs(5), unregistered)
            .await
            .expect("cancelled child was not reaped and cleaned up");
        assert!(!session_dir.exists());
        assert!(!process_is_alive(child_pid));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn kernel_timeout_and_cancellation_kill_process_group() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let script = r#"sleep 60 </dev/null >/dev/null 2>&1 &
printf '%s' "$!" > "$SANDBOX_PID_FILE.tmp"
mv "$SANDBOX_PID_FILE.tmp" "$SANDBOX_PID_FILE"
wait"#;

        // Timeout path kills the spawned grandchild in the child's process group.
        let timeout_pid_file = directory.path().join("timeout.pid");
        let mut timeout_req = request(CodeLanguage::Sh, script);
        timeout_req.timeout_secs = Some(3);
        timeout_req.env.insert(
            "SANDBOX_PID_FILE".to_owned(),
            timeout_pid_file.display().to_string(),
        );
        let output = kernel.execute(timeout_req).await.unwrap();
        assert_eq!(output.exit_code, -1);
        let timeout_pid: u32 = std::fs::read_to_string(&timeout_pid_file)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        assert!(
            wait_for_pid_exit(timeout_pid).await,
            "grandchild {timeout_pid} survived timeout"
        );

        // Cancellation (dropping the future) also kills the process group.
        let cancel_pid_file = directory.path().join("cancel.pid");
        let mut cancel_req = request(CodeLanguage::Sh, script);
        cancel_req.timeout_secs = Some(30);
        cancel_req.env.insert(
            "SANDBOX_PID_FILE".to_owned(),
            cancel_pid_file.display().to_string(),
        );
        let cancel_pid = {
            let mut exec_fut = Box::pin(kernel.execute(cancel_req));
            let wait_for_file = async {
                let deadline = Instant::now() + Duration::from_secs(5);
                loop {
                    if let Ok(contents) = std::fs::read_to_string(&cancel_pid_file)
                        && let Ok(pid) = contents.trim().parse::<u32>()
                    {
                        return pid;
                    }
                    assert!(
                        Instant::now() < deadline,
                        "grandchild pid file never appeared"
                    );
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            };
            tokio::select! {
                _ = &mut exec_fut => panic!("execution exited before grandchild started"),
                pid = wait_for_file => pid,
            }
        };
        assert!(
            wait_for_pid_exit(cancel_pid).await,
            "grandchild {cancel_pid} survived future cancellation"
        );
        let unregistered = async {
            while kernel.active_session_count() != 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        };
        tokio::time::timeout(Duration::from_secs(5), unregistered)
            .await
            .expect("cancelled execution scratch session was not cleaned up");
        assert!(
            std::fs::read_dir(scratch_root(&directory))
                .unwrap()
                .next()
                .is_none()
        );
    }

    #[cfg(all(
        unix,
        not(any(
            target_os = "cygwin",
            target_os = "horizon",
            target_os = "openbsd",
            target_os = "redox",
            target_os = "wasi",
        ))
    ))]
    #[tokio::test]
    async fn normal_exit_kills_background_process_group_without_bwrap() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let session_dir = directory.path().join("session");
        std::fs::create_dir(&session_dir).unwrap();
        let script = "sleep 60 </dev/null >/dev/null 2>&1 &\n\
                      printf '%s' \"$!\" > \"$SANDBOX_PID_FILE.tmp\"\n\
                      mv \"$SANDBOX_PID_FILE.tmp\" \"$SANDBOX_PID_FILE\"\n";
        write_private_snippet(&session_dir.join("snippet.sh"), script.as_bytes()).unwrap();
        let pid_file = directory.path().join("normal-exit.pid");
        let mut env = BTreeMap::new();
        env.insert(
            "SANDBOX_PID_FILE".to_owned(),
            pid_file.display().to_string(),
        );
        let mut command = build_interpreter_command(
            CodeLanguage::Sh,
            "snippet.sh",
            &session_dir,
            &env,
            None,
            false,
            None,
        )
        .unwrap();

        let captured = tokio::time::timeout(
            Duration::from_secs(10),
            spawn_and_capture(&mut command, CodeLanguage::Sh, 30, Vec::new(), None),
        )
        .await
        .expect("normal-exit process-group cleanup hung")
        .unwrap();
        assert!(
            captured
                .exit_status
                .as_ref()
                .is_some_and(std::process::ExitStatus::success)
        );
        let pid: u32 = std::fs::read_to_string(&pid_file)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        assert!(
            wait_for_pid_exit(pid).await,
            "background child {pid} survived the leader's normal exit"
        );
    }

    #[tokio::test]
    async fn child_cleanup_guard_aborts_tracked_tasks_on_drop() {
        let stdout_task = tokio::spawn(std::future::pending::<std::io::Result<()>>());
        let stderr_task = tokio::spawn(std::future::pending::<std::io::Result<()>>());
        let stdin_task = tokio::spawn(std::future::pending::<std::io::Result<()>>());
        {
            let mut guard = ChildCleanupGuard::new(None);
            guard.track_tasks(&stdout_task, &stderr_task, Some(&stdin_task));
        }
        assert!(stdout_task.await.unwrap_err().is_cancelled());
        assert!(stderr_task.await.unwrap_err().is_cancelled());
        assert!(stdin_task.await.unwrap_err().is_cancelled());
    }

    #[tokio::test]
    async fn drain_readers_captures_output_when_stdin_stalls() {
        let (mut writer, reader) = tokio::io::duplex(64);
        let sink = Arc::new(Mutex::new(CapturedStream::default()));
        let stdout_task = tokio::spawn(read_capped(reader, 64, Arc::clone(&sink)));
        let stderr_task = tokio::spawn(async { Ok::<(), std::io::Error>(()) });
        let stdin_task = tokio::spawn(std::future::pending::<std::io::Result<()>>());
        let writer_task = tokio::spawn(async move {
            tokio::task::yield_now().await;
            writer.write_all(b"stdout-drain-payload").await?;
            writer.shutdown().await
        });

        drain_readers(stdout_task, stderr_task, Some(stdin_task)).await;
        let _ = writer_task.await.unwrap();

        let captured = sink.lock().unwrap();
        assert_eq!(captured.retained, b"stdout-drain-payload");
        assert!(!captured.overflow);
    }

    #[test]
    fn child_cleanup_guard_kill_group_consumes_pgid_on_the_first_call() {
        let mut guard = ChildCleanupGuard::new(Some(u32::MAX));
        guard.kill_group();
        assert_eq!(guard.pgid, None);
        guard.kill_group();
        assert_eq!(guard.pgid, None);
        drop(guard);
    }

    #[cfg(unix)]
    #[test]
    fn scratch_dirs_and_snippets_are_owner_only_from_creation() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let root_mode = std::fs::symlink_metadata(scratch_root(&directory))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(root_mode, 0o700);

        let (session_dir, guard) = kernel.create_session().unwrap();
        let session_mode = std::fs::symlink_metadata(&session_dir)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(session_mode, 0o700);

        let snippet = session_dir.join("snippet.sh");
        write_private_snippet(&snippet, b"printf ok\n").unwrap();
        let snippet_mode = std::fs::symlink_metadata(&snippet)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(snippet_mode, 0o600);
        let error = write_private_snippet(&snippet, b"replacement\n").unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(std::fs::read(&snippet).unwrap(), b"printf ok\n");
        drop(guard);

        let outside = tempdir().unwrap();
        let symlink_workspace = tempdir().unwrap();
        symlink(outside.path(), scratch_root(&symlink_workspace)).unwrap();
        let Err(error) =
            CodeExecutionKernel::new(symlink_workspace.path(), KernelLimits::default())
        else {
            panic!("expected symlink scratch root to be rejected");
        };
        assert!(matches!(error, HermesError::Security(_)), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn ensure_private_kernel_dir_refuses_symlinks_and_enforces_owner_only_mode() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let directory = tempdir().unwrap();
        let real = directory.path().join("real");
        std::fs::create_dir(&real).unwrap();
        std::fs::set_permissions(&real, std::fs::Permissions::from_mode(0o755)).unwrap();

        ensure_private_kernel_dir(&real).unwrap();
        assert_eq!(
            std::fs::symlink_metadata(&real)
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o700
        );

        let link = directory.path().join("link");
        symlink(&real, &link).unwrap();
        let error = ensure_private_kernel_dir(&link).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        assert!(
            std::fs::symlink_metadata(&link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
    }

    #[cfg(unix)]
    #[test]
    fn ensure_private_kernel_dir_repairs_a_zero_permission_leaf() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir().unwrap();
        let locked = directory.path().join("locked");
        std::fs::create_dir(&locked).unwrap();
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).unwrap();

        ensure_private_kernel_dir(&locked).unwrap();

        assert_eq!(
            std::fs::symlink_metadata(&locked)
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o700
        );
    }

    #[test]
    fn kernel_new_preserves_relative_workspace_root_and_canonicalizes_scratch() {
        let restore_cwd = CwdRestore::capture();
        let directory = tempfile::tempdir_in(&restore_cwd.previous).unwrap();
        let other_directory = tempdir().unwrap();
        let relative = directory
            .path()
            .strip_prefix(restore_cwd.previous.as_path())
            .unwrap();
        assert!(relative.is_relative());

        let kernel = CodeExecutionKernel::new(relative, KernelLimits::default()).unwrap();
        let expected_scratch = std::fs::canonicalize(scratch_root(&directory)).unwrap();
        assert_eq!(kernel.workspace_root(), relative);
        assert_eq!(kernel.scratch_root, expected_scratch);
        assert!(kernel.scratch_root.is_absolute());

        std::env::set_current_dir(other_directory.path()).unwrap();
        kernel.shutdown().unwrap();
        assert!(!expected_scratch.exists());
    }

    #[cfg(unix)]
    #[test]
    fn kernel_new_rejects_a_workspace_root_below_a_symlinked_ancestor() {
        use std::os::unix::fs::symlink;

        let directory = tempdir().unwrap();
        let real = directory.path().join("real/sub");
        std::fs::create_dir_all(&real).unwrap();
        symlink(directory.path().join("real"), directory.path().join("link")).unwrap();

        // The workspace root's ancestor chain is validated component-wise, so
        // a symlinked ancestor is refused before any session directory is
        // created.
        let workspace = directory.path().join("link").join("sub");
        let Err(error) = CodeExecutionKernel::new(workspace, KernelLimits::default()) else {
            panic!("expected a workspace root below a symlinked ancestor to be rejected");
        };
        assert!(matches!(error, HermesError::Security(_)), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn kernel_new_rejects_parent_directory_traversal_in_the_workspace_root() {
        let directory = tempdir().unwrap();
        std::fs::create_dir(directory.path().join("sub")).unwrap();

        // A `..` component in the workspace root escapes the configured root
        // and is refused outright.
        let workspace = directory.path().join("sub").join("..");
        let Err(error) = CodeExecutionKernel::new(workspace, KernelLimits::default()) else {
            panic!("expected parent-directory traversal to be rejected");
        };
        assert!(matches!(error, HermesError::Security(_)), "{error}");
    }

    #[test]
    fn forbidden_env_keys_cover_interpreter_and_shell_hooks() {
        for key in [
            "LD_PRELOAD",
            "LD_LIBRARY_PATH",
            "LD_AUDIT",
            "LD_DEBUG",
            "DYLD_INSERT_LIBRARIES",
            "PATH",
            "ENV",
            "IFS",
            "PROMPT_COMMAND",
            "GIT_SSH_COMMAND",
            "PERL5OPT",
            "RUBYOPT",
            "PYTHONPATH",
            "PYTHONSTARTUP",
            "PYTHONHOME",
            "NODE_OPTIONS",
            "NODE_PATH",
            "RUSTC_WRAPPER",
            "RUSTUP_HOME",
            "RUST_BACKTRACE",
            "CARGO_HOME",
            "CARGO_TARGET_DIR",
            "BASH_ENV",
            "BASHOPTS",
            "SHELL",
            "SHELLOPTS",
        ] {
            assert!(is_forbidden_env_key(key), "{key} must be forbidden");
            let lowercase = key.to_ascii_lowercase();
            assert!(
                is_forbidden_env_key(&lowercase),
                "{lowercase} must be forbidden"
            );
        }
        // Benign keys outside the blocked families still pass through this
        // filter (the clean-env allowlist applies separately).
        for key in [
            "SANDBOX_PID_FILE",
            "SANDBOX_KERNEL_TEST_VALUE",
            "PATHFUL",
            "ENVIRONMENT",
        ] {
            assert!(!is_forbidden_env_key(key), "{key} must be allowed");
        }
    }

    #[test]
    fn forbidden_env_keys_cover_loader_crypto_and_command_hijack_families() {
        for key in [
            "GLIBC_TUNABLES",
            "OPENSSL_CONF",
            "GCONV_PATH",
            "SSLKEYLOGFILE",
            "CDPATH",
            "GIT_SSH_COMMAND",
            "LOCPATH",
            "NLSPATH",
            "HOSTALIASES",
        ] {
            assert!(is_forbidden_env_key(key), "{key} must be forbidden");
            let lowercase = key.to_ascii_lowercase();
            assert!(
                is_forbidden_env_key(&lowercase),
                "{lowercase} must be forbidden"
            );
        }
        // Near-miss keys outside the blocked families still pass through
        // this filter (the clean-env allowlist applies separately).
        for key in ["CDPATHS", "HOSTALIAS", "SSLKEYLOGFILES"] {
            assert!(!is_forbidden_env_key(key), "{key} must be allowed");
        }
    }

    #[test]
    fn forbidden_env_keys_cover_git_transport_and_runtime_injection() {
        for key in [
            "GIT_SSH",
            "GIT_SSH_COMMAND",
            "GIT_PROXY_COMMAND",
            "GIT_ASKPASS",
            "GIT_CONFIG_PARAMETERS",
            "GIT_CONFIG_COUNT",
            "GIT_CONFIG_KEY_0",
            "GIT_CONFIG_VALUE_0",
            "GIT_EXEC_PATH",
            "GIT_TEMPLATE_DIR",
            "GIT_EXTERNAL_DIFF",
            "GIT_PAGER",
            "GIT_EDITOR",
            "SSH_ASKPASS",
            "SSH_ASKPASS_REQUIRE",
            "ZDOTDIR",
            "JAVA_TOOL_OPTIONS",
            "JDK_JAVA_OPTIONS",
            "_JAVA_OPTIONS",
            "BASH_ENV",
            "ENV",
            "NODE_OPTIONS",
            "PYTHONSTARTUP",
            "PYTHONPATH",
            "RUBYOPT",
            "PERL5OPT",
            "LD_PRELOAD",
            "DYLD_INSERT_LIBRARIES",
            "GCONV_PATH",
            "HOSTALIASES",
            "LOCPATH",
            "NLSPATH",
        ] {
            assert!(is_forbidden_env_key(key), "{key} must be forbidden");
            let lowercase = key.to_ascii_lowercase();
            assert!(
                is_forbidden_env_key(&lowercase),
                "{lowercase} must be forbidden"
            );
        }
        // Near-miss keys outside the blocked families still pass through
        // this filter (the clean-env allowlist applies separately).
        for key in [
            "GIT",
            "GITX",
            "SGIT_SSH",
            "SSH_ASKPASSX",
            "ZDOTDIRX",
            "JAVA_TOOL_OPTIONSX",
            "_JAVA_OPTIONSX",
        ] {
            assert!(!is_forbidden_env_key(key), "{key} must be allowed");
        }
    }

    #[test]
    fn kernel_env_rejects_malformed_and_new_hijack_entries() {
        let forbidden = [
            "ASAN_OPTIONS",
            "TSAN_OPTIONS",
            "MSAN_OPTIONS",
            "UBSAN_OPTIONS",
            "PERL5LIB",
            "PERLLIB",
            "RUBYLIB",
            "PHPRC",
            "PHP_INI_SCAN_DIR",
            "LUA_PATH",
            "LUA_PATH_5_4",
            "LUA_CPATH",
            "LUA_INIT",
            "PS4",
            "FPATH",
            "SHINIT",
            "MALLOC_CONF",
            "SSL_CERT_FILE",
            "SSL_CERT_DIR",
            "SSL_CERT_CUSTOM",
            "CURL_CA_BUNDLE",
            "REQUESTS_CA_BUNDLE",
            "TZDIR",
            "TERMINFO_DIRS",
            "RES_OPTIONS",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
        ];
        let mut extra = BTreeMap::new();
        for key in forbidden {
            extra.insert(key.to_owned(), "forbidden".to_owned());
        }
        extra.insert(String::new(), "empty-key".to_owned());
        extra.insert("BAD=KEY".to_owned(), "equals".to_owned());
        extra.insert("BAD\0KEY".to_owned(), "nul-key".to_owned());
        extra.insert("NUL_VALUE".to_owned(), "bad\0value".to_owned());
        extra.insert("SANDBOX_KERNEL_TEST_VALUE".to_owned(), "kept".to_owned());

        let filtered = kernel_env(&extra);
        assert_eq!(filtered.len(), 1, "{filtered:?}");
        assert_eq!(
            filtered
                .get("SANDBOX_KERNEL_TEST_VALUE")
                .map(String::as_str),
            Some("kept")
        );
        for key in forbidden {
            assert!(is_forbidden_env_key(key), "{key}");
            assert!(is_forbidden_env_key(&key.to_ascii_lowercase()), "{key}");
        }
    }

    #[test]
    fn resolve_limits_clamps_zero_kernel_limits_to_one() {
        let directory = tempdir().unwrap();
        let kernel = CodeExecutionKernel::new(
            directory.path(),
            KernelLimits {
                timeout_secs: 0,
                max_output_bytes: 0,
                ..KernelLimits::default()
            },
        )
        .unwrap();
        // A zero timeout would otherwise be an instant deadline for every
        // execution, and a zero output bound would otherwise fail every
        // request; both clamp to one.
        assert_eq!(
            kernel
                .resolve_limits(&request(CodeLanguage::Sh, "true"))
                .unwrap(),
            (1, 1)
        );
        let mut req = request(CodeLanguage::Sh, "true");
        req.timeout_secs = Some(30);
        req.max_output_bytes = Some(4096);
        assert_eq!(kernel.resolve_limits(&req).unwrap(), (1, 1));

        // An explicit per-request output bound of zero is still rejected.
        let mut req = request(CodeLanguage::Sh, "true");
        req.max_output_bytes = Some(0);
        let error = kernel.resolve_limits(&req).unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
    }

    #[test]
    fn resolve_limits_clamps_extreme_timeouts_to_one_day() {
        let directory = tempdir().unwrap();
        let kernel = CodeExecutionKernel::new(
            directory.path(),
            KernelLimits {
                timeout_secs: u64::MAX,
                ..KernelLimits::default()
            },
        )
        .unwrap();
        // An extreme kernel timeout ceiling must clamp to one day instead
        // of overflowing the deadline arithmetic that schedules the
        // execution timeout.
        assert_eq!(
            kernel
                .resolve_limits(&request(CodeLanguage::Sh, "true"))
                .unwrap()
                .0,
            86_400
        );
        let mut req = request(CodeLanguage::Sh, "true");
        req.timeout_secs = Some(u64::MAX);
        assert_eq!(kernel.resolve_limits(&req).unwrap().0, 86_400);
    }

    #[test]
    fn snippet_file_name_rejects_option_and_path_injection() {
        for file_name in [
            "-snippet.py",
            "",
            ".",
            "..",
            "../snippet.py",
            r"..\snippet.py",
            "/snippet.py",
            "C:evil.py",
            "snippet.py:stream",
            "bad\0name.py",
        ] {
            let error = validate_snippet_file_name(file_name).unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "{file_name:?}: {error}"
            );
        }

        let directory = tempdir().unwrap();
        let error = build_interpreter_command(
            CodeLanguage::Python,
            "-snippet.py",
            directory.path(),
            &BTreeMap::new(),
            None,
            false,
            None,
        )
        .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert!(validate_snippet_file_name("snippet.py").is_ok());
    }

    #[test]
    fn build_bwrap_args_wraps_interpreter_with_namespaces_and_binds() {
        let directory = tempdir().unwrap();
        let session_dir = directory.path().join("session");
        let bin = directory.path().join("runtime-bin");
        std::fs::create_dir(&session_dir).unwrap();
        std::fs::create_dir(&bin).unwrap();
        write_interpreter_stub(&bin.join("python3"), 0o755);
        let path_value = std::env::join_paths([bin.as_os_str()]).unwrap();
        let render = |args: Vec<OsString>| -> Vec<String> {
            args.iter()
                .map(|arg| arg.to_string_lossy().into_owned())
                .collect()
        };
        let args = render(
            build_bwrap_args(
                &session_dir,
                false,
                "python3",
                "snippet.py",
                Some(path_value.as_os_str()),
            )
            .unwrap(),
        );

        // Lifecycle and namespace flags are always present.
        for flag in [
            "--die-with-parent",
            "--unshare-user-try",
            "--unshare-pid",
            "--new-session",
            "--unshare-ipc",
            "--unshare-uts",
            "--unshare-cgroup-try",
        ] {
            assert!(args.contains(&flag.to_owned()), "{flag} missing: {args:?}");
        }

        // The network namespace is cut unless the kernel allows network.
        assert!(
            args.contains(&"--unshare-net".to_owned()),
            "--unshare-net missing: {args:?}"
        );
        let networked = render(
            build_bwrap_args(
                &session_dir,
                true,
                "python3",
                "snippet.py",
                Some(path_value.as_os_str()),
            )
            .unwrap(),
        );
        assert!(
            !networked.contains(&"--unshare-net".to_owned()),
            "--unshare-net must be absent when network is allowed: {networked:?}"
        );
        // The user-namespace attempt survives the networked variant too, so
        // unprivileged callers keep the full namespace set either way.
        assert!(
            networked.contains(&"--unshare-user-try".to_owned()),
            "--unshare-user-try missing: {networked:?}"
        );

        // System interpreter prefixes are bound read-only exactly when they
        // exist on this host.
        for prefix in ["/usr", "/bin", "/lib", "/lib64"] {
            let expected = Path::new(prefix).exists();
            let bound = args.windows(3).any(|window| {
                window[0] == "--ro-bind" && window[1] == prefix && window[2] == prefix
            });
            assert_eq!(bound, expected, "ro-bind mismatch for {prefix}");
        }
        let alternatives_bound = |argv: &[String]| {
            argv.windows(3).any(|window| {
                window[0] == "--ro-bind-try"
                    && window[1] == "/etc/alternatives"
                    && window[2] == "/etc/alternatives"
            })
        };
        assert!(alternatives_bound(&args), "{args:?}");
        assert!(alternatives_bound(&networked), "{networked:?}");
        for path in NETWORK_READ_ONLY_MOUNTS {
            let bound = |argv: &[String]| {
                argv.windows(3).any(|window| {
                    window[0] == "--ro-bind-try" && window[1] == *path && window[2] == *path
                })
            };
            assert!(
                !bound(&args),
                "{path} leaked with network disabled: {args:?}"
            );
            assert!(bound(&networked), "{path} missing: {networked:?}");
        }
        for argv in [&args, &networked] {
            assert!(
                !argv.windows(3).any(|window| {
                    matches!(window[0].as_str(), "--ro-bind" | "--ro-bind-try")
                        && matches!(window[1].as_str(), "/etc" | "/etc/ssl")
                }),
                "an over-broad host configuration mount was emitted: {argv:?}"
            );
        }

        // The session directory is writable at /work and becomes the cwd.
        let canonical = std::fs::canonicalize(&session_dir).unwrap();
        let bind_index = args
            .iter()
            .position(|arg| arg == "--bind")
            .expect("--bind missing");
        assert_eq!(args[bind_index + 1], canonical.display().to_string());
        assert_eq!(args[bind_index + 2], "/work");
        let chdir_index = args
            .iter()
            .position(|arg| arg == "--chdir")
            .expect("--chdir missing");
        assert_eq!(args[chdir_index + 1], "/work");
        // `/tmp` is a tmpfs bounded to 64 MiB; `--size` applies to the next
        // `--tmpfs` only, so it must directly precede the mount.
        assert!(
            args.windows(4).any(|w| w[0] == "--size"
                && w[1] == "67108864"
                && w[2] == "--tmpfs"
                && w[3] == "/tmp"),
            "bounded --tmpfs /tmp missing: {args:?}"
        );
        assert!(args.windows(2).any(|w| w[0] == "--proc" && w[1] == "/proc"));
        assert!(args.windows(2).any(|w| w[0] == "--dev" && w[1] == "/dev"));

        // The argv ends with the terminator, interpreter, and snippet name.
        let terminator = args
            .iter()
            .position(|arg| arg == "--")
            .expect("-- terminator missing");
        assert_eq!(
            args[terminator + 1..].to_vec(),
            vec![
                normalized_absolute_path(&bin.join("python3"))
                    .unwrap()
                    .display()
                    .to_string(),
                "snippet.py".to_owned()
            ]
        );
    }

    #[test]
    fn build_bwrap_args_drops_caps_bounds_tmpfs_and_fails_closed() {
        let directory = tempdir().unwrap();
        let session_dir = directory.path().join("session");
        let bin = directory.path().join("runtime-bin");
        std::fs::create_dir(&session_dir).unwrap();
        std::fs::create_dir(&bin).unwrap();
        write_interpreter_stub(&bin.join("python3"), 0o755);
        let path_value = std::env::join_paths([bin.as_os_str()]).unwrap();
        let args: Vec<String> = build_bwrap_args(
            &session_dir,
            false,
            "python3",
            "snippet.py",
            Some(path_value.as_os_str()),
        )
        .unwrap()
        .iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();

        // Every ambient Linux capability is dropped inside the sandbox.
        assert!(
            args.windows(2)
                .any(|w| w[0] == "--cap-drop" && w[1] == "ALL"),
            "--cap-drop ALL missing: {args:?}"
        );
        assert!(
            args.contains(&"--unshare-cgroup-try".to_owned()),
            "--unshare-cgroup-try missing: {args:?}"
        );
        // `/tmp` is bounded to 64 MiB; `--size` applies to the next
        // `--tmpfs` only, so it must directly precede the mount.
        assert!(
            args.windows(4).any(|w| {
                w[0] == "--size" && w[1] == "67108864" && w[2] == "--tmpfs" && w[3] == "/tmp"
            }),
            "bounded --tmpfs /tmp missing: {args:?}"
        );

        // A session directory that cannot be canonicalized fails closed
        // instead of binding an unverifiable path.
        let missing = directory.path().join("missing-session");
        assert!(
            build_bwrap_args(
                &missing,
                false,
                "python3",
                "snippet.py",
                Some(path_value.as_os_str()),
            )
            .is_err(),
            "a missing session directory must fail closed"
        );
    }

    #[cfg(unix)]
    #[test]
    fn build_bwrap_args_binds_a_custom_interpreter_directory_after_the_tmpfs() {
        let directory = tempdir().unwrap();
        let bin = directory.path().join("custom-bin");
        std::fs::create_dir(&bin).unwrap();
        write_interpreter_stub(&bin.join("sh"), 0o755);
        let path_value = std::env::join_paths([bin.as_os_str().to_owned()]).unwrap();
        let session_dir = directory.path().join("session");
        std::fs::create_dir(&session_dir).unwrap();
        let args: Vec<String> = build_bwrap_args(
            &session_dir,
            false,
            "sh",
            "snippet.sh",
            Some(path_value.as_os_str()),
        )
        .unwrap()
        .iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
        let canonical_bin = std::fs::canonicalize(&bin).unwrap();
        let canonical_bin = canonical_bin.display().to_string();

        let bind_index = args
            .windows(3)
            .position(|window| {
                window[0] == "--ro-bind" && window[1] == canonical_bin && window[2] == canonical_bin
            })
            .unwrap_or_else(|| panic!("interpreter --ro-bind missing: {args:?}"));
        let tmpfs_index = args
            .windows(2)
            .position(|window| window[0] == "--tmpfs" && window[1] == "/tmp")
            .expect("--tmpfs /tmp missing");
        // A custom bin directory under `/tmp` must survive the fresh tmpfs,
        // so its bind has to follow the tmpfs mount.
        assert!(
            bind_index > tmpfs_index,
            "interpreter bind must follow --tmpfs /tmp: {args:?}"
        );

        // If the custom search list no longer resolves the interpreter, the
        // wrapper fails closed instead of spawning outside the sandbox.
        let empty = directory.path().join("empty-bin");
        std::fs::create_dir(&empty).unwrap();
        let empty_path = std::env::join_paths([empty.as_os_str().to_owned()]).unwrap();
        assert!(
            build_bwrap_args(
                &session_dir,
                false,
                "sh",
                "snippet.sh",
                Some(empty_path.as_os_str()),
            )
            .is_err(),
            "an unresolvable interpreter must fail closed"
        );
    }

    #[test]
    fn is_bindable_interpreter_dir_rejects_sensitive_and_session_paths() {
        #[cfg(not(windows))]
        let workspace = Path::new("/opt/hermes-sandbox-test");
        #[cfg(windows)]
        let workspace = Path::new(r"C:\opt\hermes-sandbox-test");
        let session_dir = workspace.join(SCRATCH_DIR_NAME).join("session-id");
        let allowed = workspace.join("tools-bin");

        // Sensitive host trees are never bindable, at any depth.
        for refused in [
            "/etc",
            "/etc/nginx",
            "/etc/alternatives-impostor",
            "/root",
            "/root/.ssh",
            "/home",
            "/home/user/.venv/bin",
            "/var",
            "/var/tmp/bin",
            "/run",
            "/run/bin",
            "/proc",
            "/proc/self",
            "/sys",
            "/dev",
            "/",
            "/tmp",
            "/work",
            "/work/session",
        ] {
            assert!(
                !is_bindable_interpreter_dir(Path::new(refused), &session_dir),
                "{refused} must not be bindable"
            );
        }
        #[cfg(not(windows))]
        {
            assert!(is_system_interpreter_dir(Path::new("/etc/alternatives")));
            assert!(is_bindable_interpreter_dir(
                Path::new("/etc/alternatives"),
                &session_dir
            ));
        }
        // A component-wise near miss of a sensitive root stays bindable.
        #[cfg(not(windows))]
        assert!(is_bindable_interpreter_dir(
            Path::new("/etc-alternatives"),
            &session_dir
        ));
        #[cfg(windows)]
        assert!(is_bindable_interpreter_dir(
            Path::new(r"C:\etc-alternatives"),
            &session_dir
        ));

        // The session directory, everything beneath it, and every ancestor
        // (scratch root, workspace root, workspace parents) are refused.
        let session_child = session_dir.join("bin");
        let scratch = workspace.join(SCRATCH_DIR_NAME);
        for refused in [
            session_dir.as_path(),
            session_child.as_path(),
            scratch.as_path(),
            workspace,
            Path::new("/"),
        ] {
            assert!(
                !is_bindable_interpreter_dir(refused, &session_dir),
                "{} must not be bindable",
                refused.display()
            );
        }
        // A sibling of the session directory stays bindable.
        assert!(is_bindable_interpreter_dir(&allowed, &session_dir));
    }

    #[cfg(unix)]
    #[test]
    fn build_bwrap_args_refuses_interpreter_directories_inside_the_session_tree() {
        use std::os::unix::fs::symlink;

        let directory = tempdir().unwrap();
        let workspace = directory.path().join("workspace");
        let session_dir = workspace.join(SCRATCH_DIR_NAME).join("session-id");
        std::fs::create_dir_all(&session_dir).unwrap();

        // A search-list directory inside the session directory is never
        // bound, even though the interpreter resolves there.
        let inside_bin = session_dir.join("bin");
        std::fs::create_dir(&inside_bin).unwrap();
        write_interpreter_stub(&inside_bin.join("sh"), 0o755);
        let inside_path = std::env::join_paths([inside_bin.as_os_str().to_owned()]).unwrap();
        assert!(
            build_bwrap_args(
                &session_dir,
                false,
                "sh",
                "snippet.sh",
                Some(inside_path.as_os_str()),
            )
            .is_err(),
            "an interpreter inside the session directory must fail closed"
        );

        // A symlinked interpreter whose canonical target sits in the
        // workspace root - an ancestor of the session directory - is refused
        // by its real location, not by its spelling.
        let bin = directory.path().join("custom-bin");
        std::fs::create_dir(&bin).unwrap();
        write_interpreter_stub(&workspace.join("sh"), 0o755);
        symlink(workspace.join("sh"), bin.join("sh")).unwrap();
        let link_path = std::env::join_paths([bin.as_os_str().to_owned()]).unwrap();
        assert!(
            build_bwrap_args(
                &session_dir,
                false,
                "sh",
                "snippet.sh",
                Some(link_path.as_os_str()),
            )
            .is_err(),
            "a symlinked interpreter into the workspace root must fail closed"
        );
    }

    /// Read back one environment entry from a [`Command`] built by
    /// [`build_interpreter_command`], so tests can assert the `PATH` the
    /// sandboxed child actually resolves with.
    #[cfg(unix)]
    fn command_env(command: &Command, key: &str) -> Option<String> {
        command
            .as_std()
            .get_envs()
            .find(|(name, _)| name.to_string_lossy() == key)
            .and_then(|(_, value)| value)
            .map(|value| value.to_string_lossy().into_owned())
    }

    /// Build the `bwrap` argv for `interpreter` on `path_value` and render it
    /// as strings for assertions.
    #[cfg(unix)]
    fn rendered_bwrap_args(session_dir: &Path, interpreter_path: &OsStr) -> Vec<String> {
        build_bwrap_args(
            session_dir,
            false,
            "sh",
            "snippet.sh",
            Some(interpreter_path),
        )
        .unwrap()
        .iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect()
    }

    /// Build the sandboxed interpreter command for `path_value`; the `bwrap`
    /// binary itself is never spawned by these unit tests.
    #[cfg(unix)]
    fn sandboxed_command(session_dir: &Path, interpreter_path: &OsStr) -> Command {
        build_interpreter_command(
            CodeLanguage::Sh,
            "snippet.sh",
            session_dir,
            &BTreeMap::new(),
            Some(interpreter_path),
            false,
            Some(&SandboxSpec {
                binary: PathBuf::from("bwrap"),
                allow_network: false,
            }),
        )
        .unwrap()
    }

    #[cfg(unix)]
    #[test]
    fn build_bwrap_args_binds_a_symlinked_interpreter_target_after_the_tmpfs() {
        use std::os::unix::fs::symlink;

        let directory = tempdir().unwrap();
        let bin = directory.path().join("custom-bin");
        let runtime = directory.path().join("custom-real");
        std::fs::create_dir(&bin).unwrap();
        std::fs::create_dir(&runtime).unwrap();
        write_interpreter_stub(&runtime.join("sh"), 0o755);
        // A search-list directory that holds only a symlink to the real
        // interpreter: binding just `custom-bin` would leave the target
        // directory absent inside the sandbox.
        symlink(runtime.join("sh"), bin.join("sh")).unwrap();
        let path_value = std::env::join_paths([bin.as_os_str().to_owned()]).unwrap();
        let session_dir = directory.path().join("session");
        std::fs::create_dir(&session_dir).unwrap();
        let args = rendered_bwrap_args(&session_dir, path_value.as_os_str());
        let tmpfs_index = args
            .windows(2)
            .position(|window| window[0] == "--tmpfs" && window[1] == "/tmp")
            .expect("--tmpfs /tmp missing");

        // Both the search-list directory and the symlink target's directory
        // are bound read-only, each exactly once, after the fresh tmpfs.
        for source in [&bin, &runtime] {
            let canonical = std::fs::canonicalize(source).unwrap();
            let canonical = canonical.display().to_string();
            let destinations: Vec<usize> = args
                .windows(3)
                .enumerate()
                .filter(|(_, window)| window[0] == "--ro-bind" && window[2] == canonical)
                .map(|(index, _)| index)
                .collect();
            assert_eq!(
                destinations.len(),
                1,
                "expected exactly one --ro-bind destination {canonical}: {args:?}"
            );
            assert_eq!(
                args[destinations[0] + 1],
                canonical,
                "the bind source must be the canonical directory {canonical}: {args:?}"
            );
            assert!(
                destinations[0] > tmpfs_index,
                "the bind for {canonical} must follow --tmpfs /tmp: {args:?}"
            );
        }

        // An exact bound `/tmp/...` search-list directory remains reachable.
        let canonical_bin = std::fs::canonicalize(&bin).unwrap();
        let expected_path = canonical_bin.display().to_string();
        assert_eq!(
            command_env(
                &sandboxed_command(&session_dir, path_value.as_os_str()),
                "PATH"
            ),
            Some(expected_path)
        );
    }

    #[cfg(unix)]
    #[test]
    fn build_bwrap_args_binds_every_interpreter_symlink_parent() {
        use std::os::unix::fs::symlink;

        let directory = tempdir().unwrap();
        let bin = directory.path().join("custom-bin");
        let intermediate = directory.path().join("intermediate");
        let runtime = directory.path().join("runtime");
        for path in [&bin, &intermediate, &runtime] {
            std::fs::create_dir(path).unwrap();
        }
        write_interpreter_stub(&runtime.join("sh"), 0o755);
        symlink(runtime.join("sh"), intermediate.join("sh")).unwrap();
        symlink(intermediate.join("sh"), bin.join("sh")).unwrap();
        let path_value = std::env::join_paths([bin.as_os_str().to_owned()]).unwrap();
        let session_dir = directory.path().join("session");
        std::fs::create_dir(&session_dir).unwrap();

        let args = rendered_bwrap_args(&session_dir, path_value.as_os_str());
        for source in [&bin, &intermediate, &runtime] {
            let canonical = std::fs::canonicalize(source).unwrap();
            let canonical = canonical.display().to_string();
            let destinations = args
                .windows(3)
                .filter(|window| window[0] == "--ro-bind" && window[2] == canonical)
                .count();
            assert_eq!(
                destinations, 1,
                "expected one bind for {canonical}: {args:?}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn build_bwrap_args_normalizes_a_dotted_custom_path_entry_everywhere() {
        let directory = tempdir().unwrap();
        let base = directory.path().join("a");
        let bin = base.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        // The `..` component only resolves on the host because `unused`
        // exists there; the sandbox's fresh `/tmp` tmpfs never creates it.
        std::fs::create_dir(base.join("unused")).unwrap();
        write_interpreter_stub(&bin.join("sh"), 0o755);
        let dotted = base.join("unused").join("..").join("bin");
        assert!(
            dotted.to_string_lossy().contains(".."),
            "fixture must be dotted"
        );
        let path_value = std::env::join_paths([dotted.as_os_str()]).unwrap();
        let session_dir = directory.path().join("session");
        std::fs::create_dir(&session_dir).unwrap();

        let normalized_bin = std::fs::canonicalize(&bin).unwrap();
        let normalized_bin = normalized_bin.display().to_string();
        let args = rendered_bwrap_args(&session_dir, path_value.as_os_str());
        assert!(
            !args
                .iter()
                .any(|arg| arg.contains("unused") || arg.contains("..")),
            "the bwrap argv must not keep the host-only `..` spelling: {args:?}"
        );
        let tmpfs_index = args
            .windows(2)
            .position(|window| window[0] == "--tmpfs" && window[1] == "/tmp")
            .expect("--tmpfs /tmp missing");
        let bind_index = args
            .windows(3)
            .position(|window| {
                window[0] == "--ro-bind"
                    && window[1] == normalized_bin
                    && window[2] == normalized_bin
            })
            .unwrap_or_else(|| panic!("normalized interpreter --ro-bind missing: {args:?}"));
        assert!(
            bind_index > tmpfs_index,
            "the normalized interpreter bind must follow --tmpfs /tmp: {args:?}"
        );

        // The child `PATH` carries the same normalized spelling as the exact
        // bind, including a bound `/tmp/...` destination, and never the
        // host-only `..` spelling.
        assert_eq!(
            command_env(
                &sandboxed_command(&session_dir, path_value.as_os_str()),
                "PATH"
            ),
            Some(normalized_bin)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn os_isolation_status_reports_resolved_paths_and_unavailable_reasons() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir().unwrap();
        // The temp root is an ancestor of the pinned parent, so pin its mode
        // instead of inheriting a group-writable directory from the umask.
        std::fs::set_permissions(directory.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
        let bin = directory.path().join("bin");
        std::fs::create_dir(&bin).unwrap();
        // Explicit mode so the pinned-binary parent check never depends on
        // the process umask.
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        let binary = bin.join("bwrap");
        write_interpreter_stub(&binary, 0o755);
        let path_value = std::env::join_paths([bin.as_os_str().to_owned()]).unwrap();

        // A fake executable `bwrap` in a writable tempdir is rejected
        // fail-closed: the tempdir is not a trusted system binary directory.
        let rejected = os_isolation_status_on(None, Some(path_value.as_os_str()));
        assert!(!rejected.available, "{}", rejected.reason);
        assert_eq!(rejected.binary, None);
        assert!(rejected.reason.contains("trusted system binary directory"));

        // Even mixed with a genuine trusted directory, the tempdir fake is
        // never selected: whatever resolves comes from the trusted entry.
        let mixed =
            std::env::join_paths([bin.as_os_str().to_owned(), OsString::from("/usr/bin")]).unwrap();
        let discovered = os_isolation_status_on(None, Some(mixed.as_os_str()));
        assert_ne!(
            discovered.binary,
            Some(binary.clone()),
            "{}",
            discovered.reason
        );
        if let Some(found) = discovered.binary.clone() {
            assert!(
                TRUSTED_SYSTEM_BIN_DIRS
                    .iter()
                    .any(|trusted| found == Path::new(trusted).join("bwrap")),
                "resolved binary {found:?} must come from a trusted system binary directory"
            );
            assert!(is_trusted_system_file(&found));
        }

        let missing_path = os_isolation_status_on(None, None);
        assert!(!missing_path.available);
        assert_eq!(missing_path.binary, None);
        assert!(missing_path.reason.contains("PATH is unset"));

        let kernel = kernel(&directory)
            .with_interpreter_path(Some(path_value))
            .with_sandbox_binary(Some(binary.clone()));
        let pinned = kernel.os_isolation_status();
        assert!(pinned.available);
        assert_eq!(pinned.binary, Some(binary));
        assert!(pinned.reason.contains("configured"));

        let missing = directory.path().join("missing-bwrap");
        let invalid = os_isolation_status_on(Some(&missing), None);
        assert!(!invalid.available);
        assert_eq!(invalid.binary, None);
        assert!(invalid.reason.contains("configured"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn trusted_system_file_verification_rejects_untrusted_chains() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};

        let directory = tempdir().unwrap();
        // Explicit modes so the fixtures never depend on the process umask.
        std::fs::set_permissions(directory.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
        let mid = directory.path().join("mid");
        std::fs::create_dir(&mid).unwrap();
        std::fs::set_permissions(&mid, std::fs::Permissions::from_mode(0o755)).unwrap();
        let binary = mid.join("bwrap");
        write_interpreter_stub(&binary, 0o755);
        let owner_uid = std::fs::symlink_metadata(&binary).unwrap().uid();

        // A clean chain (relative to the tempdir anchor) with the real
        // owner uid verifies.
        assert!(is_trusted_system_file_for_uid(
            directory.path(),
            &binary,
            owner_uid
        ));

        // A chain entry owned by any other uid is rejected.
        assert!(!is_trusted_system_file_for_uid(
            directory.path(),
            &binary,
            owner_uid.wrapping_add(1)
        ));

        // Group- or world-writable entries anywhere in the chain are
        // rejected, as is the binary itself.
        for target in [directory.path().to_path_buf(), mid.clone(), binary.clone()] {
            for loose in [0o775, 0o777, 0o666] {
                std::fs::set_permissions(&target, std::fs::Permissions::from_mode(loose)).unwrap();
                assert!(
                    !is_trusted_system_file_for_uid(directory.path(), &binary, owner_uid),
                    "mode {loose:o} on {} must be rejected",
                    target.display()
                );
            }
            std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o755)).unwrap();
        }

        // A symlink at any chain position - including the binary itself -
        // is rejected even when its target is perfectly trustworthy.
        let link = directory.path().join("link");
        symlink(&mid, &link).unwrap();
        assert!(!is_trusted_system_file_for_uid(
            directory.path(),
            &link.join("bwrap"),
            owner_uid
        ));
        let mid_link = mid.join("bwrap-link");
        symlink(&binary, &mid_link).unwrap();
        assert!(!is_trusted_system_file_for_uid(
            directory.path(),
            &mid_link,
            owner_uid
        ));

        // Non-executable or non-file finals are rejected, as are missing
        // entries and paths outside the chain root.
        let plain = mid.join("plain");
        std::fs::write(&plain, b"not executable\n").unwrap();
        std::fs::set_permissions(&plain, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(!is_trusted_system_file_for_uid(
            directory.path(),
            &plain,
            owner_uid
        ));
        let nested_dir = mid.join("nested");
        std::fs::create_dir(&nested_dir).unwrap();
        std::fs::set_permissions(&nested_dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(!is_trusted_system_file_for_uid(
            directory.path(),
            &nested_dir,
            owner_uid
        ));
        let missing = mid.join("missing");
        assert!(!is_trusted_system_file_for_uid(
            directory.path(),
            &missing,
            owner_uid
        ));
        let sibling = directory.path().join("sibling-bwrap");
        write_interpreter_stub(&sibling, 0o755);
        assert!(!is_trusted_system_file_for_uid(&mid, &sibling, owner_uid));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn trusted_system_discovery_matches_only_verified_trusted_directories() {
        let directory = tempdir().unwrap();
        let bin = directory.path().join("bin");
        std::fs::create_dir(&bin).unwrap();
        let binary = bin.join("bwrap");
        write_interpreter_stub(&binary, 0o755);

        // No `PATH` at all fails closed.
        assert_eq!(resolve_trusted_system_binary("bwrap", None), None);

        // Attacker-writable spellings - a tempdir, a `$HOME`-style local
        // bin, an empty entry, and relative entries - never resolve, even
        // when they hold an executable `bwrap`.
        for path_value in [
            std::env::join_paths([bin.as_os_str().to_owned()]).unwrap(),
            std::env::join_paths([
                directory.path().join(".local/bin").into_os_string(),
                bin.as_os_str().to_owned(),
            ])
            .unwrap(),
            std::env::join_paths([OsString::new(), bin.as_os_str().to_owned()]).unwrap(),
            std::env::join_paths([OsString::from("."), OsString::from("bin")]).unwrap(),
        ] {
            let resolved = resolve_trusted_system_binary("bwrap", Some(path_value.as_os_str()));
            assert_ne!(
                resolved,
                Some(binary.clone()),
                "the fake tempdir bwrap must never be selected via {path_value:?}"
            );
            if let Some(found) = resolved {
                assert!(
                    TRUSTED_SYSTEM_BIN_DIRS
                        .iter()
                        .any(|trusted| found == Path::new(trusted).join("bwrap")),
                    "resolved binary {found:?} must come from a trusted system binary directory"
                );
            }
        }

        // A `PATH` entry that merely starts like a trusted directory - or
        // escapes it with `..` - never matches the trusted set.
        for lookalike in [
            "/usr/binx",
            "/usr/bin/../bin",
            "/usr/local/binaries",
            "/sbin2",
        ] {
            let path_value = std::env::join_paths([OsString::from(lookalike)]).unwrap();
            assert_ne!(
                resolve_trusted_system_binary("bwrap", Some(path_value.as_os_str())),
                Some(Path::new(lookalike).join("bwrap")),
                "lookalike directory {lookalike} must never match the trusted set"
            );
        }

        // A trusted directory on the `PATH` resolves only when its full
        // chain verification holds, which is host state; assert the
        // invariant instead of the outcome.
        let path_value = std::env::join_paths([OsString::from("/usr/bin")]).unwrap();
        if let Some(found) = resolve_trusted_system_binary("bwrap", Some(path_value.as_os_str())) {
            assert_eq!(found, Path::new("/usr/bin/bwrap"));
            assert!(is_trusted_system_file(&found));
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn invalid_pinned_sandbox_never_falls_back_to_path() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir().unwrap();
        std::fs::set_permissions(directory.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
        let bin = directory.path().join("bin");
        std::fs::create_dir(&bin).unwrap();
        write_interpreter_stub(&bin.join("sh"), 0o755);
        write_interpreter_stub(&bin.join("bwrap"), 0o755);
        let path_value = std::env::join_paths([bin.as_os_str().to_owned()]).unwrap();
        let kernel = kernel(&directory)
            .with_interpreter_path(Some(path_value))
            .with_sandbox_binary(Some(directory.path().join("missing-pinned-bwrap")));

        let error = kernel
            .execute(request(CodeLanguage::Sh, "echo never-runs"))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        assert!(
            error
                .to_string()
                .contains("configured OS-level sandbox binary"),
            "{error}"
        );
        assert_eq!(kernel.active_session_count(), 0);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn pinned_sandbox_binary_trust_verification_rejects_untrusted_paths() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let directory = tempdir().unwrap();
        // The temp root is an ancestor of the pinned parent. Pin its mode so
        // a permissive umask cannot turn the clean fixture into a refusal.
        std::fs::set_permissions(directory.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
        let bin = directory.path().join("bin");
        std::fs::create_dir(&bin).unwrap();
        // Explicit modes so the fixtures never depend on the process umask.
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        let binary = bin.join("bwrap");
        write_interpreter_stub(&binary, 0o755);

        // A clean pinned binary (absolute, real executable regular file,
        // private parent, coherent ownership) is honored.
        assert_eq!(
            resolve_supported_sandbox_binary(Some(&binary), None),
            Some(binary.clone())
        );

        // A relative spelling can never be pinned.
        assert_eq!(
            resolve_supported_sandbox_binary(Some(Path::new("bwrap")), None),
            None
        );

        // Missing entries, directories, and non-executable files all fail.
        assert_eq!(
            resolve_supported_sandbox_binary(Some(&directory.path().join("missing-bwrap")), None),
            None
        );
        assert_eq!(resolve_supported_sandbox_binary(Some(&bin), None), None);
        let plain = bin.join("plain");
        std::fs::write(&plain, b"not executable\n").unwrap();
        std::fs::set_permissions(&plain, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert_eq!(resolve_supported_sandbox_binary(Some(&plain), None), None);

        // A symlinked leaf is rejected even when its target is trustworthy.
        let leaf_link = bin.join("bwrap-link");
        symlink(&binary, &leaf_link).unwrap();
        assert_eq!(
            resolve_supported_sandbox_binary(Some(&leaf_link), None),
            None
        );

        // A symlinked ancestor is rejected: the pinned spelling must not be
        // redirected into a different subtree.
        let dir_link = directory.path().join("bin-link");
        symlink(&bin, &dir_link).unwrap();
        assert_eq!(
            resolve_supported_sandbox_binary(Some(&dir_link.join("bwrap")), None),
            None
        );

        // A `..` component in the pinned spelling is rejected outright.
        let dotted = bin.join("..").join("bin").join("bwrap");
        assert_eq!(resolve_supported_sandbox_binary(Some(&dotted), None), None);

        // A group- or world-writable immediate parent can have the binary
        // swapped or reordered by another principal and is rejected.
        for loose in [0o775, 0o777] {
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(loose)).unwrap();
            assert_eq!(
                resolve_supported_sandbox_binary(Some(&binary), None),
                None,
                "parent mode {loose:o} must be rejected"
            );
        }
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();

        // A group- or world-writable binary itself is rejected too.
        for loose in [0o775, 0o777] {
            std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(loose)).unwrap();
            assert_eq!(
                resolve_supported_sandbox_binary(Some(&binary), None),
                None,
                "binary mode {loose:o} must be rejected"
            );
        }
        std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o755)).unwrap();

        // Whenever a pinned binary is honored, the status reports it as
        // available with the configured reason (host-state invariant instead
        // of outcome).
        if let Some(found) = resolve_supported_sandbox_binary(Some(&binary), None) {
            assert_eq!(found, binary);
            let status = os_isolation_status_on(Some(&found), None);
            assert!(status.available, "{}", status.reason);
            assert!(status.reason.contains("configured"));
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn pinned_sandbox_ownership_requires_euid_and_rejects_root_below_nonroot_parent() {
        let euid = 1_000;
        let foreign_uid = 1_001;
        assert!(pinned_sandbox_owners_are_trusted(euid, euid, euid));
        assert!(pinned_sandbox_owners_are_trusted(
            TRUSTED_SYSTEM_OWNER_UID,
            TRUSTED_SYSTEM_OWNER_UID,
            euid
        ));
        assert!(pinned_sandbox_owners_are_trusted(
            euid,
            TRUSTED_SYSTEM_OWNER_UID,
            euid
        ));
        assert!(
            !pinned_sandbox_owners_are_trusted(TRUSTED_SYSTEM_OWNER_UID, euid, euid),
            "a root-owned binary in a non-root-owned parent must never be trusted"
        );
        assert!(!pinned_sandbox_owners_are_trusted(foreign_uid, euid, euid));
        assert!(!pinned_sandbox_owners_are_trusted(euid, foreign_uid, euid));
        assert!(!pinned_sandbox_owners_are_trusted(
            TRUSTED_SYSTEM_OWNER_UID,
            foreign_uid,
            euid
        ));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn pinned_sandbox_binary_rejects_writable_ancestors_above_parent() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir().unwrap();
        // The temp root is the ancestor above the fixture ancestor; pin it so
        // the first trust assertion is not rejected by the process umask.
        std::fs::set_permissions(directory.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
        let ancestor = directory.path().join("ancestor");
        let bin = ancestor.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        for path in [&ancestor, &bin] {
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let binary = bin.join("bwrap");
        write_interpreter_stub(&binary, 0o755);
        assert!(is_trusted_pinned_sandbox_binary(&binary));

        for mode in [0o775, 0o777] {
            std::fs::set_permissions(&ancestor, std::fs::Permissions::from_mode(mode)).unwrap();
            assert!(
                !is_trusted_pinned_sandbox_binary(&binary),
                "ancestor mode {mode:o} must be rejected"
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn pinned_sandbox_binary_symlink_leaf_fails_closed_end_to_end() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let directory = tempdir().unwrap();
        std::fs::set_permissions(directory.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
        let bin = directory.path().join("bin");
        std::fs::create_dir(&bin).unwrap();
        write_interpreter_stub(&bin.join("sh"), 0o755);
        write_interpreter_stub(&bin.join("bwrap"), 0o755);
        let leaf_link = bin.join("bwrap-link");
        symlink(bin.join("bwrap"), &leaf_link).unwrap();
        let path_value = std::env::join_paths([bin.as_os_str().to_owned()]).unwrap();
        let kernel = kernel(&directory)
            .with_interpreter_path(Some(path_value))
            .with_sandbox_binary(Some(leaf_link));

        let error = kernel
            .execute(request(CodeLanguage::Sh, "echo never-runs"))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        assert!(
            error
                .to_string()
                .contains("configured OS-level sandbox binary"),
            "{error}"
        );
        assert_eq!(kernel.active_session_count(), 0);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn require_os_isolation_fails_closed_without_a_sandbox_binary() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir().unwrap();
        std::fs::set_permissions(directory.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
        let bin = directory.path().join("bin");
        std::fs::create_dir(&bin).unwrap();
        write_interpreter_stub(&bin.join("sh"), 0o755);
        let path_value = std::env::join_paths([bin.as_os_str().to_owned()]).unwrap();
        let kernel = CodeExecutionKernel::new(
            directory.path(),
            KernelLimits {
                require_os_isolation: true,
                ..KernelLimits::default()
            },
        )
        .unwrap()
        .with_interpreter_path(Some(path_value))
        .with_sandbox_binary(Some(directory.path().join("missing-sandbox")));

        let error = kernel
            .execute(request(CodeLanguage::Sh, "echo never-runs"))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        assert!(
            error
                .to_string()
                .contains("OS-level sandbox isolation requested"),
            "{error}"
        );
        // The failure happened before any session directory was created.
        assert_eq!(kernel.active_session_count(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn cleanup_resolves_a_symlinked_anchor_but_never_tail_components() {
        use std::os::unix::fs::{MetadataExt, symlink};

        let directory = tempdir().unwrap();
        let real_anchor = directory.path().join("real-anchor");
        let real_parent = real_anchor.join("sub");
        std::fs::create_dir_all(real_parent.join("root")).unwrap();
        let anchor_link = directory.path().join("anchor-link");
        symlink(&real_anchor, &anchor_link).unwrap();

        let (parent_fd, name) =
            open_root_parent_below_anchor(&anchor_link, Path::new("sub/root")).unwrap();
        let actual_parent = fstat(&parent_fd).unwrap();
        let expected_parent = std::fs::symlink_metadata(&real_parent).unwrap();
        assert_eq!(
            i128::from(actual_parent.st_dev),
            i128::from(expected_parent.dev())
        );
        assert_eq!(
            i128::from(actual_parent.st_ino),
            i128::from(expected_parent.ino())
        );
        assert_eq!(name.as_os_str(), OsStr::new("root"));

        let tail_link = real_anchor.join("tail-link");
        symlink(&real_parent, &tail_link).unwrap();
        assert!(open_root_parent_below_anchor(&anchor_link, Path::new("tail-link/root")).is_none());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn no_proc_root_repair_uses_the_actual_absolute_parent() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};

        let directory = tempdir().unwrap();
        let parent = directory.path().join("private-parent");
        let root = parent.join("root");
        std::fs::create_dir(&parent).unwrap();
        std::fs::create_dir(&root).unwrap();
        std::fs::set_permissions(&parent, std::fs::Permissions::from_mode(0o700)).unwrap();
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o000)).unwrap();

        let (parent_fd, name) = open_absolute_root_parent(&root).unwrap();
        let actual_parent = fstat(&parent_fd).unwrap();
        let expected_parent = std::fs::symlink_metadata(&parent).unwrap();
        assert_eq!(
            i128::from(actual_parent.st_dev),
            i128::from(expected_parent.dev())
        );
        assert_eq!(
            i128::from(actual_parent.st_ino),
            i128::from(expected_parent.ino())
        );
        assert_eq!(name.as_os_str(), OsStr::new("root"));

        let repaired = open_unreadable_dir_without_proc(
            parent_fd.as_fd(),
            name.as_os_str(),
            Mode::from_raw_mode(0o700),
        )
        .expect("the 0o000 root must be repaired through its real parent fd");
        assert_eq!(fstat(&repaired).unwrap().st_mode & 0o777, 0o700);
        drop(repaired);
        assert_eq!(
            std::fs::symlink_metadata(&root)
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o700
        );
    }

    #[cfg(unix)]
    #[test]
    fn permission_restore_does_not_follow_a_root_symlink() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let directory = tempdir().unwrap();
        let outside = directory.path().join("outside");
        let nested = outside.join("nested");
        std::fs::create_dir(&outside).unwrap();
        std::fs::create_dir(&nested).unwrap();
        std::fs::set_permissions(&outside, std::fs::Permissions::from_mode(0o500)).unwrap();
        std::fs::set_permissions(&nested, std::fs::Permissions::from_mode(0o000)).unwrap();
        let root = directory.path().join("root-link");
        symlink(&outside, &root).unwrap();

        restore_owner_permissions_no_follow(&root);

        let outside_mode = std::fs::symlink_metadata(&outside)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        let nested_mode = std::fs::symlink_metadata(&nested)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        std::fs::set_permissions(&nested, std::fs::Permissions::from_mode(0o700)).unwrap();
        std::fs::set_permissions(&outside, std::fs::Permissions::from_mode(0o700)).unwrap();
        assert_eq!(outside_mode, 0o500);
        assert_eq!(nested_mode, 0o000);
    }

    #[cfg(unix)]
    #[test]
    fn permission_restore_separates_flat_scan_cap_from_directory_budget() {
        let directory = tempdir().unwrap();
        let root = directory.path().join("root");
        std::fs::create_dir(&root).unwrap();
        for index in 0..32 {
            std::fs::write(root.join(format!("entry-{index:02}")), "x").unwrap();
        }

        // Only the root consumes directory-restoration work. A small scan cap
        // still bounds enumeration without charging those files as directories.
        assert_eq!(
            restore_owner_permissions_no_follow_bounded(&root, 100, 5),
            1
        );
        assert_eq!(
            std::fs::read_dir(&root).unwrap().count(),
            27,
            "the capped batch must unlink flat entries to make forward progress"
        );
        assert_eq!(
            restore_owner_permissions_no_follow_bounded(&root, 100, 100),
            1
        );
        assert_eq!(std::fs::read_dir(&root).unwrap().count(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn permission_restore_non_directory_entries_do_not_starve_revoked_directories() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir().unwrap();
        let root = directory.path().join("root");
        std::fs::create_dir(&root).unwrap();
        for index in 0..32 {
            std::fs::write(root.join(format!("entry-{index:02}")), "x").unwrap();
        }
        let mut locked = Vec::new();
        for index in 0..4 {
            let branch = root.join(format!("branch-{index:02}"));
            std::fs::create_dir(&branch).unwrap();
            std::fs::set_permissions(&branch, std::fs::Permissions::from_mode(0o000)).unwrap();
            locked.push(branch);
        }

        assert_eq!(restore_owner_permissions_no_follow_bounded(&root, 8, 64), 5);
        for branch in locked {
            assert_eq!(
                std::fs::symlink_metadata(branch)
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777,
                0o700
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn permission_restore_does_not_follow_a_child_symlink() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let directory = tempdir().unwrap();
        let outside = directory.path().join("outside");
        let nested = outside.join("nested");
        std::fs::create_dir(&outside).unwrap();
        std::fs::create_dir(&nested).unwrap();
        std::fs::set_permissions(&outside, std::fs::Permissions::from_mode(0o500)).unwrap();
        std::fs::set_permissions(&nested, std::fs::Permissions::from_mode(0o000)).unwrap();
        let root = directory.path().join("root");
        std::fs::create_dir(&root).unwrap();
        symlink(&outside, root.join("outside-link")).unwrap();

        restore_owner_permissions_no_follow(&root);

        let outside_mode = std::fs::symlink_metadata(&outside)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        let nested_mode = std::fs::symlink_metadata(&nested)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        std::fs::set_permissions(&nested, std::fs::Permissions::from_mode(0o700)).unwrap();
        std::fs::set_permissions(&outside, std::fs::Permissions::from_mode(0o700)).unwrap();
        assert_eq!(outside_mode, 0o500);
        assert_eq!(nested_mode, 0o000);
    }

    #[cfg(unix)]
    #[test]
    fn cleanup_removes_a_wide_tree_with_many_revoked_subdirectories() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir().unwrap();
        let root = directory.path().join("root");
        std::fs::create_dir(&root).unwrap();
        let width = 256_usize;
        for index in 0..width {
            let branch = root.join(format!("branch-{index:03}"));
            std::fs::create_dir(&branch).unwrap();
            std::fs::write(branch.join("payload"), "x").unwrap();
            if index % 2 == 0 {
                std::fs::set_permissions(&branch, std::fs::Permissions::from_mode(0o000)).unwrap();
            }
        }

        remove_session_tree(&root).unwrap();
        assert!(
            !root.exists(),
            "a wide tree of 0o000 subdirectories must be removed"
        );
    }

    #[cfg(unix)]
    #[test]
    fn cleanup_after_a_capped_walk_still_removes_the_tree() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};

        let directory = tempdir().unwrap();
        let root = directory.path().join("root");
        std::fs::create_dir(&root).unwrap();
        let locked = root.join("locked");
        std::fs::create_dir(&locked).unwrap();
        std::fs::write(locked.join("payload"), "x").unwrap();
        for index in 0..4 {
            std::fs::write(root.join(format!("entry-{index}")), "x").unwrap();
        }
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).unwrap();

        // A walk capped at the root itself counts no child, so it cannot
        // reach the revoked subdirectory; the restoration plus removal retry
        // finishes the job instead of leaving an undeletable directory behind.
        assert_eq!(restore_owner_permissions_no_follow_bounded(&root, 1, 64), 1);
        assert_eq!(
            std::fs::symlink_metadata(&locked)
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o000,
            "a walk capped before the revoked subdirectory must leave it at 0o000"
        );
        if std::fs::symlink_metadata(&locked).unwrap().uid() != 0 {
            assert!(std::fs::remove_dir_all(&root).is_err());
        }
        remove_session_tree(&root).unwrap();
        assert!(!root.exists());
    }

    #[cfg(unix)]
    #[test]
    fn capped_permission_restore_repairs_every_counted_child() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir().unwrap();
        let root = directory.path().join("root");
        std::fs::create_dir(&root).unwrap();
        let width = 16_usize;
        let branch_path = |index: usize| root.join(format!("branch-{index:02}"));
        for index in 0..width {
            let branch = branch_path(index);
            std::fs::create_dir(&branch).unwrap();
            std::fs::write(branch.join("payload"), "x").unwrap();
            std::fs::set_permissions(&branch, std::fs::Permissions::from_mode(0o000)).unwrap();
        }
        let branch_mode = |index: usize| {
            std::fs::symlink_metadata(branch_path(index))
                .map_or(0, |metadata| metadata.permissions().mode() & 0o777)
        };
        let repaired = || {
            (0..width)
                .filter(|&index| branch_mode(index) == 0o700)
                .count()
        };
        let present = || {
            (0..width)
                .filter(|&index| branch_path(index).exists())
                .count()
        };

        // The root consumes one entry slot, so the counted batch holds exactly
        // `cap - 1` directories even though the tree is wider than the bound.
        let cap = 8_usize;
        assert_eq!(
            restore_owner_permissions_no_follow_bounded(&root, cap, 64),
            cap
        );
        assert_eq!(
            repaired(),
            cap - 1,
            "every counted child must have owner permissions restored"
        );

        // Removing the repaired batch, as `remove_dir_all` does after each
        // pass, lets the next bounded pass reach fresh entries. Repeated
        // passes must keep repairing a positive batch instead of re-scanning
        // a discarded one and making no progress.
        let mut passes = 1_usize;
        while present() > 0 {
            for index in 0..width {
                if branch_mode(index) == 0o700 {
                    std::fs::remove_dir_all(branch_path(index)).unwrap();
                }
            }
            if present() == 0 {
                break;
            }
            assert!(
                restore_owner_permissions_no_follow_bounded(&root, cap, 64) > 0,
                "a bounded retry must consume its entry budget"
            );
            assert!(
                repaired() > 0,
                "a bounded retry must repair the batch it counted"
            );
            passes += 1;
            assert!(passes <= width, "bounded cleanup must converge");
        }
        assert!(passes >= 2, "the capped walk must need more than one pass");
        remove_session_tree(&root).unwrap();
        assert!(!root.exists());
    }

    #[cfg(unix)]
    #[test]
    fn scratch_guard_removes_zero_permission_subdirectories() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let (session_dir, guard) = kernel.create_session().unwrap();
        let locked = session_dir.join("locked");
        std::fs::create_dir(&locked).unwrap();
        std::fs::write(locked.join("payload"), "x").unwrap();
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).unwrap();

        drop(guard);
        assert!(
            !session_dir.exists(),
            "session directory with a 0o000 subdirectory must still be removed"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn scratch_guard_async_cleanup_waits_for_removal_and_unregister() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let (session_dir, guard) = kernel.create_session().unwrap();
        let locked = session_dir.join("locked");
        std::fs::create_dir(&locked).unwrap();
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).unwrap();

        guard.cleanup().await;

        assert!(!session_dir.exists());
        assert_eq!(kernel.active_session_count(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn scratch_guard_removes_deeply_nested_zero_permission_directories() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let (session_dir, guard) = kernel.create_session().unwrap();
        // Nest far deeper than any recursive depth bound (the previous walk
        // stopped at 64 levels) and revoke traversal on every level, so
        // removal requires restoring permissions all the way down
        // iteratively.
        let depth = 80_usize;
        let mut chain: Vec<PathBuf> = Vec::with_capacity(depth);
        let mut deep = session_dir.clone();
        for _ in 0..depth {
            deep = deep.join("d");
            std::fs::create_dir(&deep).unwrap();
            chain.push(deep.clone());
        }
        // Revoke deepest first so each chmod can still reach its target
        // through the not-yet-revoked ancestors.
        for path in chain.iter().rev() {
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o000)).unwrap();
        }

        drop(guard);
        assert!(
            !session_dir.exists(),
            "deeply nested 0o000 directories must be removed iteratively"
        );
        assert!(
            std::fs::read_dir(scratch_root(&directory))
                .unwrap()
                .next()
                .is_none(),
            "no orphaned session directory may remain under the scratch root"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn kernel_cleans_up_after_snippet_revokes_subdirectory_permissions() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let output = kernel
            .execute(request(
                CodeLanguage::Sh,
                "mkdir sub && touch sub/f && chmod 000 sub",
            ))
            .await
            .unwrap();
        assert_eq!(output.exit_code, 0, "{}", output.stderr);
        assert!(
            std::fs::read_dir(scratch_root(&directory))
                .unwrap()
                .next()
                .is_none(),
            "scratch root must be empty after the snippet revoked subdirectory permissions"
        );
    }

    #[cfg(unix)]
    #[test]
    fn kernel_shutdown_removes_sessions_with_revoked_subdirectory_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let (session_dir, _guard) = kernel.create_session().unwrap();
        let locked = session_dir.join("locked");
        std::fs::create_dir(&locked).unwrap();
        std::fs::write(locked.join("f"), "x").unwrap();
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).unwrap();

        kernel.shutdown().unwrap();
        assert!(!session_dir.exists());
        assert!(!scratch_root(&directory).exists());
    }

    #[test]
    fn two_profiles_sharing_a_workspace_get_disjoint_session_namespaces() {
        let workspace = tempdir().unwrap();
        let alpha_home = tempdir().unwrap();
        let beta_home = tempdir().unwrap();
        let alpha = kernel(&workspace).with_profile_home(alpha_home.path());
        let beta = kernel(&workspace).with_profile_home(beta_home.path());

        let alpha_namespace = alpha.profile_namespace().unwrap();
        let beta_namespace = beta.profile_namespace().unwrap();
        assert_ne!(alpha_namespace, beta_namespace);

        let (alpha_session, _alpha_guard) = alpha.create_session().unwrap();
        let (beta_session, _beta_guard) = beta.create_session().unwrap();
        assert!(
            alpha_session
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with(&alpha_namespace)
        );
        assert!(
            beta_session
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with(&beta_namespace)
        );
        assert_ne!(alpha_session, beta_session);
    }

    #[test]
    fn two_spellings_of_one_profile_share_its_namespace() {
        let workspace = tempdir().unwrap();
        let home = tempdir().unwrap();
        let direct = kernel(&workspace).with_profile_home(home.path());
        let dotted = kernel(&workspace).with_profile_home(home.path().join("."));

        assert_eq!(direct.profile_namespace(), dotted.profile_namespace());
    }

    #[test]
    fn a_kernel_without_a_profile_keeps_plain_random_session_names() {
        let workspace = tempdir().unwrap();
        let kernel = kernel(&workspace);
        assert_eq!(kernel.profile_namespace(), None);
        let (session_dir, _guard) = kernel.create_session().unwrap();
        assert!(
            !session_dir
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("profile-")
        );
    }
}
