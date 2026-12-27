//! Shell-free, bounded local process execution for command TTS/STT backends.
//!
//! Commands are always spawned with an explicit argv vector, a cleared
//! environment, piped stdio, `kill_on_drop`, and a hard deadline. Standard output
//! and standard error are read through fixed-size caps so an untrusted binary or
//! model cannot force unbounded allocation.
//!
//! Every wait is bounded, and the process group is only signalled while the group
//! leader is provably unreaped. A reaped leader frees its pid for reuse, and a
//! recycled pid that became its own group leader would turn a stale `kill(-pgid)`
//! into a signal against an unrelated process group. The runner therefore
//! observes the leader's exit with `waitid(WEXITED | WNOWAIT)`, which leaves it a
//! zombie and pins its pid, signals the group, and only then reaps.

use std::fs::OpenOptions;
use std::io::{Read as StdRead, Write as StdWrite};
use std::path::{Path, PathBuf};
use std::process::{ExitStatus, Stdio};
use std::time::Duration;

use hermes_core::{HermesError, HermesResult};
use hermes_security::Redactor;
use tempfile::{Builder as TempDirBuilder, TempDir};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;
use tokio::task::JoinHandle;
use uuid::Uuid;

/// Deadline applied while draining output after the child exits.
const DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

/// Deadline applied while reaping a killed child.
const REAP_TIMEOUT: Duration = Duration::from_secs(5);

/// Fixed read buffer used by the bounded pipe reader.
const READ_CHUNK_BYTES: usize = 8 * 1024;

/// Delay between transient `waitid` retries while observing a leader's exit.
///
/// Only the platforms with a non-reaping exit observation use it.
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
const EXIT_POLL_INTERVAL: Duration = Duration::from_millis(10);

/// Process group owned by one spawned command.
///
/// The group is signalled only while its leader is unreaped, which the runner
/// guarantees by observing the exit with `WNOWAIT` first. The leader's kernel
/// start time is recorded as well, so a signal is refused outright if the pid no
/// longer names the process this guard was created for.
struct ProcessGroupGuard {
    pgid: Option<u32>,
    leader_start: Option<u64>,
}

impl ProcessGroupGuard {
    fn new(pid: Option<u32>) -> Self {
        Self {
            pgid: pid,
            leader_start: pid.and_then(process_start_time),
        }
    }

    fn kill(&self) {
        let Some(pgid) = self.pgid else {
            return;
        };
        if let Some(expected) = self.leader_start
            && process_start_time(pgid) != Some(expected)
        {
            tracing::debug!(
                pid = pgid,
                "refusing to signal a process group whose leader was already reaped"
            );
            return;
        }
        kill_process_group(pgid);
    }

    const fn disarm(&mut self) {
        self.pgid = None;
    }
}

impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        self.kill();
    }
}

/// Kernel start time of `pid`, used to detect a recycled pid.
///
/// The value is field 22 of `/proc/<pid>/stat`, read after the command name
/// (which may itself contain spaces and parentheses). Platforms without a
/// readable `/proc` return `None`, which disables only the identity re-check:
/// the guard still relies on the unreaped-leader invariant.
fn process_start_time(pid: u32) -> Option<u64> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let (_, fields) = stat.rsplit_once(") ")?;
    fields.split_whitespace().nth(19)?.parse().ok()
}

struct AbortOnDrop<T>(JoinHandle<T>);

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

#[cfg(unix)]
fn kill_process_group(pid: u32) {
    use rustix::io::Errno;
    use rustix::process::{Pid, Signal, kill_process_group};

    if pid <= 1 {
        return;
    }
    let Some(pid) = i32::try_from(pid).ok().and_then(Pid::from_raw) else {
        return;
    };
    if let Err(error) = kill_process_group(pid, Signal::KILL)
        && error != Errno::SRCH
    {
        tracing::debug!(%error, "failed to signal command process group");
    }
}

#[cfg(not(unix))]
fn kill_process_group(_pid: u32) {}

/// What the exit observer proved about the group leader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
// A platform without the non-reaping observation constructs only
// `Unobservable`; the other verdicts stay in the match for the platforms that
// can prove them.
#[cfg_attr(
    not(all(
        unix,
        not(any(
            target_os = "cygwin",
            target_os = "horizon",
            target_os = "openbsd",
            target_os = "redox",
            target_os = "wasi",
        ))
    )),
    allow(dead_code)
)]
enum ExitObservation {
    /// The leader exited and is still an unreaped zombie, so its pid and process
    /// group id cannot have been recycled.
    Exited,
    /// The caller's deadline elapsed before the leader exited.
    TimedOut,
    /// The platform cannot observe an exit without reaping it, so the group must
    /// never be signalled afterwards.
    Unobservable,
}

/// Observe a group leader's exit without reaping it, bounded by `deadline`.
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
async fn observe_exit_unreaped(
    pid: Option<u32>,
    deadline: tokio::time::Instant,
) -> ExitObservation {
    let Some(pid) = pid.filter(|pid| *pid > 1) else {
        return ExitObservation::Unobservable;
    };
    match tokio::time::timeout_at(deadline, wait_for_exit_unreaped(pid)).await {
        Ok(true) => ExitObservation::Exited,
        Ok(false) => ExitObservation::Unobservable,
        Err(_) => ExitObservation::TimedOut,
    }
}

/// Fallback for platforms without a non-reaping exit observation.
#[cfg(not(all(
    unix,
    not(any(
        target_os = "cygwin",
        target_os = "horizon",
        target_os = "openbsd",
        target_os = "redox",
        target_os = "wasi",
    ))
)))]
async fn observe_exit_unreaped(
    _pid: Option<u32>,
    _deadline: tokio::time::Instant,
) -> ExitObservation {
    ExitObservation::Unobservable
}

/// Wait for `pid` to exit while leaving it waitable.
///
/// `WEXITED | WNOWAIT` reports the exit without reaping, which keeps the pid and
/// process group id reserved until the caller's own reap. `NOHANG` keeps the
/// loop cancellable at the caller's deadline. A platform or policy that refuses
/// `waitid` returns `false` so the caller falls back to a direct, ungrouped wait.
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
async fn wait_for_exit_unreaped(pid: u32) -> bool {
    use rustix::io::Errno;
    use rustix::process::{Pid, WaitId, WaitIdOptions, waitid};
    use tokio::signal::unix::{SignalKind, signal};

    let Some(pid) = i32::try_from(pid).ok().and_then(Pid::from_raw) else {
        return false;
    };
    let options = WaitIdOptions::EXITED | WaitIdOptions::NOWAIT | WaitIdOptions::NOHANG;
    let mut sigchld = signal(SignalKind::child()).ok();
    loop {
        match waitid(WaitId::Pid(pid), options) {
            Ok(Some(_)) => return true,
            Ok(None) => match sigchld.as_mut() {
                // A closed signal stream would never wake the loop, so fall back
                // to the caller's direct wait instead of spinning on it.
                Some(stream) => {
                    if stream.recv().await.is_none() {
                        return false;
                    }
                }
                None => tokio::time::sleep(EXIT_POLL_INTERVAL).await,
            },
            // A signal or a transient wait error is retried; the caller's
            // deadline still bounds the loop.
            Err(Errno::INTR | Errno::AGAIN) => tokio::time::sleep(EXIT_POLL_INTERVAL).await,
            Err(_) => return false,
        }
    }
}

/// Complete description of one argv-only command invocation.
pub(crate) struct CommandPlan<'a> {
    /// Executable path or name resolved without a shell.
    pub(crate) program: &'a str,
    /// Pre-rendered argument vector.
    pub(crate) args: &'a [String],
    /// Optional bytes written to the child's standard input.
    pub(crate) stdin: Option<&'a [u8]>,
    /// Maximum wall-clock runtime.
    pub(crate) timeout: Duration,
    /// Maximum captured standard-output bytes.
    pub(crate) max_stdout: usize,
    /// Maximum captured standard-error bytes.
    pub(crate) max_stderr: usize,
    /// Human-readable label used in redacted diagnostics.
    pub(crate) label: &'a str,
}

/// Bounded result of one completed command.
pub(crate) struct CommandOutput {
    /// Captured standard output (at most `max_stdout` bytes).
    pub(crate) stdout: Vec<u8>,
}

/// Run an argv-only command with a clean environment and bounded capture.
pub(crate) async fn run_command(plan: CommandPlan<'_>) -> HermesResult<CommandOutput> {
    validate_invocation(plan.program, plan.args)?;
    let mut command = Command::new(plan.program);
    command
        .args(plan.args)
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    command.process_group(0);
    let mut child = command.spawn().map_err(|error| {
        HermesError::Provider(format!(
            "{} command could not start: {}",
            plan.label,
            Redactor::redact_text(&error.to_string(), None)
        ))
    })?;
    let mut process_group = ProcessGroupGuard::new(child.id());

    let stdout_pipe = child.stdout.take().ok_or_else(|| {
        HermesError::Provider(format!("{} command produced no stdout pipe", plan.label))
    })?;
    let stderr_pipe = child.stderr.take().ok_or_else(|| {
        HermesError::Provider(format!("{} command produced no stderr pipe", plan.label))
    })?;
    let stdout_task = tokio::spawn(read_limited(stdout_pipe, plan.max_stdout));
    let stderr_task = tokio::spawn(read_limited(stderr_pipe, plan.max_stderr));

    let _stdin_task = write_stdin(child.stdin.take(), plan.stdin, plan.label);

    let deadline = tokio::time::Instant::now() + plan.timeout;
    let status = match await_command_exit(
        &mut child,
        &mut process_group,
        plan.label,
        plan.timeout,
        deadline,
    )
    .await
    {
        Ok(status) => status,
        Err(error) => {
            stdout_task.abort();
            stderr_task.abort();
            return Err(error);
        }
    };

    // Both readers share one absolute drain deadline, so a stuck descendant can
    // hold the turn for at most `DRAIN_TIMEOUT` in total rather than that long
    // per stream.
    let drain_deadline = tokio::time::Instant::now() + DRAIN_TIMEOUT;
    let (stdout, stdout_truncated) =
        match await_reader(stdout_task, plan.label, "stdout", drain_deadline).await {
            Ok(output) => output,
            Err(error) => {
                stderr_task.abort();
                return Err(error);
            }
        };
    let (stderr, _stderr_truncated) =
        await_reader(stderr_task, plan.label, "stderr", drain_deadline).await?;
    if stdout_truncated {
        return Err(HermesError::Provider(format!(
            "{} command exceeded its {}-byte stdout limit",
            plan.label, plan.max_stdout
        )));
    }
    let stderr_text = Redactor::redact_text(&String::from_utf8_lossy(&stderr), None);
    if status.success() {
        return Ok(CommandOutput { stdout });
    }
    let summary = if stderr_text.trim().is_empty() {
        "no stderr output".to_owned()
    } else {
        stderr_text.trim().to_owned()
    };
    Err(HermesError::Provider(format!(
        "{} command exited with {}: {}",
        plan.label,
        exit_description(status),
        crate::http::truncate_chars(&summary, 2_048)
    )))
}

/// Observe the leader's exit and reap it, signalling its group only when safe.
///
/// The ordering is the whole point: the group is signalled only while the
/// observer has proved the leader is unreaped (or the caller has not reaped it
/// either), so a recycled pid can never become the target. Every wait is
/// bounded, so a child that never exits cannot hold the caller past its
/// deadline.
async fn await_command_exit(
    child: &mut tokio::process::Child,
    process_group: &mut ProcessGroupGuard,
    label: &str,
    timeout: Duration,
    deadline: tokio::time::Instant,
) -> HermesResult<ExitStatus> {
    match observe_exit_unreaped(child.id(), deadline).await {
        ExitObservation::Exited => {
            // The leader is an unreaped zombie here, so its pid and process group
            // id are still reserved by the kernel. Killing the group first can
            // therefore never hit a recycled pid, and it stops background
            // descendants from holding the pipes open after the leader exits.
            process_group.kill();
            process_group.disarm();
            reap_child(child, label).await
        }
        ExitObservation::TimedOut => {
            // Nothing reaped the leader, so the group id is still ours.
            process_group.kill();
            process_group.disarm();
            let _ = child.start_kill();
            if let Err(error) = reap_child(child, label).await {
                tracing::debug!(%error, label, "failed to reap timed-out command");
            }
            Err(HermesError::Timeout(format!(
                "{label} command did not finish within {timeout:?}"
            )))
        }
        ExitObservation::Unobservable => {
            // Nothing proved the leader was unreaped, so signalling the numeric
            // group id could hit a recycled one: disarm and only ever signal the
            // direct child through `kill_on_drop` from here on.
            process_group.disarm();
            match tokio::time::timeout_at(deadline, child.wait()).await {
                Ok(Ok(status)) => Ok(status),
                Ok(Err(error)) => Err(HermesError::Io(error)),
                Err(_) => {
                    let _ = child.start_kill();
                    if let Err(error) = reap_child(child, label).await {
                        tracing::debug!(%error, label, "failed to reap timed-out command");
                    }
                    Err(HermesError::Timeout(format!(
                        "{label} command did not finish within {timeout:?}"
                    )))
                }
            }
        }
    }
}

/// Reject empty/NUL-bearing invocations before touching the process table.
fn validate_invocation(program: &str, args: &[String]) -> HermesResult<()> {
    if program.trim().is_empty() {
        return Err(HermesError::Validation(
            "command program must not be empty".to_owned(),
        ));
    }
    if program.contains('\0') {
        return Err(HermesError::Validation(
            "command program must not contain NUL bytes".to_owned(),
        ));
    }
    for (index, argument) in args.iter().enumerate() {
        if argument.contains('\0') {
            return Err(HermesError::Validation(format!(
                "command argument {index} must not contain NUL bytes"
            )));
        }
    }
    Ok(())
}

/// Feed one payload to a child's standard input, or close the pipe.
///
/// The write runs on its own aborted-on-drop task so a child that never reads
/// its standard input cannot block the deadline, and dropping the guard closes
/// the pipe at scope exit either way.
fn write_stdin(
    stdin: Option<tokio::process::ChildStdin>,
    payload: Option<&[u8]>,
    label: &str,
) -> Option<AbortOnDrop<()>> {
    let mut stdin = stdin?;
    let payload = payload?;
    let payload = payload.to_vec();
    let label = label.to_owned();
    Some(AbortOnDrop(tokio::spawn(async move {
        if let Err(error) = stdin.write_all(&payload).await {
            tracing::debug!(%error, label, "command stdin closed early");
        }
        if let Err(error) = stdin.shutdown().await {
            tracing::debug!(%error, label, "command stdin shutdown failed");
        }
    })))
}

/// Human-readable exit description without panicking on signal exits.
fn exit_description(status: ExitStatus) -> String {
    match status.code() {
        Some(code) => format!("exit code {code}"),
        None => format!("signal ({status})"),
    }
}

/// Capture at most `limit` bytes and drain the remainder to avoid a broken pipe.
async fn read_limited<R>(mut reader: R, limit: usize) -> std::io::Result<(Vec<u8>, bool)>
where
    R: AsyncRead + Unpin,
{
    let mut payload = Vec::new();
    let mut buffer = [0_u8; READ_CHUNK_BYTES];
    let mut truncated = false;
    loop {
        let read = reader.read(&mut buffer).await?;
        if read == 0 {
            return Ok((payload, truncated));
        }
        let capacity = limit.saturating_sub(payload.len());
        let retained = read.min(capacity);
        payload.extend_from_slice(&buffer[..retained]);
        truncated |= retained < read;
    }
}

/// Reap one child under a bounded wait.
///
/// A child that cannot be reaped inside [`REAP_TIMEOUT`] (an uninterruptible
/// sleep, a stuck kernel wait) must never block the caller forever; the error
/// names the label only.
async fn reap_child(child: &mut tokio::process::Child, label: &str) -> HermesResult<ExitStatus> {
    match tokio::time::timeout(REAP_TIMEOUT, child.wait()).await {
        Ok(Ok(status)) => Ok(status),
        Ok(Err(error)) => Err(HermesError::Io(error)),
        Err(_) => Err(HermesError::Timeout(format!(
            "{label} command did not reap within {REAP_TIMEOUT:?}"
        ))),
    }
}

/// Await one bounded pipe reader, aborting cleanly on a stuck descendant.
///
/// The deadline is absolute and shared by every reader of one command, so the
/// total drain time is bounded by [`DRAIN_TIMEOUT`] rather than that long per
/// stream.
async fn await_reader(
    mut task: JoinHandle<std::io::Result<(Vec<u8>, bool)>>,
    label: &str,
    stream: &str,
    deadline: tokio::time::Instant,
) -> HermesResult<(Vec<u8>, bool)> {
    match tokio::time::timeout_at(deadline, &mut task).await {
        Ok(Ok(Ok(value))) => Ok(value),
        Ok(Ok(Err(error))) => Err(HermesError::Io(error)),
        Ok(Err(error)) => Err(HermesError::Provider(format!(
            "{label} {stream} reader task failed: {error}"
        ))),
        Err(_) => {
            task.abort();
            Err(HermesError::Timeout(format!(
                "{label} {stream} reader did not finish within {DRAIN_TIMEOUT:?}"
            )))
        }
    }
}

/// Render `{placeholder}` tokens in an argv template without shell interpolation.
///
/// Substitution is single-pass: placeholder-like text inside a caller-supplied value
/// is inserted literally and never rescanned, so request text cannot smuggle a
/// `{output}` or `{format}` token into a later replacement.
pub(crate) fn render_args(template: &[String], values: &[(&str, &str)]) -> Vec<String> {
    template
        .iter()
        .map(|argument| render_template(argument, values))
        .collect()
}

/// Substitute the earliest matching placeholder in one template argument.
fn render_template(template: &str, values: &[(&str, &str)]) -> String {
    let mut output = String::with_capacity(template.len());
    let mut cursor = 0_usize;
    while cursor < template.len() {
        let remainder = &template[cursor..];
        let next = values
            .iter()
            .filter_map(|(key, value)| remainder.find(key).map(|position| (position, *key, *value)))
            .min_by_key(|(position, _, _)| *position);
        let Some((position, key, value)) = next else {
            output.push_str(remainder);
            break;
        };
        output.push_str(&remainder[..position]);
        output.push_str(value);
        cursor += position + key.len();
    }
    output
}

/// Whether any argument in `template` contains `placeholder`.
pub(crate) fn contains_placeholder(template: &[String], placeholder: &str) -> bool {
    template
        .iter()
        .any(|argument| argument.contains(placeholder))
}

/// Reject a substituted option value that could be parsed as a new flag.
///
/// Applies to `{model}`, `{language}`, and `{voice}` values that originate from a
/// model-facing request. A leading `-` must never become a fresh argv option, and
/// control characters (including NUL) are never valid option payloads.
pub(crate) fn validate_substituted_option(label: &str, value: &str) -> HermesResult<()> {
    if value.starts_with('-') {
        return Err(HermesError::Validation(format!(
            "{label} must not start with '-' when substituted into command arguments"
        )));
    }
    if value.chars().any(char::is_control) {
        return Err(HermesError::Validation(format!(
            "{label} must not contain control characters in command arguments"
        )));
    }
    Ok(())
}

/// Reject `{text}` values that would become a leading `-` option argument.
///
/// Text delivered on standard input (no `{text}` placeholder) never reaches argv. A
/// `{text}` value is accepted only when an earlier template argument is the literal
/// `--` end-of-options marker or when the prefix rendered before the placeholder is
/// non-empty and does not itself start with `-`. Prefix placeholders are resolved
/// with the same `values` used for the final argv rendering, so a generated format,
/// output path, or optional voice keeps the text inside a single token, while an
/// empty optional value or a literal `-` prefix cannot turn the text into a fresh
/// argv option.
pub(crate) fn validate_text_argument(
    template: &[String],
    text: &str,
    values: &[(&str, &str)],
) -> HermesResult<()> {
    if !text.starts_with('-') {
        return Ok(());
    }
    for (index, argument) in template.iter().enumerate() {
        let Some(position) = argument.find("{text}") else {
            continue;
        };
        let guarded = template[..index].iter().any(|argument| argument == "--");
        let prefix = render_template(&argument[..position], values);
        if !guarded && (prefix.is_empty() || prefix.starts_with('-')) {
            return Err(HermesError::Validation(
                "command text must not start with '-' unless the template inserts it after '--' or receives it on stdin"
                    .to_owned(),
            ));
        }
    }
    Ok(())
}

/// Owner-scoped temporary directory and file removed together on drop.
pub(crate) struct TempMediaFile {
    /// Private (mode `0700` on Unix) directory holding the media file.
    ///
    /// The field is never read directly; holding it keeps the directory alive so its
    /// `Drop` implementation removes the file and directory together.
    _directory: TempDir,
    /// Absolute path inside the private directory.
    path: PathBuf,
}

impl TempMediaFile {
    /// Create a new private temporary file containing `bytes`.
    pub(crate) fn create(prefix: &str, extension: &str, bytes: &[u8]) -> HermesResult<Self> {
        let directory = private_temp_dir()?;
        let path = directory.path().join(temp_file_name(prefix, extension));
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        let mut file = match options.open(&path) {
            Ok(file) => file,
            Err(error) => return Err(HermesError::Io(error)),
        };
        if let Err(error) = file.write_all(bytes) {
            drop(file);
            let _ = std::fs::remove_file(&path);
            return Err(HermesError::Io(error));
        }
        Ok(Self {
            _directory: directory,
            path,
        })
    }

    /// Reserve a unique path inside a private directory for a child to create.
    ///
    /// The containing directory is created by [`tempfile::Builder`] with owner-only
    /// permissions (explicitly `0700` on Unix), so no sibling `/tmp` user can race the
    /// path or pre-create a symlink for the child to follow.
    pub(crate) fn reserve(prefix: &str, extension: &str) -> HermesResult<Self> {
        let directory = private_temp_dir()?;
        let path = directory.path().join(temp_file_name(prefix, extension));
        Ok(Self {
            _directory: directory,
            path,
        })
    }

    /// Borrow the managed temporary path.
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempMediaFile {
    fn drop(&mut self) {
        if let Err(error) = std::fs::remove_file(&self.path)
            && error.kind() != std::io::ErrorKind::NotFound
        {
            tracing::debug!(
                path = %self.path.display(),
                %error,
                "failed to remove temporary media file"
            );
        }
        // The private `_directory` drops after this method and removes the empty directory.
    }
}

/// Create an owner-only temporary directory under the system temporary directory.
fn private_temp_dir() -> HermesResult<TempDir> {
    let directory = TempDirBuilder::new()
        .prefix("hermes-media-")
        .tempdir()
        .map_err(HermesError::Io)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(directory.path(), std::fs::Permissions::from_mode(0o700))
            .map_err(HermesError::Io)?;
    }
    Ok(directory)
}

/// Build a collision-resistant file name for a private directory.
fn temp_file_name(prefix: &str, extension: &str) -> String {
    let safe_prefix: String = prefix
        .chars()
        .filter(|character| character.is_ascii_alphanumeric() || *character == '-')
        .take(32)
        .collect();
    let safe_prefix = if safe_prefix.is_empty() {
        "media".to_owned()
    } else {
        safe_prefix
    };
    let safe_extension: String = extension
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .take(12)
        .collect();
    if safe_extension.is_empty() {
        format!("hermes-{safe_prefix}-{}", Uuid::new_v4().simple())
    } else {
        format!(
            "hermes-{safe_prefix}-{}.{safe_extension}",
            Uuid::new_v4().simple()
        )
    }
}

/// Read an already-open regular file while enforcing a hard byte cap.
pub(crate) fn read_open_file_bounded(
    file: std::fs::File,
    path: &Path,
    limit: usize,
    label: &str,
) -> HermesResult<Vec<u8>> {
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(HermesError::Validation(format!(
            "{label} path '{}' is not a regular file",
            path.display()
        )));
    }
    let declared = usize::try_from(metadata.len()).unwrap_or(usize::MAX);
    if declared > limit {
        return Err(HermesError::Provider(format!(
            "{label} file '{}' is {declared} bytes, exceeding the {limit}-byte limit",
            path.display()
        )));
    }
    let cap = u64::try_from(limit).unwrap_or(u64::MAX).saturating_add(1);
    let mut reader = file.take(cap);
    let mut payload = Vec::new();
    reader.read_to_end(&mut payload)?;
    if payload.len() > limit {
        return Err(HermesError::Provider(format!(
            "{label} file '{}' exceeded the {limit}-byte limit while reading",
            path.display()
        )));
    }
    Ok(payload)
}

/// Read a confined file while enforcing a hard byte cap before allocation.
pub(crate) fn read_file_bounded(path: &Path, limit: usize, label: &str) -> HermesResult<Vec<u8>> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let file_name = path.file_name().ok_or_else(|| {
        HermesError::Validation(format!(
            "{label} path '{}' has no file name",
            path.display()
        ))
    })?;
    let policy = hermes_security::PathPolicy::new(parent)?;
    let (file, resolved) = policy.open_read_resolved(Path::new(file_name))?;
    read_open_file_bounded(file, &resolved, limit, label)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn validate_text_argument_rejects_text_after_empty_voice() {
        let template = vec!["{voice}{text}".to_owned()];
        let values = [("{voice}", ""), ("{text}", "-o/tmp/x")];
        let error = validate_text_argument(&template, "-o/tmp/x", &values).unwrap_err();
        assert!(matches!(&error, HermesError::Validation(_)), "{error:?}");
    }

    #[test]
    fn validate_text_argument_rejects_any_unguarded_empty_rendered_prefix() {
        let values = [("{voice}", ""), ("{model}", ""), ("{text}", "-o/tmp/x")];
        let templates = [
            vec!["{text}".to_owned()],
            vec!["{model}{text}".to_owned()],
            vec!["{voice}{model}{text}".to_owned()],
        ];
        for template in templates {
            let error = validate_text_argument(&template, "-o/tmp/x", &values).unwrap_err();
            assert!(matches!(&error, HermesError::Validation(_)), "{error:?}");
        }

        let empty_output = [("{output}", ""), ("{text}", "-o/tmp/x")];
        let template = vec!["{output}{text}".to_owned()];
        let error = validate_text_argument(&template, "-o/tmp/x", &empty_output).unwrap_err();
        assert!(matches!(&error, HermesError::Validation(_)), "{error:?}");

        let template = vec![
            "{voice}{text}".to_owned(),
            "--".to_owned(),
            "{text}".to_owned(),
        ];
        let error = validate_text_argument(&template, "-o/tmp/x", &values).unwrap_err();
        assert!(matches!(&error, HermesError::Validation(_)), "{error:?}");

        let template = vec!["prefix={text}".to_owned()];
        assert!(validate_text_argument(&template, "-o/tmp/x", &values).is_ok());
    }

    #[test]
    fn validate_text_argument_rejects_flag_rendered_by_leading_dash_template() {
        for text in ["-help", "-o/tmp/x"] {
            let template = vec!["-{text}".to_owned()];
            let values = [("{text}", text)];
            let error = validate_text_argument(&template, text, &values).unwrap_err();
            assert!(matches!(&error, HermesError::Validation(_)), "{error:?}");
        }

        let template = vec!["--".to_owned(), "-{text}".to_owned()];
        let values = [("{text}", "-help")];
        assert!(validate_text_argument(&template, "-help", &values).is_ok());
    }

    #[test]
    fn validate_text_argument_allows_text_after_non_empty_voice() {
        let template = vec!["{voice}{text}".to_owned()];
        let values = [("{voice}", "alloy"), ("{text}", "-safe")];
        assert!(validate_text_argument(&template, "-safe", &values).is_ok());
        assert_eq!(
            render_args(&template, &values),
            vec!["alloy-safe".to_owned()]
        );
    }

    #[test]
    fn validate_text_argument_allows_text_after_non_empty_format() {
        let template = vec!["{format}{text}".to_owned()];
        let values = [("{format}", "mp3"), ("{text}", "-safe")];
        assert!(validate_text_argument(&template, "-safe", &values).is_ok());
        assert_eq!(render_args(&template, &values), vec!["mp3-safe".to_owned()]);
    }

    #[test]
    fn validate_text_argument_allows_text_after_non_empty_output() {
        let output = TempMediaFile::reserve("tts-output", "mp3").unwrap();
        let output_path = output.path().to_string_lossy().into_owned();
        let template = vec!["{output}{text}".to_owned()];
        let values = [("{output}", output_path.as_str()), ("{text}", "-safe")];
        assert!(validate_text_argument(&template, "-safe", &values).is_ok());
        assert_eq!(
            render_args(&template, &values),
            vec![format!("{output_path}-safe")]
        );
    }

    #[test]
    fn validate_text_argument_allows_text_after_double_dash_guard() {
        let template = vec!["--".to_owned(), "{voice}{text}".to_owned()];
        let values = [("{voice}", ""), ("{text}", "-safe")];
        assert!(validate_text_argument(&template, "-safe", &values).is_ok());
    }

    #[test]
    fn read_file_bounded_accepts_absolute_temp_media_paths() {
        let file = TempMediaFile::create("read-test", "wav", b"audio").unwrap();
        assert_eq!(
            read_file_bounded(file.path(), 5, "test input").unwrap(),
            b"audio"
        );
        let error = read_file_bounded(file.path(), 4, "test input").unwrap_err();
        assert!(
            matches!(&error, HermesError::Provider(message) if message.contains("exceeding the 4-byte limit")),
            "{error:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn bounded_reads_reject_symlinks_and_non_regular_files() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("audio.wav"), b"audio").unwrap();
        let link = directory.path().join("link.wav");
        symlink("audio.wav", &link).unwrap();
        let error = read_file_bounded(&link, 16, "test input").unwrap_err();
        assert!(matches!(&error, HermesError::Security(_)), "{error:?}");

        let error = read_file_bounded(directory.path(), 16, "test input").unwrap_err();
        assert!(matches!(&error, HermesError::Security(_)), "{error:?}");
        let file = std::fs::File::open(directory.path()).unwrap();
        let error = read_open_file_bounded(file, directory.path(), 16, "test input").unwrap_err();
        assert!(
            matches!(&error, HermesError::Validation(message) if message.contains("is not a regular file")),
            "{error:?}"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn oversized_stderr_is_drained_without_sigpipe() {
        const STDERR_LIMIT: usize = 64 * 1024;

        let mut command = Command::new("/bin/sh");
        command
            .args(["-c", "printf '%131072s' x >&2"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        command.process_group(0);
        let mut child = command.spawn().unwrap();
        let stderr = child.stderr.take().unwrap();
        let reader = tokio::spawn(read_limited(stderr, STDERR_LIMIT));
        let status = child.wait().await.unwrap();
        let (captured, truncated) = reader.await.unwrap().unwrap();

        assert!(status.success(), "verbose child failed: {status}");
        assert!(truncated);
        assert_eq!(captured.len(), STDERR_LIMIT);
        assert!(captured.iter().all(|byte| *byte == b' '));
    }

    #[cfg(unix)]
    fn process_is_running(pid: u32) -> bool {
        let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else {
            return false;
        };
        stat.rsplit_once(") ")
            .and_then(|(_, fields)| fields.chars().next())
            .is_some_and(|state| !matches!(state, 'Z' | 'X'))
    }

    #[cfg(unix)]
    #[test]
    fn kill_process_group_terminates_dedicated_child_group() {
        use std::os::unix::process::{CommandExt as _, ExitStatusExt as _};

        let mut child = std::process::Command::new("/bin/sleep")
            .arg("30")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .process_group(0)
            .spawn()
            .unwrap();
        let pid = child.id();
        assert!(pid > 1);
        assert!(child.try_wait().unwrap().is_none());

        kill_process_group(pid);

        let status = child.wait().unwrap();
        assert!(!status.success());
        assert!(status.signal().is_some(), "child exited normally: {status}");
    }

    // The identity re-check reads the kernel start time from `/proc/<pid>/stat`,
    // which only Linux exposes: on any other Unix the helper below returns `None`
    // and the unwraps would fail.
    #[cfg(target_os = "linux")]
    #[test]
    fn process_group_guard_refuses_a_foreign_leader_identity() {
        use std::os::unix::process::{CommandExt as _, ExitStatusExt as _};

        let mut child = std::process::Command::new("/bin/sleep")
            .arg("30")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .process_group(0)
            .spawn()
            .unwrap();
        let pid = child.id();
        assert!(pid > 1);
        let start = process_start_time(pid).unwrap();
        assert_eq!(process_start_time(pid), Some(start));

        // A guard whose recorded start time does not name this leader must not
        // signal its pid, which is exactly the recycled-pid case.
        let mut stale = ProcessGroupGuard {
            pgid: Some(pid),
            leader_start: Some(start.wrapping_add(1)),
        };
        stale.kill();
        stale.disarm();
        assert!(
            child.try_wait().unwrap().is_none(),
            "guard signalled a group it could not identify"
        );

        // The matching identity still reaches the group.
        let mut matching = ProcessGroupGuard {
            pgid: Some(pid),
            leader_start: Some(start),
        };
        matching.kill();
        matching.disarm();
        let status = child.wait().unwrap();
        assert!(status.signal().is_some(), "child exited normally: {status}");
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
    async fn exit_observation_leaves_the_leader_reapable() {
        let mut child = Command::new("/bin/sh")
            .args(["-c", ":"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let pid = child.id().unwrap();
        let observed = tokio::time::timeout(Duration::from_secs(2), wait_for_exit_unreaped(pid))
            .await
            .unwrap();
        assert!(observed, "exit observation missed a short-lived child");
        let status = child.wait().await.unwrap();
        assert!(status.success(), "leader status was lost: {status}");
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
    async fn exit_observation_is_bounded_by_the_caller_deadline() {
        let mut child = Command::new("/bin/sleep")
            .arg("30")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .process_group(0)
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let pid = child.id().unwrap();
        let deadline = tokio::time::Instant::now() + Duration::from_millis(50);
        assert_eq!(
            observe_exit_unreaped(Some(pid), deadline).await,
            ExitObservation::TimedOut
        );
        kill_process_group(pid);
        let _ = child.wait().await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn command_timeout_kills_sleeping_grandchild() {
        let marker = TempMediaFile::reserve("group-kill", "pid").unwrap();
        let args = vec![
            "-c".to_owned(),
            "/bin/sleep 30 & echo $! > \"$1\"; wait".to_owned(),
            "sh".to_owned(),
            marker.path().to_string_lossy().into_owned(),
        ];
        let result = run_command(CommandPlan {
            program: "/bin/sh",
            args: &args,
            stdin: None,
            timeout: Duration::from_millis(500),
            max_stdout: 16,
            max_stderr: 64 * 1024,
            label: "process-group test",
        })
        .await;
        assert!(matches!(&result, Err(HermesError::Timeout(_))));

        let pid = std::fs::read_to_string(marker.path())
            .unwrap()
            .trim()
            .parse::<u32>()
            .unwrap();
        assert!(pid > 0);
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while process_is_running(pid) && std::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert!(!process_is_running(pid), "grandchild {pid} survived");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn command_success_kills_surviving_process_group_descendant() {
        let marker = TempMediaFile::reserve("normal-exit-group-kill", "pid").unwrap();
        let args = vec![
            "-c".to_owned(),
            "/bin/sleep 30 & echo $! > \"$1\"; exit 0".to_owned(),
            "sh".to_owned(),
            marker.path().to_string_lossy().into_owned(),
        ];
        let result = tokio::time::timeout(
            Duration::from_secs(10),
            run_command(CommandPlan {
                program: "/bin/sh",
                args: &args,
                stdin: None,
                timeout: Duration::from_secs(5),
                max_stdout: 16,
                max_stderr: 64 * 1024,
                label: "normal-exit process-group test",
            }),
        )
        .await
        .unwrap();
        assert!(result.is_ok(), "command did not complete cleanly");

        let pid = std::fs::read_to_string(marker.path())
            .unwrap()
            .trim()
            .parse::<u32>()
            .unwrap();
        assert!(pid > 0);
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while process_is_running(pid) && std::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert!(!process_is_running(pid), "descendant {pid} survived");
    }
}
