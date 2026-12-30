//! Bounded execution of external clipboard helpers.
//!
//! Every fallback candidate gets its own complete timeout. A helper stuck on a
//! desktop clipboard protocol is killed without consuming the next helper's
//! budget, and copy-side pipe failures remain local to the clipboard operation
//! instead of being mistaken for a dead terminal.
//!
//! Each helper also runs in a scrubbed environment: Hermes credentials are
//! never inherited by a third-party desktop tool, while the display variables
//! it needs to reach the session (`DISPLAY`, `WAYLAND_DISPLAY`, the Xauthority
//! file, and the runtime directory) still pass.

use std::collections::BTreeMap;
use std::process::Stdio;
use std::time::Duration;

use hermes_terminal::build_clipboard_helper_env;
use tokio::io::{AsyncRead, AsyncReadExt as _, AsyncWriteExt as _};
use tokio::process::{Child, ChildStdin, Command};
use tokio::task::JoinHandle;

/// Default timeout for one ordinary clipboard helper.
pub const DEFAULT_CLIPBOARD_HELPER_TIMEOUT: Duration = Duration::from_secs(5);

/// Default timeout for one PowerShell helper, whose cold start can be slower.
pub const DEFAULT_POWERSHELL_HELPER_TIMEOUT: Duration = Duration::from_secs(15);

/// Maximum captured output from one clipboard read helper.
pub const MAX_CLIPBOARD_OUTPUT_BYTES: usize = 4 * 1024 * 1024;

const CLIPBOARD_KILL_WAIT: Duration = Duration::from_secs(1);
const OUTPUT_CHUNK_BYTES: usize = 16 * 1024;

/// Select the independent budget for `program`.
///
/// Matching ignores directory components and ASCII case, covering both
/// `powershell` and `powershell.exe` on all host platforms.
#[must_use]
pub fn clipboard_helper_timeout(program: &str) -> Duration {
    let basename = program.rsplit(['/', '\\']).next().unwrap_or(program);
    if basename.to_ascii_lowercase().starts_with("powershell") {
        DEFAULT_POWERSHELL_HELPER_TIMEOUT
    } else {
        DEFAULT_CLIPBOARD_HELPER_TIMEOUT
    }
}

/// One argv-only clipboard helper invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipboardHelperSpec {
    /// Executable name or path, never interpreted by a shell.
    pub program: String,
    /// Literal arguments passed to the executable.
    pub args: Vec<String>,
    /// Full wall-clock budget assigned independently to this helper.
    pub timeout: Duration,
    /// Additional environment values, primarily for transport configuration.
    pub environment: BTreeMap<String, String>,
}

impl ClipboardHelperSpec {
    /// Construct an invocation with its program-dependent default timeout.
    #[must_use]
    pub fn new(program: impl Into<String>, args: Vec<String>) -> Self {
        let program = program.into();
        let timeout = clipboard_helper_timeout(&program);
        Self {
            program,
            args,
            timeout,
            environment: BTreeMap::new(),
        }
    }

    /// Override the independent timeout, useful for constrained call sites.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Add one environment value without executing through a shell.
    #[must_use]
    pub fn with_environment(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.environment.insert(key.into(), value.into());
        self
    }
}

/// Final process or I/O classification for one clipboard helper.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClipboardHelperStatus {
    /// The helper exited successfully, accepted all input, and stayed in bounds.
    Success,
    /// The helper exited with an unsuccessful status.
    Unsuccessful,
    /// Its independent deadline elapsed and termination was requested.
    TimedOut,
    /// The operating system refused to start the helper.
    StartFailed,
    /// Waiting for the helper's exit status failed.
    WaitFailed,
    /// Copy input could not be delivered to the helper.
    InputFailed,
    /// Paste output could not be read within the capture bound.
    OutputFailed,
}

/// Result of feeding copy text to one helper's standard input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClipboardInputStatus {
    /// This invocation was a read and had no copy input.
    NotUsed,
    /// All copy bytes were delivered and the pipe was closed.
    Written,
    /// Killing or losing the helper closed the pipe during a copy.
    BrokenPipe,
    /// Another helper-local input error stopped the copy.
    WriteFailed,
}

/// Bounded outcome of one clipboard helper.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipboardHelperOutcome {
    /// Process and stream classification.
    pub status: ClipboardHelperStatus,
    /// Captured paste output, empty on failure or for a copy operation.
    pub stdout: Vec<u8>,
    /// Copy-side input result.
    pub input: ClipboardInputStatus,
    /// Always false: clipboard helper failures never prove terminal death.
    pub terminal_dead: bool,
}

impl ClipboardHelperOutcome {
    fn new(status: ClipboardHelperStatus, input: ClipboardInputStatus, stdout: Vec<u8>) -> Self {
        Self {
            status,
            stdout,
            input,
            terminal_dead: false,
        }
    }

    /// Whether this helper completed its clipboard operation successfully.
    #[must_use]
    pub const fn succeeded(&self) -> bool {
        matches!(self.status, ClipboardHelperStatus::Success)
    }
}

/// Run one clipboard helper with its complete independent timeout.
///
/// Copy bytes are written on a separate task, so a child that never reads its
/// input cannot block deadline handling. Paste output is drained concurrently
/// and capped. On timeout the child is killed, its streams are closed, and
/// waiting for reaping is itself bounded. Every returned outcome leaves the
/// terminal marked alive.
pub async fn run_clipboard_helper(
    helper: &ClipboardHelperSpec,
    copy_input: Option<&[u8]>,
) -> ClipboardHelperOutcome {
    let copying = copy_input.is_some();
    let mut command = Command::new(&helper.program);
    command
        .args(&helper.args)
        .env_clear()
        .envs(build_clipboard_helper_env(&helper.environment))
        .stdin(if copying {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(if copying {
            Stdio::null()
        } else {
            Stdio::piped()
        })
        .stderr(Stdio::null())
        .kill_on_drop(true);
    let Ok(mut child) = command.spawn() else {
        return ClipboardHelperOutcome::new(
            ClipboardHelperStatus::StartFailed,
            ClipboardInputStatus::NotUsed,
            Vec::new(),
        );
    };

    let mut input_task = match (child.stdin.take(), copy_input) {
        (Some(stdin), Some(bytes)) => {
            let bytes = bytes.to_vec();
            Some(tokio::spawn(write_clipboard_input(stdin, bytes)))
        }
        _ => None,
    };
    let mut output_task = child
        .stdout
        .take()
        .map(|stdout| tokio::spawn(read_clipboard_output(stdout)));

    let execution = await_clipboard_helper(&mut child, &mut input_task, &mut output_task);
    if let Ok(outcome) = tokio::time::timeout(helper.timeout, execution).await {
        outcome
    } else {
        if let Some(task) = output_task.as_ref() {
            task.abort();
        }
        let _ = child.start_kill();
        let _ = tokio::time::timeout(CLIPBOARD_KILL_WAIT, child.wait()).await;
        let input = match input_task.take() {
            Some(mut task) => match tokio::time::timeout(CLIPBOARD_KILL_WAIT, &mut task).await {
                Ok(Ok(status)) => status,
                Ok(Err(_)) => ClipboardInputStatus::WriteFailed,
                Err(_) => {
                    task.abort();
                    ClipboardInputStatus::WriteFailed
                }
            },
            None => ClipboardInputStatus::NotUsed,
        };
        ClipboardHelperOutcome::new(ClipboardHelperStatus::TimedOut, input, Vec::new())
    }
}

/// Run clipboard fallbacks in order, stopping after the first success.
///
/// The returned attempts show timeout and input failures without turning them
/// into terminal failures. Each candidate starts with the full budget stored in
/// its own [`ClipboardHelperSpec`], never with time left over from a predecessor.
pub async fn run_clipboard_fallback_chain(
    helpers: &[ClipboardHelperSpec],
    copy_input: Option<&[u8]>,
) -> Vec<ClipboardHelperOutcome> {
    let mut outcomes = Vec::with_capacity(helpers.len());
    for helper in helpers {
        let outcome = run_clipboard_helper(helper, copy_input).await;
        let succeeded = outcome.succeeded();
        outcomes.push(outcome);
        if succeeded {
            break;
        }
    }
    outcomes
}

async fn await_clipboard_helper(
    child: &mut Child,
    input_task: &mut Option<JoinHandle<ClipboardInputStatus>>,
    output_task: &mut Option<JoinHandle<std::io::Result<Vec<u8>>>>,
) -> ClipboardHelperOutcome {
    let exit = child.wait().await;
    let input = match input_task {
        Some(task) => match task.await {
            Ok(status) => status,
            Err(_) => ClipboardInputStatus::WriteFailed,
        },
        None => ClipboardInputStatus::NotUsed,
    };
    let output = match output_task {
        Some(task) => match task.await {
            Ok(result) => result,
            Err(_) => Err(std::io::Error::other("clipboard output task failed")),
        },
        None => Ok(Vec::new()),
    };

    let status = match (&exit, &output) {
        (Err(_), _) => ClipboardHelperStatus::WaitFailed,
        (_, Err(_)) => ClipboardHelperStatus::OutputFailed,
        (Ok(_), _)
            if matches!(
                input,
                ClipboardInputStatus::BrokenPipe | ClipboardInputStatus::WriteFailed
            ) =>
        {
            ClipboardHelperStatus::InputFailed
        }
        (Ok(exit), Ok(_)) if exit.success() => ClipboardHelperStatus::Success,
        (Ok(_), Ok(_)) => ClipboardHelperStatus::Unsuccessful,
    };
    let stdout = if matches!(
        status,
        ClipboardHelperStatus::Unsuccessful | ClipboardHelperStatus::WaitFailed
    ) {
        Vec::new()
    } else {
        output.unwrap_or_default()
    };
    ClipboardHelperOutcome::new(status, input, stdout)
}

async fn write_clipboard_input(mut stdin: ChildStdin, bytes: Vec<u8>) -> ClipboardInputStatus {
    let result = async {
        stdin.write_all(&bytes).await?;
        stdin.flush().await
    };
    match result.await {
        Ok(()) => ClipboardInputStatus::Written,
        Err(error) if error.kind() == std::io::ErrorKind::BrokenPipe => {
            ClipboardInputStatus::BrokenPipe
        }
        Err(_) => ClipboardInputStatus::WriteFailed,
    }
}

async fn read_clipboard_output<R>(mut output: R) -> std::io::Result<Vec<u8>>
where
    R: AsyncRead + Unpin,
{
    let mut bytes = Vec::new();
    let mut buffer = [0_u8; OUTPUT_CHUNK_BYTES];
    loop {
        let read = output.read(&mut buffer).await?;
        if read == 0 {
            return Ok(bytes);
        }
        if bytes.len().saturating_add(read) > MAX_CLIPBOARD_OUTPUT_BYTES {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "clipboard helper output exceeded its capture bound",
            ));
        }
        bytes.extend_from_slice(&buffer[..read]);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::io::{Read as _, Write as _};

    use super::*;

    const HELPER_MODE: &str = "CLIPBOARD_BOUND_TEST_MODE";

    #[test]
    fn clipboard_helper_test_entrypoint() {
        let mode = std::env::var(HELPER_MODE).unwrap_or_default();
        match mode.as_str() {
            "stuck" => std::thread::sleep(Duration::from_secs(30)),
            "emit" => {
                let mut output = std::io::stdout();
                output.write_all(b"from fallback\n").unwrap();
                output.flush().unwrap();
                std::process::exit(0);
            }
            "copy" => {
                let mut bytes = Vec::new();
                std::io::stdin().read_to_end(&mut bytes).unwrap();
                std::process::exit(0);
            }
            "exit" => std::process::exit(0),
            _ => {}
        }
    }

    fn helper(mode: &str, timeout: Duration) -> ClipboardHelperSpec {
        ClipboardHelperSpec::new(
            std::env::current_exe()
                .unwrap()
                .to_string_lossy()
                .into_owned(),
            vec![
                "--exact".to_owned(),
                "clipboard_helper_bounds::tests::clipboard_helper_test_entrypoint".to_owned(),
                "--nocapture".to_owned(),
                "--test-threads=1".to_owned(),
            ],
        )
        .with_timeout(timeout)
        .with_environment(HELPER_MODE, mode)
    }

    #[test]
    fn helper_budgets_are_program_specific_and_cross_platform() {
        assert_eq!(
            clipboard_helper_timeout("wl-copy"),
            DEFAULT_CLIPBOARD_HELPER_TIMEOUT
        );
        for program in [
            "powershell",
            "powershell.exe",
            "PowerShell.EXE",
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
            "/usr/local/bin/powershell",
        ] {
            assert_eq!(
                clipboard_helper_timeout(program),
                DEFAULT_POWERSHELL_HELPER_TIMEOUT,
                "{program}"
            );
        }
    }

    #[tokio::test]
    async fn stuck_paste_helper_is_killed_and_next_helper_gets_a_full_budget() {
        let attempts = run_clipboard_fallback_chain(
            &[
                helper("stuck", Duration::from_millis(25)),
                helper("emit", Duration::from_secs(2)),
            ],
            None,
        )
        .await;
        assert_eq!(attempts.len(), 2);
        assert_eq!(attempts[0].status, ClipboardHelperStatus::TimedOut);
        assert!(attempts[1].succeeded());
        assert!(String::from_utf8_lossy(&attempts[1].stdout).contains("from fallback"));
        assert!(attempts.iter().all(|attempt| !attempt.terminal_dead));
    }

    #[tokio::test]
    async fn stuck_copy_helper_cannot_hang_or_stop_a_working_fallback() {
        let payload = vec![b'x'; 1_000_000];
        let attempts = run_clipboard_fallback_chain(
            &[
                helper("stuck", Duration::from_millis(25)),
                helper("copy", Duration::from_secs(2)),
            ],
            Some(&payload),
        )
        .await;
        assert_eq!(attempts.len(), 2);
        assert_eq!(attempts[0].status, ClipboardHelperStatus::TimedOut);
        assert!(attempts[1].succeeded());
        assert_eq!(attempts[1].input, ClipboardInputStatus::Written);
        assert!(attempts.iter().all(|attempt| !attempt.terminal_dead));
    }

    #[tokio::test]
    async fn helper_killed_mid_copy_owns_broken_pipe_and_keeps_terminal_alive() {
        let payload = vec![b'x'; 4_000_000];
        let outcome =
            run_clipboard_helper(&helper("exit", Duration::from_secs(2)), Some(&payload)).await;
        assert_eq!(outcome.status, ClipboardHelperStatus::InputFailed);
        assert!(matches!(
            outcome.input,
            ClipboardInputStatus::BrokenPipe | ClipboardInputStatus::WriteFailed
        ));
        assert!(!outcome.terminal_dead);
    }

    #[tokio::test]
    async fn short_budget_fails_closed_without_waiting_for_a_stuck_helper() {
        let outcome = run_clipboard_helper(&helper("stuck", Duration::from_millis(20)), None).await;
        assert_eq!(outcome.status, ClipboardHelperStatus::TimedOut);
        assert_eq!(outcome.input, ClipboardInputStatus::NotUsed);
        assert!(!outcome.terminal_dead);
    }
}
