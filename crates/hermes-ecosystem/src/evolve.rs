//! Bridge to a standalone `evolve` executable with strict argument arrays,
//! allowlisted environment propagation, bounded output capture, and timeouts.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use std::ffi::{OsStr, OsString};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, TryRecvError};
use std::time::{Duration, Instant};

use hermes_core::{HermesError, HermesResult};
use hermes_security::is_dangerous_env_key;

/// Environment variable naming an explicit executable override.
pub const EVOLVE_BIN_ENV: &str = "HERMES_EVOLVE_BIN";
/// Default executable name searched on `PATH`.
pub const DEFAULT_EVOLVE_BIN_NAME: &str = "evolve";
/// Maximum captured bytes per output stream (4 MiB).
pub const MAX_EVOLVE_OUTPUT_BYTES: usize = 4 * 1024 * 1024;
/// Default execution timeout in seconds.
pub const DEFAULT_EVOLVE_TIMEOUT_SECS: u64 = 300;
/// Maximum allowed execution timeout in seconds.
pub const MAX_EVOLVE_TIMEOUT_SECS: u64 = 3600;
/// Maximum time to wait for pipe capture after the child exits or is killed.
const PIPE_DRAIN_GRACE: Duration = Duration::from_millis(500);

/// Resolution source for an explicitly provided executable path.
const SOURCE_OVERRIDE: &str = "override";
/// Resolution source for an executable discovered through `PATH`.
const SOURCE_PATH: &str = "path";

/// Environment variables forwarded to the child process when present.
const fn allowed_env_vars() -> &'static [&'static str] {
    &[
        "PATH",
        "HOME",
        "TMPDIR",
        "LANG",
        "LC_ALL",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "NO_COLOR",
        "OPENAI_BASE_URL",
        "HERMES_MODEL",
        "EVOLUTION_LOCAL_MODEL",
    ]
}

/// Configuration for one bridge invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvolveBridgeConfig {
    /// Explicit executable path or a path supplied through the environment.
    pub binary_override: Option<PathBuf>,
    /// Hermes home directory exported as `HERMES_HOME`.
    pub hermes_home: PathBuf,
    /// Optional checkout directory exported when present.
    pub agent_repo: Option<PathBuf>,
    /// Maximum runtime before the child process is terminated.
    pub timeout: Duration,
    /// Maximum captured bytes for each output stream.
    pub max_output_bytes: usize,
}

impl EvolveBridgeConfig {
    /// Create a configuration with default timeout and output bounds.
    pub fn new(hermes_home: PathBuf) -> Self {
        Self {
            binary_override: None,
            hermes_home,
            agent_repo: None,
            timeout: Duration::from_secs(DEFAULT_EVOLVE_TIMEOUT_SECS),
            max_output_bytes: MAX_EVOLVE_OUTPUT_BYTES,
        }
    }
}

/// Supported subcommands for the external executable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvolveSubcommand {
    /// Print version metadata.
    Version,
    /// Verify and summarize the embedded continuation manifest.
    Continuation,
    /// Validate a skill document or target suite.
    Validate {
        /// Skill document or target suite JSON file to validate.
        file: PathBuf,
        /// Optional maximum skill size in characters.
        max_skill_size: Option<usize>,
    },
    /// Run a verification target.
    Verify {
        /// Verification subcommand to run.
        command: String,
        /// Additional arguments forwarded to the verification subcommand.
        args: Vec<String>,
    },
    /// Inspect a saved run directory.
    Report {
        /// Directory containing saved run artifacts.
        run_dir: PathBuf,
    },
    /// Run the skill workflow.
    Skill {
        /// Skill name, directory path, or `SKILL.md` path.
        skill: String,
        /// Optional hermes-agent repository path used for skill discovery.
        hermes_path: Option<PathBuf>,
        /// Golden dataset path or output path for generated datasets.
        dataset: Option<PathBuf>,
        /// Model identifier for the optimizer role.
        optimizer_model: Option<String>,
        /// Model identifier for the evaluation role.
        eval_model: Option<String>,
        /// Directory receiving run artifacts.
        output_dir: Option<PathBuf>,
        /// Validate setup and return without running the optimizer.
        dry_run: bool,
        /// Overwrite the source skill after a significant improvement.
        apply: bool,
        /// Maximum optimization iterations.
        max_iterations: Option<usize>,
        /// Additional live arguments, including validated credential options and
        /// the bridge-only `--timeout-secs` option removed before execution.
        extra_args: Vec<String>,
    },
}

impl EvolveSubcommand {
    /// Validate structural and live bridge option invariants.
    pub fn validate(&self) -> HermesResult<()> {
        PreparedEvolveInvocation::new(self, false).map(|_| ())
    }

    /// Build the strict argument array for this subcommand.
    ///
    /// When `json` is true, `--json` is placed before the subcommand. Callers
    /// should invoke [`Self::validate`] (or use [`run_evolve`]) so invalid
    /// commands and bridge options are rejected. Only [`run_evolve`] removes
    /// the bridge-only timeout option from the external argument array.
    pub fn to_args(&self, json: bool) -> Vec<String> {
        self.to_args_with_live_args(json, None)
    }

    fn to_args_with_live_args(&self, json: bool, live_args: Option<&[String]>) -> Vec<String> {
        let mut args = Vec::new();
        if json {
            args.push("--json".to_owned());
        }
        match self {
            Self::Version => args.push("version".to_owned()),
            Self::Continuation => args.push("continuation".to_owned()),
            Self::Validate {
                file,
                max_skill_size,
            } => {
                args.push("validate".to_owned());
                args.push("--file".to_owned());
                args.push(path_argument(file));
                if let Some(max_skill_size) = max_skill_size {
                    args.push("--max-skill-size".to_owned());
                    args.push(max_skill_size.to_string());
                }
            }
            Self::Verify {
                command,
                args: extra,
            } => {
                args.push("verify".to_owned());
                args.push(command.clone());
                args.extend(extra.iter().cloned());
            }
            Self::Report { run_dir } => {
                args.push("report".to_owned());
                args.push("--run-dir".to_owned());
                args.push(path_argument(run_dir));
            }
            Self::Skill {
                skill,
                hermes_path,
                dataset,
                optimizer_model,
                eval_model,
                output_dir,
                dry_run,
                apply,
                max_iterations,
                extra_args,
            } => {
                args.push("skill".to_owned());
                args.push("--skill".to_owned());
                args.push(skill.clone());
                if let Some(path) = hermes_path {
                    args.push("--hermes-path".to_owned());
                    args.push(path_argument(path));
                }
                if let Some(path) = dataset {
                    args.push("--dataset".to_owned());
                    args.push(path_argument(path));
                }
                if let Some(model) = optimizer_model {
                    args.push("--optimizer-model".to_owned());
                    args.push(model.clone());
                }
                if let Some(model) = eval_model {
                    args.push("--eval-model".to_owned());
                    args.push(model.clone());
                }
                if let Some(path) = output_dir {
                    args.push("--output-dir".to_owned());
                    args.push(path_argument(path));
                }
                if *dry_run {
                    args.push("--dry-run".to_owned());
                }
                if *apply {
                    args.push("--apply".to_owned());
                }
                if let Some(max_iterations) = max_iterations {
                    args.push("--max-iterations".to_owned());
                    args.push(max_iterations.to_string());
                }
                args.extend(live_args.unwrap_or(extra_args.as_slice()).iter().cloned());
            }
        }
        args
    }
}

/// Resolved executable location and how it was selected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvolveBinaryInfo {
    /// Resolved executable path.
    pub path: PathBuf,
    /// Resolution mechanism (`"override"` or `"path"`).
    pub source: &'static str,
}

/// Typed process result documented by the external command interface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvolveExitStatus {
    /// Success, including an improvement or dry run.
    Success,
    /// Domain error, invalid input, or failed gate.
    DomainError,
    /// Command-line usage or argument parsing failure.
    Usage,
    /// No deployable or significant improvement.
    NoImprovement,
    /// Evaluation skipped because too few examples were available.
    EvaluationSkipped,
    /// Exhausted shared call or wall-clock budget.
    BudgetExhausted,
}

impl EvolveExitStatus {
    /// Return the documented numeric process status.
    pub const fn code(self) -> i32 {
        match self {
            Self::Success => 0,
            Self::DomainError => 1,
            Self::Usage => 2,
            Self::NoImprovement => 3,
            Self::EvaluationSkipped => 4,
            Self::BudgetExhausted => 5,
        }
    }

    /// Convert a numeric status, rejecting undocumented or unavailable codes.
    pub fn from_code(code: i32) -> HermesResult<Self> {
        match code {
            0 => Ok(Self::Success),
            1 => Ok(Self::DomainError),
            2 => Ok(Self::Usage),
            3 => Ok(Self::NoImprovement),
            4 => Ok(Self::EvaluationSkipped),
            5 => Ok(Self::BudgetExhausted),
            -1 => Err(HermesError::Tool(
                "evolve process terminated without an exit code".to_owned(),
            )),
            _ => Err(HermesError::Tool(format!(
                "evolve returned undocumented exit status {code}"
            ))),
        }
    }
}

/// Captured outcome of one bridge invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvolveRunOutcome {
    /// Documented numeric process exit status.
    pub exit_code: i32,
    /// Typed process exit status.
    pub status: EvolveExitStatus,
    /// Captured standard output text.
    pub stdout: String,
    /// Captured standard error text.
    pub stderr: String,
    /// Whether either stream exceeded the configured capture limit.
    pub truncated: bool,
}

fn path_argument(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn has_nul(value: &OsStr) -> bool {
    value.as_encoded_bytes().contains(&0)
}

#[cfg(unix)]
fn executable_mode(metadata: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::PermissionsExt;

    metadata.permissions().mode() & 0o111 != 0
}

#[cfg(not(unix))]
const fn executable_mode(_metadata: &std::fs::Metadata) -> bool {
    true
}

fn is_regular_executable(metadata: &std::fs::Metadata) -> bool {
    metadata.is_file() && executable_mode(metadata)
}

fn resolve_override_binary(path: &Path) -> HermesResult<EvolveBinaryInfo> {
    let raw = path.as_os_str();
    if raw.is_empty() {
        return Err(HermesError::Validation(
            "evolve binary path must not be empty".to_owned(),
        ));
    }
    if has_nul(raw) {
        return Err(HermesError::Security(
            "evolve binary path must not contain NUL bytes".to_owned(),
        ));
    }
    let metadata = match std::fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let display = path.display();
            return Err(HermesError::NotFound(format!(
                "evolve binary not found: {display}"
            )));
        }
        Err(error) => return Err(HermesError::Io(error)),
    };
    if metadata.file_type().is_symlink() {
        let display = path.display();
        return Err(HermesError::Security(format!(
            "refusing symlink evolve binary: {display}"
        )));
    }
    if !metadata.is_file() {
        let display = path.display();
        return Err(HermesError::Security(format!(
            "evolve binary must be a regular file: {display}"
        )));
    }
    if !executable_mode(&metadata) {
        let display = path.display();
        return Err(HermesError::Validation(format!(
            "evolve binary is not executable: {display}"
        )));
    }
    Ok(EvolveBinaryInfo {
        path: path.to_path_buf(),
        source: SOURCE_OVERRIDE,
    })
}

fn search_path_binary(path_var: &OsStr) -> HermesResult<EvolveBinaryInfo> {
    for directory in std::env::split_paths(path_var) {
        if directory.as_os_str().is_empty() || has_nul(directory.as_os_str()) {
            continue;
        }
        let candidate = directory.join(DEFAULT_EVOLVE_BIN_NAME);
        if has_nul(candidate.as_os_str()) {
            continue;
        }
        // The candidate leaf is inspected without following a symlink, so a
        // symlinked `evolve` is refused exactly like an explicit override
        // while symlinked parent directories keep resolving.
        let Ok(metadata) = std::fs::symlink_metadata(&candidate) else {
            continue;
        };
        if is_regular_executable(&metadata) {
            return Ok(EvolveBinaryInfo {
                path: candidate,
                source: SOURCE_PATH,
            });
        }
    }
    Err(HermesError::NotFound(format!(
        "evolve binary '{DEFAULT_EVOLVE_BIN_NAME}' not found in PATH"
    )))
}

/// Resolve the external binary from an explicit override or `PATH`.
///
/// Explicit overrides reject empty paths, NUL bytes, symlinks, missing paths,
/// non-regular files, and non-executable files. `PATH` searches skip empty or
/// NUL-containing entries and select the first regular executable file,
/// refusing a symlinked `evolve` leaf exactly like an override while symlinked
/// parent directories of a candidate remain valid.
pub fn resolve_evolve_binary(
    override_path: Option<&Path>,
    path_var: Option<&OsStr>,
) -> HermesResult<EvolveBinaryInfo> {
    if let Some(path) = override_path {
        return resolve_override_binary(path);
    }
    let Some(path_var) = path_var else {
        return Err(HermesError::NotFound(format!(
            "evolve binary '{DEFAULT_EVOLVE_BIN_NAME}' not found: PATH is unset"
        )));
    };
    search_path_binary(path_var)
}

fn validated_timeout(timeout: Duration) -> HermesResult<Duration> {
    if timeout.is_zero() {
        return Err(HermesError::Validation(
            "evolve timeout must be greater than zero".to_owned(),
        ));
    }
    if timeout > Duration::from_secs(MAX_EVOLVE_TIMEOUT_SECS) {
        return Err(HermesError::Validation(format!(
            "evolve timeout must not exceed {MAX_EVOLVE_TIMEOUT_SECS}s"
        )));
    }
    Ok(timeout)
}

fn resolve_binary_from_env<F>(
    config: &EvolveBridgeConfig,
    env_lookup: &F,
) -> HermesResult<EvolveBinaryInfo>
where
    F: Fn(&str) -> Option<OsString>,
{
    let override_path = config.binary_override.clone().or_else(|| {
        env_lookup(EVOLVE_BIN_ENV)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
    });
    let path_var = env_lookup("PATH");
    resolve_evolve_binary(override_path.as_deref(), path_var.as_deref())
}

fn configure_command<F>(
    command: &mut Command,
    config: &EvolveBridgeConfig,
    forward_env: &[String],
    env_lookup: &F,
) where
    F: Fn(&str) -> Option<OsString>,
{
    command.env_clear();
    for &name in allowed_env_vars() {
        if let Some(value) = env_lookup(name) {
            command.env(name, value);
        }
    }
    for name in forward_env {
        if let Some(value) = env_lookup(name) {
            command.env(name, value);
        }
    }
    command.env("HERMES_HOME", &config.hermes_home);
    if let Some(checkout) = &config.agent_repo {
        command.env("HERMES_AGENT_REPO", checkout);
    }
}

fn reject_nul_argument(argument: &str) -> HermesResult<()> {
    if argument.contains('\0') {
        return Err(HermesError::Validation(
            "evolve arguments must not contain NUL bytes".to_owned(),
        ));
    }
    Ok(())
}

const ALLOWED_FORWARD_ENV_VARS: &[&str] =
    &["HERMES_EVOLVE_API_KEY", "HERMES_EVOLVE_REFLECTION_API_KEY"];

fn validate_forward_env(names: &[String]) -> HermesResult<()> {
    if names.len() > ALLOWED_FORWARD_ENV_VARS.len() {
        return Err(HermesError::Validation(
            "evolve can forward at most one key variable per endpoint".to_owned(),
        ));
    }
    for (index, name) in names.iter().enumerate() {
        let mut characters = name.chars();
        let valid_first = characters
            .next()
            .is_some_and(|character| character == '_' || character.is_ascii_alphabetic());
        let valid_name = valid_first
            && characters.all(|character| character == '_' || character.is_ascii_alphanumeric())
            && name
                .chars()
                .any(|character| character.is_ascii_alphanumeric());
        if !valid_name {
            return Err(HermesError::Validation(
                "evolve key environment names must be valid variable names".to_owned(),
            ));
        }
        let allowed = ALLOWED_FORWARD_ENV_VARS.contains(&name.as_str());
        if is_dangerous_env_key(name) && !allowed {
            return Err(HermesError::Validation(
                "evolve key environment names must not use dangerous process variables".to_owned(),
            ));
        }
        if !allowed {
            return Err(HermesError::Validation(
                "evolve only forwards its dedicated key environment variables".to_owned(),
            ));
        }
        if names[..index].contains(name) {
            return Err(HermesError::Validation(
                "evolve key environment names must be unique".to_owned(),
            ));
        }
    }
    Ok(())
}

#[derive(Debug, Default)]
struct EvolveLiveOptions {
    args: Vec<String>,
    forward_env: Vec<String>,
    timeout: Option<Duration>,
}

struct PreparedEvolveInvocation {
    args: Vec<String>,
    forward_env: Vec<String>,
    timeout: Option<Duration>,
}

impl PreparedEvolveInvocation {
    fn new(subcommand: &EvolveSubcommand, json: bool) -> HermesResult<Self> {
        if let EvolveSubcommand::Verify { command, .. } = subcommand
            && command.trim().is_empty()
        {
            return Err(HermesError::Validation(
                "evolve verify command must not be empty".to_owned(),
            ));
        }
        let live = match subcommand {
            EvolveSubcommand::Skill { extra_args, .. } => parse_live_options(extra_args)?,
            _ => EvolveLiveOptions::default(),
        };
        let args = subcommand.to_args_with_live_args(json, Some(&live.args));
        Ok(Self {
            args,
            forward_env: live.forward_env,
            timeout: live.timeout,
        })
    }
}

fn live_option_value<'a>(
    args: &'a [String],
    index: &mut usize,
    inline: Option<&'a str>,
) -> HermesResult<&'a str> {
    let value = if let Some(value) = inline {
        value
    } else {
        *index += 1;
        args.get(*index).map_or("", String::as_str)
    };
    if value.is_empty() || value.starts_with("--") {
        return Err(HermesError::Validation(
            "evolve live value options require a non-empty value".to_owned(),
        ));
    }
    Ok(value)
}

fn conflicting_key_source() -> HermesError {
    HermesError::Validation(
        "evolve key file and key environment options conflict and cannot be repeated".to_owned(),
    )
}

fn parse_live_options(extra_args: &[String]) -> HermesResult<EvolveLiveOptions> {
    let mut options = EvolveLiveOptions::default();
    let mut primary_key_seen = false;
    let mut reflection_key_seen = false;
    let mut remote_seen = false;
    let mut timeout_seen = false;
    let mut index = 0_usize;
    while index < extra_args.len() {
        let argument = &extra_args[index];
        if argument == "--" {
            options.args.extend(extra_args[index..].iter().cloned());
            break;
        }
        let (flag, inline) = argument
            .split_once('=')
            .map_or((argument.as_str(), None), |(flag, value)| {
                (flag, Some(value))
            });
        match flag {
            "--api-key-file" | "--api-key-env" => {
                if primary_key_seen {
                    return Err(conflicting_key_source());
                }
                primary_key_seen = true;
                let value = live_option_value(extra_args, &mut index, inline)?;
                if flag == "--api-key-env" && !options.forward_env.iter().any(|name| name == value)
                {
                    options.forward_env.push(value.to_owned());
                }
                options.args.push(flag.to_owned());
                options.args.push(value.to_owned());
            }
            "--reflection-api-key-file" | "--reflection-api-key-env" => {
                if reflection_key_seen {
                    return Err(conflicting_key_source());
                }
                reflection_key_seen = true;
                let value = live_option_value(extra_args, &mut index, inline)?;
                if flag == "--reflection-api-key-env"
                    && !options.forward_env.iter().any(|name| name == value)
                {
                    options.forward_env.push(value.to_owned());
                }
                options.args.push(flag.to_owned());
                options.args.push(value.to_owned());
            }
            "--allow-remote-endpoint" => {
                if remote_seen || inline.is_some() {
                    return Err(HermesError::Validation(
                        "evolve remote endpoint permission is a non-value flag used at most once"
                            .to_owned(),
                    ));
                }
                remote_seen = true;
                options.args.push(flag.to_owned());
            }
            "--timeout-secs" => {
                if timeout_seen {
                    return Err(HermesError::Validation(
                        "evolve timeout-secs cannot be repeated".to_owned(),
                    ));
                }
                timeout_seen = true;
                let value = live_option_value(extra_args, &mut index, inline)?;
                let seconds = value.parse::<u64>().map_err(|_| {
                    HermesError::Validation(
                        "evolve timeout-secs must be a positive integer".to_owned(),
                    )
                })?;
                options.timeout = Some(validated_timeout(Duration::from_secs(seconds))?);
            }
            _ => options.args.push(argument.clone()),
        }
        index += 1;
    }
    validate_forward_env(&options.forward_env)?;
    Ok(options)
}

enum CaptureEvent {
    Data(Vec<u8>),
    Finished { truncated: bool },
    Failed(std::io::Error),
}

type CaptureReceiver = Receiver<CaptureEvent>;

fn capture_stream<R>(mut reader: R, limit: usize, sender: &mpsc::Sender<CaptureEvent>)
where
    R: Read,
{
    let mut buffer = [0_u8; 8192];
    let mut captured = 0_usize;
    loop {
        match reader.read(&mut buffer) {
            Ok(0) => {
                let _ = sender.send(CaptureEvent::Finished { truncated: false });
                return;
            }
            Ok(read_bytes) => {
                let remaining = limit.saturating_sub(captured);
                let keep = read_bytes.min(remaining);
                if keep > 0
                    && sender
                        .send(CaptureEvent::Data(buffer[..keep].to_vec()))
                        .is_err()
                {
                    return;
                }
                captured = captured.saturating_add(keep);
                if read_bytes > remaining {
                    let _ = sender.send(CaptureEvent::Finished { truncated: true });
                    return;
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => {
                let _ = sender.send(CaptureEvent::Failed(error));
                return;
            }
        }
    }
}

fn spawn_capture<R>(reader: R, limit: usize, name: &str) -> std::io::Result<CaptureReceiver>
where
    R: Read + Send + 'static,
{
    let (sender, receiver) = mpsc::channel();
    let _ = std::thread::Builder::new()
        .name(name.to_owned())
        .spawn(move || capture_stream(reader, limit, &sender))?;
    Ok(receiver)
}

fn capture_disconnected_error() -> HermesError {
    HermesError::Io(std::io::Error::other(
        "evolve output reader terminated unexpectedly",
    ))
}

fn drain_capture(
    receiver: Option<CaptureReceiver>,
    deadline: Instant,
) -> HermesResult<(Vec<u8>, bool)> {
    let Some(receiver) = receiver else {
        return Ok((Vec::new(), false));
    };
    let mut bytes = Vec::new();
    let truncated = false;
    loop {
        let event = match receiver.try_recv() {
            Ok(event) => event,
            Err(TryRecvError::Empty) => {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Ok((bytes, truncated));
                }
                match receiver.recv_timeout(remaining) {
                    Ok(event) => event,
                    Err(RecvTimeoutError::Timeout) => return Ok((bytes, truncated)),
                    Err(RecvTimeoutError::Disconnected) => {
                        return Err(capture_disconnected_error());
                    }
                }
            }
            Err(TryRecvError::Disconnected) => return Err(capture_disconnected_error()),
        };
        match event {
            CaptureEvent::Data(chunk) => bytes.extend(chunk),
            CaptureEvent::Finished {
                truncated: stream_truncated,
            } => return Ok((bytes, truncated || stream_truncated)),
            CaptureEvent::Failed(error) => return Err(HermesError::Io(error)),
        }
    }
}

#[cfg(unix)]
fn kill_process_group_sync(pgid: u32) {
    use rustix::io::Errno;
    use rustix::process::{Pid, Signal, kill_process_group};

    let Some(pgid) = i32::try_from(pgid)
        .ok()
        .filter(|&pgid| pgid > 1)
        .and_then(Pid::from_raw)
    else {
        return;
    };
    if let Err(error) = kill_process_group(pgid, Signal::KILL)
        && error != Errno::SRCH
    {
        tracing::debug!(%error, "failed to signal evolve process group");
    }
}

#[cfg(not(unix))]
const fn kill_process_group_sync(_pgid: u32) {}

fn terminate_child(child: &mut Child) {
    kill_process_group_sync(child.id());
    let _ = child.kill();
}

fn wait_with_timeout(child: &mut Child, timeout: Duration) -> HermesResult<ExitStatus> {
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Ok(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    terminate_child(child);
                    let _ = child.wait();
                    let seconds = timeout.as_secs();
                    return Err(HermesError::Timeout(format!(
                        "evolve timed out after {seconds}s"
                    )));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(error) => {
                terminate_child(child);
                let _ = child.wait();
                return Err(HermesError::Io(error));
            }
        }
    }
}

fn run_evolve_with_env<F>(
    config: &EvolveBridgeConfig,
    subcommand: &EvolveSubcommand,
    json: bool,
    env_lookup: &F,
) -> HermesResult<EvolveRunOutcome>
where
    F: Fn(&str) -> Option<OsString>,
{
    #[cfg(unix)]
    use std::os::unix::process::CommandExt as _;

    let PreparedEvolveInvocation {
        args,
        forward_env,
        timeout,
    } = PreparedEvolveInvocation::new(subcommand, json)?;
    for argument in &args {
        reject_nul_argument(argument)?;
    }
    if has_nul(config.hermes_home.as_os_str()) {
        return Err(HermesError::Validation(
            "HERMES_HOME must not contain NUL bytes".to_owned(),
        ));
    }
    if let Some(checkout) = &config.agent_repo
        && has_nul(checkout.as_os_str())
    {
        return Err(HermesError::Validation(
            "HERMES_AGENT_REPO must not contain NUL bytes".to_owned(),
        ));
    }
    let timeout = validated_timeout(timeout.unwrap_or(config.timeout))?;
    let max_output_bytes = config.max_output_bytes.min(MAX_EVOLVE_OUTPUT_BYTES);
    let binary = resolve_binary_from_env(config, env_lookup)?;

    let mut command = Command::new(&binary.path);
    command
        .args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    command.process_group(0);
    configure_command(&mut command, config, &forward_env, env_lookup);

    let mut child = command.spawn()?;
    let stdout_reader = match child.stdout.take() {
        Some(pipe) => match spawn_capture(pipe, max_output_bytes, "evolve-stdout") {
            Ok(handle) => Some(handle),
            Err(error) => {
                terminate_child(&mut child);
                let _ = child.wait();
                return Err(HermesError::Io(error));
            }
        },
        None => None,
    };
    let stderr_reader = match child.stderr.take() {
        Some(pipe) => match spawn_capture(pipe, max_output_bytes, "evolve-stderr") {
            Ok(handle) => Some(handle),
            Err(error) => {
                terminate_child(&mut child);
                let _ = child.wait();
                return Err(HermesError::Io(error));
            }
        },
        None => None,
    };
    let status = wait_with_timeout(&mut child, timeout)?;
    let drain_deadline = Instant::now() + PIPE_DRAIN_GRACE;
    let (stdout_bytes, stdout_truncated) = drain_capture(stdout_reader, drain_deadline)?;
    let (stderr_bytes, stderr_truncated) = drain_capture(stderr_reader, drain_deadline)?;
    let exit_code = status.code().unwrap_or(-1);
    let exit_status = EvolveExitStatus::from_code(exit_code)?;
    Ok(EvolveRunOutcome {
        exit_code,
        status: exit_status,
        stdout: String::from_utf8_lossy(&stdout_bytes).into_owned(),
        stderr: String::from_utf8_lossy(&stderr_bytes).into_owned(),
        truncated: stdout_truncated || stderr_truncated,
    })
}

/// Run the resolved `evolve` binary with a strict argument array.
///
/// Arguments are rejected when they contain NUL bytes. The timeout must be
/// nonzero and no greater than `MAX_EVOLVE_TIMEOUT_SECS`. The environment is
/// cleared and rebuilt from a non-secret allowlist, exactly the key variables
/// named by live key options, `HERMES_HOME`, and optional `HERMES_AGENT_REPO`.
/// Output capture and post-exit draining are bounded. Undocumented or missing
/// exit codes are errors; the six documented codes receive a typed status.
pub fn run_evolve(
    config: &EvolveBridgeConfig,
    subcommand: &EvolveSubcommand,
    json: bool,
) -> HermesResult<EvolveRunOutcome> {
    run_evolve_with_env(config, subcommand, json, &|name: &str| {
        std::env::var_os(name)
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_lines)]
mod tests {
    #[cfg(unix)]
    use std::collections::BTreeMap;
    use std::ffi::OsString;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::time::Duration;

    use hermes_core::HermesError;
    use tempfile::tempdir;

    use super::{
        EvolveBridgeConfig, EvolveExitStatus, EvolveSubcommand, MAX_EVOLVE_TIMEOUT_SECS,
        PreparedEvolveInvocation, allowed_env_vars, configure_command, parse_live_options,
        resolve_evolve_binary, run_evolve_with_env, validate_forward_env, validated_timeout,
    };

    #[cfg(unix)]
    use super::{
        DEFAULT_EVOLVE_BIN_NAME, EVOLVE_BIN_ENV, EvolveRunOutcome, MAX_EVOLVE_OUTPUT_BYTES,
        run_evolve,
    };

    fn argv(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_owned()).collect()
    }

    fn skill_with_extra_args(extra_args: Vec<String>) -> EvolveSubcommand {
        EvolveSubcommand::Skill {
            skill: "example".to_owned(),
            hermes_path: None,
            dataset: None,
            optimizer_model: None,
            eval_model: None,
            output_dir: None,
            dry_run: false,
            apply: false,
            max_iterations: None,
            extra_args,
        }
    }

    #[cfg(unix)]
    fn write_script(path: &Path, body: &str) {
        use std::io::Write;
        use std::os::unix::fs::PermissionsExt;

        let tmp = path.with_extension("tmp");
        let mut file = std::fs::File::create(&tmp).unwrap();
        file.write_all(body.as_bytes()).unwrap();
        file.sync_all().unwrap();
        drop(file);
        let mut permissions = std::fs::metadata(&tmp).unwrap().permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(&tmp, permissions).unwrap();
        std::fs::rename(&tmp, path).unwrap();
    }

    #[cfg(unix)]
    fn retry_executable_busy<T>(
        mut run: impl FnMut() -> hermes_core::HermesResult<T>,
    ) -> hermes_core::HermesResult<T> {
        match run() {
            Err(HermesError::Io(error))
                if error.kind() == std::io::ErrorKind::ExecutableFileBusy =>
            {
                run()
            }
            result => result,
        }
    }

    #[cfg(unix)]
    fn run_stub(
        config: &EvolveBridgeConfig,
        subcommand: &EvolveSubcommand,
        json: bool,
        env: &[(&str, &str)],
    ) -> hermes_core::HermesResult<EvolveRunOutcome> {
        let lookup: BTreeMap<String, OsString> = env
            .iter()
            .map(|(key, value)| ((*key).to_owned(), OsString::from(value)))
            .collect();
        retry_executable_busy(|| {
            run_evolve_with_env(config, subcommand, json, &|name| lookup.get(name).cloned())
        })
    }

    #[test]
    fn builds_argument_arrays_without_json() {
        assert_eq!(EvolveSubcommand::Version.to_args(false), argv(&["version"]));
        assert_eq!(
            EvolveSubcommand::Continuation.to_args(false),
            argv(&["continuation"])
        );
        assert_eq!(
            EvolveSubcommand::Validate {
                file: PathBuf::from("SKILL.md"),
                max_skill_size: None,
            }
            .to_args(false),
            argv(&["validate", "--file", "SKILL.md"])
        );
        assert_eq!(
            EvolveSubcommand::Validate {
                file: PathBuf::from("suite.json"),
                max_skill_size: Some(4096),
            }
            .to_args(false),
            argv(&[
                "validate",
                "--file",
                "suite.json",
                "--max-skill-size",
                "4096",
            ])
        );
        assert_eq!(
            EvolveSubcommand::Verify {
                command: "workload-reach".to_owned(),
                args: Vec::new(),
            }
            .to_args(false),
            argv(&["verify", "workload-reach"])
        );
        assert_eq!(
            EvolveSubcommand::Verify {
                command: "workload-reach".to_owned(),
                args: vec!["--host".to_owned(), "example.invalid".to_owned()],
            }
            .to_args(false),
            argv(&["verify", "workload-reach", "--host", "example.invalid"])
        );
        assert_eq!(
            EvolveSubcommand::Report {
                run_dir: PathBuf::from("run"),
            }
            .to_args(false),
            argv(&["report", "--run-dir", "run"])
        );
        assert_eq!(
            EvolveSubcommand::Skill {
                skill: "review".to_owned(),
                hermes_path: None,
                dataset: None,
                optimizer_model: None,
                eval_model: None,
                output_dir: None,
                dry_run: false,
                apply: false,
                max_iterations: None,
                extra_args: Vec::new(),
            }
            .to_args(false),
            argv(&["skill", "--skill", "review"])
        );
        assert_eq!(
            EvolveSubcommand::Skill {
                skill: "review".to_owned(),
                hermes_path: Some(PathBuf::from("repo")),
                dataset: Some(PathBuf::from("set.jsonl")),
                optimizer_model: Some("opt-model".to_owned()),
                eval_model: Some("eval-model".to_owned()),
                output_dir: Some(PathBuf::from("runs")),
                dry_run: true,
                apply: true,
                max_iterations: Some(3),
                extra_args: vec!["--extra".to_owned(), "value".to_owned()],
            }
            .to_args(false),
            argv(&[
                "skill",
                "--skill",
                "review",
                "--hermes-path",
                "repo",
                "--dataset",
                "set.jsonl",
                "--optimizer-model",
                "opt-model",
                "--eval-model",
                "eval-model",
                "--output-dir",
                "runs",
                "--dry-run",
                "--apply",
                "--max-iterations",
                "3",
                "--extra",
                "value",
            ])
        );
    }

    #[test]
    fn places_json_before_every_subcommand() {
        assert_eq!(
            EvolveSubcommand::Version.to_args(true),
            argv(&["--json", "version"])
        );
        assert_eq!(
            EvolveSubcommand::Continuation.to_args(true),
            argv(&["--json", "continuation"])
        );
        assert_eq!(
            EvolveSubcommand::Validate {
                file: PathBuf::from("suite.json"),
                max_skill_size: Some(2048),
            }
            .to_args(true),
            argv(&[
                "--json",
                "validate",
                "--file",
                "suite.json",
                "--max-skill-size",
                "2048",
            ])
        );
        assert_eq!(
            EvolveSubcommand::Verify {
                command: "workload-reach".to_owned(),
                args: vec!["--host".to_owned(), "example.invalid".to_owned()],
            }
            .to_args(true),
            argv(&[
                "--json",
                "verify",
                "workload-reach",
                "--host",
                "example.invalid",
            ])
        );
        assert_eq!(
            EvolveSubcommand::Report {
                run_dir: PathBuf::from("run"),
            }
            .to_args(true),
            argv(&["--json", "report", "--run-dir", "run"])
        );
        assert_eq!(
            EvolveSubcommand::Skill {
                skill: "review".to_owned(),
                hermes_path: None,
                dataset: None,
                optimizer_model: Some("opt-model".to_owned()),
                eval_model: Some("eval-model".to_owned()),
                output_dir: None,
                dry_run: true,
                apply: false,
                max_iterations: Some(2),
                extra_args: vec!["--flag".to_owned()],
            }
            .to_args(true),
            argv(&[
                "--json",
                "skill",
                "--skill",
                "review",
                "--optimizer-model",
                "opt-model",
                "--eval-model",
                "eval-model",
                "--dry-run",
                "--max-iterations",
                "2",
                "--flag",
            ])
        );
    }

    #[test]
    fn rejects_nul_bytes_in_arguments() {
        let config = EvolveBridgeConfig::new(PathBuf::from("home"));
        let bad_commands = [
            EvolveSubcommand::Validate {
                file: PathBuf::from("bad\0file"),
                max_skill_size: None,
            },
            EvolveSubcommand::Verify {
                command: "bad\0target".to_owned(),
                args: Vec::new(),
            },
            EvolveSubcommand::Report {
                run_dir: PathBuf::from("bad\0run"),
            },
            EvolveSubcommand::Skill {
                skill: "ok".to_owned(),
                hermes_path: None,
                dataset: None,
                optimizer_model: None,
                eval_model: None,
                output_dir: None,
                dry_run: false,
                apply: false,
                max_iterations: None,
                extra_args: vec!["--flag\0".to_owned()],
            },
        ];
        let env = |_: &str| -> Option<OsString> { None };
        for command in bad_commands {
            let error = run_evolve_with_env(&config, &command, false, &env).unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{error}");
            assert!(error.to_string().contains("NUL"), "{error}");
        }
    }

    #[test]
    fn rejects_empty_or_whitespace_verify_command() {
        let config = EvolveBridgeConfig::new(PathBuf::from("home"));
        let env = |_: &str| -> Option<OsString> { None };
        for command in ["", "   ", "\t\n"] {
            let error = run_evolve_with_env(
                &config,
                &EvolveSubcommand::Verify {
                    command: command.to_owned(),
                    args: vec!["--ok".to_owned()],
                },
                false,
                &env,
            )
            .unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{error}");
            assert!(error.to_string().contains("must not be empty"), "{error}");
        }
    }

    #[test]
    fn default_allowlist_excludes_ambient_secrets() {
        let allowed = allowed_env_vars();
        assert!(!allowed.contains(&"OPENAI_API_KEY"));
        assert!(!allowed.contains(&"AWS_SECRET_ACCESS_KEY"));
        assert!(allowed.contains(&"OPENAI_BASE_URL"));
    }

    #[test]
    fn validates_key_environment_names_and_cardinality() {
        validate_forward_env(&argv(&[
            "HERMES_EVOLVE_API_KEY",
            "HERMES_EVOLVE_REFLECTION_API_KEY",
        ]))
        .unwrap();
        for name in [
            "",
            "   ",
            "BAD\0NAME",
            "BAD=NAME",
            "1BAD",
            "BAD-NAME",
            "PATH",
            "HOME",
            "LD_PRELOAD",
            "RUST_LOG",
            "OPENAI_API_KEY",
            "NOUS_API_KEY",
            "GITHUB_TOKEN",
            "BASH_ENV",
            "GCONV_PATH",
            "OPENSSL_CONF",
            "NODE_OPTIONS",
            "GIT_CONFIG_GLOBAL",
            "HERMES_GATEWAY_BEARER_TOKEN",
        ] {
            let error = validate_forward_env(&[name.to_owned()]).unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{error}");
        }
        let too_many = argv(&[
            "HERMES_EVOLVE_API_KEY",
            "HERMES_EVOLVE_REFLECTION_API_KEY",
            "HERMES_GATEWAY_BEARER_TOKEN",
        ]);
        assert!(validate_forward_env(&too_many).is_err());
    }

    #[test]
    fn assembles_key_file_arguments_and_removes_bridge_timeout() {
        let command = skill_with_extra_args(argv(&[
            "--api-key-file=identity/key",
            "--timeout-secs",
            "45",
            "--allow-remote-endpoint",
            "--request-timeout",
            "5",
        ]));
        let prepared = PreparedEvolveInvocation::new(&command, false).unwrap();
        assert_eq!(
            prepared.args,
            argv(&[
                "skill",
                "--skill",
                "example",
                "--api-key-file",
                "identity/key",
                "--allow-remote-endpoint",
                "--request-timeout",
                "5",
            ])
        );
        assert_eq!(prepared.timeout, Some(Duration::from_secs(45)));
        assert_eq!(prepared.forward_env, Vec::<String>::new());
    }

    #[test]
    fn end_of_options_preserves_all_trailing_arguments() {
        let trailing = argv(&[
            "--",
            "--api-key-env",
            "HERMES_EVOLVE_API_KEY",
            "--timeout-secs",
            "5",
        ]);
        let options = parse_live_options(&trailing).unwrap();
        assert_eq!(options.args, trailing);
        assert_eq!(options.forward_env, Vec::<String>::new());
        assert_eq!(options.timeout, None);
    }

    #[test]
    fn rejects_conflicting_key_sources() {
        for args in [
            argv(&[
                "--api-key-file",
                "identity/key",
                "--api-key-env",
                "HERMES_EVOLVE_API_KEY",
            ]),
            argv(&[
                "--reflection-api-key-env",
                "HERMES_EVOLVE_REFLECTION_API_KEY",
                "--reflection-api-key-file=identity/key",
            ]),
        ] {
            let error = parse_live_options(&args).unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{error}");
        }
    }

    #[test]
    fn rejects_zero_and_excessive_timeouts() {
        assert!(validated_timeout(Duration::ZERO).is_err());
        assert!(validated_timeout(Duration::from_secs(MAX_EVOLVE_TIMEOUT_SECS + 1)).is_err());
        assert_eq!(
            validated_timeout(Duration::from_secs(15)).unwrap(),
            Duration::from_secs(15)
        );
        assert_eq!(
            validated_timeout(Duration::from_secs(MAX_EVOLVE_TIMEOUT_SECS)).unwrap(),
            Duration::from_secs(MAX_EVOLVE_TIMEOUT_SECS)
        );
        for seconds in [0, MAX_EVOLVE_TIMEOUT_SECS + 1] {
            let args = vec!["--timeout-secs".to_owned(), seconds.to_string()];
            let error = parse_live_options(&args).unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{error}");
        }
    }

    #[test]
    fn maps_documented_exit_codes_and_rejects_others() {
        for (code, expected) in [
            (0, EvolveExitStatus::Success),
            (1, EvolveExitStatus::DomainError),
            (2, EvolveExitStatus::Usage),
            (3, EvolveExitStatus::NoImprovement),
            (4, EvolveExitStatus::EvaluationSkipped),
            (5, EvolveExitStatus::BudgetExhausted),
        ] {
            assert_eq!(EvolveExitStatus::from_code(code).unwrap(), expected);
            assert_eq!(expected.code(), code);
        }
        for code in [-1, 6, 255] {
            assert!(EvolveExitStatus::from_code(code).is_err());
        }
    }

    #[cfg(unix)]
    #[test]
    fn resolves_override_and_path_executables() {
        let dir = tempdir().unwrap();
        let script = dir.path().join(DEFAULT_EVOLVE_BIN_NAME);
        write_script(&script, "#!/bin/sh\nexit 0\n");

        let override_info = resolve_evolve_binary(Some(&script), None).unwrap();
        assert_eq!(override_info.path, script);
        assert_eq!(override_info.source, "override");

        let path_var = dir.path().as_os_str().to_os_string();
        let path_info = resolve_evolve_binary(None, Some(path_var.as_os_str())).unwrap();
        assert_eq!(path_info.path, script);
        assert_eq!(path_info.source, "path");

        let first = tempdir().unwrap();
        let second = tempdir().unwrap();
        std::fs::write(first.path().join(DEFAULT_EVOLVE_BIN_NAME), "#!/bin/sh\n").unwrap();
        let second_script = second.path().join(DEFAULT_EVOLVE_BIN_NAME);
        write_script(&second_script, "#!/bin/sh\nexit 0\n");
        let joined = std::env::join_paths([first.path(), second.path()]).unwrap();
        let found = resolve_evolve_binary(None, Some(joined.as_os_str())).unwrap();
        assert_eq!(found.path, second_script);
        assert_eq!(found.source, "path");
    }

    #[cfg(unix)]
    #[test]
    fn refuses_symlink_override() {
        let dir = tempdir().unwrap();
        let target = dir.path().join("real");
        write_script(&target, "#!/bin/sh\nexit 0\n");
        let link = dir.path().join("link");
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let error = resolve_evolve_binary(Some(&link), None).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn path_discovery_refuses_symlinked_evolve_binary() {
        let dir = tempdir().unwrap();
        let target = dir.path().join("real-evolve");
        write_script(&target, "#!/bin/sh\nexit 0\n");
        let link = dir.path().join(DEFAULT_EVOLVE_BIN_NAME);
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let path_var = dir.path().as_os_str().to_os_string();
        let error = resolve_evolve_binary(None, Some(path_var.as_os_str())).unwrap_err();
        assert!(matches!(error, HermesError::NotFound(_)), "{error}");

        let later = tempdir().unwrap();
        let later_script = later.path().join(DEFAULT_EVOLVE_BIN_NAME);
        write_script(&later_script, "#!/bin/sh\nexit 0\n");
        let joined = std::env::join_paths([dir.path(), later.path()]).unwrap();
        let found = resolve_evolve_binary(None, Some(joined.as_os_str())).unwrap();
        assert_eq!(found.path, later_script);
        assert_eq!(found.source, "path");
    }

    #[cfg(unix)]
    #[test]
    fn path_discovery_allows_symlinked_parent_directories() {
        let real = tempdir().unwrap();
        let script = real.path().join(DEFAULT_EVOLVE_BIN_NAME);
        write_script(&script, "#!/bin/sh\nexit 0\n");
        let dir = tempdir().unwrap();
        let linked = dir.path().join("linked-bin");
        std::os::unix::fs::symlink(real.path(), &linked).unwrap();

        let path_var = std::env::join_paths([linked.as_os_str()]).unwrap();
        let found = resolve_evolve_binary(None, Some(path_var.as_os_str())).unwrap();
        assert_eq!(found.path, linked.join(DEFAULT_EVOLVE_BIN_NAME));
        assert_eq!(found.source, "path");
    }

    #[test]
    fn rejects_missing_empty_nonregular_and_unset_binary() {
        let dir = tempdir().unwrap();
        assert!(matches!(
            resolve_evolve_binary(Some(Path::new("")), None).unwrap_err(),
            HermesError::Validation(_)
        ));
        assert!(matches!(
            resolve_evolve_binary(Some(&dir.path().join("missing")), None).unwrap_err(),
            HermesError::NotFound(_)
        ));
        assert!(matches!(
            resolve_evolve_binary(Some(dir.path()), None).unwrap_err(),
            HermesError::Security(_)
        ));
        assert!(matches!(
            resolve_evolve_binary(None, None).unwrap_err(),
            HermesError::NotFound(_)
        ));
        let empty_path = OsString::from("");
        assert!(matches!(
            resolve_evolve_binary(None, Some(empty_path.as_os_str())).unwrap_err(),
            HermesError::NotFound(_)
        ));

        #[cfg(unix)]
        {
            let plain = dir.path().join("plain");
            std::fs::write(&plain, "#!/bin/sh\n").unwrap();
            assert!(matches!(
                resolve_evolve_binary(Some(&plain), None).unwrap_err(),
                HermesError::Validation(_)
            ));
            let nul = PathBuf::from("evolve\0name");
            assert!(matches!(
                resolve_evolve_binary(Some(&nul), None).unwrap_err(),
                HermesError::Security(_)
            ));
        }
    }

    #[cfg(unix)]
    #[test]
    fn public_run_evolve_executes_override_binary() {
        let dir = tempdir().unwrap();
        let script = dir.path().join(DEFAULT_EVOLVE_BIN_NAME);
        write_script(
            &script,
            "#!/bin/sh\nprintf 'ok:%s\\n' \"${HERMES_HOME:-}\"\n",
        );
        let home = dir.path().join("home");
        let mut config = EvolveBridgeConfig::new(home.clone());
        config.binary_override = Some(script);
        config.timeout = Duration::from_secs(5);
        config.max_output_bytes = MAX_EVOLVE_OUTPUT_BYTES;

        let outcome =
            retry_executable_busy(|| run_evolve(&config, &EvolveSubcommand::Version, false))
                .unwrap();
        assert_eq!(outcome.exit_code, 0);
        let home_text = home.display().to_string();
        let expected = format!("ok:{home_text}");
        let stdout = outcome.stdout.as_str();
        assert!(stdout.contains(&expected), "{stdout}");
    }

    #[cfg(unix)]
    #[test]
    fn live_subprocess_exports_home_and_scrubs_unlisted_env() {
        let dir = tempdir().unwrap();
        let script = dir.path().join(DEFAULT_EVOLVE_BIN_NAME);
        write_script(
            &script,
            "#!/bin/sh\n\
             printf 'home=%s\\n' \"${HERMES_HOME:-}\"\n\
             printf 'aws=%s\\n' \"${AWS_SECRET_ACCESS_KEY:-unset}\"\n\
             printf 'allowed=%s\\n' \"${NO_COLOR:-unset}\"\n\
             printf 'repo=%s\\n' \"${HERMES_AGENT_REPO:-unset}\"\n",
        );
        let home = dir.path().join("home");
        let checkout = dir.path().join("checkout");
        let mut config = EvolveBridgeConfig::new(home.clone());
        config.binary_override = Some(script);
        config.agent_repo = Some(checkout.clone());
        config.timeout = Duration::from_secs(5);
        config.max_output_bytes = 4096;

        let outcome = run_stub(
            &config,
            &EvolveSubcommand::Version,
            false,
            &[
                ("HERMES_HOME", "ignored-home"),
                ("AWS_SECRET_ACCESS_KEY", "must-not-leak"),
                ("NO_COLOR", "1"),
            ],
        )
        .unwrap();
        assert_eq!(outcome.exit_code, 0);
        let home_text = home.display().to_string();
        let checkout_text = checkout.display().to_string();
        let expected_home = format!("home={home_text}");
        let expected_repo = format!("repo={checkout_text}");
        let stdout = outcome.stdout.as_str();
        assert!(stdout.contains(&expected_home), "{stdout}");
        assert!(stdout.contains("aws=unset"), "{stdout}");
        assert!(stdout.contains("allowed=1"), "{stdout}");
        assert!(stdout.contains(&expected_repo), "{stdout}");
        assert!(!stdout.contains("must-not-leak"));
        assert!(!stdout.contains("ignored-home"));
    }

    #[cfg(unix)]
    #[test]
    fn scrubs_ambient_openai_api_key_by_default() {
        let dir = tempdir().unwrap();
        let script = dir.path().join(DEFAULT_EVOLVE_BIN_NAME);
        write_script(
            &script,
            "#!/bin/sh\nprintf 'openai=%s\\n' \"${OPENAI_API_KEY:-unset}\"\n",
        );
        let mut config = EvolveBridgeConfig::new(dir.path().join("home"));
        config.binary_override = Some(script);
        config.timeout = Duration::from_secs(5);
        config.max_output_bytes = 4096;

        let outcome = run_stub(
            &config,
            &EvolveSubcommand::Version,
            false,
            &[("OPENAI_API_KEY", "ambient-openai-secret")],
        )
        .unwrap();
        assert_eq!(outcome.exit_code, 0);
        assert_eq!(outcome.stdout, "openai=unset\n");
        assert!(!outcome.stdout.contains("ambient-openai-secret"));
    }

    #[test]
    fn forwards_only_evolve_dedicated_key_variables() {
        let options = parse_live_options(&argv(&[
            "--api-key-env",
            "HERMES_EVOLVE_API_KEY",
            "--reflection-api-key-env",
            "HERMES_EVOLVE_REFLECTION_API_KEY",
        ]))
        .unwrap();
        assert_eq!(
            options.forward_env,
            argv(&["HERMES_EVOLVE_API_KEY", "HERMES_EVOLVE_REFLECTION_API_KEY",])
        );

        let config = EvolveBridgeConfig::new(PathBuf::from("home"));
        let mut command = Command::new("unused");
        configure_command(
            &mut command,
            &config,
            &options.forward_env,
            &|name| match name {
                "HERMES_EVOLVE_API_KEY"
                | "HERMES_EVOLVE_REFLECTION_API_KEY"
                | "UNLISTED_SERVICE_KEY" => Some(OsString::from("placeholder")),
                _ => None,
            },
        );
        for name in ["HERMES_EVOLVE_API_KEY", "HERMES_EVOLVE_REFLECTION_API_KEY"] {
            assert!(command.get_envs().any(|(key, _)| key == name));
        }
        assert!(
            !command
                .get_envs()
                .any(|(name, _)| name == "UNLISTED_SERVICE_KEY")
        );
    }

    #[cfg(unix)]
    #[test]
    fn surviving_descendant_cannot_hang_output_drain() {
        use std::time::Instant;

        let dir = tempdir().unwrap();
        let script = dir.path().join(DEFAULT_EVOLVE_BIN_NAME);
        write_script(
            &script,
            "#!/bin/sh\nprintf 'parent-done\\n'\n(sleep 5) &\nexit 0\n",
        );
        let mut config = EvolveBridgeConfig::new(dir.path().join("home"));
        config.binary_override = Some(script);
        config.timeout = Duration::from_secs(5);
        config.max_output_bytes = 4096;

        let started = Instant::now();
        let outcome = run_stub(
            &config,
            &EvolveSubcommand::Version,
            false,
            &[("PATH", "/usr/bin:/bin")],
        )
        .unwrap();
        let elapsed = started.elapsed();
        assert_eq!(outcome.exit_code, 0);
        assert_eq!(outcome.stdout, "parent-done\n");
        assert!(elapsed < Duration::from_secs(3), "drain took {elapsed:?}");
    }

    #[cfg(unix)]
    #[test]
    fn live_subprocess_truncates_output_streams() {
        let dir = tempdir().unwrap();
        let script = dir.path().join(DEFAULT_EVOLVE_BIN_NAME);
        write_script(
            &script,
            "#!/bin/sh\n\
             (\n\
               i=0\n\
               while [ \"$i\" -lt 200 ]; do printf 'O'; i=$((i + 1)); done\n\
             ) &\n\
             (\n\
               i=0\n\
               while [ \"$i\" -lt 200 ]; do printf 'E' >&2; i=$((i + 1)); done\n\
             ) &\n\
             wait\n\
             exit 0\n",
        );
        let mut config = EvolveBridgeConfig::new(dir.path().join("home"));
        config.binary_override = Some(script);
        config.timeout = Duration::from_secs(5);
        config.max_output_bytes = 64;

        let outcome = run_stub(&config, &EvolveSubcommand::Continuation, false, &[]).unwrap();
        assert_eq!(outcome.exit_code, 0);
        assert!(outcome.truncated);
        assert_eq!(outcome.stdout, "O".repeat(64));
        assert_eq!(outcome.stderr, "E".repeat(64));

        config.max_output_bytes = 512;
        let full = run_stub(&config, &EvolveSubcommand::Continuation, false, &[]).unwrap();
        assert_eq!(full.exit_code, 0);
        assert!(!full.truncated);
        assert_eq!(full.stdout, "O".repeat(200));
        assert_eq!(full.stderr, "E".repeat(200));
    }

    #[cfg(unix)]
    #[test]
    fn live_subprocess_timeout_kills_process_group() {
        use std::time::Instant;

        let dir = tempdir().unwrap();
        let script = dir.path().join(DEFAULT_EVOLVE_BIN_NAME);
        let pid_file = dir.path().join("descendant.pid");
        let pid_file_text = pid_file.display().to_string();
        write_script(
            &script,
            &format!(
                "#!/bin/sh\n\
                 sleep 30 &\n\
                 printf '%s\\n' \"$!\" > \"{pid_file_text}\"\n\
                 while :; do sleep 30; done\n"
            ),
        );
        let mut config = EvolveBridgeConfig::new(dir.path().join("home"));
        config.binary_override = Some(script);
        config.timeout = Duration::from_millis(250);
        config.max_output_bytes = 1024;

        let started = Instant::now();
        let error = run_stub(
            &config,
            &EvolveSubcommand::Version,
            false,
            &[("PATH", "/usr/bin:/bin")],
        )
        .unwrap_err();
        let elapsed = started.elapsed();
        assert!(matches!(error, HermesError::Timeout(_)), "{error}");
        assert!(elapsed < Duration::from_secs(5), "timeout took {elapsed:?}");

        let descendant_pid = std::fs::read_to_string(pid_file)
            .unwrap()
            .trim()
            .parse::<i32>()
            .unwrap();
        let descendant = rustix::process::Pid::from_raw(descendant_pid).unwrap();
        let descendant_pid_text = descendant_pid.to_string();
        for _ in 0..50 {
            let gone = matches!(
                rustix::process::test_kill_process(descendant),
                Err(rustix::io::Errno::SRCH)
            );
            let zombie = Command::new("ps")
                .args(["-o", "stat=", "-p", &descendant_pid_text])
                .output()
                .is_ok_and(|output| {
                    !output.status.success()
                        || String::from_utf8_lossy(&output.stdout)
                            .trim()
                            .starts_with('Z')
                });
            if gone || zombie {
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        panic!("descendant process survived timeout");
    }

    #[cfg(unix)]
    #[test]
    fn resolves_override_from_environment_variable() {
        let dir = tempdir().unwrap();
        let script = dir.path().join(DEFAULT_EVOLVE_BIN_NAME);
        write_script(&script, "#!/bin/sh\nprintf 'from-env\\n'\n");
        let mut config = EvolveBridgeConfig::new(dir.path().join("home"));
        config.timeout = Duration::from_secs(5);
        let script_value = script.to_string_lossy().into_owned();

        let outcome = run_stub(
            &config,
            &EvolveSubcommand::Version,
            false,
            &[(EVOLVE_BIN_ENV, script_value.as_str())],
        )
        .unwrap();
        assert_eq!(outcome.exit_code, 0);
        assert_eq!(outcome.stdout, "from-env\n");
    }
}
