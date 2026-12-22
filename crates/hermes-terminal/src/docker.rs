#![forbid(unsafe_code)]
#![warn(missing_docs)]

//! Docker sandbox ownership cleanup helpers.
//!
//! Persistent sandboxes outlive their containers, so a root-run container can
//! leave setuid/setgid files behind in bind mounts that the host user cannot
//! safely reclaim. These helpers port the ownership handback fixes from the
//! reference implementation:
//!
//! - [`StripSandboxPrivileges`] builds a throwaway container that mounts only
//!   the existing sandbox binds and walks those sandbox trees. Nested bind
//!   mounts from the live container are deliberately **not** used as prune
//!   points: the throwaway does not mount them, so the underlying sandbox files
//!   beneath those paths must be walked and stripped.
//! - [`remove_workspace_containers`] stops each matching container, strips
//!   privileges from its sandbox binds, and only then removes it with
//!   `docker rm -v` (never `docker rm -f -v`).
//!
//! The command runner is injectable so both behaviors are deterministic in
//! unit tests without a Docker daemon.

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use hermes_core::{HermesError, HermesResult, SecretScope};

use crate::bounded::BoundedBuffer;
use crate::local::{RedactScopes, RedactingStream};

/// Docker label selecting Hermes workspace containers.
const WORKSPACE_LABEL: &str = "hermes-workspace";

/// Docker label every Hermes-managed container carries.
const AGENT_LABEL: &str = "hermes-agent";

/// Prefix for throwaway ownership-strip containers.
const HANDBACK_CONTAINER_PREFIX: &str = "hermes-handback-";

/// Private tmpfs root containing only generated cleanup bind destinations.
const CLEANUP_MOUNT_ROOT: &str = "/hermes-cleanup";

/// Maximum time a single Docker CLI invocation may run.
const DOCKER_CLI_TIMEOUT: Duration = Duration::from_secs(120);

/// Maximum captured standard output from one Docker CLI invocation.
const DOCKER_STDOUT_LIMIT: usize = 1024 * 1024;

/// Maximum captured standard error from one Docker CLI invocation.
const DOCKER_STDERR_LIMIT: usize = 8 * 1024;

/// Poll interval while waiting for a Docker CLI child process.
const DOCKER_POLL_INTERVAL: Duration = Duration::from_millis(20);

/// Grace period for capped stdout/stderr reader drains. Readers that finish are
/// joined; remaining waits stay bounded while descendant processes are killed.
const DOCKER_READER_GRACE: Duration = Duration::from_millis(250);

/// Per-entry mode clearing used by the direct `find -exec` action.
const STRIP_SPECIAL_BITS_SCRIPT: &str = "for p do \
[ ! -L \"$p\" ] || exit 1; \
chmod ug-s -- \"$p\" || exit 1; \
[ ! -L \"$p\" ] || exit 1; done";

/// Script that clears setuid/setgid bits and re-chowns each regular file to
/// its own UID. There are deliberately no pipelines: `find -exec ... +`
/// propagates failures from `find`, `stat`, and `chown`, and `set -e` aborts
/// immediately so the caller never treats a partial strip as success. Linux has
/// no portable no-follow `chmod -h`; checks on both sides of each non-atomic
/// `chmod` fail closed if an entry is observably replaced by a symlink.
const SAME_OWNER_CHOWN: &str = "set -e; \
\"$@\" \\( -type f -o -type d \\) ! -type l -perm /6000 \
-exec sh -c 'for p do \
[ ! -L \"$p\" ] || exit 1; \
chmod ug-s -- \"$p\" || exit 1; \
[ ! -L \"$p\" ] || exit 1; done' _ {} +; \
\"$@\" -type f ! -type l -exec sh -c 'for f do \
[ ! -L \"$f\" ] || exit 1; \
u=$(stat -c %u -- \"$f\") || exit 1; \
[ ! -L \"$f\" ] || exit 1; \
chown -h -- \"$u\" \"$f\" || exit 1; done' _ {} +";

/// One host-to-container bind mount used by a sandbox container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxMount {
    source: PathBuf,
    target: String,
}

impl SandboxMount {
    /// Create a sandbox bind mount description.
    #[must_use]
    pub fn new(source: impl Into<PathBuf>, target: impl Into<String>) -> Self {
        Self {
            source: source.into(),
            target: target.into(),
        }
    }

    /// Host directory mounted into the container.
    #[must_use]
    pub fn source(&self) -> &Path {
        &self.source
    }

    /// Container-side mount target.
    #[must_use]
    pub fn target(&self) -> &str {
        &self.target
    }
}

/// Captured result of one Docker CLI invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DockerCommandOutput {
    success: bool,
    stdout: String,
    stderr: String,
}

impl DockerCommandOutput {
    /// Create a captured command result.
    #[must_use]
    pub fn new(success: bool, stdout: impl Into<String>) -> Self {
        Self {
            success,
            stdout: stdout.into(),
            stderr: String::new(),
        }
    }

    /// Whether Docker exited successfully.
    #[must_use]
    pub fn succeeded(&self) -> bool {
        self.success
    }

    /// Captured, redacted standard output.
    #[must_use]
    pub fn stdout(&self) -> &str {
        &self.stdout
    }

    /// Captured, redacted standard error.
    #[must_use]
    pub fn stderr(&self) -> &str {
        &self.stderr
    }

    fn with_stderr(mut self, stderr: String) -> Self {
        self.stderr = stderr;
        self
    }
}

/// Executes a Docker CLI argv and captures its outcome.
///
/// Tests inject a deterministic fake; production callers can use
/// [`ProcessDockerCli`] or a daemon client with its own timeout policy.
pub trait DockerCliRunner {
    /// Run one complete `docker ...` argv and capture standard output.
    fn run(&mut self, argv: &[String]) -> HermesResult<DockerCommandOutput>;
}

/// Docker CLI runner backed by [`std::process::Command`].
#[derive(Debug, Clone, Default)]
pub struct ProcessDockerCli {
    secrets: Option<Arc<SecretScope>>,
}

impl ProcessDockerCli {
    /// Create a runner without a configured secret scope.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Redact both captured streams with `secrets` before returning or logging them.
    #[must_use]
    pub fn with_secrets(mut self, secrets: Arc<SecretScope>) -> Self {
        self.secrets = Some(secrets);
        self
    }

    fn run_with_deadlines(
        &self,
        argv: &[String],
        cli_timeout: Duration,
        reader_grace: Duration,
        reap_grace: Duration,
    ) -> HermesResult<DockerCommandOutput> {
        let Some((program, arguments)) = argv.split_first() else {
            return Err(HermesError::Validation(
                "Docker command argv must not be empty".to_owned(),
            ));
        };
        let mut command = docker_command(program, arguments);
        let mut child = command.spawn().map_err(HermesError::Io)?;
        let mut stdout_reader = child.stdout.take().map(|stream| {
            spawn_bounded_reader(
                stream,
                DOCKER_STDOUT_LIMIT,
                RedactScopes::new(self.secrets.clone(), None),
            )
        });
        let mut stderr_reader = child.stderr.take().map(|stream| {
            spawn_bounded_reader(
                stream,
                DOCKER_STDERR_LIMIT,
                RedactScopes::new(self.secrets.clone(), None),
            )
        });
        let deadline = Instant::now() + cli_timeout;
        let status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break Some(status),
                Ok(None) => {}
                Err(error) => {
                    terminate_child(&mut child, reap_grace);
                    return Err(HermesError::Io(error));
                }
            }
            if Instant::now() >= deadline {
                terminate_child(&mut child, reap_grace);
                break None;
            }
            std::thread::sleep(DOCKER_POLL_INTERVAL);
        };
        let reader_deadline = Instant::now() + reader_grace;
        let mut stdout = receive_bounded(&mut stdout_reader, reader_deadline);
        let mut stderr = receive_bounded(&mut stderr_reader, reader_deadline);
        if status.is_some() && (stdout.is_none() || stderr.is_none()) {
            terminate_child(&mut child, reap_grace);
            let reader_deadline = Instant::now() + reader_grace;
            if stdout.is_none() {
                stdout = receive_bounded(&mut stdout_reader, reader_deadline);
            }
            if stderr.is_none() {
                stderr = receive_bounded(&mut stderr_reader, reader_deadline);
            }
        }
        let stdout = stdout.unwrap_or_default();
        let stderr = stderr.unwrap_or_default();
        match status {
            Some(status) => {
                if !status.success() && !stderr.is_empty() {
                    tracing::warn!(stderr = %stderr, "Docker CLI invocation exited non-zero");
                }
                Ok(DockerCommandOutput::new(status.success(), stdout).with_stderr(stderr))
            }
            None => Err(HermesError::Io(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                format!(
                    "Docker CLI invocation timed out after {}s: {stderr}",
                    cli_timeout.as_secs()
                ),
            ))),
        }
    }
}

fn docker_command(program: &str, arguments: &[String]) -> Command {
    let mut command = Command::new(program);
    command
        .args(arguments)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for variable in [
        "LD_PRELOAD",
        "LD_AUDIT",
        "LD_LIBRARY_PATH",
        "DYLD_INSERT_LIBRARIES",
        "DYLD_LIBRARY_PATH",
    ] {
        command.env_remove(variable);
    }
    match sanitize_path(std::env::var_os("PATH").as_deref()) {
        Some(path) => {
            command.env("PATH", path);
        }
        None => {
            command.env_remove("PATH");
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    command
}

impl DockerCliRunner for ProcessDockerCli {
    fn run(&mut self, argv: &[String]) -> HermesResult<DockerCommandOutput> {
        self.run_with_deadlines(
            argv,
            DOCKER_CLI_TIMEOUT,
            DOCKER_READER_GRACE,
            DOCKER_READER_GRACE,
        )
    }
}

fn sanitize_path(value: Option<&std::ffi::OsStr>) -> Option<OsString> {
    let paths: Vec<PathBuf> = value
        .into_iter()
        .flat_map(std::env::split_paths)
        .filter(|path| path_is_safe_process_path(path))
        .collect();
    if paths.is_empty() {
        None
    } else {
        std::env::join_paths(paths).ok()
    }
}

fn path_is_safe_process_path(path: &Path) -> bool {
    if !path.is_absolute() {
        return false;
    }
    for component in path.components() {
        match component {
            Component::Prefix(_) => {
                #[cfg(not(windows))]
                {
                    return false;
                }
            }
            Component::RootDir | Component::Normal(_) => {}
            Component::CurDir | Component::ParentDir => return false,
        }
    }
    !path
        .as_os_str()
        .to_string_lossy()
        .split(['/', '\\'])
        .any(|component| matches!(component, "." | ".."))
}

fn read_bounded(reader: &mut impl Read, limit: usize, secrets: RedactScopes) -> String {
    let mut captured = BoundedBuffer::new(limit);
    let mut redacting = RedactingStream::new(secrets);
    let mut buffer = [0_u8; 8192];
    loop {
        match reader.read(&mut buffer) {
            Ok(0) => break,
            Ok(count) => redacting.push(&buffer[..count], |emitted| {
                captured.push(emitted.as_bytes());
                true
            }),
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => break,
        }
    }
    redacting.finish(|emitted| captured.push(emitted.as_bytes()));
    captured.finish()
}

#[derive(Debug)]
struct BoundedReader {
    receiver: std::sync::mpsc::Receiver<String>,
    worker: std::thread::JoinHandle<()>,
}

fn spawn_bounded_reader(
    mut stream: impl Read + Send + 'static,
    limit: usize,
    secrets: RedactScopes,
) -> BoundedReader {
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    let worker = std::thread::spawn(move || {
        let _ = sender.send(read_bounded(&mut stream, limit, secrets));
    });
    BoundedReader { receiver, worker }
}

fn receive_bounded(reader: &mut Option<BoundedReader>, deadline: Instant) -> Option<String> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    let received = reader.as_ref()?.receiver.recv_timeout(remaining);
    match received {
        Ok(text) => {
            if let Some(reader) = reader.take() {
                let _ = reader.worker.join();
            }
            Some(text)
        }
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
            if let Some(reader) = reader.take() {
                let _ = reader.worker.join();
            }
            None
        }
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => None,
    }
}

fn terminate_child(child: &mut std::process::Child, reap_grace: Duration) {
    crate::process_group::kill_process_group(child.id());
    let _ = child.kill();
    let deadline = Instant::now() + reap_grace;
    loop {
        match child.try_wait() {
            Ok(Some(_)) | Err(_) => return,
            Ok(None) if Instant::now() >= deadline => return,
            Ok(None) => std::thread::sleep(DOCKER_POLL_INTERVAL),
        }
    }
}

/// Inputs for one privilege-strip pass over a stopped sandbox container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StripSandboxPrivileges {
    container_id: String,
    image: String,
    mounts: Vec<SandboxMount>,
    live_only_mount_targets: Vec<String>,
    may_set_file_caps: bool,
}

impl StripSandboxPrivileges {
    /// Build a privilege-strip request.
    ///
    /// `live_only_mount_targets` records the nested mount destinations Docker
    /// reported for the live container. They are retained for diagnostics but
    /// are intentionally not used to prune the throwaway walk.
    #[must_use]
    pub fn new(
        container_id: impl Into<String>,
        image: impl Into<String>,
        mounts: Vec<SandboxMount>,
        live_only_mount_targets: Vec<String>,
        may_set_file_caps: bool,
    ) -> Self {
        Self {
            container_id: container_id.into(),
            image: image.into(),
            mounts,
            live_only_mount_targets,
            may_set_file_caps,
        }
    }

    /// Container whose sandbox binds are being stripped.
    #[must_use]
    pub fn container_id(&self) -> &str {
        &self.container_id
    }

    /// Image used for the throwaway helper container.
    #[must_use]
    pub fn image(&self) -> &str {
        &self.image
    }

    /// Sandbox binds that are mounted into the throwaway container.
    #[must_use]
    pub fn mounts(&self) -> &[SandboxMount] {
        &self.mounts
    }

    /// Nested live-container mount targets that must not prune the walk.
    #[must_use]
    pub fn live_only_mount_targets(&self) -> &[String] {
        &self.live_only_mount_targets
    }

    /// Whether the source container could write file capabilities.
    #[must_use]
    pub fn may_set_file_caps(&self) -> bool {
        self.may_set_file_caps
    }

    /// Validated absolute `find` argv for the generated cleanup mountpoints.
    ///
    /// The walk targets the private `/hermes-cleanup/mN` destinations that
    /// [`Self::throwaway_argv`] binds each source to, so the returned argv is
    /// executable inside the throwaway container as-is and never references
    /// caller-facing targets that are not mounted there. The prune list is
    /// always empty: live-only mounts are not mounted in the throwaway.
    pub fn walk_argv(&self) -> HermesResult<Vec<String>> {
        let mounts = validate_mounts(&self.mounts)?;
        let cleanup_targets = (0..mounts.len())
            .map(|index| format!("{CLEANUP_MOUNT_ROOT}/m{index}"))
            .collect::<Vec<_>>();
        sandbox_find_argv_from_targets(&cleanup_targets, &[], &[])
    }

    /// Complete argv for the throwaway container, including the walk command.
    pub fn throwaway_argv(&self, docker_exe: &str) -> HermesResult<Vec<String>> {
        validate_image(&self.image)?;
        let mounts = validate_mounts(&self.mounts)?;
        let cleanup_targets = (0..mounts.len())
            .map(|index| format!("{CLEANUP_MOUNT_ROOT}/m{index}"))
            .collect::<Vec<_>>();
        let walk = sandbox_find_argv_from_targets(&cleanup_targets, &[], &[])?;
        let mut argv = vec![
            docker_exe.to_owned(),
            "run".to_owned(),
            "--rm".to_owned(),
            "-i".to_owned(),
            "--pull".to_owned(),
            "never".to_owned(),
            "--network".to_owned(),
            "none".to_owned(),
            "--user".to_owned(),
            "0:0".to_owned(),
            "--cap-drop=ALL".to_owned(),
            "--cap-add".to_owned(),
            "CHOWN".to_owned(),
            "--cap-add".to_owned(),
            "DAC_OVERRIDE".to_owned(),
            "--cap-add".to_owned(),
            "FOWNER".to_owned(),
            "--security-opt=no-new-privileges:true".to_owned(),
            "--pids-limit".to_owned(),
            "64".to_owned(),
            "--label".to_owned(),
            "hermes-handback=1".to_owned(),
            "-e".to_owned(),
            "PATH=/usr/sbin:/usr/bin:/sbin:/bin".to_owned(),
            "-e".to_owned(),
            "LD_PRELOAD=".to_owned(),
            "-e".to_owned(),
            "LD_LIBRARY_PATH=".to_owned(),
            "-w".to_owned(),
            "/".to_owned(),
            "--name".to_owned(),
            format!(
                "{HANDBACK_CONTAINER_PREFIX}{}-{}",
                short_container_id(&self.container_id),
                uuid::Uuid::new_v4()
            ),
            "--tmpfs".to_owned(),
            format!("{CLEANUP_MOUNT_ROOT}:rw,nosuid,nodev,noexec"),
        ];
        for ((source, _), target) in mounts.into_iter().zip(cleanup_targets) {
            argv.push("--mount".to_owned());
            argv.push(format!("type=bind,src={},dst={target}", source.display()));
        }
        argv.push("--entrypoint".to_owned());
        argv.push(String::new());
        argv.push(self.image.clone());
        if self.may_set_file_caps {
            argv.push("/bin/sh".to_owned());
            argv.push("-c".to_owned());
            argv.push(SAME_OWNER_CHOWN.to_owned());
            argv.push("sh".to_owned());
            argv.extend(walk);
        } else {
            argv.extend(walk);
            argv.extend([
                "(".to_owned(),
                "-type".to_owned(),
                "f".to_owned(),
                "-o".to_owned(),
                "-type".to_owned(),
                "d".to_owned(),
                ")".to_owned(),
                "!".to_owned(),
                "-type".to_owned(),
                "l".to_owned(),
                "-perm".to_owned(),
                "/6000".to_owned(),
                "-exec".to_owned(),
                "sh".to_owned(),
                "-c".to_owned(),
                STRIP_SPECIAL_BITS_SCRIPT.to_owned(),
                "_".to_owned(),
                "{}".to_owned(),
                "+".to_owned(),
            ]);
        }
        Ok(argv)
    }
}

/// Strip sandbox privileges for one stopped container.
///
/// Returns `true` when the throwaway container exited successfully. A nonzero
/// throwaway exit or a spawn/transport failure is returned as an error so
/// callers cannot mistake a failed strip for a successful one. An empty mount
/// list performs no work and returns `false`.
pub fn strip_sandbox_privileges(
    runner: &mut dyn DockerCliRunner,
    docker_exe: &str,
    request: &StripSandboxPrivileges,
) -> HermesResult<bool> {
    if request.mounts.is_empty() {
        return Ok(false);
    }
    let argv = request.throwaway_argv(docker_exe)?;
    let helper_name = handback_container_name(&argv).map(str::to_owned);
    let force_remove_helper = |runner: &mut dyn DockerCliRunner| {
        if let Some(helper_name) = helper_name.as_deref() {
            let _ = runner.run(&[
                docker_exe.to_owned(),
                "rm".to_owned(),
                "-f".to_owned(),
                helper_name.to_owned(),
            ]);
        }
    };
    let output = match runner.run(&argv) {
        Ok(output) => output,
        Err(error) => {
            force_remove_helper(runner);
            return Err(error);
        }
    };
    if !output.succeeded() {
        // A non-zero throwaway exit can still leave the helper container
        // behind (created but failed, or stuck alive), so remove it by its
        // exact generated name before failing closed.
        force_remove_helper(runner);
        return Err(HermesError::Security(
            "throwaway privilege strip exited non-zero".to_owned(),
        ));
    }
    Ok(true)
}

fn handback_container_name(argv: &[String]) -> Option<&str> {
    if argv.get(1).map(String::as_str) != Some("run") {
        return None;
    }
    argv.windows(2).find_map(|pair| {
        let name = pair.get(1)?;
        (pair.first().map(String::as_str) == Some("--name")
            && name.starts_with(HANDBACK_CONTAINER_PREFIX))
        .then_some(name.as_str())
    })
}

/// Build a `find` argv that walks sandbox mounts without following symlinks.
///
/// `prune_mounts` prunes only mount points nested beneath one of the walked
/// targets. The privilege-strip path deliberately passes an empty list; this
/// helper remains public so the distinction is covered directly by tests.
pub fn sandbox_find_argv(
    mounts: &[SandboxMount],
    prune_mounts: &[String],
    tail: &[String],
) -> HermesResult<Vec<String>> {
    let targets = validate_mounts(mounts)?
        .into_iter()
        .map(|(_, target)| target)
        .collect::<Vec<_>>();
    sandbox_find_argv_from_targets(&targets, prune_mounts, tail)
}

fn sandbox_find_argv_from_targets(
    targets: &[String],
    prune_mounts: &[String],
    tail: &[String],
) -> HermesResult<Vec<String>> {
    let mut prune_points = BTreeSet::new();
    for point in prune_mounts {
        let normalized = validate_prune_mount(point)?;
        if targets
            .iter()
            .any(|target| posix_path_is_strictly_beneath(&normalized, target.as_str()))
        {
            prune_points.insert(normalized);
        }
    }

    let mut argv = vec!["/usr/bin/find".to_owned(), "-P".to_owned()];
    argv.extend(targets.iter().cloned());
    argv.push("-xdev".to_owned());
    if prune_points.is_empty() {
        argv.extend(tail.iter().cloned());
        return Ok(argv);
    }
    argv.push("(".to_owned());
    for (index, point) in prune_points.iter().enumerate() {
        if index > 0 {
            argv.push("-o".to_owned());
        }
        argv.push("-path".to_owned());
        argv.push(escape_find_glob(point));
    }
    argv.extend([")".to_owned(), "-prune".to_owned(), "-o".to_owned()]);
    argv.push("(".to_owned());
    if tail.is_empty() {
        argv.push("-false".to_owned());
    } else {
        argv.extend(tail.iter().cloned());
    }
    argv.push(")".to_owned());
    Ok(argv)
}

fn validate_image(image: &str) -> HermesResult<()> {
    if image.is_empty() {
        return Err(HermesError::Validation(
            "sandbox helper image must not be empty".to_owned(),
        ));
    }
    if image.starts_with('-') {
        return Err(HermesError::Validation(
            "sandbox helper image must not start with '-'".to_owned(),
        ));
    }
    if image
        .chars()
        .any(|character| character.is_whitespace() || character.is_control() || character == '\0')
    {
        return Err(HermesError::Validation(
            "sandbox helper image contains unsafe characters".to_owned(),
        ));
    }
    Ok(())
}

const SAFE_CONTAINER_ROOTS: &[&str] = &["/workspace", "/workspaces", "/data", "/mnt/data"];

const FORBIDDEN_CONTAINER_PATHS: &[&str] = &[
    "/bin",
    "/sbin",
    "/usr",
    "/lib",
    "/lib64",
    "/etc",
    "/proc",
    "/sys",
    "/dev",
    "/var/run",
    "/run",
    "/root",
    "/opt/hermes",
    "/usr/local/hermes",
    "/app/hermes",
    "/hermes",
    "/workspace/.hermes",
    "/workspace/.hermes-tools",
    "/workspaces/.hermes",
    "/data/.hermes",
    "/mnt/data/.hermes",
];

const FORBIDDEN_HOST_PATHS: &[&str] = &[
    "/etc",
    "/home",
    "/proc",
    "/root",
    "/sys",
    "/dev",
    "/run",
    "/var",
    "/var/run",
    "/var/run/docker.sock",
    "/var/lib",
    "/var/lib/docker",
    "/var/db",
    "/var/log",
    "/private/etc",
    "/private/var",
    "/private/var/run",
    "/private/var/db",
    "/private/var/lib",
    "/private/var/log",
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/lib32",
    "/opt",
    "/boot",
    "/srv",
    "/mnt",
    "/media",
    "/lost+found",
];

/// Host scratch roots rejected as exact mount sources only, so dedicated
/// subdirectories beneath them (for example a session's `tempfile::tempdir()`
/// directory) remain valid sandbox sources.
const EXACT_FORBIDDEN_HOST_PATHS: &[&str] = &[
    "/tmp",
    "/var/tmp",
    "/private/tmp",
    "/private/var",
    "/var/folders",
    "/private/var/folders",
];

/// Scratch namespaces whose dedicated non-root subdirectories remain valid
/// mount sources. The roots themselves are rejected via
/// [`EXACT_FORBIDDEN_HOST_PATHS`].
const SCRATCH_SUBDIR_ROOTS: &[&str] = &[
    "/tmp",
    "/private/tmp",
    "/var/tmp",
    "/private/var/tmp",
    "/var/folders",
    "/private/var/folders",
];

fn validate_mounts(mounts: &[SandboxMount]) -> HermesResult<Vec<(PathBuf, String)>> {
    if mounts.is_empty() {
        return Err(HermesError::Validation(
            "sandbox walk requires at least one mount".to_owned(),
        ));
    }
    let targets = validate_mount_targets(mounts)?;
    let sources = mounts
        .iter()
        .map(|mount| validate_mount_source(&mount.source))
        .collect::<HermesResult<Vec<_>>>()?;
    Ok(sources.into_iter().zip(targets).collect())
}

fn validate_mount_targets(mounts: &[SandboxMount]) -> HermesResult<Vec<String>> {
    let targets = mounts
        .iter()
        .map(|mount| validate_mount_target(&mount.target))
        .collect::<HermesResult<Vec<_>>>()?;
    for (index, target) in targets.iter().enumerate() {
        if targets[..index].iter().any(|other| {
            posix_path_is_or_beneath(target.as_str(), other.as_str())
                || posix_path_is_or_beneath(other.as_str(), target.as_str())
        }) {
            return Err(HermesError::Security(
                "sandbox mount targets must not duplicate, overlap, or nest".to_owned(),
            ));
        }
    }
    Ok(targets)
}

fn validate_mount_target(target: &str) -> HermesResult<String> {
    let normalized = normalize_container_mount_path("target", target)?;
    if normalized == "/" {
        return Err(HermesError::Validation(
            "sandbox mount target must not be the filesystem root".to_owned(),
        ));
    }
    if FORBIDDEN_CONTAINER_PATHS
        .iter()
        .any(|forbidden| posix_path_is_or_beneath(&normalized, forbidden))
    {
        return Err(HermesError::Security(
            "sandbox mount target would shadow a system or runtime path".to_owned(),
        ));
    }
    if !SAFE_CONTAINER_ROOTS
        .iter()
        .any(|root| posix_path_is_or_beneath(&normalized, root))
    {
        return Err(HermesError::Security(
            "sandbox mount target must be in a workspace or data namespace".to_owned(),
        ));
    }
    Ok(normalized)
}

fn validate_mount_source(source: &Path) -> HermesResult<PathBuf> {
    let raw = source.to_str().ok_or_else(|| {
        HermesError::Validation("sandbox mount source must be valid UTF-8".to_owned())
    })?;
    #[cfg(windows)]
    reject_sensitive_windows_host_source(raw)?;
    let normalized = normalize_host_mount_path("source", raw)?;
    validate_host_source_confinement(&normalized)?;
    reject_symlink_components(&normalized)?;

    let metadata = std::fs::symlink_metadata(&normalized).map_err(|error| {
        HermesError::Validation(format!("sandbox mount source is not accessible: {error}"))
    })?;
    if metadata.file_type().is_symlink() {
        return Err(HermesError::Security(
            "sandbox mount source must not be a symlink".to_owned(),
        ));
    }
    if !metadata.is_dir() {
        return Err(HermesError::Validation(
            "sandbox mount source must be a directory".to_owned(),
        ));
    }
    let canonical = std::fs::canonicalize(&normalized).map_err(|error| {
        HermesError::Validation(format!(
            "sandbox mount source could not be canonicalized: {error}"
        ))
    })?;
    let canonical_raw = canonical.to_str().ok_or_else(|| {
        HermesError::Validation("sandbox mount source must canonicalize to valid UTF-8".to_owned())
    })?;
    let canonical = normalize_host_mount_path("source", canonical_raw)?;
    validate_host_source_confinement(&canonical)?;
    Ok(canonical)
}

/// Normalize a container-side POSIX mount path without consulting any host
/// platform path semantics.
///
/// Container targets always live in the Linux guest, where `Path::is_absolute`
/// and separator handling on a Windows host would otherwise misclassify them.
fn normalize_container_mount_path(label: &str, value: &str) -> HermesResult<String> {
    validate_mount_value(label, value)?;
    if value.contains('\\') {
        return Err(HermesError::Validation(format!(
            "sandbox mount {label} must not contain backslashes"
        )));
    }
    if !value.starts_with('/') {
        return Err(HermesError::Validation(format!(
            "sandbox mount {label} must be an absolute path"
        )));
    }
    let mut components = Vec::new();
    for component in value.split('/') {
        match component {
            "" => {}
            "." | ".." => {
                return Err(HermesError::Validation(format!(
                    "sandbox mount {label} must not contain '.' or '..' components"
                )));
            }
            component => components.push(component),
        }
    }
    if components.is_empty() {
        Ok("/".to_owned())
    } else {
        Ok(format!("/{}", components.join("/")))
    }
}

#[cfg(not(windows))]
fn normalize_host_mount_path(label: &str, value: &str) -> HermesResult<PathBuf> {
    validate_mount_value(label, value)?;
    if !value.starts_with('/') || !Path::new(value).is_absolute() {
        return Err(HermesError::Validation(format!(
            "sandbox mount {label} must be an absolute path"
        )));
    }
    let mut normalized = PathBuf::new();
    for component in Path::new(value).components() {
        match component {
            Component::RootDir => normalized.push(Path::new("/")),
            Component::Normal(component) => normalized.push(component),
            Component::CurDir | Component::ParentDir | Component::Prefix(_) => {
                return Err(HermesError::Validation(format!(
                    "sandbox mount {label} must not contain '.' or '..' components"
                )));
            }
        }
    }
    if value
        .split('/')
        .any(|component| matches!(component, "." | ".."))
    {
        return Err(HermesError::Validation(format!(
            "sandbox mount {label} must not contain '.' or '..' components"
        )));
    }
    Ok(normalized)
}

#[cfg(windows)]
fn normalize_host_mount_path(label: &str, value: &str) -> HermesResult<PathBuf> {
    validate_mount_value(label, value)?;
    let value = strip_windows_verbatim_drive_prefix(value)?;
    if value.starts_with('/') {
        return Err(HermesError::Validation(format!(
            "sandbox mount {label} must be an absolute Windows path"
        )));
    }
    if value
        .split(['/', '\\'])
        .any(|component| matches!(component, "." | ".."))
    {
        return Err(HermesError::Validation(format!(
            "sandbox mount {label} must not contain '.' or '..' components"
        )));
    }
    let path = Path::new(value);
    if !path.is_absolute() {
        return Err(HermesError::Validation(format!(
            "sandbox mount {label} must be an absolute path"
        )));
    }
    let Some(Component::Prefix(prefix)) = path.components().next() else {
        return Err(HermesError::Security(format!(
            "sandbox mount {label} must not use a Windows device or verbatim path"
        )));
    };
    if !matches!(
        prefix.kind(),
        std::path::Prefix::Disk(_) | std::path::Prefix::UNC(_, _)
    ) {
        return Err(HermesError::Security(format!(
            "sandbox mount {label} must not use a Windows device or verbatim path"
        )));
    }
    Ok(path.to_path_buf())
}

#[cfg(windows)]
fn reject_sensitive_windows_host_source(value: &str) -> HermesResult<()> {
    if value.starts_with('/') {
        let normalized = normalize_container_mount_path("source", value)?;
        validate_unix_host_source_confinement(&normalized)?;
    }
    let temp_dir = std::env::temp_dir();
    if windows_path_is_sensitive_host_root(value, &temp_dir.to_string_lossy()) {
        return Err(HermesError::Security(
            "sandbox mount source exposes a sensitive host path".to_owned(),
        ));
    }
    Ok(())
}

/// Strip a `\\?\C:\...` drive verbatim prefix while refusing UNC verbatim and
/// device namespaces outright.
#[cfg(any(windows, test))]
fn strip_windows_verbatim_drive_prefix(value: &str) -> HermesResult<&str> {
    if let Some(rest) = value.strip_prefix("\\\\?\\") {
        if rest
            .get(..4)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("UNC\\"))
        {
            return Err(HermesError::Security(
                "sandbox mount source must not use a UNC verbatim path".to_owned(),
            ));
        }
        let bytes = rest.as_bytes();
        if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
            return Ok(rest);
        }
        return Err(HermesError::Security(
            "sandbox mount source must not use an unsupported verbatim path".to_owned(),
        ));
    }
    if value.starts_with("\\\\.\\") || value.starts_with("//?/") || value.starts_with("//./") {
        return Err(HermesError::Security(
            "sandbox mount source must not use a Windows device path".to_owned(),
        ));
    }
    Ok(value)
}

fn posix_path_is_or_beneath(path: &str, parent: &str) -> bool {
    path == parent
        || (path.starts_with(parent)
            && (parent == "/" || path.as_bytes().get(parent.len()) == Some(&b'/')))
}

fn posix_path_is_strictly_beneath(path: &str, parent: &str) -> bool {
    path != parent && posix_path_is_or_beneath(path, parent)
}

fn validate_host_source_confinement(source: &Path) -> HermesResult<()> {
    let raw = source.to_str().ok_or_else(|| {
        HermesError::Validation("sandbox mount source must be valid UTF-8".to_owned())
    })?;
    validate_unix_host_source_confinement(raw)?;
    #[cfg(windows)]
    {
        let temp_dir = std::env::temp_dir();
        if windows_path_is_sensitive_host_root(raw, &temp_dir.to_string_lossy()) {
            return Err(HermesError::Security(
                "sandbox mount source exposes a sensitive host path".to_owned(),
            ));
        }
    }
    Ok(())
}

fn validate_unix_host_source_confinement(value: &str) -> HermesResult<()> {
    if !value.starts_with('/') {
        return Ok(());
    }
    let normalized = normalize_container_mount_path("source", value)?;
    if normalized == "/" || EXACT_FORBIDDEN_HOST_PATHS.contains(&normalized.as_str()) {
        return Err(HermesError::Security(
            "sandbox mount source exposes a sensitive host path".to_owned(),
        ));
    }
    if SCRATCH_SUBDIR_ROOTS
        .iter()
        .any(|root| posix_path_is_strictly_beneath(&normalized, root))
    {
        return Ok(());
    }
    if FORBIDDEN_HOST_PATHS.iter().any(|forbidden| {
        posix_path_is_or_beneath(&normalized, forbidden)
            || posix_path_is_or_beneath(forbidden, normalized.as_str())
    }) {
        return Err(HermesError::Security(
            "sandbox mount source exposes a sensitive host path".to_owned(),
        ));
    }
    Ok(())
}

/// Pure Windows host-root classifier, shared by production validation and
/// cross-platform unit tests.
#[cfg(any(windows, test))]
fn windows_path_is_sensitive_host_root(value: &str, temp_dir: &str) -> bool {
    let value = strip_windows_verbatim_drive_prefix(value).unwrap_or(value);
    let temp_dir = strip_windows_verbatim_drive_prefix(temp_dir).unwrap_or(temp_dir);
    let value = value.trim_end_matches(['\\', '/']);
    let temp_dir = temp_dir.trim_end_matches(['\\', '/']);
    if !value.is_empty() && value.eq_ignore_ascii_case(temp_dir) {
        return true;
    }

    let (drive, rest) = windows_drive_prefix(value);
    if drive.is_some() && rest.trim_matches(['\\', '/']).is_empty() {
        return true;
    }
    if !rest.starts_with('\\') && !rest.starts_with('/') {
        return false;
    }
    let relative = rest.trim_start_matches(['\\', '/']);
    if relative.eq_ignore_ascii_case("Users") {
        return true;
    }
    [
        "Windows",
        "Program Files",
        "Program Files (x86)",
        "ProgramData",
        "System Volume Information",
        "$Recycle.Bin",
    ]
    .iter()
    .any(|root| windows_relative_is_or_beneath(relative, root))
}

#[cfg(any(windows, test))]
fn windows_drive_prefix(value: &str) -> (Option<char>, &str) {
    let bytes = value.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        (Some(char::from(bytes[0])), &value[2..])
    } else {
        (None, value)
    }
}

#[cfg(any(windows, test))]
fn windows_relative_is_or_beneath(path: &str, root: &str) -> bool {
    path.eq_ignore_ascii_case(root)
        || (path.len() > root.len()
            && path
                .get(..root.len())
                .is_some_and(|prefix| prefix.eq_ignore_ascii_case(root))
            && path
                .as_bytes()
                .get(root.len())
                .is_some_and(|separator| *separator == b'\\' || *separator == b'/'))
}

fn reject_symlink_components(path: &Path) -> HermesResult<()> {
    for ancestor in path.ancestors() {
        match std::fs::symlink_metadata(ancestor) {
            Ok(metadata) if metadata.file_type().is_symlink() => {
                #[cfg(target_os = "macos")]
                {
                    // macOS tempdirs legitimately traverse the two SIP-sealed
                    // root aliases; every other symlink ancestor still fails.
                    let target = std::fs::read_link(ancestor).ok();
                    if crate::local::macos_system_root_alias_is_verified(
                        ancestor,
                        target.as_deref(),
                    ) {
                        continue;
                    }
                }
                return Err(HermesError::Security(
                    "sandbox mount source must not contain symlink components".to_owned(),
                ));
            }
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(HermesError::Validation(format!(
                    "sandbox mount source is not accessible: {error}"
                )));
            }
        }
    }
    Ok(())
}

fn validate_mount_value(label: &str, value: &str) -> HermesResult<()> {
    if value.is_empty() {
        return Err(HermesError::Validation(format!(
            "sandbox mount {label} must not be empty"
        )));
    }
    if value
        .chars()
        .any(|character| character.is_control() || matches!(character, ',' | '"' | '\''))
    {
        return Err(HermesError::Validation(format!(
            "sandbox mount {label} contains unsafe mount-value characters"
        )));
    }
    Ok(())
}

fn validate_prune_mount(point: &str) -> HermesResult<String> {
    let normalized = normalize_container_mount_path("prune", point)?;
    if normalized == "/" {
        return Err(HermesError::Validation(
            "sandbox prune mount must not be the filesystem root".to_owned(),
        ));
    }
    Ok(normalized)
}

/// Remove every Hermes container bound to a recreated workspace.
///
/// For each container ID listed by Docker the sequence is:
///
/// 1. `docker update --restart=no <cid>` best-effort so a restart policy cannot
///    race the stop/strip/remove sequence;
/// 2. `docker stop -t 0 <cid>`; a failed stop leaves that container untouched;
/// 3. `strip` (normally [`strip_sandbox_privileges`]) while the stopped
///    container's binds are still inspectable;
/// 4. `docker rm -v <cid>` with no `-f`, only after the strip succeeds.
///
/// A privilege-strip failure is logged and skips removal so privileged files on
/// host bind mounts are never orphaned behind a deleted container. Returns the
/// number of containers removed.
pub fn remove_workspace_containers(
    runner: &mut dyn DockerCliRunner,
    docker_exe: &str,
    workspace_key: &str,
    strip: &mut dyn FnMut(&mut dyn DockerCliRunner, &str) -> HermesResult<()>,
) -> HermesResult<usize> {
    if workspace_key.is_empty()
        || workspace_key
            .chars()
            .any(|character| character.is_control() || matches!(character, ',' | '='))
    {
        return Err(HermesError::Validation(
            "workspace key must be a non-empty Docker label value".to_owned(),
        ));
    }
    let listing = runner.run(&[
        docker_exe.to_owned(),
        "ps".to_owned(),
        "-a".to_owned(),
        "--filter".to_owned(),
        format!("label={AGENT_LABEL}=1"),
        "--filter".to_owned(),
        format!("label={WORKSPACE_LABEL}={workspace_key}"),
        "--format".to_owned(),
        "{{.ID}}".to_owned(),
    ])?;
    if !listing.succeeded() {
        return Ok(0);
    }

    let mut removed = 0_usize;
    for container_id in listing
        .stdout()
        .lines()
        .map(str::trim)
        .filter(|candidate| !candidate.is_empty())
    {
        if !is_safe_container_id(container_id) {
            tracing::debug!(container = container_id, "skipping unsafe container ID");
            continue;
        }
        match runner.run(&[
            docker_exe.to_owned(),
            "update".to_owned(),
            "--restart=no".to_owned(),
            container_id.to_owned(),
        ]) {
            Ok(output) if output.succeeded() => {}
            Ok(_) => {
                tracing::warn!(
                    container = container_id,
                    "workspace container restart policy could not be disabled"
                );
            }
            Err(error) => {
                tracing::warn!(
                    %error,
                    container = container_id,
                    "workspace container restart policy update failed"
                );
            }
        }
        let stop = match runner.run(&[
            docker_exe.to_owned(),
            "stop".to_owned(),
            "-t".to_owned(),
            "0".to_owned(),
            container_id.to_owned(),
        ]) {
            Ok(output) => output,
            Err(error) => {
                tracing::debug!(%error, container = container_id, "workspace container stop failed");
                continue;
            }
        };
        if !stop.succeeded() {
            tracing::debug!(container = container_id, "workspace container did not stop");
            continue;
        }
        if let Err(error) = strip(runner, container_id) {
            tracing::warn!(
                %error,
                container = container_id,
                "sandbox privilege strip failed; keeping container to avoid orphaning privileged files"
            );
            continue;
        }
        let remove = match runner.run(&[
            docker_exe.to_owned(),
            "rm".to_owned(),
            "-v".to_owned(),
            container_id.to_owned(),
        ]) {
            Ok(output) => output,
            Err(error) => {
                tracing::debug!(%error, container = container_id, "workspace container removal failed");
                continue;
            }
        };
        if remove.succeeded() {
            removed += 1;
        }
    }
    Ok(removed)
}

fn short_container_id(container_id: &str) -> String {
    let sanitized: String = container_id
        .chars()
        .filter(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '_' | '-' | '.')
        })
        .take(12)
        .collect();
    if sanitized.is_empty() {
        "unknown".to_owned()
    } else {
        sanitized
    }
}

fn is_safe_container_id(container_id: &str) -> bool {
    (1..=256).contains(&container_id.len())
        && !container_id.starts_with('-')
        && container_id.chars().all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '_' | '-' | '.')
        })
}

fn escape_find_glob(path: &str) -> String {
    let mut escaped = String::with_capacity(path.len());
    for character in path.chars() {
        if matches!(character, '[' | ']' | '*' | '?' | '\\') {
            escaped.push('\\');
        }
        escaped.push(character);
    }
    escaped
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::VecDeque;

    use super::*;

    struct FakeDocker {
        calls: Vec<Vec<String>>,
        responses: VecDeque<HermesResult<DockerCommandOutput>>,
    }

    impl FakeDocker {
        fn new(responses: impl IntoIterator<Item = DockerCommandOutput>) -> Self {
            Self::with_results(responses.into_iter().map(Ok))
        }

        fn with_results(
            responses: impl IntoIterator<Item = HermesResult<DockerCommandOutput>>,
        ) -> Self {
            Self {
                calls: Vec::new(),
                responses: responses.into_iter().collect(),
            }
        }
    }

    impl DockerCliRunner for FakeDocker {
        fn run(&mut self, argv: &[String]) -> HermesResult<DockerCommandOutput> {
            self.calls.push(argv.to_vec());
            self.responses.pop_front().ok_or_else(|| {
                HermesError::Validation("fake Docker runner ran out of responses".to_owned())
            })?
        }
    }

    fn valid_mounts(source: &Path, targets: &[&str]) -> Vec<SandboxMount> {
        targets
            .iter()
            .map(|target| SandboxMount::new(source, *target))
            .collect()
    }

    fn successful(stdout: &str) -> DockerCommandOutput {
        DockerCommandOutput::new(true, stdout)
    }

    fn failed() -> DockerCommandOutput {
        DockerCommandOutput::new(false, "")
    }

    #[test]
    fn throwaway_walk_does_not_prune_live_only_mounts() {
        let source = tempfile::tempdir().unwrap();
        let mounts = valid_mounts(source.path(), &["/workspace/home", "/workspaces/shared"]);
        let live_only = vec![
            "/workspace/home/.hermes/skills".to_owned(),
            "/workspaces/shared/nested".to_owned(),
        ];
        let request = StripSandboxPrivileges::new(
            "0123456789abcdef",
            "sha256:example",
            mounts.clone(),
            live_only.clone(),
            false,
        );

        let walk = request
            .walk_argv()
            .unwrap_or_else(|error| panic!("walk command failed: {error}"));
        assert_eq!(walk.first().map(String::as_str), Some("/usr/bin/find"));
        assert_eq!(
            walk.iter().filter(|argument| *argument == "-path").count(),
            0
        );
        // The walk targets only the generated cleanup mountpoints that the
        // throwaway container actually binds, never the caller-facing paths.
        for (index, caller_target) in ["/workspace/home", "/workspaces/shared"].iter().enumerate() {
            assert_eq!(
                walk.iter()
                    .filter(|argument| *argument == &format!("/hermes-cleanup/m{index}"))
                    .count(),
                1,
                "walk must target the generated mountpoint for {caller_target}"
            );
            assert_eq!(
                walk.iter()
                    .filter(|argument| argument.as_str() == *caller_target)
                    .count(),
                0,
                "walk must not reference the caller target: {caller_target}"
            );
        }
        for live in &live_only {
            assert_eq!(
                walk.iter().filter(|argument| *argument == live).count(),
                0,
                "live-only mount must not prune the throwaway walk: {live}"
            );
        }

        let pruned = sandbox_find_argv(&mounts, &live_only, &[])
            .unwrap_or_else(|error| panic!("pruned walk command failed: {error}"));
        assert_eq!(
            pruned
                .iter()
                .filter(|argument| *argument == "-path")
                .count(),
            2
        );
    }

    #[test]
    fn strip_runs_the_throwaway_walk_without_privileged_prune_paths() {
        let source = tempfile::tempdir().unwrap();
        let mounts = valid_mounts(source.path(), &["/workspace/home"]);
        let request = StripSandboxPrivileges::new(
            "0123456789abcdef",
            "sha256:example",
            mounts,
            vec!["/workspace/home/.hermes/skills".to_owned()],
            true,
        );
        let mut runner = FakeDocker::new([successful("")]);
        let succeeded = strip_sandbox_privileges(&mut runner, "docker", &request)
            .unwrap_or_else(|error| panic!("strip command failed: {error}"));
        assert!(succeeded);
        assert_eq!(runner.calls.len(), 1);
        let argv = &runner.calls[0];
        assert_eq!(argv.first().map(String::as_str), Some("docker"));
        assert_eq!(argv.get(1).map(String::as_str), Some("run"));
        assert_eq!(
            argv.iter().filter(|argument| *argument == "-path").count(),
            0
        );
        assert!(!argv.iter().any(|argument| {
            argument == "/workspace/home" || argument == "/workspace/home/.hermes/skills"
        }));
        assert_eq!(
            argv.iter()
                .filter(|argument| *argument == "/hermes-cleanup/m0")
                .count(),
            1
        );
        assert!(argv.iter().any(|argument| {
            argument.starts_with("type=bind,src=") && argument.ends_with(",dst=/hermes-cleanup/m0")
        }));
        assert!(
            argv.iter()
                .any(|argument| argument == "/hermes-cleanup:rw,nosuid,nodev,noexec")
        );
    }

    #[test]
    fn workspace_removal_stops_strips_then_removes_without_force() {
        let source = tempfile::tempdir().unwrap();
        let mut runner = FakeDocker::new([
            successful("0123456789ab\n"),
            successful(""),
            successful(""),
            successful(""),
            successful(""),
        ]);
        let mut stripped = Vec::new();
        let removed = remove_workspace_containers(
            &mut runner,
            "docker",
            "workspace-digest",
            &mut |runner, container_id| {
                stripped.push(container_id.to_owned());
                let request = StripSandboxPrivileges::new(
                    container_id,
                    "sha256:example",
                    valid_mounts(source.path(), &["/workspace/home"]),
                    vec!["/workspace/home/.hermes/skills".to_owned()],
                    false,
                );
                strip_sandbox_privileges(runner, "docker", &request)?;
                Ok(())
            },
        )
        .unwrap_or_else(|error| panic!("workspace removal failed: {error}"));

        assert_eq!(removed, 1);
        assert_eq!(stripped, vec!["0123456789ab"]);
        assert_eq!(runner.calls.len(), 5);
        assert_eq!(
            runner.calls[0],
            vec![
                "docker",
                "ps",
                "-a",
                "--filter",
                "label=hermes-agent=1",
                "--filter",
                "label=hermes-workspace=workspace-digest",
                "--format",
                "{{.ID}}"
            ]
        );
        assert_eq!(
            runner.calls[1],
            vec!["docker", "update", "--restart=no", "0123456789ab"]
        );
        assert_eq!(
            runner.calls[2],
            vec!["docker", "stop", "-t", "0", "0123456789ab"]
        );
        assert_eq!(runner.calls[3].get(1).map(String::as_str), Some("run"));
        assert_eq!(
            runner.calls[3]
                .iter()
                .filter(|argument| *argument == "-path")
                .count(),
            0
        );
        assert!(runner.calls[3].iter().any(|argument| {
            argument.starts_with("type=bind,src=") && argument.ends_with(",dst=/hermes-cleanup/m0")
        }));
        assert_eq!(runner.calls[4], vec!["docker", "rm", "-v", "0123456789ab"]);
        assert_eq!(
            runner.calls[4]
                .iter()
                .filter(|argument| *argument == "-f")
                .count(),
            0
        );
    }

    #[test]
    fn workspace_removal_keeps_container_when_stop_fails() {
        let mut runner = FakeDocker::new([successful("0123456789ab\n"), successful(""), failed()]);
        let mut stripped = Vec::new();
        let removed = remove_workspace_containers(
            &mut runner,
            "docker",
            "workspace-digest",
            &mut |_runner, container_id| {
                stripped.push(container_id.to_owned());
                Ok(())
            },
        )
        .unwrap_or_else(|error| panic!("workspace removal failed: {error}"));

        assert_eq!(removed, 0);
        assert_eq!(stripped.len(), 0);
        assert_eq!(runner.calls.len(), 3);
        assert_eq!(
            runner.calls[2],
            vec!["docker", "stop", "-t", "0", "0123456789ab"]
        );
    }

    #[test]
    fn workspace_removal_keeps_container_when_strip_reports_an_error() {
        let mut runner =
            FakeDocker::new([successful("0123456789ab\n"), successful(""), successful("")]);
        let removed = remove_workspace_containers(
            &mut runner,
            "docker",
            "workspace-digest",
            &mut |_runner, _container_id| Err(HermesError::Security("strip failed".to_owned())),
        )
        .unwrap_or_else(|error| panic!("workspace removal failed: {error}"));

        assert_eq!(removed, 0);
        assert_eq!(runner.calls.len(), 3);
        assert!(
            runner
                .calls
                .iter()
                .all(|call| call.get(1).map(String::as_str) != Some("rm")),
            "a failed strip must not remove the container"
        );
    }

    #[test]
    fn strip_fails_closed_when_throwaway_exits_non_zero() {
        let source = tempfile::tempdir().unwrap();
        let request = StripSandboxPrivileges::new(
            "0123456789abcdef",
            "sha256:example",
            valid_mounts(source.path(), &["/workspace/home"]),
            Vec::new(),
            false,
        );
        let mut runner = FakeDocker::new([failed(), successful("")]);
        let result = strip_sandbox_privileges(&mut runner, "docker", &request);
        assert!(matches!(result, Err(HermesError::Security(_))));
        // A non-zero throwaway exit must still remove the helper container by
        // its exact generated name so it cannot linger.
        assert_eq!(runner.calls.len(), 2);
        let helper_name = handback_container_name(&runner.calls[0])
            .expect("throwaway run must include its helper name")
            .to_owned();
        assert_eq!(
            runner.calls[1],
            vec![
                "docker".to_owned(),
                "rm".to_owned(),
                "-f".to_owned(),
                helper_name,
            ]
        );
    }

    #[test]
    fn handback_timeout_force_removes_the_exact_helper_name() {
        let source = tempfile::tempdir().unwrap();
        let request = StripSandboxPrivileges::new(
            "0123456789abcdef",
            "sha256:example",
            valid_mounts(source.path(), &["/workspace/home"]),
            Vec::new(),
            false,
        );
        let timeout = HermesError::Io(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            "Docker CLI deadline elapsed",
        ));
        let mut runner = FakeDocker::with_results([Err(timeout), Ok(successful(""))]);

        let result = strip_sandbox_privileges(&mut runner, "docker", &request);
        assert!(matches!(
            result,
            Err(HermesError::Io(ref error)) if error.kind() == std::io::ErrorKind::TimedOut
        ));
        assert_eq!(runner.calls.len(), 2);
        let helper_name = handback_container_name(&runner.calls[0])
            .expect("throwaway run must include its helper name")
            .to_owned();
        assert_eq!(
            runner.calls[1],
            vec![
                "docker".to_owned(),
                "rm".to_owned(),
                "-f".to_owned(),
                helper_name,
            ]
        );
    }

    #[test]
    fn duplicate_and_nested_mount_targets_are_security_errors() {
        for targets in [
            ["/workspace", "/workspace"],
            ["/workspace", "/workspace/link"],
            ["/workspace/link", "/workspace"],
            ["/data/set", "/data/set/nested"],
        ] {
            let mounts = targets
                .iter()
                .map(|target| SandboxMount::new("/sandbox/source", *target))
                .collect::<Vec<_>>();
            assert!(matches!(
                validate_mount_targets(&mounts),
                Err(HermesError::Security(_))
            ));
            assert!(matches!(
                sandbox_find_argv(&mounts, &[], &[]),
                Err(HermesError::Security(_))
            ));
            let request = StripSandboxPrivileges::new(
                "0123456789abcdef",
                "sha256:example",
                mounts,
                Vec::new(),
                false,
            );
            assert!(matches!(
                request.throwaway_argv("docker"),
                Err(HermesError::Security(_))
            ));
        }

        let source = tempfile::tempdir().unwrap();
        let disjoint = valid_mounts(source.path(), &["/workspace/a", "/workspace/ab"]);
        assert!(validate_mount_targets(&disjoint).is_ok());
        assert!(sandbox_find_argv(&disjoint, &[], &[]).is_ok());
    }

    #[test]
    fn throwaway_remaps_each_bind_to_a_distinct_generated_target() {
        let source = tempfile::tempdir().unwrap();
        let request = StripSandboxPrivileges::new(
            "0123456789abcdef",
            "sha256:example",
            valid_mounts(source.path(), &["/workspace", "/data/input"]),
            Vec::new(),
            false,
        );
        let argv = request.throwaway_argv("docker").unwrap();

        assert!(
            !argv
                .iter()
                .any(|argument| { argument == "/workspace" || argument == "/data/input" })
        );
        for (index, original) in ["/workspace", "/data/input"].iter().enumerate() {
            let generated = format!("/hermes-cleanup/m{index}");
            assert_eq!(
                argv.iter()
                    .filter(|argument| **argument == generated)
                    .count(),
                1
            );
            assert_eq!(
                argv.iter()
                    .filter(|argument| argument.ends_with(&format!(",dst={generated}")))
                    .count(),
                1,
                "caller target was not remapped: {original}"
            );
        }
    }

    #[test]
    fn docker_argv_validation_rejects_injection_inputs() {
        let unsafe_mount = SandboxMount::new("/sandbox/home,type=bind", "/workspace/home");
        let request = StripSandboxPrivileges::new(
            "0123456789abcdef",
            "sha256:example",
            vec![unsafe_mount],
            Vec::new(),
            false,
        );
        assert!(matches!(
            request.throwaway_argv("docker"),
            Err(HermesError::Validation(_))
        ));

        let root_mount = SandboxMount::new("/sandbox/home", "/");
        assert!(matches!(
            sandbox_find_argv(&[root_mount], &[], &[]),
            Err(HermesError::Validation(_))
        ));

        let relative_mount = SandboxMount::new("/sandbox/home", "root");
        assert!(matches!(
            sandbox_find_argv(&[relative_mount], &[], &[]),
            Err(HermesError::Validation(_))
        ));

        let root_prune = vec!["/".to_owned()];
        let source = tempfile::tempdir().unwrap();
        assert!(matches!(
            sandbox_find_argv(
                &valid_mounts(source.path(), &["/workspace/home"]),
                &root_prune,
                &[]
            ),
            Err(HermesError::Validation(_))
        ));

        let request = StripSandboxPrivileges::new(
            "0123456789abcdef",
            "--privileged",
            vec![SandboxMount::new("/sandbox/home", "/workspace/home")],
            Vec::new(),
            false,
        );
        assert!(matches!(
            request.throwaway_argv("docker"),
            Err(HermesError::Validation(_))
        ));
    }

    #[test]
    fn root_equivalent_dot_components_are_rejected() {
        for target in ["/./", "/tmp/..", "/workspace/../etc", "/workspace/./etc"] {
            let mount = SandboxMount::new("/sandbox/home", target);
            assert!(
                matches!(
                    sandbox_find_argv(&[mount], &[], &[]),
                    Err(HermesError::Validation(_))
                ),
                "mount target with dot components must be rejected: {target}"
            );
        }

        let source = tempfile::tempdir().unwrap();
        for prune in ["/root/./skills", "/root/../etc", "/workspace/.."] {
            assert!(
                matches!(
                    sandbox_find_argv(
                        &valid_mounts(source.path(), &["/workspace/home"]),
                        &[prune.to_owned()],
                        &[]
                    ),
                    Err(HermesError::Validation(_))
                ),
                "prune mount with dot components must be rejected: {prune}"
            );
        }
    }

    #[test]
    fn mount_targets_allow_only_workspace_and_data_namespaces() {
        for target in [
            "/",
            "/bin",
            "/sbin/tool",
            "/usr/local/bin/hermes",
            "/lib",
            "/lib64/runtime",
            "/etc",
            "/etc/hermes/config",
            "/proc/self",
            "/sys/kernel",
            "/dev/null",
            "/var/run/docker.sock",
            "/run/containerd",
            "/root/project",
            "/opt/hermes/wrappers/exec",
            "/hermes/tools",
            "/tmp/workspace",
            "/opt/workspace",
            "/workspace/.hermes/bin/wrapper",
        ] {
            assert!(
                validate_mount_target(target).is_err(),
                "unsafe mount target was accepted: {target}"
            );
        }
        for target in [
            "/workspace",
            "/workspace/project",
            "/workspaces/team/project",
            "/data/input",
            "/mnt/data/set",
        ] {
            assert!(
                validate_mount_target(target).is_ok(),
                "safe mount target was rejected: {target}"
            );
        }
        for target in [
            "workspace/project",
            "../workspace",
            "/workspace/../etc",
            "/workspace/./tools",
            "/workspace/\0bad",
            "/workspace/\u{1b}bad",
            "/workspace/line\nbreak",
        ] {
            assert!(
                validate_mount_target(target).is_err(),
                "malformed mount target was accepted: {target:?}"
            );
        }
    }

    #[test]
    fn mount_sources_reject_traversal_control_characters_and_sensitive_paths() {
        for source in [
            "/",
            "/etc",
            "/etc/passwd",
            "/proc/self/root",
            "/sys/kernel",
            "/dev/sda",
            "/run",
            "/var",
            "/var/run/docker.sock",
            "/var/lib/docker/overlay2",
            "/home",
            "/home/user",
            "sandbox/workspace",
            "../sandbox/workspace",
            "/sandbox/../etc",
            "/sandbox/./workspace",
            "/sandbox/\0bad",
            "/workspace/line\nbreak",
        ] {
            assert!(
                validate_mount_source(Path::new(source)).is_err(),
                "unsafe mount source was accepted: {source:?}"
            );
        }
        for ancestor in ["/var", "/home"] {
            assert!(matches!(
                validate_mount_source(Path::new(ancestor)),
                Err(HermesError::Security(_))
            ));
        }

        let host = tempfile::tempdir().unwrap();
        let missing = host.path().join("missing-source");
        assert!(matches!(
            validate_mount_source(&missing),
            Err(HermesError::Validation(_))
        ));
    }

    #[test]
    fn mount_sources_reject_sensitive_host_os_roots_and_scratch_roots() {
        // Sensitive host OS roots are rejected bidirectionally, so both the
        // root itself and any path beneath it fail closed.
        for source in [
            "/usr",
            "/usr/bin",
            "/usr/local",
            "/bin",
            "/bin/sh",
            "/sbin",
            "/lib",
            "/lib/x86_64",
            "/lib64",
            "/lib32",
            "/opt",
            "/opt/tool",
            "/boot",
            "/boot/efi",
            "/srv",
            "/srv/site",
            "/mnt",
            "/mnt/data",
            "/media",
            "/media/usb",
            "/lost+found",
            "/tmp",
            "/var/tmp",
        ] {
            assert!(
                matches!(
                    validate_mount_source(Path::new(source)),
                    Err(HermesError::Security(_))
                ),
                "sensitive host root was accepted: {source}"
            );
        }

        // Every entry point rejects the sensitive roots as mount sources.
        for source in ["/usr", "/usr/bin", "/boot", "/opt", "/tmp"] {
            let mounts = vec![SandboxMount::new(source, "/workspace/x")];
            assert!(
                matches!(
                    sandbox_find_argv(&mounts, &[], &[]),
                    Err(HermesError::Security(_))
                ),
                "find walk accepted a sensitive host source: {source}"
            );
            let request = StripSandboxPrivileges::new(
                "0123456789abcdef",
                "sha256:example",
                mounts,
                Vec::new(),
                false,
            );
            assert!(
                matches!(request.walk_argv(), Err(HermesError::Security(_))),
                "walk argv accepted a sensitive host source: {source}"
            );
            assert!(
                matches!(
                    request.throwaway_argv("docker"),
                    Err(HermesError::Security(_))
                ),
                "throwaway argv accepted a sensitive host source: {source}"
            );
        }

        // Scoped scratch subdirectories (for example a session tempdir under
        // /tmp) remain valid mount sources.
        let scoped = tempfile::tempdir().unwrap();
        assert!(validate_mount_source(scoped.path()).is_ok());
        let nested = scoped.path().join("work");
        std::fs::create_dir(&nested).unwrap();
        assert!(validate_mount_source(&nested).is_ok());
        assert!(sandbox_find_argv(&valid_mounts(&nested, &["/workspace/x"]), &[], &[]).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn mount_sources_reject_leaf_and_ancestor_symlinks() {
        use std::os::unix::fs::symlink;

        let host = tempfile::tempdir().unwrap();
        let target = tempfile::tempdir().unwrap();
        let leaf_link = host.path().join("leaf-link");
        symlink(target.path(), &leaf_link).unwrap();
        assert!(matches!(
            validate_mount_source(&leaf_link),
            Err(HermesError::Security(_))
        ));

        let child = target.path().join("child");
        std::fs::create_dir(&child).unwrap();
        let ancestor_link = host.path().join("ancestor-link");
        symlink(target.path(), &ancestor_link).unwrap();
        assert!(matches!(
            validate_mount_source(&ancestor_link.join("child")),
            Err(HermesError::Security(_))
        ));
    }

    #[test]
    fn throwaway_always_drops_capabilities_and_disables_new_privileges() {
        let source = tempfile::tempdir().unwrap();
        for may_set_file_caps in [false, true] {
            let request = StripSandboxPrivileges::new(
                "0123456789abcdef",
                "sha256:example",
                valid_mounts(source.path(), &["/workspace"]),
                Vec::new(),
                may_set_file_caps,
            );
            let argv = request.throwaway_argv("docker").unwrap();
            assert_eq!(
                argv.iter()
                    .filter(|argument| *argument == "--cap-drop=ALL")
                    .count(),
                1
            );
            assert_eq!(
                argv.iter()
                    .filter(|argument| *argument == "--security-opt=no-new-privileges:true")
                    .count(),
                1
            );
            assert!(!argv.iter().any(|argument| argument == "--privileged"));
            assert_eq!(
                argv.windows(2)
                    .find(|pair| pair[0] == "/usr/bin/find")
                    .map(|pair| pair[1].as_str()),
                Some("-P")
            );
            assert!(!argv.iter().any(|argument| argument == "find"));
            assert!(
                argv.iter()
                    .any(|argument| argument == "/hermes-cleanup:rw,nosuid,nodev,noexec")
            );
        }
    }

    #[test]
    fn prune_expression_keeps_the_complete_action_on_the_non_pruned_branch() {
        let source = tempfile::tempdir().unwrap();
        let mounts = valid_mounts(source.path(), &["/workspace"]);
        let prunes = vec!["/workspace/nested".to_owned()];
        let tail = ["-type", "f", "-o", "-type", "d", "-perm", "/6000"].map(str::to_owned);
        let argv = sandbox_find_argv(&mounts, &prunes, &tail).unwrap();
        assert!(
            argv.join(" ")
                .ends_with("-prune -o ( -type f -o -type d -perm /6000 )"),
            "incorrect find expression: {}",
            argv.join(" ")
        );

        let empty_tail = sandbox_find_argv(&mounts, &prunes, &[]).unwrap();
        assert!(empty_tail.join(" ").ends_with("-prune -o ( -false )"));
    }

    #[test]
    fn same_owner_chown_uses_no_pipeline_and_does_not_follow_symlinks() {
        let bytes = SAME_OWNER_CHOWN.as_bytes();
        for (index, byte) in bytes.iter().enumerate() {
            if *byte == b'|' {
                let adjacent =
                    (index > 0 && bytes[index - 1] == b'|') || bytes.get(index + 1) == Some(&b'|');
                assert!(
                    adjacent,
                    "SAME_OWNER_CHOWN must not use a pipe that masks a failure: {SAME_OWNER_CHOWN}"
                );
            }
        }
        assert!(SAME_OWNER_CHOWN.contains("! -type l -perm /6000"));
        for script in [SAME_OWNER_CHOWN, STRIP_SPECIAL_BITS_SCRIPT] {
            assert!(!script.contains("chmod ug-s -- {} +"));
            let chmod = script.find("chmod ug-s -- \"$p\"").unwrap();
            let checks = script
                .match_indices("[ ! -L \"$p\" ] || exit 1")
                .map(|(index, _)| index)
                .collect::<Vec<_>>();
            assert_eq!(checks.len(), 2);
            assert!(checks[0] < chmod && chmod < checks[1]);
        }
        assert!(SAME_OWNER_CHOWN.contains("-type f ! -type l -exec sh -c"));
        assert!(SAME_OWNER_CHOWN.contains("[ ! -L \"$f\" ] || exit 1"));
        assert!(SAME_OWNER_CHOWN.contains("stat -c %u -- \"$f\""));
        assert!(SAME_OWNER_CHOWN.contains("chown -h -- \"$u\" \"$f\""));
        assert!(
            SAME_OWNER_CHOWN.find("[ ! -L").unwrap() < SAME_OWNER_CHOWN.find("chown -h").unwrap()
        );
        assert!(
            SAME_OWNER_CHOWN.find("stat -c").unwrap() < SAME_OWNER_CHOWN.find("chown -h").unwrap()
        );
        assert!(!SAME_OWNER_CHOWN.contains("| sort"));
        assert!(!SAME_OWNER_CHOWN.contains("while IFS="));
        assert!(
            SAME_OWNER_CHOWN.find("chmod ug-s").unwrap()
                < SAME_OWNER_CHOWN.find("chown -h").unwrap(),
            "setuid/setgid bits must be stripped before re-owning"
        );
    }

    #[cfg(unix)]
    #[test]
    fn same_owner_chown_aborts_when_the_walk_fails() {
        let status = Command::new("sh")
            .arg("-c")
            .arg(SAME_OWNER_CHOWN)
            .arg("sh")
            .arg("false")
            .status()
            .expect("spawn shell for SAME_OWNER_CHOWN");
        assert!(
            !status.success(),
            "a failing find/stat/chown must abort the strip script"
        );
    }

    #[test]
    fn docker_path_discards_relative_empty_and_dot_entries() {
        #[cfg(unix)]
        {
            let path = std::env::join_paths([
                "/usr/bin",
                ".",
                "",
                "relative/bin",
                "../bin",
                "/usr/local/bin",
                "/opt/../bin",
                "/opt/./bin",
            ])
            .unwrap();
            let sanitized = sanitize_path(Some(path.as_os_str())).unwrap();
            let entries = std::env::split_paths(&sanitized).collect::<Vec<_>>();
            assert_eq!(
                entries,
                vec![PathBuf::from("/usr/bin"), PathBuf::from("/usr/local/bin")]
            );

            let unsafe_only =
                std::env::join_paths([".", "", "relative/bin", "/opt/../bin"]).unwrap();
            assert_eq!(sanitize_path(Some(unsafe_only.as_os_str())), None);
        }
        #[cfg(windows)]
        {
            let path = std::env::join_paths([
                r"C:\Windows\System32",
                ".",
                "",
                r"relative\bin",
                r"..\bin",
                r"C:\Program Files\Tools",
                r"C:\opt\..\bin",
                r"C:\opt\.\bin",
            ])
            .unwrap();
            let sanitized = sanitize_path(Some(path.as_os_str())).unwrap();
            let entries = std::env::split_paths(&sanitized).collect::<Vec<_>>();
            assert_eq!(
                entries,
                vec![
                    PathBuf::from(r"C:\Windows\System32"),
                    PathBuf::from(r"C:\Program Files\Tools")
                ]
            );

            let unsafe_only =
                std::env::join_paths([".", "", r"relative\bin", r"C:\opt\..\bin"]).unwrap();
            assert_eq!(sanitize_path(Some(unsafe_only.as_os_str())), None);
        }
        assert_eq!(sanitize_path(None), None);
    }

    #[test]
    fn windows_verbatim_prefix_and_sensitive_root_helpers_are_exact() {
        assert_eq!(
            strip_windows_verbatim_drive_prefix(r"\\?\C:\Users\runner\Temp").unwrap(),
            r"C:\Users\runner\Temp"
        );
        assert_eq!(
            strip_windows_verbatim_drive_prefix(r"C:\Users\runner").unwrap(),
            r"C:\Users\runner"
        );
        assert_eq!(
            strip_windows_verbatim_drive_prefix(r"\\?\C:").unwrap(),
            r"C:"
        );
        for rejected in [
            r"\\?\UNC\server\share",
            r"\\?\unc\server\share",
            r"\\.\C:\Windows",
            r"\\?\Volume{volume-id}",
            r"//?/C:/Windows",
        ] {
            assert!(
                matches!(
                    strip_windows_verbatim_drive_prefix(rejected),
                    Err(HermesError::Security(_))
                ),
                "verbatim/device prefix was accepted: {rejected}"
            );
        }

        let temp_dir = r"C:\Scratch\Temp";
        for sensitive in [
            r"C:\",
            r"D:\",
            r"C:\Windows",
            r"C:\Windows\System32",
            r"C:\Program Files",
            r"C:\Program Files (x86)\App",
            r"C:\ProgramData\app",
            r"C:\System Volume Information",
            r"C:\$Recycle.Bin",
            r"C:\Users",
            temp_dir,
        ] {
            assert!(
                windows_path_is_sensitive_host_root(sensitive, temp_dir),
                "sensitive Windows host root was accepted: {sensitive}"
            );
        }
        for allowed in [
            r"Users",
            r"C:Users",
            r"C:\Users\alice",
            r"C:\Users2",
            r"C:\Windows.old",
            r"C:\ProgramDatax",
            r"C:\Program Files (x86x)\App",
            r"C:\Scratch\Temp\.tmp-session",
            r"C:relative",
        ] {
            assert!(
                !windows_path_is_sensitive_host_root(allowed, temp_dir),
                "non-sensitive Windows host path was rejected: {allowed}"
            );
        }
    }

    #[test]
    fn unix_confinement_rejects_sensitive_roots_but_allows_scoped_scratch() {
        for source in [
            "/",
            "/var",
            "/private/var",
            "/var/folders",
            "/private/var/folders",
            "/private/tmp",
            "/var/tmp",
            "/tmp",
            "/var/run",
            "/var/db",
            "/var/lib",
            "/var/log",
            "/private/etc",
            "/private/var/run",
            "/private/var/db",
            "/private/var/lib",
            "/private/var/log",
        ] {
            assert!(
                matches!(
                    validate_unix_host_source_confinement(source),
                    Err(HermesError::Security(_))
                ),
                "sensitive Unix host root was accepted: {source}"
            );
        }
        for source in [
            "/tmp/session",
            "/private/tmp/session",
            "/var/tmp/session",
            "/private/var/tmp/session",
            "/var/folders/xx/yy",
            "/private/var/folders/xx/yy",
        ] {
            assert!(
                validate_unix_host_source_confinement(source).is_ok(),
                "scoped scratch subdirectory was rejected: {source}"
            );
        }
        for source in ["/tmp/../etc", "/var/folders/../etc", "/private/tmp/./x"] {
            assert!(
                matches!(
                    validate_unix_host_source_confinement(source),
                    Err(HermesError::Validation(_))
                ),
                "dot component was accepted: {source}"
            );
        }
    }

    #[cfg(windows)]
    #[test]
    fn mount_sources_reject_windows_sensitive_host_roots() {
        for source in [
            r"C:\",
            r"D:\",
            r"\Windows",
            r"\Users",
            r"\Program Files",
            r"C:\Windows",
            r"C:\Windows\System32",
            r"C:\Program Files",
            r"C:\Program Files (x86)\App",
            r"C:\ProgramData",
            r"C:\System Volume Information",
            r"C:\$Recycle.Bin",
            r"C:\Users",
        ] {
            assert!(
                matches!(
                    validate_mount_source(Path::new(source)),
                    Err(HermesError::Security(_))
                ),
                "sensitive Windows host source was accepted: {source}"
            );
        }
        let temp_dir = std::env::temp_dir();
        assert!(matches!(
            validate_mount_source(&temp_dir),
            Err(HermesError::Security(_))
        ));
    }

    #[test]
    fn docker_command_removes_dynamic_linker_environment() {
        let command = docker_command("docker", &[]);
        for variable in [
            "LD_PRELOAD",
            "LD_AUDIT",
            "LD_LIBRARY_PATH",
            "DYLD_INSERT_LIBRARIES",
            "DYLD_LIBRARY_PATH",
        ] {
            assert!(
                command.get_envs().any(|(key, value)| {
                    value.is_none() && key == std::ffi::OsStr::new(variable)
                }),
                "dynamic linker variable was not explicitly removed: {variable}"
            );
        }
    }

    #[test]
    fn docker_reader_redacts_before_applying_its_output_cap() {
        let secret = concat!("cap-boundary-", "secret-", "731");
        let mut scope = SecretScope::in_memory();
        scope.set("DOCKER_CAP_TEST_SECRET", secret).unwrap();
        let payload = format!("{}{secret}{}", "A".repeat(20), "B".repeat(2));
        let output = read_bounded(
            &mut std::io::Cursor::new(payload),
            32,
            RedactScopes::new(Some(Arc::new(scope)), None),
        );

        assert!(output.contains("[REDACTED]"));
        assert!(!output.contains("cap-boundary"));
        assert!(!output.contains("secret-731"));
    }

    #[cfg(unix)]
    #[test]
    fn docker_cli_redacts_both_streams_with_the_active_scope() {
        let mut scope = SecretScope::in_memory();
        scope
            .set("DOCKER_TEST_SECRET", "docker-scope-secret-731")
            .unwrap();
        let mut runner = ProcessDockerCli::new().with_secrets(Arc::new(scope));
        let output = runner
            .run(&[
                "sh".to_owned(),
                "-c".to_owned(),
                "printf 'docker-scope-secret-731'; printf 'docker-scope-secret-731' >&2; exit 9"
                    .to_owned(),
            ])
            .unwrap();
        assert!(!output.succeeded());
        assert_eq!(output.stdout(), "[REDACTED]");
        assert_eq!(output.stderr(), "[REDACTED]");
    }

    #[cfg(unix)]
    #[test]
    fn docker_cli_timeout_and_reap_are_bounded() {
        let started = Instant::now();
        let result = ProcessDockerCli::new().run_with_deadlines(
            &["sh".to_owned(), "-c".to_owned(), "sleep 30".to_owned()],
            Duration::from_millis(40),
            Duration::from_millis(40),
            Duration::from_millis(40),
        );
        assert!(matches!(
            &result,
            Err(HermesError::Io(error)) if error.kind() == std::io::ErrorKind::TimedOut
        ));
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "timed out Docker CLI remained blocked: {:?}",
            started.elapsed()
        );
    }

    #[cfg(unix)]
    #[test]
    fn docker_cli_run_is_bounded_when_descendants_hold_the_pipes() {
        let started = Instant::now();
        let result = ProcessDockerCli::new().run(&[
            "sh".to_owned(),
            "-c".to_owned(),
            "sleep 60 & echo hi".to_owned(),
        ]);
        let elapsed = started.elapsed();
        assert!(result.is_ok(), "docker CLI run failed: {result:?}");
        assert!(
            elapsed < Duration::from_secs(2),
            "docker CLI run must not block on a descendant holding stdout/stderr: {elapsed:?}"
        );
    }
}
