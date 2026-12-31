//! Hardened command adapters for isolated Docker, SSH, and Kubernetes backends.

use std::collections::BTreeMap;
use std::future::Future;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use hermes_core::config::MAX_TERMINAL_OUTPUT_BYTES;
use hermes_core::{HermesError, HermesResult, SecretScope, TerminalBackendKind, TerminalConfig};
use hermes_security::boundary::{BoundaryFacts, DockerBoundaryConfig, derive_boundary_facts};
use tokio::io::AsyncWriteExt as _;
use tokio::process::Command;
use tokio::runtime::Handle;
use tokio::sync::OnceCell;

use crate::local::{
    DEFAULT_MAX_OUTPUT_BYTES, DEFAULT_TIMEOUT_SECS, LocalTerminal, MAX_TIMEOUT_SECS, RedactScopes,
    RunOptions, child_spawn_env, run_argv_with_options,
};
use crate::types::{ExecOutput, ExecRequest, TerminalBackend, TerminalErr};

/// Default namespace used when constructing a Kubernetes backend from config.
pub const DEFAULT_KUBERNETES_NAMESPACE: &str = "default";

/// Default dedicated pod name used when constructing a Kubernetes backend from config.
pub const DEFAULT_KUBERNETES_POD: &str = "hermes-terminal";

/// In-container mount target for the optional Docker workspace bind mount.
pub const DEFAULT_DOCKER_MOUNT_TARGET: &str = "/workspace";

/// Maximum accepted captured output bound for remote terminal backends (16 MiB).
pub(crate) const MAX_OUTPUT_BYTES: usize = MAX_TERMINAL_OUTPUT_BYTES;

/// Default non-root UID:GID used by hardened Docker containers.
pub const DEFAULT_DOCKER_USER: &str = "65534:65534";

/// Default CPU quota emitted for hardened Docker containers.
pub const DEFAULT_DOCKER_CPUS: &str = "1";

/// Default open-file descriptor ceiling emitted for hardened Docker containers.
pub const DEFAULT_DOCKER_NOFILE_LIMIT: &str = "1024:1024";

/// Default Docker container memory ceiling in megabytes.
pub const DEFAULT_DOCKER_MEMORY_MB: u32 = 512;

/// Minimum accepted Docker container memory ceiling in megabytes.
pub const MIN_DOCKER_MEMORY_MB: u32 = 64;

/// Maximum accepted Docker container memory ceiling in megabytes.
pub const MAX_DOCKER_MEMORY_MB: u32 = 16_384;

/// Default Docker container PID ceiling.
pub const DEFAULT_DOCKER_PIDS_LIMIT: u32 = 256;

/// Minimum accepted Docker container PID ceiling.
pub const MIN_DOCKER_PIDS_LIMIT: u32 = 16;

/// Maximum accepted Docker container PID ceiling.
pub const MAX_DOCKER_PIDS_LIMIT: u32 = 4_096;

/// Prefix of the deterministic, unique Docker container names assigned to every
/// `docker run` this backend starts, so orphaned containers can be reaped by
/// name after a timeout or cancellation.
pub const DOCKER_CONTAINER_NAME_PREFIX: &str = "hermes-exec-";

/// Maximum time spent on the `docker kill` step of a named Docker container
/// reap after a timeout or cancellation.
const DOCKER_KILL_TIMEOUT: Duration = Duration::from_secs(2);

/// Maximum time spent on the `docker rm -f` step of a named Docker container
/// reap after a timeout or cancellation.
///
/// Forced removal always receives this full budget afresh: it is never shared
/// with the preceding `docker kill`, so a kill that burns its whole window
/// cannot shorten or skip container removal. Both steps together stay within a
/// five-second window.
const DOCKER_RM_TIMEOUT: Duration = Duration::from_secs(3);

/// Maximum time spent resolving an SSH target's effective configuration with
/// `ssh -G`.
const SSH_CONFIG_PROBE_TIMEOUT: Duration = Duration::from_secs(10);

/// Default SSH connect budget when the user's configuration does not set one.
const DEFAULT_SSH_CONNECT_TIMEOUT_SECS: u64 = 10;

/// Connect budget used when `ConnectTimeout` is zero (OpenSSH's "no limit").
const UNLIMITED_SSH_CONNECT_TIMEOUT_SECS: u64 = 120;

/// Base time allowed for one atomic remote file save, before adding the
/// resolved SSH connect budget.
const WRITE_FILE_TIMEOUT_SECS: u64 = 30;

/// Polling cadence of the bounded, non-Tokio reap child wait.
const DOCKER_REAP_POLL_INTERVAL: Duration = Duration::from_millis(25);

/// Environment variables forwarded to Docker cleanup child processes.
const DOCKER_REAP_ENV_ALLOWLIST: [&str; 7] = [
    "PATH",
    "HOME",
    "DOCKER_HOST",
    "DOCKER_CONTEXT",
    "DOCKER_TLS_VERIFY",
    "DOCKER_CERT_PATH",
    "XDG_RUNTIME_DIR",
];

/// Maximum number of detached Docker cleanup threads that may coexist.
const MAX_DETACHED_REAPS: usize = 32;

static ACTIVE_DETACHED_REAPS: AtomicUsize = AtomicUsize::new(0);

/// Docker-backed isolated terminal using a hardened, networkless container.
///
/// The container rootfs stays read-only with no network, dropped
/// capabilities, and bounded memory and PID ceilings. An optional workspace
/// bind mount and tighter resource limits attach with the `with_*` builders.
#[derive(Debug, Clone)]
pub struct DockerTerminal {
    image: String,
    default_timeout_secs: u64,
    default_max_output_bytes: usize,
    workspace_mount: Option<(PathBuf, bool)>,
    memory_mb: u32,
    pids_limit: u32,
    secrets: Option<Arc<SecretScope>>,
}

impl DockerTerminal {
    /// Create a Docker backend with default timeout and output bounds.
    pub fn new(image: impl Into<String>) -> Self {
        Self::with_limits(image, DEFAULT_TIMEOUT_SECS, DEFAULT_MAX_OUTPUT_BYTES)
    }

    /// Create a Docker backend with explicit timeout and output bounds.
    ///
    /// The workspace bind mount starts unset and the memory and PID ceilings
    /// start at [`DEFAULT_DOCKER_MEMORY_MB`] and [`DEFAULT_DOCKER_PIDS_LIMIT`].
    /// The timeout bound is clamped to `1..=MAX_TIMEOUT_SECS`; the output bound
    /// is clamped to `1..=MAX_OUTPUT_BYTES`.
    pub fn with_limits(
        image: impl Into<String>,
        default_timeout_secs: u64,
        default_max_output_bytes: usize,
    ) -> Self {
        Self {
            image: image.into(),
            default_timeout_secs: default_timeout_secs.clamp(1, MAX_TIMEOUT_SECS),
            default_max_output_bytes: default_max_output_bytes.clamp(1, MAX_OUTPUT_BYTES),
            workspace_mount: None,
            memory_mb: DEFAULT_DOCKER_MEMORY_MB,
            pids_limit: DEFAULT_DOCKER_PIDS_LIMIT,
            secrets: None,
        }
    }

    /// Attach a secret scope used when redacting backend diagnostics and
    /// captured output for every request this backend executes.
    #[must_use]
    pub fn with_secrets(mut self, secrets: Arc<SecretScope>) -> Self {
        self.secrets = Some(secrets);
        self
    }

    /// Bind a host directory into the container at [`DEFAULT_DOCKER_MOUNT_TARGET`].
    ///
    /// The source is validated fail-closed: it must be an existing
    /// non-symlink directory whose input and canonical forms are valid
    /// UTF-8 without control characters, quotes (`"`, `'`), or the `,`, `:`,
    /// and `=` separators of Docker's `--mount` CSV syntax, and it must not
    /// resolve to a sensitive host root or a credential directory. On Unix,
    /// validation and argv construction also require every ancestor to be a
    /// real directory owned by root or the effective user and to be free of
    /// non-sticky group- or world-writable permissions. The
    /// container rootfs stays read-only; only the mounted workspace becomes
    /// writable when `read_only` is false.
    ///
    /// # Errors
    ///
    /// Returns a validation or security error when the mount source is
    /// rejected; the half-built backend is dropped in that case.
    pub fn with_workspace_mount(
        mut self,
        host_dir: impl Into<PathBuf>,
        read_only: bool,
    ) -> HermesResult<Self> {
        let host_dir = host_dir.into();
        let canonical = validate_docker_mount_source(&host_dir)?;
        self.workspace_mount = Some((canonical, read_only));
        Ok(self)
    }

    /// Return the validated workspace bind mount, if configured.
    #[must_use]
    pub fn workspace_mount(&self) -> Option<(&Path, bool)> {
        self.workspace_mount
            .as_ref()
            .map(|(source, read_only)| (source.as_path(), *read_only))
    }

    /// Set the container memory ceiling in megabytes.
    ///
    /// # Errors
    ///
    /// Returns an error when `memory_mb` is outside
    /// `MIN_DOCKER_MEMORY_MB..=MAX_DOCKER_MEMORY_MB`.
    pub fn with_memory_mb(mut self, memory_mb: u32) -> HermesResult<Self> {
        if !(MIN_DOCKER_MEMORY_MB..=MAX_DOCKER_MEMORY_MB).contains(&memory_mb) {
            return Err(HermesError::Validation(format!(
                "docker memory must be between {MIN_DOCKER_MEMORY_MB} and {MAX_DOCKER_MEMORY_MB} megabytes"
            )));
        }
        self.memory_mb = memory_mb;
        Ok(self)
    }

    /// Set the container PID ceiling.
    ///
    /// # Errors
    ///
    /// Returns an error when `pids_limit` is outside
    /// `MIN_DOCKER_PIDS_LIMIT..=MAX_DOCKER_PIDS_LIMIT`.
    pub fn with_pids_limit(mut self, pids_limit: u32) -> HermesResult<Self> {
        if !(MIN_DOCKER_PIDS_LIMIT..=MAX_DOCKER_PIDS_LIMIT).contains(&pids_limit) {
            return Err(HermesError::Validation(format!(
                "docker pids limit must be between {MIN_DOCKER_PIDS_LIMIT} and {MAX_DOCKER_PIDS_LIMIT}"
            )));
        }
        self.pids_limit = pids_limit;
        Ok(self)
    }

    /// Validate the configured image name and workspace mount source.
    ///
    /// # Errors
    ///
    /// Returns an error when the image name is malformed or the configured
    /// workspace mount source is no longer an acceptable directory.
    pub fn validate(&self) -> HermesResult<()> {
        validate_docker_image(&self.image)?;
        if let Some((source, _)) = &self.workspace_mount {
            revalidate_configured_docker_mount(source)?;
        }
        Ok(())
    }

    /// Build a pure, hardened Docker argv for inspection and unit testing.
    ///
    /// The container always runs as the non-root [`DEFAULT_DOCKER_USER`], with
    /// a memory ceiling that also pins `--memory-swap` to the same value, a
    /// bounded CPU quota, a bounded open-file descriptor ulimit, `sh` as an
    /// explicit entrypoint, an init process that reaps zombie children inside
    /// the container, and a fresh [`DOCKER_CONTAINER_NAME_PREFIX`] name so
    /// callers can reap the container after a timeout or cancellation.
    pub fn build_argv(&self, req: &ExecRequest) -> HermesResult<Vec<String>> {
        self.build_argv_with_name(req, &fresh_container_name())
    }

    /// Build a pure, hardened Docker argv pinned to a known container name.
    ///
    /// The name must be exactly `hermes-exec-<uuid>` (see
    /// [`DOCKER_CONTAINER_NAME_PREFIX`]); it is validated fail-closed so a
    /// caller-supplied name can never be mistaken for a Docker flag or carry
    /// shell metacharacters into the reaping command. Every other sandbox
    /// flag matches [`DockerTerminal::build_argv`].
    pub fn build_argv_with_name(&self, req: &ExecRequest, name: &str) -> HermesResult<Vec<String>> {
        validate_docker_image(&self.image)?;
        validate_docker_container_name(name)?;
        let mut argv = vec![
            "docker".to_owned(),
            "run".to_owned(),
            "--rm".to_owned(),
            "--init".to_owned(),
            "--name".to_owned(),
            name.to_owned(),
            "--network=none".to_owned(),
            "--read-only".to_owned(),
            "--cap-drop=ALL".to_owned(),
            "--security-opt=no-new-privileges".to_owned(),
            format!("--pids-limit={}", self.pids_limit),
            format!("--memory={}m", self.memory_mb),
            format!("--memory-swap={}m", self.memory_mb),
            format!("--cpus={DEFAULT_DOCKER_CPUS}"),
            format!("--ulimit=nofile={DEFAULT_DOCKER_NOFILE_LIMIT}"),
            format!("--user={DEFAULT_DOCKER_USER}"),
            "-i".to_owned(),
        ];
        if let Some((configured, read_only)) = &self.workspace_mount {
            // Re-validate at argv-build time so a post-construction symlink,
            // intermediate-parent swap, or sensitive-directory swap cannot reach
            // the host CLI.
            let canonical = revalidate_configured_docker_mount(configured)?;
            let spec = format!(
                "type=bind,src={},dst={DEFAULT_DOCKER_MOUNT_TARGET}{}",
                canonical.display(),
                if *read_only { ",readonly" } else { "" }
            );
            argv.push("--mount".to_owned());
            argv.push(spec);
            argv.push("-w".to_owned());
            argv.push(DEFAULT_DOCKER_MOUNT_TARGET.to_owned());
        }
        argv.push("--entrypoint=sh".to_owned());
        argv.push(self.image.clone());
        argv.push("-c".to_owned());
        argv.push(req.command.clone());
        Ok(argv)
    }

    /// Boundary configuration this backend applies to every container.
    ///
    /// The sandbox always runs without network, with a read-only root filesystem,
    /// and without added arguments or automatic read-only mounts. The argv also
    /// carries `--init` and a `--name` for zombie reaping and orphan cleanup;
    /// neither changes the reported network or mount boundary. A configured
    /// workspace bind is carried as an explicit volume entry unless its source
    /// carries a volume-spec separator, in which case a valueless `--mount`
    /// sentinel is carried instead so the boundary listing fails closed rather
    /// than mis-splitting the host path.
    #[must_use]
    pub fn boundary_config(&self) -> DockerBoundaryConfig {
        let mut docker_volumes = Vec::new();
        let mut docker_extra_args = Vec::new();
        if let Some((source, read_only)) = &self.workspace_mount {
            let spec_safe = source
                .to_str()
                .is_some_and(|raw| !contains_forbidden_mount_char(raw));
            if spec_safe {
                docker_volumes.push(format!(
                    "{}:{DEFAULT_DOCKER_MOUNT_TARGET}{}",
                    source.display(),
                    if *read_only { ":ro" } else { "" }
                ));
            } else {
                docker_extra_args.push("--mount".to_owned());
            }
        }
        DockerBoundaryConfig {
            docker_volumes,
            docker_extra_args,
            docker_network: false,
            container_persistent: false,
            automatic_mounts: false,
            cwd: String::new(),
        }
    }

    /// Boundary facts an approval card shows for this backend.
    ///
    /// Availability stays configured unless the caller supplies a live probe
    /// result. A configured workspace bind is reported at the container mount
    /// target and marks host access. Any valid image name is accepted without
    /// inspecting the image's metadata, so the facts also carry a note that
    /// volumes the image declares itself are not listed.
    #[must_use]
    pub fn boundary_facts(&self, available: Option<bool>) -> BoundaryFacts {
        let mut facts = derive_boundary_facts(
            "docker",
            Some(&self.boundary_config()),
            self.workspace_mount.is_some(),
            crate::availability_from_probe(available),
        );
        facts.notes.push(
            "The image's declared volumes are not inspected; it may add container mounts."
                .to_owned(),
        );
        facts
    }
}

#[async_trait]
impl TerminalBackend for DockerTerminal {
    fn kind(&self) -> TerminalBackendKind {
        TerminalBackendKind::Docker
    }

    fn max_timeout_secs(&self) -> u64 {
        self.default_timeout_secs.clamp(1, MAX_TIMEOUT_SECS)
    }

    fn max_output_bytes(&self) -> Option<usize> {
        Some(self.default_max_output_bytes)
    }

    async fn execute(&self, req: &ExecRequest) -> HermesResult<ExecOutput> {
        reject_host_env(req, "docker")?;
        reject_host_cwd(req, "docker")?;
        let name = fresh_container_name();
        let argv = self.build_argv_with_name(req, &name)?;
        let mut reap = ContainerReapGuard::new(name);
        let outcome = run_remote_argv(
            &argv,
            req,
            self.max_timeout_secs(),
            self.default_max_output_bytes,
            "docker",
            self.secrets.clone(),
        )
        .await;
        // A container that finishes cleanly self-removes through `--rm`; any
        // other path reaps it by name so a killed client cannot strand a
        // compute loop on the Docker daemon. The timeout and error paths
        // reap while the guard stays armed and disarm only afterwards, so a
        // future dropped mid-reap still reaps through `Drop`.
        match outcome {
            Ok(output) if !output.timed_out => {
                reap.disarm();
                Ok(output)
            }
            Ok(output) => {
                if let Some(name) = reap.name() {
                    reap_docker_container(name).await;
                }
                let _ = reap.disarm();
                Ok(output)
            }
            Err(error) => {
                if let Some(name) = reap.name() {
                    reap_docker_container(name).await;
                }
                let _ = reap.disarm();
                Err(error)
            }
        }
    }
}

async fn ssh_connect_timeout(target_args: &[String], default: u64) -> (Vec<String>, u64) {
    let mut command = Command::new("ssh");
    command
        .arg("-G")
        .args(target_args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    let output = match tokio::time::timeout(SSH_CONFIG_PROBE_TIMEOUT, command.output()).await {
        Ok(Ok(output)) if output.status.success() => {
            String::from_utf8_lossy(&output.stdout).into_owned()
        }
        _ => String::new(),
    };
    ssh_connect_timeout_from_config(&output, default)
}

fn ssh_connect_timeout_from_config(output: &str, default: u64) -> (Vec<String>, u64) {
    let configured = output.lines().find_map(|line| {
        let (key, value) = line.split_once(' ')?;
        key.eq_ignore_ascii_case("connecttimeout")
            .then(|| value.trim())
    });
    if let Some(seconds) = configured.and_then(|value| value.parse::<u64>().ok()) {
        return (
            Vec::new(),
            if seconds == 0 {
                UNLIMITED_SSH_CONNECT_TIMEOUT_SECS
            } else {
                seconds
            },
        );
    }
    (
        vec!["-o".to_owned(), format!("ConnectTimeout={default}")],
        default,
    )
}

/// SSH-backed remote terminal using strict host-key and option handling.
#[allow(clippy::struct_field_names)]
#[derive(Debug, Clone)]
pub struct SshTerminal {
    target: String,
    default_timeout_secs: u64,
    default_max_output_bytes: usize,
    port: Option<u16>,
    identity_file: Option<PathBuf>,
    default_cwd: Option<String>,
    secrets: Option<Arc<SecretScope>>,
    connect_budget_cache: Arc<OnceCell<u64>>,
}

impl SshTerminal {
    /// Create an SSH backend with default timeout and output bounds.
    pub fn new(target: impl Into<String>) -> Self {
        Self::with_limits(target, DEFAULT_TIMEOUT_SECS, DEFAULT_MAX_OUTPUT_BYTES)
    }

    /// Create an SSH backend with explicit defaults.
    ///
    /// Optional port, identity-file, and remote working-directory settings
    /// default to `None` and can be attached with the `with_*` builders. The
    /// timeout bound is clamped to `1..=MAX_TIMEOUT_SECS`; the output bound is
    /// clamped to `1..=MAX_OUTPUT_BYTES`.
    pub fn with_limits(
        target: impl Into<String>,
        default_timeout_secs: u64,
        default_max_output_bytes: usize,
    ) -> Self {
        Self {
            target: target.into(),
            default_timeout_secs: default_timeout_secs.clamp(1, MAX_TIMEOUT_SECS),
            default_max_output_bytes: default_max_output_bytes.clamp(1, MAX_OUTPUT_BYTES),
            port: None,
            identity_file: None,
            default_cwd: None,
            secrets: None,
            connect_budget_cache: Arc::new(OnceCell::new()),
        }
    }

    /// Attach a secret scope used when redacting backend diagnostics and
    /// captured output for every request this backend executes.
    #[must_use]
    pub fn with_secrets(mut self, secrets: Arc<SecretScope>) -> Self {
        self.secrets = Some(secrets);
        self
    }

    /// Select a non-zero remote SSH port for this backend.
    ///
    /// Port `0` fails closed at construction instead of at argv build time.
    pub fn with_port(mut self, port: u16) -> HermesResult<Self> {
        validate_ssh_port(port)?;
        self.port = Some(port);
        Ok(self)
    }

    /// Attach an SSH identity file used with `IdentitiesOnly=yes`.
    ///
    /// The path must be valid UTF-8, non-empty, at most 4096 bytes, free of
    /// control characters, and must not start with `'-'` so it cannot be
    /// mistaken for an ssh option. The path is passed as a single argv
    /// element and is never interpolated into a shell.
    pub fn with_identity_file(mut self, identity_file: impl Into<PathBuf>) -> HermesResult<Self> {
        let identity_file = identity_file.into();
        validated_ssh_identity(&identity_file)?;
        self.identity_file = Some(identity_file);
        Ok(self)
    }

    /// Attach a default remote working directory.
    ///
    /// When a request carries its own `cwd`, that path takes precedence for
    /// the call. Otherwise commands are wrapped as a compound group
    /// `cd -- '<escaped>' && {\nsh -c '<escaped command>'\n}` using POSIX
    /// single-quote escaping.
    pub fn with_default_cwd(mut self, default_cwd: impl Into<String>) -> HermesResult<Self> {
        let default_cwd = default_cwd.into();
        validate_remote_cwd(&default_cwd)?;
        self.default_cwd = Some(default_cwd);
        Ok(self)
    }

    /// Validate the SSH destination and reject option-injection targets.
    pub fn validate(&self) -> HermesResult<()> {
        validate_ssh_target(&self.target)?;
        if let Some(port) = self.port {
            validate_ssh_port(port)?;
        }
        if let Some(identity_file) = &self.identity_file {
            validated_ssh_identity(identity_file)?;
        }
        if let Some(default_cwd) = &self.default_cwd {
            validate_remote_cwd(default_cwd)?;
        }
        Ok(())
    }

    /// Build a pure SSH argv for inspection and unit testing.
    ///
    /// Host keys must already be known (`StrictHostKeyChecking=yes`),
    /// pseudo-terminal allocation is explicitly disabled with `-T`, and
    /// port-forwarding plus local-command execution are disabled. This pure
    /// builder uses the default ten-second connect budget; live execution
    /// resolves a configured `ConnectTimeout` with `ssh -G` instead.
    pub fn build_argv(&self, req: &ExecRequest) -> HermesResult<Vec<String>> {
        self.build_argv_with_connect_options(
            req,
            &[
                "-o".to_owned(),
                format!("ConnectTimeout={DEFAULT_SSH_CONNECT_TIMEOUT_SECS}"),
            ],
        )
    }

    fn build_argv_with_connect_options(
        &self,
        req: &ExecRequest,
        connect_options: &[String],
    ) -> HermesResult<Vec<String>> {
        validate_ssh_target(&self.target)?;
        let mut argv = vec![
            "ssh".to_owned(),
            "-T".to_owned(),
            "-o".to_owned(),
            "BatchMode=yes".to_owned(),
            "-o".to_owned(),
            "StrictHostKeyChecking=yes".to_owned(),
            "-o".to_owned(),
            "ClearAllForwardings=yes".to_owned(),
            "-o".to_owned(),
            "PermitLocalCommand=no".to_owned(),
        ];
        argv.extend(connect_options.iter().cloned());
        if self.identity_file.is_some() {
            argv.push("-o".to_owned());
            argv.push("IdentitiesOnly=yes".to_owned());
        }
        argv.extend(self.ssh_target_arguments()?);
        argv.push("--".to_owned());
        argv.push(self.target.clone());
        argv.push(self.remote_command(req)?);
        Ok(argv)
    }

    fn ssh_target_arguments(&self) -> HermesResult<Vec<String>> {
        let mut arguments = Vec::new();
        if let Some(port) = self.port {
            validate_ssh_port(port)?;
            arguments.push("-p".to_owned());
            arguments.push(port.to_string());
        }
        if let Some(identity_file) = &self.identity_file {
            arguments.push("-i".to_owned());
            arguments.push(validated_ssh_identity(identity_file)?.to_owned());
        }
        Ok(arguments)
    }

    async fn connect_budget(&self) -> HermesResult<(Vec<String>, u64)> {
        validate_ssh_target(&self.target)?;
        let mut target = self.ssh_target_arguments()?;
        target.push("--".to_owned());
        target.push(self.target.clone());
        let seconds = *self
            .connect_budget_cache
            .get_or_init(|| async {
                ssh_connect_timeout(&target, DEFAULT_SSH_CONNECT_TIMEOUT_SECS)
                    .await
                    .1
            })
            .await;
        // Only the fallback needs an explicit option. A configured budget
        // equal to the fallback receives the same value, which is
        // semantically identical.
        let options = if seconds == DEFAULT_SSH_CONNECT_TIMEOUT_SECS {
            vec![
                "-o".to_owned(),
                format!("ConnectTimeout={DEFAULT_SSH_CONNECT_TIMEOUT_SECS}"),
            ]
        } else {
            Vec::new()
        };
        Ok((options, seconds))
    }

    /// Boundary facts an approval card shows for this backend.
    ///
    /// The SSH host exposes its whole filesystem and its network policy is not
    /// reported, so network reach stays unknown. Availability stays configured
    /// unless the caller supplies a live probe result.
    #[must_use]
    pub fn boundary_facts(&self, available: Option<bool>) -> BoundaryFacts {
        derive_boundary_facts(
            "ssh",
            None,
            false,
            crate::availability_from_probe(available),
        )
    }

    /// Replace one remote file atomically, keeping the mode of the file it
    /// replaces.
    ///
    /// The bytes travel on standard input of the generated
    /// [`crate::remote_fs::atomic_replace_script`], which stages them in a
    /// private directory on the same filesystem and renames the complete file
    /// into place. A private file stays private, a script keeps its execute
    /// bit, and a symlink is replaced by a plain file that inherits the linked
    /// file's owner and non-set-id mode. A save that cannot preserve the old
    /// mode writes nothing.
    ///
    /// # Errors
    ///
    /// Returns a validation error for a relative or control-bearing target or
    /// content over the remote write bound, and a tool error when the remote
    /// script refuses or the transport fails. Remote stderr is not echoed: it
    /// may quote a secret the file contains.
    pub async fn write_file(&self, target: &str, content: &str) -> HermesResult<()> {
        let script = crate::remote_fs::atomic_replace_script(target, content.len())
            .map_err(|error| HermesError::Validation(error.to_string()))?;
        let (connect_options, connect_seconds) = self.connect_budget().await?;
        let write_timeout_secs = WRITE_FILE_TIMEOUT_SECS
            .saturating_add(connect_seconds)
            .min(MAX_TIMEOUT_SECS);
        let request = ExecRequest {
            command: script,
            timeout_secs: Some(write_timeout_secs),
            max_output_bytes: Some(4_096),
            secrets: self.secrets.clone(),
            ..ExecRequest::default()
        };
        let argv = self.build_argv_with_connect_options(&request, &connect_options)?;
        let (program, arguments) = argv.split_first().ok_or_else(|| {
            HermesError::Validation("remote file save command is empty".to_owned())
        })?;
        let mut command = Command::new(program);
        command
            .args(arguments)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .env_clear()
            .envs(child_spawn_env(&BTreeMap::new())?);
        let mut child = command.spawn().map_err(|error| {
            HermesError::Io(std::io::Error::new(
                error.kind(),
                "remote file save could not start ssh",
            ))
        })?;
        let status = tokio::time::timeout(Duration::from_secs(write_timeout_secs), async move {
            let mut stdin = child.stdin.take().ok_or_else(|| {
                HermesError::Tool("remote file save has no stdin pipe".to_owned())
            })?;
            stdin.write_all(content.as_bytes()).await.map_err(|error| {
                HermesError::Io(std::io::Error::new(
                    error.kind(),
                    "remote file save could not send content",
                ))
            })?;
            drop(stdin);
            child.wait().await.map_err(|error| {
                HermesError::Io(std::io::Error::new(
                    error.kind(),
                    "remote file save could not wait for ssh",
                ))
            })
        })
        .await
        .map_err(|_| HermesError::Tool("remote file save timed out".to_owned()))??;
        if !status.success() {
            return Err(HermesError::Tool(format!(
                "remote file save failed ({status})"
            )));
        }
        Ok(())
    }

    /// Compose the remote command, prefixing a POSIX-escaped `cd` when an
    /// effective working directory is configured for the call.
    ///
    /// Commands always run through POSIX `sh -c` with single-quote escaping,
    /// and empty or whitespace-only commands are rejected before any remote
    /// shell can interpret them. ASCII control characters other than newline
    /// and tab are rejected. Commands and working directories carrying
    /// non-POSIX quote-breakout sequences (a backslash immediately preceding
    /// a single quote, or a trailing backslash) are rejected fail-closed so a
    /// `fish`-, `csh`-, or `tcsh`-style login shell on the remote host can
    /// never re-open the quotes POSIX escaping just closed. Pinned host
    /// working directory descriptors (`cwd_fd`) are likewise rejected: the
    /// remote shell cannot honor a host-side descriptor, and silently
    /// dropping it could leave execution pinned to an unexpected remote
    /// directory instead.
    ///
    /// Orphaned remote compute loops are contained by the transport: the
    /// local `ssh` client runs in a dedicated process group that is killed at
    /// the deadline, and the closed connection prompts the remote `sshd` to
    /// tear the session command down. Processes that deliberately detach
    /// from the session cannot be contained from the client side without
    /// replacing the POSIX-pure wrapper asserted by the unit tests, so the
    /// wrapper stays unchanged.
    fn remote_command(&self, req: &ExecRequest) -> Result<String, TerminalErr> {
        if req.command.trim().is_empty() {
            return Err(TerminalErr::InvalidRequest(
                "SSH command must not be empty".to_owned(),
            ));
        }
        if req
            .command
            .chars()
            .any(|character| character.is_ascii_control() && !matches!(character, '\n' | '\t'))
        {
            return Err(TerminalErr::InvalidRequest(
                "SSH command must not contain ASCII control characters other than newline and tab"
                    .to_owned(),
            ));
        }
        if contains_non_posix_quote_escape(&req.command) {
            return Err(TerminalErr::InvalidRequest(
                "SSH command must not contain a backslash before a single quote".to_owned(),
            ));
        }
        if req.command.ends_with('\\') {
            return Err(TerminalErr::InvalidRequest(
                "SSH command must not end with a backslash".to_owned(),
            ));
        }
        if req.cwd_fd.is_some() {
            return Err(TerminalErr::InvalidRequest(
                "pinned host working directory descriptors (cwd_fd) are not supported by the ssh terminal backend"
                    .to_owned(),
            ));
        }
        let effective_cwd = match req.cwd.as_deref() {
            Some(path) => Some(path.to_str().ok_or_else(|| {
                TerminalErr::InvalidRequest(
                    "ssh request cwd must be valid UTF-8 for remote execution".to_owned(),
                )
            })?),
            None => self.default_cwd.as_deref(),
        };
        let command = format!("sh -c {}", posix_single_quote(&req.command));
        let Some(cwd) = effective_cwd else {
            return Ok(command);
        };
        validate_remote_cwd(cwd)?;
        let escaped = posix_single_quote(cwd);
        Ok(format!("cd -- {escaped} && {{\n{command}\n}}"))
    }
}

#[async_trait]
impl TerminalBackend for SshTerminal {
    fn kind(&self) -> TerminalBackendKind {
        TerminalBackendKind::Ssh
    }

    fn max_timeout_secs(&self) -> u64 {
        self.default_timeout_secs.clamp(1, MAX_TIMEOUT_SECS)
    }

    fn max_output_bytes(&self) -> Option<usize> {
        Some(self.default_max_output_bytes)
    }

    fn owns_remote_workspace(&self) -> bool {
        true
    }

    async fn write_workspace_file(&self, target: &str, content: &str) -> HermesResult<()> {
        self.write_file(target, content).await
    }

    async fn execute(&self, req: &ExecRequest) -> HermesResult<ExecOutput> {
        reject_host_env(req, "ssh")?;
        let (connect_options, connect_seconds) = self.connect_budget().await?;
        let argv = self.build_argv_with_connect_options(req, &connect_options)?;
        let extra_seconds = connect_seconds.saturating_sub(DEFAULT_SSH_CONNECT_TIMEOUT_SECS);
        let maximum = self.max_timeout_secs().saturating_add(extra_seconds);
        let mut effective = req.clone();
        effective.timeout_secs = Some(
            req.timeout_secs
                .unwrap_or_else(|| self.max_timeout_secs())
                .saturating_add(extra_seconds),
        );
        run_remote_argv(
            &argv,
            &effective,
            maximum,
            self.default_max_output_bytes,
            "ssh",
            self.secrets.clone(),
        )
        .await
    }
}

/// Kubernetes execution backend using a KUBSEM-compatible `kubectl exec` argv
/// against a dedicated pod.
#[derive(Debug, Clone)]
pub struct KubernetesTerminal {
    namespace: String,
    pod: String,
    container: Option<String>,
    default_timeout_secs: u64,
    default_max_output_bytes: usize,
    secrets: Option<Arc<SecretScope>>,
}

impl KubernetesTerminal {
    /// Create a Kubernetes backend targeting `pod` in `namespace`.
    pub fn new(namespace: impl Into<String>, pod: impl Into<String>) -> Self {
        Self::with_limits(
            namespace,
            pod,
            DEFAULT_TIMEOUT_SECS,
            DEFAULT_MAX_OUTPUT_BYTES,
        )
    }

    /// Create a Kubernetes backend with explicit timeout and output bounds.
    ///
    /// The timeout bound is clamped to `1..=MAX_TIMEOUT_SECS`; the output bound
    /// is clamped to `1..=MAX_OUTPUT_BYTES`.
    pub fn with_limits(
        namespace: impl Into<String>,
        pod: impl Into<String>,
        default_timeout_secs: u64,
        default_max_output_bytes: usize,
    ) -> Self {
        Self {
            namespace: namespace.into(),
            pod: pod.into(),
            container: None,
            default_timeout_secs: default_timeout_secs.clamp(1, MAX_TIMEOUT_SECS),
            default_max_output_bytes: default_max_output_bytes.clamp(1, MAX_OUTPUT_BYTES),
            secrets: None,
        }
    }

    /// Attach a secret scope used when redacting backend diagnostics and
    /// captured output for every request this backend executes.
    #[must_use]
    pub fn with_secrets(mut self, secrets: Arc<SecretScope>) -> Self {
        self.secrets = Some(secrets);
        self
    }

    /// Select a specific container within the target pod.
    ///
    /// # Errors
    ///
    /// Returns an error when `container` is not an RFC 1123 DNS label
    /// (1-63 lowercase alphanumeric or `-` characters, not starting or
    /// ending with `-`).
    pub fn with_container(mut self, container: impl Into<String>) -> HermesResult<Self> {
        let container = container.into();
        validate_kubernetes_container(&container)?;
        self.container = Some(container);
        Ok(self)
    }

    /// Select a different target pod for this backend.
    ///
    /// # Errors
    ///
    /// Returns an error when `pod` is not an RFC 1123 DNS subdomain:
    /// 1-253 bytes of dot-separated DNS labels.
    pub fn with_pod(mut self, pod: impl Into<String>) -> HermesResult<Self> {
        let pod = pod.into();
        validate_kubernetes_pod(&pod)?;
        self.pod = pod;
        Ok(self)
    }

    /// Return the target pod name.
    #[must_use]
    pub fn pod(&self) -> &str {
        &self.pod
    }

    /// Return the optional target container name.
    #[must_use]
    pub fn container(&self) -> Option<&str> {
        self.container.as_deref()
    }

    /// Validate namespace, pod, and optional container names.
    pub fn validate(&self) -> HermesResult<()> {
        validate_kubernetes_namespace(&self.namespace)?;
        validate_kubernetes_pod(&self.pod)?;
        if let Some(container) = &self.container {
            validate_kubernetes_container(container)?;
        }
        Ok(())
    }

    /// Build a pure `kubectl exec` argv for inspection and unit testing.
    ///
    /// Orphaned remote compute loops are contained by the exec stream: the
    /// local `kubectl` client runs in a dedicated process group that is
    /// killed at the deadline, and the closed stream prompts the kubelet to
    /// terminate the exec'd process in the pod, so no extra argv wrapper is
    /// added on top of the format asserted by the unit tests.
    pub fn build_argv(&self, req: &ExecRequest) -> HermesResult<Vec<String>> {
        self.validate()?;
        let mut argv = vec![
            "kubectl".to_owned(),
            "exec".to_owned(),
            "--namespace".to_owned(),
            self.namespace.clone(),
            self.pod.clone(),
        ];
        if let Some(container) = &self.container {
            argv.push("-c".to_owned());
            argv.push(container.clone());
        }
        argv.push("--".to_owned());
        argv.push("sh".to_owned());
        argv.push("-c".to_owned());
        argv.push(req.command.clone());
        Ok(argv)
    }
}

#[async_trait]
impl TerminalBackend for KubernetesTerminal {
    fn kind(&self) -> TerminalBackendKind {
        TerminalBackendKind::Kubernetes
    }

    fn max_timeout_secs(&self) -> u64 {
        self.default_timeout_secs.clamp(1, MAX_TIMEOUT_SECS)
    }

    fn max_output_bytes(&self) -> Option<usize> {
        Some(self.default_max_output_bytes)
    }

    async fn execute(&self, req: &ExecRequest) -> HermesResult<ExecOutput> {
        reject_host_env(req, "kubernetes")?;
        reject_host_cwd(req, "kubernetes")?;
        let argv = self.build_argv(req)?;
        run_remote_argv(
            &argv,
            req,
            self.max_timeout_secs(),
            self.default_max_output_bytes,
            "kubernetes",
            self.secrets.clone(),
        )
        .await
    }
}

async fn run_remote_argv(
    argv: &[String],
    req: &ExecRequest,
    max_timeout_secs: u64,
    default_max_output_bytes: usize,
    backend_label: &str,
    backend_secrets: Option<Arc<SecretScope>>,
) -> HermesResult<ExecOutput> {
    let timeout_secs = req.timeout_secs.map_or(max_timeout_secs, |requested| {
        requested.clamp(1, max_timeout_secs)
    });
    let max_output_bytes = req
        .max_output_bytes
        .map_or(default_max_output_bytes, |requested| {
            requested.clamp(1, default_max_output_bytes)
        });
    let env = BTreeMap::new();
    let secrets = RedactScopes::new(req.secrets.clone(), backend_secrets);
    run_argv_with_options(
        argv,
        RunOptions {
            cwd: None,
            cwd_fd: None,
            env: &env,
            timeout_secs,
            max_output_bytes,
            backend_label,
            secrets: &secrets,
            // The memory scope is decided where user-controlled work starts
            // (the local and background backends), not for control-plane
            // commands to remote adapters.
            memory_scope: None,
        },
    )
    .await
}

fn reject_host_env(req: &ExecRequest, backend: &str) -> HermesResult<()> {
    if req.env.is_empty() {
        Ok(())
    } else {
        Err(HermesError::Security(format!(
            "custom environment variables are not supported by the {backend} terminal backend; refusing to pass model input to the host CLI"
        )))
    }
}

/// Fail closed when a request carries a host working directory into a remote
/// sandbox that cannot honor it.
///
/// Docker and Kubernetes sandboxes resolve directories inside the sandbox, so
/// a host `cwd` or pinned host descriptor would either be silently dropped or
/// misapplied; both are refused before any client process starts.
fn reject_host_cwd(req: &ExecRequest, backend: &str) -> HermesResult<()> {
    if req.cwd.is_none() && req.cwd_fd.is_none() {
        Ok(())
    } else {
        Err(HermesError::Validation(format!(
            "custom working directories are not supported by the {backend} terminal backend; refusing to apply a host path to a remote sandbox"
        )))
    }
}

/// Generate a fresh deterministic `hermes-exec-<uuid>` container name.
fn fresh_container_name() -> String {
    format!("{DOCKER_CONTAINER_NAME_PREFIX}{}", uuid::Uuid::new_v4())
}

/// Validate a Docker container name this backend will reap.
///
/// The name must be exactly `hermes-exec-<uuid>` so a caller-supplied value
/// can never be mistaken for a Docker flag or smuggle shell metacharacters
/// into the reaping command.
fn validate_docker_container_name(name: &str) -> Result<(), TerminalErr> {
    let Some(suffix) = name.strip_prefix(DOCKER_CONTAINER_NAME_PREFIX) else {
        return Err(TerminalErr::InvalidRequest(format!(
            "docker container name must start with '{DOCKER_CONTAINER_NAME_PREFIX}'"
        )));
    };
    if uuid::Uuid::parse_str(suffix).is_err() {
        return Err(TerminalErr::InvalidRequest(
            "docker container name must carry a valid UUID suffix".to_owned(),
        ));
    }
    Ok(())
}

/// One bounded cleanup step for a named Docker container.
struct DockerReapStep {
    /// Cleanup verb (`kill` or `rm`) used in diagnostics.
    action: &'static str,
    /// Full argv, including the `docker` program.
    argv: Vec<String>,
    /// Dedicated worst-case budget for this step alone.
    budget: Duration,
}

impl DockerReapStep {
    /// Container name targeted by this step, used in diagnostics.
    fn container(&self) -> &str {
        self.argv.last().map_or("<unknown>", String::as_str)
    }

    /// Build the shell-free cleanup command with a minimal inherited environment.
    fn command(&self) -> Option<std::process::Command> {
        self.command_with_environment(|key| std::env::var_os(key))
    }

    fn command_with_environment<F>(&self, environment: F) -> Option<std::process::Command>
    where
        F: Fn(&str) -> Option<std::ffi::OsString>,
    {
        let (program, args) = self.argv.split_first()?;
        let mut command = std::process::Command::new(program);
        command.env_clear();
        for key in DOCKER_REAP_ENV_ALLOWLIST {
            if let Some(value) = environment(key) {
                command.env(key, value);
            }
        }
        command
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        Some(command)
    }
}

/// Build the ordered cleanup steps for a named Docker container.
///
/// Killing is always attempted before forced removal so no running container
/// is reaped without first receiving an explicit termination request. Each
/// step carries its own dedicated budget, so a `docker kill` that burns all of
/// [`DOCKER_KILL_TIMEOUT`] still leaves [`DOCKER_RM_TIMEOUT`] for removal.
/// Both steps pass the container name after a `--` end-of-options separator so
/// it can never be reinterpreted as a flag, should the name validation ever
/// loosen.
fn docker_reap_steps(name: &str) -> [DockerReapStep; 2] {
    [
        DockerReapStep {
            action: "kill",
            argv: vec![
                "docker".to_owned(),
                "kill".to_owned(),
                "--".to_owned(),
                name.to_owned(),
            ],
            budget: DOCKER_KILL_TIMEOUT,
        },
        DockerReapStep {
            action: "rm",
            argv: vec![
                "docker".to_owned(),
                "rm".to_owned(),
                "-f".to_owned(),
                "--".to_owned(),
                name.to_owned(),
            ],
            budget: DOCKER_RM_TIMEOUT,
        },
    ]
}

/// Run every cleanup step under its own fresh, dedicated deadline.
///
/// Each deadline is derived from the step's own budget immediately before that
/// step starts, so a step that exhausts its budget only costs its own bounded
/// window: the following step still runs with its full, untouched budget and
/// can never be skipped by an earlier stall.
async fn drive_docker_reap_steps<F, Fut>(steps: [DockerReapStep; 2], mut run: F)
where
    F: FnMut(&DockerReapStep) -> Fut,
    Fut: Future<Output = ()>,
{
    for step in steps {
        let deadline = tokio::time::Instant::now() + step.budget;
        if tokio::time::timeout_at(deadline, run(&step)).await.is_err() {
            tracing::debug!(
                container = step.container(),
                action = step.action,
                "Docker container cleanup step exhausted its own budget"
            );
        }
    }
}

/// Best-effort `docker kill` followed by `docker rm -f`, one budget each.
///
/// The cleanup runs without a shell and only logs failures: by the time it
/// runs the local client is already gone, so this is a cleanup fallback rather
/// than an execution step. A missing container or Docker daemon simply
/// surfaces as an unsuccessful status. Every step is bounded independently, so
/// a hung `docker kill` can never skip the forced removal.
async fn reap_docker_container(name: &str) {
    drive_docker_reap_steps(docker_reap_steps(name), |step| {
        let action = step.action;
        let command = step.command().map(|command| {
            let mut command = Command::from(command);
            command.kill_on_drop(true);
            command
        });
        async move {
            let Some(mut command) = command else {
                return;
            };
            match command.status().await {
                Ok(status) if status.success() => {}
                Ok(status) => {
                    tracing::debug!(
                        container = name,
                        action,
                        exit_code = ?status.code(),
                        "Docker container cleanup step did not succeed"
                    );
                }
                Err(error) => {
                    tracing::debug!(
                        container = name,
                        action,
                        error = %error,
                        "failed to spawn a Docker container cleanup step"
                    );
                }
            }
        }
    })
    .await;
}

/// Wait for a child process to exit, killing it once `timeout` elapses.
///
/// Polls with short sleeps instead of blocking indefinitely: past the
/// deadline the child is killed and reaped through `wait`, so a hung Docker
/// CLI can never permanently leak the detached reaper thread.
fn wait_child_bounded(child: &mut std::process::Child, timeout: Duration) {
    let deadline = std::time::Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return,
            Ok(None) => {}
            Err(error) => {
                tracing::debug!(
                    error = %error,
                    "failed to poll the Docker container reap child"
                );
                return;
            }
        }
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return;
        }
        std::thread::sleep(DOCKER_REAP_POLL_INTERVAL);
    }
}

struct DetachedReapSlot;

impl DetachedReapSlot {
    fn reserve() -> Option<Self> {
        ACTIVE_DETACHED_REAPS
            .try_update(Ordering::AcqRel, Ordering::Acquire, |active| {
                if active < MAX_DETACHED_REAPS {
                    Some(active + 1)
                } else {
                    None
                }
            })
            .ok()?;
        Some(Self)
    }
}

impl Drop for DetachedReapSlot {
    fn drop(&mut self) {
        ACTIVE_DETACHED_REAPS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Synchronous fallback cleanup outside a Tokio runtime context.
///
/// Runs both cleanup steps on a detached helper thread so dropping the guard
/// never blocks the dropping thread. At most [`MAX_DETACHED_REAPS`] helper
/// threads coexist, and each releases its reservation on exit. Each step gets
/// its own dedicated budget from [`docker_reap_steps`], and
/// [`wait_child_bounded`] kills and reaps a child that outlives that budget, so
/// a hung `docker kill` can neither skip the forced removal nor leak the thread
/// indefinitely.
fn reap_docker_container_detached(name: String) {
    let Some(slot) = DetachedReapSlot::reserve() else {
        tracing::debug!("detached Docker container reap limit reached");
        return;
    };
    let spawned = std::thread::Builder::new()
        .name("hermes-docker-reap".to_owned())
        .spawn(move || {
            let _slot = slot;
            for step in docker_reap_steps(&name) {
                let Some(mut command) = step.command() else {
                    continue;
                };
                match command.spawn() {
                    Ok(mut child) => wait_child_bounded(&mut child, step.budget),
                    Err(error) => {
                        tracing::debug!(
                            container = %name,
                            action = step.action,
                            error = %error,
                            "failed to spawn a detached Docker container cleanup step"
                        );
                    }
                }
            }
        });
    if spawned.is_err() {
        tracing::debug!("failed to detach the Docker container reap");
    }
}

/// Guard that reaps a named Docker container when a run is cancelled.
///
/// Awaited completion paths reap through a borrowed [`ContainerReapGuard::name`]
/// and disarm only after that reap returns, so a future dropped mid-reap still
/// reaps through `Drop`; dropping the execution future mid-flight (task
/// cancellation) likewise drops the guard, which reaps the container in the
/// background so a killed `docker` client cannot strand the container on the
/// Docker daemon.
struct ContainerReapGuard {
    name: Option<String>,
}

impl ContainerReapGuard {
    fn new(name: String) -> Self {
        Self { name: Some(name) }
    }

    /// Borrow the container name without disarming the guard.
    ///
    /// Cleanup paths that reap by name use this so the guard stays armed
    /// across the reap; only a completed reap disarms it.
    fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Disarm the guard, returning the container name to reap explicitly.
    fn disarm(&mut self) -> Option<String> {
        self.name.take()
    }
}

impl Drop for ContainerReapGuard {
    fn drop(&mut self) {
        let Some(name) = self.name.take() else {
            return;
        };
        tracing::debug!(
            container = %name,
            "reaping the Docker container after cancellation"
        );
        match Handle::try_current() {
            Ok(handle) => {
                handle.spawn(async move {
                    reap_docker_container(&name).await;
                });
            }
            Err(_) => reap_docker_container_detached(name),
        }
    }
}

/// Construct a terminal backend from typed workspace configuration.
///
/// Kubernetes configuration has no explicit pod field, so the registry uses
/// [`DEFAULT_KUBERNETES_POD`] in the configured namespace. Unsupported remote
/// providers fail closed rather than silently falling back to local execution.
pub fn backend_from_config(
    cfg: &TerminalConfig,
    cwd: PathBuf,
) -> HermesResult<Box<dyn TerminalBackend>> {
    backend_from_config_impl(cfg, cwd, false)
}

/// Construct a terminal backend whose local variant follows the process-wide
/// session folder claim.
///
/// A single-session CLI enables the claim so a resumed or worktree session
/// keeps its chosen folder across config and `.env` reloads; every other
/// backend keeps the configured default.
pub fn backend_from_config_with_session_cwd(
    cfg: &TerminalConfig,
    cwd: PathBuf,
) -> HermesResult<Box<dyn TerminalBackend>> {
    backend_from_config_impl(cfg, cwd, true)
}

fn backend_from_config_impl(
    cfg: &TerminalConfig,
    cwd: PathBuf,
    session_cwd_claim: bool,
) -> HermesResult<Box<dyn TerminalBackend>> {
    if cfg.timeout_secs == 0 {
        return Err(HermesError::Config(
            "terminal.timeout_secs must be greater than zero".to_owned(),
        ));
    }
    if cfg.max_output_bytes == 0 {
        return Err(HermesError::Config(
            "terminal.max_output_bytes must be greater than zero".to_owned(),
        ));
    }

    match cfg.backend {
        TerminalBackendKind::Local => Ok(Box::new(
            LocalTerminal::with_limits(cwd, cfg.timeout_secs, cfg.max_output_bytes)
                .with_session_cwd_claim(session_cwd_claim),
        )),
        TerminalBackendKind::Docker => {
            let image = cfg.docker_image.as_ref().ok_or_else(|| {
                HermesError::Config(
                    "terminal.docker_image is required for the Docker backend".to_owned(),
                )
            })?;
            let backend =
                DockerTerminal::with_limits(image.clone(), cfg.timeout_secs, cfg.max_output_bytes);
            backend.validate()?;
            Ok(Box::new(backend))
        }
        TerminalBackendKind::Ssh => {
            let target = cfg.ssh_target.as_ref().ok_or_else(|| {
                HermesError::Config(
                    "terminal.ssh_target is required for the SSH backend".to_owned(),
                )
            })?;
            let backend =
                SshTerminal::with_limits(target.clone(), cfg.timeout_secs, cfg.max_output_bytes);
            backend.validate()?;
            Ok(Box::new(backend))
        }
        TerminalBackendKind::Kubernetes => {
            let namespace = cfg
                .k8s_namespace
                .as_deref()
                .unwrap_or(DEFAULT_KUBERNETES_NAMESPACE);
            let backend = KubernetesTerminal::with_limits(
                namespace,
                DEFAULT_KUBERNETES_POD,
                cfg.timeout_secs,
                cfg.max_output_bytes,
            );
            backend.validate()?;
            Ok(Box::new(backend))
        }
        TerminalBackendKind::Modal | TerminalBackendKind::Daytona | TerminalBackendKind::Vercel => {
            Err(HermesError::Config(format!(
                "terminal backend {:?} is not available in this build",
                cfg.backend
            )))
        }
    }
}

fn validate_docker_image(image: &str) -> Result<(), TerminalErr> {
    if image.is_empty() || image.len() > 255 {
        return Err(TerminalErr::InvalidRequest(
            "docker image must contain between 1 and 255 bytes".to_owned(),
        ));
    }
    let Some(first) = image.chars().next() else {
        return Err(TerminalErr::InvalidRequest(
            "docker image must not be empty".to_owned(),
        ));
    };
    if !first.is_ascii_alphanumeric() {
        return Err(TerminalErr::InvalidRequest(
            "docker image must start with an alphanumeric character".to_owned(),
        ));
    }
    if !image.chars().all(|character| {
        character.is_ascii_alphanumeric() || matches!(character, '_' | '.' | '/' | ':' | '@' | '-')
    }) {
        return Err(TerminalErr::InvalidRequest(
            "docker image contains unsupported characters".to_owned(),
        ));
    }
    Ok(())
}

/// Host directories that must never be exposed, even partially, as a Docker
/// workspace bind mount (including macOS canonical `/private/*` aliases,
/// system frameworks, spool/backup state, and container or virtual-machine
/// runtime state directories).
const DOCKER_MOUNT_BLOCKED_ROOTS: [&str; 37] = [
    "/etc",
    "/proc",
    "/sys",
    "/dev",
    "/boot",
    "/root",
    "/bin",
    "/sbin",
    "/usr",
    "/lib",
    "/lib64",
    "/run",
    "/var/run",
    "/var/log",
    "/var/spool",
    "/var/backups",
    "/var/lib/docker",
    "/var/lib/containerd",
    "/var/lib/kubelet",
    "/var/lib/containers",
    "/var/lib/crio",
    "/var/lib/lxd",
    "/var/lib/libvirt",
    "/System",
    "/Library",
    "/private/etc",
    "/private/var/run",
    "/private/var/root",
    "/private/var/db",
    "/private/var/log",
    "/private/var/spool",
    "/private/var/backups",
    "/private/var/lib/docker",
    "/private/var/lib/containerd",
    "/private/var/lib/lxd",
    "/private/var/lib/libvirt",
    "/private/var/vm",
];

/// Host directories that are too broad to expose as a workspace even though
/// their subdirectories stay eligible (for example `/tmp` scratch dirs and
/// macOS `/private/var/folders/...` temporary directories). The macOS
/// `/private` alias root sits here as well: mounting it wholesale would expose
/// `/private/etc`, `/private/var/root`, `/private/var/db`, `/private/var/run`,
/// and `/private/tmp` through the exact-match gap the subdirectory blocklists
/// leave open.
const DOCKER_MOUNT_BLOCKED_EXACT: [&str; 11] = [
    "/",
    "/home",
    "/tmp",
    "/var",
    "/var/home",
    "/var/tmp",
    "/Users",
    "/private",
    "/private/tmp",
    "/private/var",
    "/private/var/tmp",
];

/// Direct-user home roots and their children (`/home/<user>`, `/Users/<user>`,
/// and `/var/home/<user>`) must never be mounted.
const DOCKER_MOUNT_BLOCKED_HOME_ROOTS: [&str; 3] = ["/home", "/Users", "/var/home"];

/// Credential directory and file names rejected case-insensitively as any
/// component of a mount source.
const DOCKER_MOUNT_BLOCKED_COMPONENTS: [&str; 15] = [
    ".ssh",
    ".gnupg",
    ".aws",
    ".azure",
    ".gcloud",
    ".terraform.d",
    ".pki",
    ".kube",
    ".docker",
    ".config",
    ".codex",
    ".git-credentials",
    ".netrc",
    ".npmrc",
    ".pypirc",
];

fn contains_forbidden_mount_char(value: &str) -> bool {
    value.chars().any(|character| {
        character.is_control() || matches!(character, ',' | ':' | '=' | '"' | '\'')
    })
}

fn path_component_eq_insensitive(left: Component<'_>, right: Component<'_>) -> bool {
    match (left, right) {
        (Component::Normal(left), Component::Normal(right)) => left.eq_ignore_ascii_case(right),
        (left, right) => left == right,
    }
}

fn path_eq_insensitive(left: &Path, right: &Path) -> bool {
    let mut left = left.components();
    let mut right = right.components();
    loop {
        match (left.next(), right.next()) {
            (None, None) => return true,
            (Some(left), Some(right)) if path_component_eq_insensitive(left, right) => {}
            _ => return false,
        }
    }
}

fn path_starts_with_insensitive(path: &Path, prefix: &Path) -> bool {
    let mut path = path.components();
    for expected in prefix.components() {
        match path.next() {
            Some(actual) if path_component_eq_insensitive(actual, expected) => {}
            _ => return false,
        }
    }
    true
}

fn check_docker_mount_blocklist(path: &Path) -> HermesResult<()> {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    check_docker_mount_blocklist_with_home(path, home.as_deref())
}

fn check_docker_mount_blocklist_with_home(path: &Path, home: Option<&Path>) -> HermesResult<()> {
    for exact in DOCKER_MOUNT_BLOCKED_EXACT {
        if path_eq_insensitive(path, Path::new(exact)) {
            return Err(HermesError::Security(format!(
                "docker workspace mount source {exact} is a sensitive host root and must not be mounted"
            )));
        }
    }
    for blocked in DOCKER_MOUNT_BLOCKED_ROOTS {
        if path_starts_with_insensitive(path, Path::new(blocked)) {
            return Err(HermesError::Security(format!(
                "docker workspace mount source is inside sensitive host path {blocked}"
            )));
        }
    }
    for root in DOCKER_MOUNT_BLOCKED_HOME_ROOTS {
        if path_eq_insensitive(path, Path::new(root)) || is_direct_child_of(path, Path::new(root)) {
            return Err(HermesError::Security(format!(
                "docker workspace mount source is the user home root {root} or one of its direct children and must not be mounted"
            )));
        }
    }
    if let Some(home) = home {
        // A symlinked or otherwise non-canonical `$HOME` (for example
        // `/var/root` on macOS, or an alias under the real home root) would
        // otherwise hide the real home directory from the ancestor check, so
        // both the raw and the canonicalized forms are tested.
        let canonical_home = std::fs::canonicalize(home).ok();
        let blocks_home_ancestor = path_starts_with_insensitive(home, path)
            || canonical_home
                .as_deref()
                .is_some_and(|canon| path_starts_with_insensitive(canon, path));
        if blocks_home_ancestor || is_same_host_path(path, home) {
            return Err(HermesError::Security(
                "docker workspace mount source is the current user home directory or one of its ancestors and must not be mounted"
                    .to_owned(),
            ));
        }
    }
    for component in path.components() {
        if let Component::Normal(segment) = component
            && let Some(segment) = segment.to_str()
            && DOCKER_MOUNT_BLOCKED_COMPONENTS
                .iter()
                .any(|blocked| segment.eq_ignore_ascii_case(blocked))
        {
            return Err(HermesError::Security(
                "docker workspace mount source must not expose credential files or directories"
                    .to_owned(),
            ));
        }
    }
    Ok(())
}

/// Return whether `path` has `parent` as its exact parent directory, comparing
/// normal components with ASCII case folding.
fn is_direct_child_of(path: &Path, parent: &Path) -> bool {
    path_starts_with_insensitive(path, parent)
        && path
            .parent()
            .is_some_and(|actual| path_eq_insensitive(actual, parent))
}

/// Return whether two host paths refer to the same location, comparing
/// canonical forms when both paths exist.
fn is_same_host_path(path: &Path, other: &Path) -> bool {
    if path_eq_insensitive(path, other) {
        return true;
    }
    match (std::fs::canonicalize(path), std::fs::canonicalize(other)) {
        (Ok(path), Ok(other)) => path_eq_insensitive(&path, &other),
        _ => false,
    }
}

/// Whether an ancestor directory's permission bits prevent other users from
/// adding or replacing entries, unless the sticky bit limits removal to the
/// entry owner.
#[cfg(unix)]
fn docker_mount_ancestor_mode_is_safe(mode: u32) -> bool {
    (mode & 0o1000) != 0 || (mode & (0o020 | 0o002)) == 0
}

/// Whether an ancestor directory has a trusted owner.
#[cfg(unix)]
fn docker_mount_ancestor_owner_is_safe(owner: u32, effective_uid: u32) -> bool {
    owner == 0 || owner == effective_uid
}

/// Verify that every ancestor of the canonical mount source is a real
/// directory owned by root or the effective user, and that no non-sticky
/// group- or world-writable directory sits on the path.
///
/// `symlink_metadata` inspects each component itself rather than following a
/// final-component symlink, and re-canonicalizing every ancestor rejects an
/// intermediate symlink swapped in after the source was canonicalized. Sticky
/// shared directories (`/tmp`, mode `0o1777`) remain eligible because other
/// users cannot replace entries they do not own.
#[cfg(unix)]
fn validate_docker_mount_ancestors(canonical: &Path) -> HermesResult<()> {
    use std::os::unix::fs::MetadataExt;

    let effective_uid = rustix::process::geteuid().as_raw();
    for ancestor in canonical.ancestors() {
        let metadata = std::fs::symlink_metadata(ancestor).map_err(|error| {
            HermesError::Security(format!(
                "docker workspace mount source ancestor permissions could not be inspected: {error}"
            ))
        })?;
        if metadata.file_type().is_symlink() {
            return Err(HermesError::Security(
                "docker workspace mount source must not have a symlinked ancestor".to_owned(),
            ));
        }
        if !metadata.is_dir() {
            return Err(HermesError::Security(
                "docker workspace mount source ancestors must remain directories".to_owned(),
            ));
        }
        let canonical_ancestor = std::fs::canonicalize(ancestor).map_err(|error| {
            HermesError::Security(format!(
                "docker workspace mount source ancestor chain could not be verified: {error}"
            ))
        })?;
        if canonical_ancestor != ancestor {
            return Err(HermesError::Security(
                "docker workspace mount source ancestor chain must not contain symlinks".to_owned(),
            ));
        }
        if !docker_mount_ancestor_owner_is_safe(metadata.uid(), effective_uid) {
            return Err(HermesError::Security(
                "docker workspace mount source has an ancestor owned by another user".to_owned(),
            ));
        }
        if !docker_mount_ancestor_mode_is_safe(metadata.mode()) {
            return Err(HermesError::Security(
                "docker workspace mount source has a group- or world-writable ancestor without the sticky bit"
                    .to_owned(),
            ));
        }
    }
    Ok(())
}

fn revalidate_configured_docker_mount(configured: &Path) -> HermesResult<PathBuf> {
    let canonical = validate_docker_mount_source(configured)?;
    if canonical != configured {
        return Err(HermesError::Security(
            "docker workspace mount source changed target since configuration".to_owned(),
        ));
    }
    #[cfg(unix)]
    validate_docker_mount_ancestors(&canonical)?;
    Ok(canonical)
}

/// Validate a host directory intended for the Docker workspace bind mount.
///
/// Fail-closed checks: the input path must be non-empty valid UTF-8 without
/// control characters, quotes (`"`, `'`), or the `,`, `:`, and `=` separators
/// of Docker's `--mount` CSV syntax; trailing `/` and `/.` suffixes are
/// stripped before calling `symlink_metadata` so POSIX `lstat(2)` does not
/// dereference a trailing-slash symlink; `symlink_metadata` must report an
/// existing non-symlink directory; the canonicalized path must repeat those
/// character rules and pass [`check_docker_mount_blocklist`], which also
/// rejects user home roots (`/home`, `/Users`, and `/var/home`), entire user
/// home directories (`/home/<user>`, `/Users/<user>`, `/var/home/<user>`, and
/// `$HOME`) plus ancestors of `$HOME`. The canonical path is returned on
/// success so callers mount exactly what was checked.
fn validate_docker_mount_source(path: &Path) -> HermesResult<PathBuf> {
    let Some(raw) = path.to_str() else {
        return Err(HermesError::Validation(
            "docker workspace mount source must be valid UTF-8".to_owned(),
        ));
    };
    if raw.is_empty() {
        return Err(HermesError::Validation(
            "docker workspace mount source must not be empty".to_owned(),
        ));
    }
    if contains_forbidden_mount_char(raw) {
        return Err(HermesError::Security(
            "docker workspace mount source must not contain control characters, quotes, or the ',', ':', '=' mount-spec separators"
                .to_owned(),
        ));
    }
    // Strip trailing `/` and `/.` so POSIX `lstat(2)` inspects the symlink
    // itself rather than dereferencing through the trailing separator.
    let mut trimmed = raw.trim_end_matches('/');
    while let Some(stripped) = trimmed.strip_suffix("/.") {
        trimmed = stripped.trim_end_matches('/');
    }
    let check_path = if trimmed.is_empty() {
        Path::new("/")
    } else {
        Path::new(trimmed)
    };
    let metadata = std::fs::symlink_metadata(check_path).map_err(|error| {
        HermesError::Validation(format!(
            "docker workspace mount source is not an accessible directory: {error}"
        ))
    })?;
    if metadata.is_symlink() {
        return Err(HermesError::Security(
            "docker workspace mount source must not be a symlink".to_owned(),
        ));
    }
    if !metadata.is_dir() {
        return Err(HermesError::Validation(
            "docker workspace mount source must be a directory".to_owned(),
        ));
    }
    let canonical = std::fs::canonicalize(check_path).map_err(|error| {
        HermesError::Validation(format!(
            "docker workspace mount source could not be canonicalized: {error}"
        ))
    })?;
    let Some(canonical_raw) = canonical.to_str() else {
        return Err(HermesError::Validation(
            "docker workspace mount source must canonicalize to valid UTF-8".to_owned(),
        ));
    };
    if contains_forbidden_mount_char(canonical_raw) {
        return Err(HermesError::Security(
            "docker workspace mount source canonicalizes to a path with control characters, quotes, or mount-spec separators"
                .to_owned(),
        ));
    }
    check_docker_mount_blocklist(&canonical)?;
    Ok(canonical)
}

pub(crate) fn validate_ssh_target(target: &str) -> Result<(), TerminalErr> {
    if target.is_empty() || target.len() > 255 {
        return Err(TerminalErr::InvalidRequest(
            "ssh target must contain between 1 and 255 bytes".to_owned(),
        ));
    }
    if target.contains("://") || target.contains('/') {
        return Err(TerminalErr::InvalidRequest(
            "ssh target must be [user@]host, not a URI".to_owned(),
        ));
    }
    if target.starts_with('-') {
        return Err(TerminalErr::InvalidRequest(
            "ssh target must not start with '-'".to_owned(),
        ));
    }
    if target
        .chars()
        .any(|character| character.is_control() || character.is_whitespace())
    {
        return Err(TerminalErr::InvalidRequest(
            "ssh target must not contain whitespace or control characters".to_owned(),
        ));
    }
    Ok(())
}

/// Maximum accepted length of an SSH identity file path in bytes.
pub(crate) const MAX_IDENTITY_FILE_BYTES: usize = 4096;

/// Maximum accepted length of a remote working directory in bytes.
pub(crate) const MAX_REMOTE_CWD_BYTES: usize = 4096;

pub(crate) fn validate_ssh_port(port: u16) -> Result<(), TerminalErr> {
    if port == 0 {
        return Err(TerminalErr::InvalidRequest(
            "ssh port must be at least 1".to_owned(),
        ));
    }
    Ok(())
}

pub(crate) fn validated_ssh_identity(identity_file: &Path) -> Result<&str, TerminalErr> {
    let identity = identity_file.to_str().ok_or_else(|| {
        TerminalErr::InvalidRequest("ssh identity file path must be valid UTF-8".to_owned())
    })?;
    if identity.trim().is_empty() {
        return Err(TerminalErr::InvalidRequest(
            "ssh identity file path must not be empty".to_owned(),
        ));
    }
    if identity.len() > MAX_IDENTITY_FILE_BYTES {
        return Err(TerminalErr::InvalidRequest(format!(
            "ssh identity file path must not exceed {MAX_IDENTITY_FILE_BYTES} bytes"
        )));
    }
    if identity.starts_with('-') {
        return Err(TerminalErr::InvalidRequest(
            "ssh identity file path must not start with '-'".to_owned(),
        ));
    }
    if identity.starts_with('~') {
        return Err(TerminalErr::InvalidRequest(
            "ssh identity file path must not start with '~'".to_owned(),
        ));
    }
    if identity.contains('%') {
        return Err(TerminalErr::InvalidRequest(
            "ssh identity file path must not contain OpenSSH '%' tokens".to_owned(),
        ));
    }
    if Path::new(identity)
        .components()
        .any(|component| matches!(component, std::path::Component::ParentDir))
    {
        return Err(TerminalErr::InvalidRequest(
            "ssh identity file path must not contain parent-directory traversal".to_owned(),
        ));
    }
    if identity.chars().any(char::is_control) {
        return Err(TerminalErr::InvalidRequest(
            "ssh identity file path must not contain control characters".to_owned(),
        ));
    }
    Ok(identity)
}

/// Quote `value` as one literal POSIX shell word using single quotes.
///
/// The input must already be free of non-POSIX quote-breakout sequences (see
/// [`contains_non_posix_quote_escape`]), because the emitted `'\''` escape
/// idiom itself depends on the remote login shell being POSIX-compatible.
fn posix_single_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\\''"))
}

/// Return whether `value` contains a backslash immediately preceding a
/// single quote.
///
/// Under non-POSIX login shells such as `fish`, `csh`, and `tcsh`, `\'`
/// inside single quotes is an escape rather than a literal, so the sequence
/// would re-open the quote POSIX single-quote escaping just closed and let
/// crafted input break out of the remote command wrapper.
fn contains_non_posix_quote_escape(value: &str) -> bool {
    value.contains("\\'")
}

pub(crate) fn validate_remote_cwd(cwd: &str) -> Result<(), TerminalErr> {
    if cwd.trim().is_empty() {
        return Err(TerminalErr::InvalidRequest(
            "remote working directory must not be empty".to_owned(),
        ));
    }
    if cwd == "-" {
        return Err(TerminalErr::InvalidRequest(
            "remote working directory must not be '-'".to_owned(),
        ));
    }
    if cwd.len() > MAX_REMOTE_CWD_BYTES {
        return Err(TerminalErr::InvalidRequest(format!(
            "remote working directory must not exceed {MAX_REMOTE_CWD_BYTES} bytes"
        )));
    }
    if cwd.chars().any(char::is_control) {
        return Err(TerminalErr::InvalidRequest(
            "remote working directory must not contain control characters".to_owned(),
        ));
    }
    // A trailing backslash would escape the closing single quote in fish and
    // other non-POSIX shells that interpret escapes inside single quotes.
    if cwd.trim_end().ends_with('\\') {
        return Err(TerminalErr::InvalidRequest(
            "remote working directory must not end with a backslash".to_owned(),
        ));
    }
    // A backslash immediately preceding a single quote re-opens the closed
    // quote in fish-, csh-, and tcsh-style login shells, so the sequence is
    // rejected before POSIX single-quote escaping ever emits it.
    if contains_non_posix_quote_escape(cwd) {
        return Err(TerminalErr::InvalidRequest(
            "remote working directory must not contain a backslash before a single quote"
                .to_owned(),
        ));
    }
    Ok(())
}

fn validate_kubernetes_namespace(namespace: &str) -> Result<(), TerminalErr> {
    if is_dns_label(namespace) {
        Ok(())
    } else {
        Err(TerminalErr::InvalidRequest(
            "Kubernetes namespace must be an RFC 1123 DNS label".to_owned(),
        ))
    }
}

fn validate_kubernetes_pod(pod: &str) -> Result<(), TerminalErr> {
    if pod.is_empty() || pod.len() > 253 {
        return Err(TerminalErr::InvalidRequest(
            "Kubernetes pod name must contain between 1 and 253 bytes".to_owned(),
        ));
    }
    if pod.split('.').all(is_dns_label) {
        Ok(())
    } else {
        Err(TerminalErr::InvalidRequest(
            "Kubernetes pod name must contain only RFC 1123 DNS labels".to_owned(),
        ))
    }
}

fn validate_kubernetes_container(container: &str) -> Result<(), TerminalErr> {
    if is_dns_label(container) {
        Ok(())
    } else {
        Err(TerminalErr::InvalidRequest(
            "Kubernetes container name must be an RFC 1123 DNS label".to_owned(),
        ))
    }
}

fn is_dns_label(value: &str) -> bool {
    if value.is_empty() || value.len() > 63 {
        return false;
    }
    let bytes = value.as_bytes();
    let Some(first) = bytes.first() else {
        return false;
    };
    let Some(last) = bytes.last() else {
        return false;
    };
    if !first.is_ascii_lowercase() && !first.is_ascii_digit() {
        return false;
    }
    if !last.is_ascii_lowercase() && !last.is_ascii_digit() {
        return false;
    }
    bytes
        .iter()
        .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || *byte == b'-')
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use hermes_security::boundary::{Knowledge, NetworkPolicy, format_boundary_summary};
    use tempfile::tempdir;

    use super::*;

    #[cfg(unix)]
    fn set_test_dir_mode(path: &Path, mode: u32) {
        use std::os::unix::fs::PermissionsExt;

        let Ok(metadata) = std::fs::symlink_metadata(path) else {
            panic!("test directory is missing: {}", path.display());
        };
        let mut permissions = metadata.permissions();
        permissions.set_mode(mode);
        if let Err(error) = std::fs::set_permissions(path, permissions) {
            panic!(
                "failed to set mode {mode:o} on test directory {}: {error}",
                path.display()
            );
        }
    }

    fn request(command: &str) -> ExecRequest {
        ExecRequest {
            command: command.to_owned(),
            ..ExecRequest::default()
        }
    }

    #[test]
    fn ssh_connect_timeout_honours_config_and_falls_back_cleanly() {
        assert_eq!(
            ssh_connect_timeout_from_config("hostname example.org\nconnecttimeout 45\n", 10),
            (Vec::new(), 45)
        );
        assert_eq!(
            ssh_connect_timeout_from_config("ConnectTimeout 0\n", 10),
            (Vec::new(), 120)
        );
        assert_eq!(
            ssh_connect_timeout_from_config("hostname example.org\n", 10),
            (vec!["-o".to_owned(), "ConnectTimeout=10".to_owned()], 10)
        );
        assert_eq!(
            ssh_connect_timeout_from_config("connecttimeout forever\n", 7),
            (vec!["-o".to_owned(), "ConnectTimeout=7".to_owned()], 7)
        );
    }

    #[test]
    fn ssh_without_options_emits_hardened_argv() {
        let terminal = SshTerminal::with_limits("ops@example.com", 10, 128);
        let argv = terminal.build_argv(&request("echo remote")).unwrap();
        let argv: Vec<&str> = argv.iter().map(String::as_str).collect();
        assert_eq!(
            argv,
            vec![
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=yes",
                "-o",
                "ClearAllForwardings=yes",
                "-o",
                "PermitLocalCommand=no",
                "-o",
                "ConnectTimeout=10",
                "--",
                "ops@example.com",
                "sh -c 'echo remote'",
            ]
        );
    }

    #[test]
    fn ssh_options_emit_identity_only_port_and_cwd_wrapping() {
        let terminal = SshTerminal::with_limits("ops@example.com", 30, 4096)
            .with_port(2222)
            .unwrap()
            .with_identity_file("/etc/ssh/keys/ops_ed25519")
            .unwrap()
            .with_default_cwd("/srv/app")
            .unwrap();
        terminal.validate().unwrap();
        let argv = terminal.build_argv(&request("echo remote")).unwrap();
        let argv: Vec<&str> = argv.iter().map(String::as_str).collect();
        assert_eq!(
            argv,
            vec![
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=yes",
                "-o",
                "ClearAllForwardings=yes",
                "-o",
                "PermitLocalCommand=no",
                "-o",
                "ConnectTimeout=10",
                "-o",
                "IdentitiesOnly=yes",
                "-p",
                "2222",
                "-i",
                "/etc/ssh/keys/ops_ed25519",
                "--",
                "ops@example.com",
                "cd -- '/srv/app' && {\nsh -c 'echo remote'\n}",
            ]
        );
    }

    #[test]
    fn ssh_default_cwd_single_quotes_are_posix_escaped() {
        let terminal = SshTerminal::new("ops@example.com")
            .with_default_cwd("/srv/it's")
            .unwrap();
        let argv = terminal.build_argv(&request("pwd")).unwrap();
        assert_eq!(
            argv.last().map(String::as_str),
            Some("cd -- '/srv/it'\\''s' && {\nsh -c 'pwd'\n}")
        );
    }

    #[test]
    fn ssh_request_cwd_overrides_the_default_cwd() {
        let terminal = SshTerminal::new("ops@example.com")
            .with_default_cwd("/default/dir")
            .unwrap();
        let mut req = request("pwd");
        req.cwd = Some(PathBuf::from("/request/dir"));
        let argv = terminal.build_argv(&req).unwrap();
        assert_eq!(
            argv.last().map(String::as_str),
            Some("cd -- '/request/dir' && {\nsh -c 'pwd'\n}")
        );
    }

    #[test]
    fn ssh_cwd_wrapping_preserves_posix_precedence_and_rejects_empty_command() {
        let terminal = SshTerminal::new("ops@example.com")
            .with_default_cwd("/srv/app")
            .unwrap();
        for cmd in [
            "false; rm -rf /",
            "a || b",
            "echo hi # comment",
            "sleep 1 &",
        ] {
            let argv = terminal.build_argv(&request(cmd)).unwrap();
            assert_eq!(
                argv.last().map(String::as_str),
                Some(format!("cd -- '/srv/app' && {{\nsh -c '{cmd}'\n}}").as_str())
            );
        }
        for empty in ["", "   ", "\t\n"] {
            assert!(
                matches!(
                    terminal.build_argv(&request(empty)),
                    Err(HermesError::Validation(_))
                ),
                "accepted empty command {empty:?}"
            );
        }
    }

    #[test]
    fn ssh_rejects_empty_command_without_cwd_and_escapes_command_quotes() {
        let terminal = SshTerminal::new("ops@example.com");
        for empty in ["", "   ", "\t\n"] {
            assert!(
                matches!(
                    terminal.build_argv(&request(empty)),
                    Err(HermesError::Validation(_))
                ),
                "accepted empty command {empty:?}"
            );
        }
        let argv = terminal.build_argv(&request("printf '%s' 'hi'")).unwrap();
        assert_eq!(
            argv.last().map(String::as_str),
            Some("sh -c 'printf '\\''%s'\\'' '\\''hi'\\'''")
        );
        let mut req = request("pwd");
        req.cwd = Some(PathBuf::from("/srv/app\\"));
        assert!(matches!(
            terminal.build_argv(&req),
            Err(HermesError::Validation(_))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn ssh_rejects_non_utf8_request_cwd() {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;

        let terminal = SshTerminal::new("ops@example.com");
        let mut req = request("pwd");
        req.cwd = Some(PathBuf::from(OsString::from_vec(vec![0xff, 0xfe])));
        assert!(terminal.build_argv(&req).is_err());
    }

    #[test]
    fn ssh_builder_rejects_invalid_options() {
        assert!(SshTerminal::new("ops@example.com").with_port(0).is_err());

        for identity in [
            "",
            "   ",
            "-oProxyCommand=evil",
            "/tmp/%r_key",
            "~other/.ssh/id_ed25519",
            "../id_ed25519",
            "/bad\npath",
            "/bad\0path",
        ] {
            assert!(
                SshTerminal::new("ops@example.com")
                    .with_identity_file(identity)
                    .is_err(),
                "accepted identity {identity:?}"
            );
        }

        for cwd in [
            "",
            "   ",
            "-",
            "line\nbreak",
            "carriage\rreturn",
            "nul\0byte",
            "/srv/app\\",
            "/srv/app\\\\",
            "/srv/app\\ ",
        ] {
            assert!(
                SshTerminal::new("ops@example.com")
                    .with_default_cwd(cwd)
                    .is_err(),
                "accepted cwd {cwd:?}"
            );
        }
    }

    #[test]
    fn ssh_default_cwd_length_is_bounded() {
        let too_long = "a".repeat(MAX_REMOTE_CWD_BYTES + 1);
        assert!(
            SshTerminal::new("ops@example.com")
                .with_default_cwd(too_long)
                .is_err()
        );
        let exact = "a".repeat(MAX_REMOTE_CWD_BYTES);
        assert!(
            SshTerminal::new("ops@example.com")
                .with_default_cwd(exact)
                .is_ok()
        );
    }

    // The mount tests are Unix-only: a mount source must not contain `:`, which the mount
    // specification reserves, so every Windows drive path is refused.
    #[cfg(unix)]
    #[test]
    fn docker_workspace_mount_validates_paths_and_emits_mount_flag() {
        use std::os::unix::fs::PermissionsExt;

        assert_eq!(DEFAULT_DOCKER_MOUNT_TARGET, "/workspace");
        assert!(
            DockerTerminal::new("alpine:3.20")
                .workspace_mount()
                .is_none()
        );

        let workspace = tempdir().unwrap();
        let project = workspace.path().join("project");
        std::fs::create_dir(&project).unwrap();
        // Pin deterministic modes so a permissive process umask cannot make
        // the freshly created project directory group-writable.
        let mut workspace_permissions = std::fs::metadata(workspace.path()).unwrap().permissions();
        workspace_permissions.set_mode(0o700);
        std::fs::set_permissions(workspace.path(), workspace_permissions).unwrap();
        let mut project_permissions = std::fs::metadata(&project).unwrap().permissions();
        project_permissions.set_mode(0o755);
        std::fs::set_permissions(&project, project_permissions).unwrap();
        let canonical = std::fs::canonicalize(&project).unwrap();

        let read_only_terminal = DockerTerminal::new("alpine:3.20")
            .with_workspace_mount(&project, true)
            .unwrap();
        let (mounted, read_only) = read_only_terminal.workspace_mount().unwrap();
        assert!(read_only);
        assert_eq!(mounted, canonical.as_path());
        read_only_terminal.validate().unwrap();

        let expected_ro = format!(
            "type=bind,src={},dst={DEFAULT_DOCKER_MOUNT_TARGET},readonly",
            canonical.display()
        );
        let argv = read_only_terminal.build_argv(&request("pwd")).unwrap();
        assert!(argv.contains(&expected_ro));
        assert!(argv.contains(&"--mount".to_owned()));
        assert!(argv.contains(&"-w".to_owned()));
        assert!(argv.contains(&"--read-only".to_owned()));
        let mount_index = argv
            .iter()
            .position(|argument| argument == "--mount")
            .unwrap();
        assert_eq!(argv[mount_index + 1], expected_ro);
        let workdir_index = argv.iter().position(|argument| argument == "-w").unwrap();
        assert_eq!(argv[workdir_index + 1], DEFAULT_DOCKER_MOUNT_TARGET);
        let image_index = argv
            .iter()
            .position(|argument| argument == "alpine:3.20")
            .unwrap();
        assert!(mount_index < image_index);

        let read_write_terminal = DockerTerminal::new("alpine:3.20")
            .with_workspace_mount(&project, false)
            .unwrap();
        assert!(!read_write_terminal.workspace_mount().unwrap().1);
        let expected_writable = format!(
            "type=bind,src={},dst={DEFAULT_DOCKER_MOUNT_TARGET}",
            canonical.display()
        );
        let argv = read_write_terminal.build_argv(&request("pwd")).unwrap();
        assert!(argv.contains(&expected_writable));

        for hostile in ["/", "/etc", "/tmp", "/home", "/var/run"] {
            let refused = DockerTerminal::new("alpine:3.20").with_workspace_mount(hostile, true);
            assert!(refused.is_err(), "accepted mount source {hostile:?}");
        }
        for hostile in ["/", "/etc", "/tmp"] {
            let refused = DockerTerminal::new("alpine:3.20").with_workspace_mount(hostile, true);
            assert!(
                matches!(refused, Err(HermesError::Security(_))),
                "did not security-refuse {hostile:?}"
            );
        }

        let manifest = workspace.path().join("manifest.yaml");
        std::fs::write(&manifest, "kind: workspace").unwrap();
        assert!(
            DockerTerminal::new("alpine:3.20")
                .with_workspace_mount(&manifest, true)
                .is_err()
        );

        for hostile in [
            "/definitely/missing/colon:dir",
            "/definitely/missing/eq=dir",
            "/definitely/missing/nul\0dir",
            "",
        ] {
            let refused = DockerTerminal::new("alpine:3.20").with_workspace_mount(hostile, true);
            assert!(refused.is_err(), "accepted mount source {hostile:?}");
        }

        let comma_dir = workspace.path().join("comma,dir");
        std::fs::create_dir(&comma_dir).unwrap();
        let refused = DockerTerminal::new("alpine:3.20").with_workspace_mount(&comma_dir, true);
        assert!(matches!(refused, Err(HermesError::Security(_))));

        let ssh_dir = workspace.path().join(".ssh");
        std::fs::create_dir(&ssh_dir).unwrap();
        let refused = DockerTerminal::new("alpine:3.20").with_workspace_mount(&ssh_dir, true);
        assert!(matches!(refused, Err(HermesError::Security(_))));

        let kube_dir = project.join(".kube");
        std::fs::create_dir(&kube_dir).unwrap();
        let refused = DockerTerminal::new("alpine:3.20").with_workspace_mount(&kube_dir, true);
        assert!(matches!(refused, Err(HermesError::Security(_))));

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let escape = workspace.path().join("escape");
            std::fs::create_dir(&escape).unwrap();
            let link = workspace.path().join("link");
            symlink(&escape, &link).unwrap();
            let refused = DockerTerminal::new("alpine:3.20").with_workspace_mount(&link, true);
            assert!(matches!(refused, Err(HermesError::Security(_))));
        }
    }

    #[cfg(unix)]
    #[test]
    fn docker_workspace_mount_revalidates_toctou_and_canonical_swaps() {
        use std::os::unix::fs::symlink;

        let workspace = tempdir().unwrap();
        set_test_dir_mode(workspace.path(), 0o700);
        let sub = workspace.path().join("sub");
        std::fs::create_dir(&sub).unwrap();
        set_test_dir_mode(&sub, 0o755);
        let outside = workspace.path().join("outside");
        std::fs::create_dir(&outside).unwrap();

        // A symlink swapped in after construction is caught at argv-build time.
        let terminal = DockerTerminal::new("alpine:3.20")
            .with_workspace_mount(&sub, false)
            .unwrap();
        let moved = workspace.path().join("moved");
        std::fs::rename(&sub, &moved).unwrap();
        symlink(&outside, &sub).unwrap();
        assert!(terminal.build_argv(&request("ls")).is_err());
        assert!(terminal.validate().is_err());

        // A clean input path reached through an intermediate symlink whose
        // canonical target carries a mount-spec separator is still rejected.
        let hostile_target = workspace.path().join("target,x");
        std::fs::create_dir(&hostile_target).unwrap();
        std::fs::create_dir(hostile_target.join("inside")).unwrap();
        let alias = workspace.path().join("alias");
        symlink(&hostile_target, &alias).unwrap();
        let refused =
            DockerTerminal::new("alpine:3.20").with_workspace_mount(alias.join("inside"), true);
        assert!(matches!(refused, Err(HermesError::Security(_))));

        // Swapping an intermediate parent directory to a symlink targeting a
        // different directory causes canonical drift and is rejected.
        let parent = workspace.path().join("parent");
        let nested = parent.join("sub");
        std::fs::create_dir_all(&nested).unwrap();
        set_test_dir_mode(&parent, 0o755);
        set_test_dir_mode(&nested, 0o755);
        let other_parent = workspace.path().join("other_parent");
        std::fs::create_dir_all(other_parent.join("sub")).unwrap();
        let drift_terminal = DockerTerminal::new("alpine:3.20")
            .with_workspace_mount(&nested, true)
            .unwrap();
        std::fs::rename(&parent, workspace.path().join("parent_old")).unwrap();
        symlink(&other_parent, &parent).unwrap();
        assert!(matches!(
            drift_terminal.validate(),
            Err(HermesError::Security(_))
        ));
        assert!(matches!(
            drift_terminal.build_argv(&request("ls")),
            Err(HermesError::Security(_))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn docker_workspace_mount_blocks_trailing_slash_symlinks_quotes_and_blocklist_variants() {
        let workspace = tempdir().unwrap();
        set_test_dir_mode(workspace.path(), 0o700);
        let project = workspace.path().join("project");
        std::fs::create_dir(&project).unwrap();
        set_test_dir_mode(&project, 0o755);
        let canonical = std::fs::canonicalize(&project).unwrap();

        // Legitimate directory with trailing slash still canonicalizes cleanly.
        let with_slash = format!("{}/", project.display());
        let accepted = DockerTerminal::new("alpine:3.20")
            .with_workspace_mount(&with_slash, true)
            .unwrap();
        assert_eq!(accepted.workspace_mount().unwrap().0, canonical.as_path());

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let target = workspace.path().join("target");
            std::fs::create_dir(&target).unwrap();
            let link = workspace.path().join("link");
            symlink(&target, &link).unwrap();
            for suffix in ["/", "///", "/.", "/.//", "/./."] {
                let candidate = format!("{}{suffix}", link.display());
                let refused =
                    DockerTerminal::new("alpine:3.20").with_workspace_mount(&candidate, true);
                assert!(
                    matches!(refused, Err(HermesError::Security(_))),
                    "accepted trailing-separator symlink {candidate:?}"
                );
            }

            // Quotes in both raw and canonical paths are rejected.
            for quote_name in ["dq\"dir", "sq'dir"] {
                let dir = workspace.path().join(quote_name);
                std::fs::create_dir(&dir).unwrap();
                let refused = DockerTerminal::new("alpine:3.20").with_workspace_mount(&dir, true);
                assert!(
                    matches!(refused, Err(HermesError::Security(_))),
                    "accepted quoted mount source {dir:?}"
                );
            }
        }

        for hostile in ["/definitely/missing/dq\"dir", "/definitely/missing/sq'dir"] {
            let refused = DockerTerminal::new("alpine:3.20").with_workspace_mount(hostile, true);
            assert!(
                matches!(refused, Err(HermesError::Security(_))),
                "accepted quoted mount source {hostile:?}"
            );
        }

        // Case-insensitive credential directory and file names are rejected on disk.
        for cred in [
            ".SSH",
            ".AWS",
            ".Kube",
            ".Docker",
            ".Gnupg",
            ".Codex",
            ".Git-Credentials",
            ".NETRC",
            ".Npmrc",
            ".Pypirc",
        ] {
            let cred_dir = workspace.path().join(cred);
            std::fs::create_dir(&cred_dir).unwrap();
            let refused = DockerTerminal::new("alpine:3.20").with_workspace_mount(&cred_dir, true);
            assert!(
                matches!(refused, Err(HermesError::Security(_))),
                "accepted credential directory {cred_dir:?}"
            );
            let nested = cred_dir.join("sub");
            std::fs::create_dir(&nested).unwrap();
            let refused_nested =
                DockerTerminal::new("alpine:3.20").with_workspace_mount(&nested, true);
            assert!(
                matches!(refused_nested, Err(HermesError::Security(_))),
                "accepted nested credential directory {nested:?}"
            );
        }

        // Pure blocklist helper covers macOS `/private/*` aliases, container
        // runtime paths, user home directories, log directories, and
        // case-insensitive credential components while keeping temp dirs and
        // nested project directories eligible.
        for blocked in [
            "/private/etc",
            "/private/etc/ssh",
            "/private/var/run",
            "/private/var/root",
            "/private/var/db",
            "/private/var/lib/docker",
            "/private/var/lib/containerd",
            "/private/var/log",
            "/private/var/log/app",
            "/private/tmp",
            "/private/var",
            "/var/lib/kubelet",
            "/var/lib/containers",
            "/var/lib/crio",
            "/var/lib/lxd",
            "/var/lib/libvirt",
            "/var/lib/lxd/containers",
            "/var/backups",
            "/var/backups/app",
            "/var/spool",
            "/var/spool/cron",
            "/System",
            "/System/Library",
            "/Library",
            "/Library/Keychains",
            "/private/var/vm",
            "/private/var/vm/sleepimage",
            "/private/var/spool",
            "/private/var/backups",
            "/private/var/lib/lxd",
            "/private/var/lib/libvirt",
            "/var/log",
            "/var/log/app",
            "/tmp/ws/.SSH",
            "/tmp/ws/.git-credentials",
            "/tmp/ws/.netrc",
            "/tmp/ws/.npmrc",
            "/tmp/ws/.pypirc",
            "/tmp/ws/.NETRC",
            "/home/alice",
            "/home/alice/",
            "/Users/alice",
            "/Users/alice/",
        ] {
            assert!(
                matches!(
                    check_docker_mount_blocklist(Path::new(blocked)),
                    Err(HermesError::Security(_))
                ),
                "blocklist accepted {blocked:?}"
            );
        }
        for allowed in [
            "/private/var/folders/ab/ws",
            "/private/tmp/ws",
            "/tmp/ws",
            "/home/alice/projects/app",
            "/Users/alice/projects/app",
            "/var/www/app",
        ] {
            assert!(
                check_docker_mount_blocklist(Path::new(allowed)).is_ok(),
                "blocklist rejected {allowed:?}"
            );
        }
    }

    #[test]
    fn docker_mount_blocklist_covers_system_spool_backup_and_vm_roots() {
        for blocked in [
            "/var/spool",
            "/var/spool/cron",
            "/var/backups",
            "/var/backups/app",
            "/var/lib/lxd",
            "/var/lib/lxd/containers",
            "/var/lib/libvirt",
            "/var/lib/libvirt/images",
            "/System",
            "/System/Library",
            "/Library",
            "/Library/Keychains",
            "/private/var/vm",
            "/private/var/vm/sleepimage",
            "/private/var/spool",
            "/private/var/backups",
            "/private/var/lib/lxd",
            "/private/var/lib/libvirt",
            "/VAR/SPOOL/CRON",
            "/library/keychains",
        ] {
            assert!(
                matches!(
                    check_docker_mount_blocklist(Path::new(blocked)),
                    Err(HermesError::Security(_))
                ),
                "blocklist accepted {blocked:?}"
            );
        }

        // Component-prefix matching must not turn similarly named project
        // directories into false positives.
        for allowed in ["/var/spoolish", "/var/backups-work", "/LibraryApps/ws"] {
            assert!(
                check_docker_mount_blocklist(Path::new(allowed)).is_ok(),
                "blocklist rejected {allowed:?}"
            );
        }
    }

    #[test]
    fn docker_mount_blocklist_rejects_home_directory_and_canonical_home_env() {
        let workspace = tempdir().unwrap();
        let home = workspace.path().join("home").join("alice");
        let project = home.join("projects").join("app");
        std::fs::create_dir_all(&project).unwrap();
        let canonical_home = std::fs::canonicalize(&home).unwrap();
        let canonical_project = std::fs::canonicalize(&project).unwrap();

        // Simulated user home directory matching $HOME is rejected exactly,
        // while a project nested inside it stays eligible.
        let refused =
            check_docker_mount_blocklist_with_home(&canonical_home, Some(&canonical_home));
        assert!(
            matches!(refused, Err(HermesError::Security(_))),
            "accepted simulated HOME directory"
        );
        assert!(
            check_docker_mount_blocklist_with_home(&canonical_project, Some(&canonical_home))
                .is_ok(),
            "rejected project nested under HOME"
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            // A symlink alias to HOME canonicalizes to the same directory and
            // must be rejected as the current user's home directory.
            let alias = workspace.path().join("home-alias");
            symlink(&home, &alias).unwrap();
            let refused = check_docker_mount_blocklist_with_home(&alias, Some(&canonical_home));
            assert!(
                matches!(refused, Err(HermesError::Security(_))),
                "accepted symlink alias to HOME"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn docker_mount_blocklist_rejects_ancestors_of_a_symlinked_home() {
        use std::os::unix::fs::symlink;

        let scratch = tempdir().unwrap();
        let users = scratch.path().join("real_root").join("users");
        let alice = users.join("alice");
        std::fs::create_dir_all(&alice).unwrap();
        let link_home = scratch.path().join("link_home");
        symlink(&alice, &link_home).unwrap();
        let canonical_users = std::fs::canonicalize(&users).unwrap();

        // A non-canonical `$HOME` must not hide the real home directory from
        // the ancestor check: the canonicalized home still lives under
        // `real_root/users`, so mounting that ancestor is refused.
        let refused = check_docker_mount_blocklist_with_home(&canonical_users, Some(&link_home));
        assert!(
            matches!(refused, Err(HermesError::Security(_))),
            "accepted an ancestor of the canonical home directory"
        );

        // Directories outside the home tree stay eligible under the same
        // symlinked `$HOME`.
        let unrelated = scratch.path().join("unrelated");
        std::fs::create_dir(&unrelated).unwrap();
        let canonical_unrelated = std::fs::canonicalize(&unrelated).unwrap();
        assert!(
            check_docker_mount_blocklist_with_home(&canonical_unrelated, Some(&link_home)).is_ok(),
            "rejected an unrelated directory under a symlinked home"
        );
    }

    #[cfg(unix)]
    #[test]
    fn docker_workspace_mount_refuses_codex_home_auth_and_allows_project_files() {
        let workspace = tempdir().unwrap();
        set_test_dir_mode(workspace.path(), 0o700);
        let home = workspace.path().join("home");
        let codex = home.join(".codex");
        std::fs::create_dir_all(&codex).unwrap();
        std::fs::write(codex.join("auth.json"), b"{}").unwrap();
        let refused = DockerTerminal::new("alpine:3.20").with_workspace_mount(&codex, true);
        assert!(
            matches!(refused, Err(HermesError::Security(_))),
            "accepted .codex credential directory"
        );

        let project = workspace.path().join("project");
        std::fs::create_dir(&project).unwrap();
        set_test_dir_mode(&project, 0o755);
        std::fs::write(project.join("auth.json"), b"{}").unwrap();
        std::fs::write(project.join("report.json"), b"{}").unwrap();
        let canonical = std::fs::canonicalize(&project).unwrap();
        let accepted = DockerTerminal::new("alpine:3.20")
            .with_workspace_mount(&project, true)
            .unwrap();
        assert_eq!(accepted.workspace_mount().unwrap().0, canonical.as_path());
    }

    #[test]
    fn docker_resource_limits_validate_bounds_and_emit_flags() {
        assert_eq!(DEFAULT_DOCKER_MEMORY_MB, 512);
        assert_eq!(MIN_DOCKER_MEMORY_MB, 64);
        assert_eq!(MAX_DOCKER_MEMORY_MB, 16_384);
        assert_eq!(DEFAULT_DOCKER_PIDS_LIMIT, 256);
        assert_eq!(MIN_DOCKER_PIDS_LIMIT, 16);
        assert_eq!(MAX_DOCKER_PIDS_LIMIT, 4_096);

        for memory_mb in [
            MIN_DOCKER_MEMORY_MB,
            DEFAULT_DOCKER_MEMORY_MB,
            MAX_DOCKER_MEMORY_MB,
        ] {
            assert!(
                DockerTerminal::new("alpine:3.20")
                    .with_memory_mb(memory_mb)
                    .is_ok(),
                "rejected memory {memory_mb}"
            );
        }
        for pids_limit in [
            MIN_DOCKER_PIDS_LIMIT,
            DEFAULT_DOCKER_PIDS_LIMIT,
            MAX_DOCKER_PIDS_LIMIT,
        ] {
            assert!(
                DockerTerminal::new("alpine:3.20")
                    .with_pids_limit(pids_limit)
                    .is_ok(),
                "rejected pids limit {pids_limit}"
            );
        }
        for memory_mb in [MIN_DOCKER_MEMORY_MB - 1, MAX_DOCKER_MEMORY_MB + 1] {
            assert!(
                DockerTerminal::new("alpine:3.20")
                    .with_memory_mb(memory_mb)
                    .is_err(),
                "accepted memory {memory_mb}"
            );
        }
        for pids_limit in [MIN_DOCKER_PIDS_LIMIT - 1, MAX_DOCKER_PIDS_LIMIT + 1] {
            assert!(
                DockerTerminal::new("alpine:3.20")
                    .with_pids_limit(pids_limit)
                    .is_err(),
                "accepted pids limit {pids_limit}"
            );
        }

        let tuned = DockerTerminal::new("alpine:3.20")
            .with_memory_mb(2_048)
            .unwrap()
            .with_pids_limit(512)
            .unwrap();
        let argv = tuned.build_argv(&request("true")).unwrap();
        assert!(argv.contains(&"--memory=2048m".to_owned()));
        assert!(argv.contains(&"--memory-swap=2048m".to_owned()));
        assert!(argv.contains(&"--cpus=1".to_owned()));
        assert!(argv.contains(&"--ulimit=nofile=1024:1024".to_owned()));
        assert!(argv.contains(&"--user=65534:65534".to_owned()));
        assert!(argv.contains(&"--pids-limit=512".to_owned()));
        assert!(argv.contains(&"--entrypoint=sh".to_owned()));

        let defaults = DockerTerminal::new("alpine:3.20")
            .build_argv(&request("true"))
            .unwrap();
        assert!(defaults.contains(&format!("--memory={DEFAULT_DOCKER_MEMORY_MB}m")));
        assert!(defaults.contains(&format!("--memory-swap={DEFAULT_DOCKER_MEMORY_MB}m")));
        assert!(defaults.contains(&format!("--pids-limit={DEFAULT_DOCKER_PIDS_LIMIT}")));

        let image_index = defaults
            .iter()
            .position(|argument| argument == "alpine:3.20")
            .unwrap();
        assert_eq!(defaults[image_index - 1], "--entrypoint=sh");
        assert_eq!(defaults[image_index + 1], "-c");
        assert_eq!(defaults[image_index + 2], "true");
        assert!(!defaults.iter().any(|argument| argument == "sh"));
    }

    #[test]
    fn terminal_with_limits_clamps_output_bounds() {
        for clamped in [0, 1, MAX_OUTPUT_BYTES, usize::MAX] {
            let expected = clamped.clamp(1, MAX_OUTPUT_BYTES);

            let docker = DockerTerminal::with_limits("alpine:3.20", 0, clamped);
            assert_eq!(docker.max_timeout_secs(), 1);
            assert_eq!(docker.max_output_bytes(), Some(expected));

            let ssh = SshTerminal::with_limits("ops@example.com", 0, clamped);
            assert_eq!(ssh.max_timeout_secs(), 1);
            assert_eq!(ssh.max_output_bytes(), Some(expected));

            let kubernetes = KubernetesTerminal::with_limits("sandbox", "runner-1", 0, clamped);
            assert_eq!(kubernetes.max_timeout_secs(), 1);
            assert_eq!(kubernetes.max_output_bytes(), Some(expected));
        }
        assert_eq!(
            DockerTerminal::with_limits("alpine:3.20", 10, 0).max_output_bytes(),
            Some(1)
        );
        assert_eq!(
            SshTerminal::with_limits("ops@example.com", 10, usize::MAX).max_output_bytes(),
            Some(MAX_OUTPUT_BYTES)
        );
        assert_eq!(
            KubernetesTerminal::with_limits("sandbox", "runner-1", 10, 0).max_output_bytes(),
            Some(1)
        );
    }

    #[test]
    fn docker_boundary_facts_reflect_the_hardened_argv() {
        let terminal = DockerTerminal::new("alpine:3.20");
        let config = terminal.boundary_config();
        assert_eq!(config.docker_volumes, Vec::<String>::new());
        assert_eq!(config.docker_extra_args, Vec::<String>::new());
        assert!(!config.docker_network);
        assert!(!config.container_persistent);
        assert!(!config.automatic_mounts);
        assert_eq!(config.cwd, "");

        let facts = terminal.boundary_facts(None);
        assert_eq!(facts.env_type, "docker");
        assert_eq!(facts.availability, Knowledge::Configured);
        assert_eq!(facts.network, NetworkPolicy::Off);
        assert_eq!(facts.mounts, []);
        assert!(!facts.host_access);
        assert!(
            facts
                .notes
                .iter()
                .any(|note| note.contains("declared volumes"))
        );

        let verified = terminal.boundary_facts(Some(true));
        assert_eq!(verified.availability, Knowledge::Verified);
        let unavailable = terminal.boundary_facts(Some(false));
        assert_eq!(unavailable.availability, Knowledge::Unavailable);
        assert!(
            unavailable
                .notes
                .iter()
                .any(|note| note.contains("will not run elsewhere"))
        );
    }

    #[cfg(unix)]
    #[test]
    fn docker_boundary_facts_note_image_declared_volumes() {
        // Any valid image name is accepted without inspecting the image's
        // metadata, so the facts must never imply the container has no mounts
        // beyond the configured workspace bind.
        let terminal = DockerTerminal::new("alpine:3.20");
        let facts = terminal.boundary_facts(None);
        assert!(
            facts
                .notes
                .iter()
                .any(|note| note.contains("declared volumes") && note.contains("not inspected"))
        );

        let workspace = tempdir().unwrap();
        set_test_dir_mode(workspace.path(), 0o700);
        let project = workspace.path().join("project");
        std::fs::create_dir(&project).unwrap();
        set_test_dir_mode(&project, 0o755);
        let mounted = DockerTerminal::new("alpine:3.20")
            .with_workspace_mount(&project, true)
            .unwrap();
        let facts = mounted.boundary_facts(None);
        assert_eq!(facts.mounts.len(), 1);
        assert_eq!(facts.mounts[0].target, DEFAULT_DOCKER_MOUNT_TARGET);
        assert!(
            facts
                .notes
                .iter()
                .any(|note| note.contains("declared volumes") && note.contains("not inspected"))
        );
        let summary = format_boundary_summary(&facts);
        assert!(summary.contains("Note: The image's declared volumes"));
    }

    #[cfg(unix)]
    #[test]
    fn docker_boundary_facts_fail_closed_when_mount_source_carries_separators() {
        let workspace = tempdir().unwrap();
        set_test_dir_mode(workspace.path(), 0o700);
        let project = workspace.path().join("project");
        std::fs::create_dir(&project).unwrap();
        set_test_dir_mode(&project, 0o755);

        // Construction validation keeps separators out of every mount source,
        // so reaching this state requires mutating the field directly: a colon
        // in the host path would make a `-v` spec split on the wrong boundary.
        let mut terminal = DockerTerminal::new("alpine:3.20");
        terminal.workspace_mount = Some((PathBuf::from("/host/proj:etc"), false));
        let config = terminal.boundary_config();
        assert_eq!(config.docker_volumes, Vec::<String>::new());
        assert_eq!(config.docker_extra_args, vec!["--mount".to_owned()]);

        let facts = terminal.boundary_facts(None);
        assert!(facts.host_access);
        assert_eq!(facts.mounts, []);
        assert!(
            facts
                .notes
                .iter()
                .any(|note| note.contains("cannot be listed"))
        );
        let summary = format_boundary_summary(&facts);
        assert!(!summary.contains("/host/proj"));
        assert!(!summary.contains(":etc"));

        // A separator-free source still travels as an ordinary volume entry.
        let clean = DockerTerminal::new("alpine:3.20")
            .with_workspace_mount(&project, false)
            .unwrap();
        let config = clean.boundary_config();
        assert_eq!(config.docker_extra_args, Vec::<String>::new());
        assert_eq!(config.docker_volumes.len(), 1);
        let facts = clean.boundary_facts(None);
        assert_eq!(facts.mounts.len(), 1);
        assert_eq!(facts.mounts[0].target, DEFAULT_DOCKER_MOUNT_TARGET);
    }

    #[cfg(unix)]
    #[test]
    fn docker_boundary_facts_fail_closed_when_mount_source_is_not_utf8() {
        use std::ffi::OsStr;
        use std::os::unix::ffi::OsStrExt;

        let mut terminal = DockerTerminal::new("alpine:3.20");
        terminal.workspace_mount =
            Some((PathBuf::from(OsStr::from_bytes(b"/host/proj/\xff")), false));

        let config = terminal.boundary_config();
        assert_eq!(config.docker_volumes, Vec::<String>::new());
        assert_eq!(config.docker_extra_args, vec!["--mount".to_owned()]);

        let facts = terminal.boundary_facts(None);
        assert!(facts.host_access);
        assert_eq!(facts.mounts.len(), 0);
        assert!(
            facts
                .notes
                .iter()
                .any(|note| note.contains("cannot be listed"))
        );
        let summary = format_boundary_summary(&facts);
        assert!(!summary.contains("/host/proj"));
    }

    #[cfg(unix)]
    #[test]
    fn docker_boundary_facts_report_the_workspace_mount_and_host_access() {
        let workspace = tempdir().unwrap();
        set_test_dir_mode(workspace.path(), 0o700);
        let project = workspace.path().join("project");
        std::fs::create_dir(&project).unwrap();
        set_test_dir_mode(&project, 0o755);

        for read_only in [true, false] {
            let terminal = DockerTerminal::new("alpine:3.20")
                .with_workspace_mount(&project, read_only)
                .unwrap();
            let config = terminal.boundary_config();
            assert_eq!(config.docker_volumes.len(), 1);
            assert_eq!(
                config.docker_volumes[0],
                format!(
                    "{}:{DEFAULT_DOCKER_MOUNT_TARGET}{}",
                    std::fs::canonicalize(&project).unwrap().display(),
                    if read_only { ":ro" } else { "" }
                )
            );

            let facts = terminal.boundary_facts(None);
            assert_eq!(facts.network, NetworkPolicy::Off);
            assert!(facts.host_access);
            assert_eq!(facts.mounts.len(), 1);
            assert_eq!(facts.mounts[0].target, DEFAULT_DOCKER_MOUNT_TARGET);
            assert_eq!(facts.mounts[0].read_only, read_only);
        }
    }

    #[test]
    fn ssh_boundary_facts_report_host_files_and_unknown_network() {
        let terminal = SshTerminal::new("ssh-host");
        let facts = terminal.boundary_facts(None);
        assert_eq!(facts.env_type, "ssh");
        assert_eq!(facts.availability, Knowledge::Configured);
        assert_eq!(facts.network, NetworkPolicy::Unknown);
        assert_eq!(facts.mounts.len(), 1);
        assert_eq!(facts.mounts[0].target, "/");
        assert!(!facts.host_access);
        assert!(
            facts
                .notes
                .iter()
                .any(|note| note.contains("network policy"))
        );

        let verified = terminal.boundary_facts(Some(true));
        assert_eq!(verified.availability, Knowledge::Verified);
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
    fn kubernetes_terminal_validates_pod_and_container_and_orders_flags_before_separator() {
        let terminal = KubernetesTerminal::new("sandbox", "staging-pod")
            .with_pod("agent-pod-1")
            .unwrap()
            .with_container("runner")
            .unwrap();
        assert_eq!(terminal.pod(), "agent-pod-1");
        assert_eq!(terminal.container(), Some("runner"));
        terminal.validate().unwrap();

        let argv = terminal.build_argv(&request("echo pod")).unwrap();
        let rendered: Vec<&str> = argv.iter().map(String::as_str).collect();
        assert_eq!(
            rendered,
            vec![
                "kubectl",
                "exec",
                "--namespace",
                "sandbox",
                "agent-pod-1",
                "-c",
                "runner",
                "--",
                "sh",
                "-c",
                "echo pod",
            ]
        );
        let container_flag = rendered
            .iter()
            .position(|argument| *argument == "-c")
            .unwrap();
        let separator = rendered
            .iter()
            .position(|argument| *argument == "--")
            .unwrap();
        assert!(container_flag < separator);
        assert_eq!(rendered[container_flag + 1], "runner");
        assert_eq!(rendered[container_flag - 1], "agent-pod-1");

        let oversized = "a".repeat(64);
        for name in [
            "-bad",
            "bad-",
            "UPPER",
            "a/b",
            "a..b",
            "",
            oversized.as_str(),
        ] {
            assert!(
                KubernetesTerminal::new("sandbox", "runner-1")
                    .with_pod(name)
                    .is_err(),
                "accepted pod {name:?}"
            );
            assert!(
                KubernetesTerminal::new("sandbox", "runner-1")
                    .with_container(name)
                    .is_err(),
                "accepted container {name:?}"
            );
        }

        let legacy = KubernetesTerminal::new("sandbox", DEFAULT_KUBERNETES_POD);
        assert_eq!(legacy.pod(), DEFAULT_KUBERNETES_POD);
        assert_eq!(legacy.container(), None);
        let legacy_argv = legacy.build_argv(&request("true")).unwrap();
        assert_eq!(legacy_argv[4], DEFAULT_KUBERNETES_POD);
        assert_eq!(legacy_argv[5], "--");
    }

    #[test]
    fn docker_argv_carries_init_and_unique_hermes_exec_names() {
        let terminal = DockerTerminal::new("alpine:3.20");
        let first = terminal.build_argv(&request("true")).unwrap();
        let second = terminal.build_argv(&request("true")).unwrap();
        assert!(first.contains(&"--init".to_owned()));
        assert!(second.contains(&"--init".to_owned()));

        let name_at = |argv: &[String]| {
            let index = argv
                .iter()
                .position(|argument| argument == "--name")
                .unwrap();
            argv[index + 1].clone()
        };
        let first_name = name_at(&first);
        let second_name = name_at(&second);
        assert_ne!(first_name, second_name);
        for name in [first_name, second_name] {
            assert!(name.starts_with(DOCKER_CONTAINER_NAME_PREFIX));
            assert_eq!(name.len(), DOCKER_CONTAINER_NAME_PREFIX.len() + 36);
            validate_docker_container_name(&name).unwrap();
        }
    }

    #[test]
    fn docker_build_argv_with_name_pins_and_validates_the_container_name() {
        let terminal = DockerTerminal::new("alpine:3.20");
        let name = format!("{DOCKER_CONTAINER_NAME_PREFIX}{}", uuid::Uuid::new_v4());
        let argv = terminal
            .build_argv_with_name(&request("true"), &name)
            .unwrap();
        let name_index = argv
            .iter()
            .position(|argument| argument == "--name")
            .unwrap();
        assert_eq!(argv[name_index + 1], name);
        assert!(argv.contains(&"--init".to_owned()));

        for hostile in [
            "--privileged",
            "hermes-exec-not-a-uuid",
            "hermes-exec-",
            "hermes-exec-$(rm -rf /)",
            "other-00000000-0000-4000-8000-000000000000",
            "hermes-exec-00000000-0000-4000-8000-000000000000 trailing",
            "",
        ] {
            assert!(
                terminal
                    .build_argv_with_name(&request("true"), hostile)
                    .is_err(),
                "accepted container name {hostile:?}"
            );
        }
    }

    #[tokio::test]
    async fn docker_and_kubernetes_execute_fail_closed_on_host_cwd() {
        let backends: Vec<Box<dyn TerminalBackend>> = vec![
            Box::new(DockerTerminal::new("alpine:3.20")),
            Box::new(KubernetesTerminal::new("sandbox", "runner-1")),
        ];
        for backend in backends {
            let mut req = request("printf should-not-run");
            req.cwd = Some(PathBuf::from("/tmp/host-workspace"));
            let error = backend.execute(&req).await.unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "accepted host cwd: {error}"
            );
            assert!(
                error.to_string().contains("custom working directories"),
                "wrong refusal for host cwd: {error}"
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn docker_and_kubernetes_execute_fail_closed_on_pinned_host_cwd_fd() {
        use std::os::fd::OwnedFd;

        use crate::types::PinnedCwd;

        let directory = tempdir().unwrap();
        let descriptor = OwnedFd::from(std::fs::File::open(directory.path()).unwrap());
        let backends: Vec<Box<dyn TerminalBackend>> = vec![
            Box::new(DockerTerminal::new("alpine:3.20")),
            Box::new(KubernetesTerminal::new("sandbox", "runner-1")),
        ];
        for backend in backends {
            let mut req = request("printf should-not-run");
            req.cwd_fd = Some(PinnedCwd::from_fd(descriptor.try_clone().unwrap()));
            let error = backend.execute(&req).await.unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "accepted pinned host cwd: {error}"
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn ssh_fails_closed_on_pinned_host_cwd_fd() {
        use std::os::fd::OwnedFd;

        use crate::types::PinnedCwd;

        let directory = tempdir().unwrap();
        let descriptor = OwnedFd::from(std::fs::File::open(directory.path()).unwrap());
        let terminal = SshTerminal::new("runner.example.invalid");

        // A pinned host working directory descriptor is meaningless over the
        // transport, so it must be refused even when no remote cwd is set:
        // dropping it silently could pin execution to an unexpected host
        // directory instead.
        let mut req = request("pwd");
        req.cwd = None;
        req.cwd_fd = Some(PinnedCwd::from_fd(descriptor));
        assert!(
            matches!(terminal.build_argv(&req), Err(HermesError::Validation(_))),
            "ssh build_argv accepted a pinned host cwd_fd"
        );

        let error = terminal.execute(&req).await.unwrap_err();
        assert!(
            matches!(error, HermesError::Validation(_)),
            "ssh execute accepted a pinned host cwd_fd: {error}"
        );
    }

    #[test]
    fn ssh_rejects_non_posix_quote_breakouts_in_command_and_cwd() {
        let terminal = SshTerminal::new("ops@example.com");

        // `\'` anywhere in the command or a trailing backslash both allow a
        // fish/csh/tcsh login shell to re-open the closed single quote.
        for command in [
            "printf 'pre\\'post'",
            "echo '\\''",
            "echo hi\\",
            "echo double\\\\",
        ] {
            assert!(
                matches!(
                    terminal.build_argv(&request(command)),
                    Err(HermesError::Validation(_))
                ),
                "accepted command {command:?}"
            );
        }

        // Legitimate POSIX quoting still passes through single-quote escaping,
        // including escaped spaces and mid-command backslashes.
        for command in [
            "printf '%s' 'hi'",
            "echo trailing\\ space",
            "echo mid\\backslash",
        ] {
            let argv = terminal.build_argv(&request(command)).unwrap();
            let expected = format!("sh -c '{}'", command.replace('\'', "'\\''"));
            assert_eq!(
                argv.last().map(String::as_str),
                Some(expected.as_str()),
                "rejected legitimate command {command:?}"
            );
        }

        for cwd in [
            "/srv/it\\'s",
            "/srv/pre\\'post",
            "/srv/app\\",
            "/srv/app\\ ",
        ] {
            let mut req = request("pwd");
            req.cwd = Some(PathBuf::from(cwd));
            assert!(
                matches!(terminal.build_argv(&req), Err(HermesError::Validation(_))),
                "accepted request cwd {cwd:?}"
            );
            assert!(
                SshTerminal::new("ops@example.com")
                    .with_default_cwd(cwd)
                    .is_err(),
                "accepted default cwd {cwd:?}"
            );
        }
    }

    #[test]
    fn docker_mount_blocklist_rejects_var_tmp_roots() {
        for blocked in ["/var/tmp", "/private/var/tmp"] {
            assert!(
                matches!(
                    check_docker_mount_blocklist(Path::new(blocked)),
                    Err(HermesError::Security(_))
                ),
                "blocklist accepted {blocked:?}"
            );
        }
        // Scratch directories below the blocked roots stay eligible.
        for allowed in ["/var/tmp/ws", "/private/var/tmp/ws"] {
            assert!(
                check_docker_mount_blocklist(Path::new(allowed)).is_ok(),
                "blocklist rejected {allowed:?}"
            );
        }
    }

    #[test]
    fn docker_mount_blocklist_rejects_bare_private_root() {
        // Mounting `/private` wholesale would expose `/private/etc`,
        // `/private/var/root`, `/private/var/db`, `/private/var/run`, and
        // `/private/tmp`, so the bare alias root is rejected exactly while
        // its subdirectories stay eligible.
        assert!(
            matches!(
                check_docker_mount_blocklist_with_home(Path::new("/private"), None),
                Err(HermesError::Security(_))
            ),
            "blocklist accepted the bare /private alias root"
        );
        for allowed in [
            "/private/var/folders/ab/ws",
            "/private/tmp/ws",
            "/srv/app/ws",
        ] {
            assert!(
                check_docker_mount_blocklist_with_home(Path::new(allowed), None).is_ok(),
                "blocklist rejected {allowed:?}"
            );
        }
    }

    #[tokio::test]
    async fn run_remote_argv_merges_backend_and_request_secret_scopes() {
        let backend_secret = "B2x-backend-scope-secret-551";
        let request_secret = "R7y-request-scope-secret-773";
        let mut backend_scope = SecretScope::in_memory();
        backend_scope.set("BACKEND_TOKEN", backend_secret).unwrap();
        let mut request_scope = SecretScope::in_memory();
        request_scope.set("REQUEST_TOKEN", request_secret).unwrap();

        let argv = vec![
            "sh".to_owned(),
            "-c".to_owned(),
            format!("printf '%s' '{backend_secret}-{request_secret}'"),
        ];
        let req = request("").with_secrets(Arc::new(request_scope));
        let output = run_remote_argv(
            &argv,
            &req,
            5,
            4096,
            "docker",
            Some(Arc::new(backend_scope)),
        )
        .await
        .unwrap();
        assert_eq!(output.exit_code, 0);
        assert!(!output.stdout.contains(backend_secret));
        assert!(!output.stdout.contains(request_secret));
        assert_eq!(output.stdout.matches("[REDACTED]").count(), 2);
    }

    #[test]
    fn remote_backend_secret_builders_attach_scopes() {
        let mut scope = SecretScope::in_memory();
        scope.set("REMOTE_TOKEN", "T4z-remote-scope-3312").unwrap();
        let scope = Arc::new(scope);
        let docker = DockerTerminal::new("alpine:3.20").with_secrets(Arc::clone(&scope));
        let ssh = SshTerminal::new("ops@example.com").with_secrets(Arc::clone(&scope));
        let kubernetes = KubernetesTerminal::new("sandbox", "runner-1").with_secrets(scope);
        assert!(docker.build_argv(&request("true")).is_ok());
        assert!(ssh.build_argv(&request("true")).is_ok());
        assert!(kubernetes.build_argv(&request("true")).is_ok());
    }

    #[test]
    fn docker_reap_steps_kill_first_with_independent_budgets() {
        let name = format!("{DOCKER_CONTAINER_NAME_PREFIX}{}", uuid::Uuid::new_v4());
        let steps = docker_reap_steps(&name);
        assert_eq!(steps.len(), 2);
        let rendered: Vec<Vec<&str>> = steps
            .iter()
            .map(|step| step.argv.iter().map(String::as_str).collect())
            .collect();
        assert_eq!(
            rendered,
            vec![
                vec!["docker", "kill", "--", name.as_str()],
                vec!["docker", "rm", "-f", "--", name.as_str()],
            ]
        );
        assert_eq!(
            steps.iter().map(|step| step.action).collect::<Vec<_>>(),
            vec!["kill", "rm"]
        );
        // Each step carries its own budget instead of sharing one deadline:
        // exhausting the kill window leaves the removal window untouched.
        assert_eq!(steps[0].budget, DOCKER_KILL_TIMEOUT);
        assert_eq!(steps[1].budget, DOCKER_RM_TIMEOUT);
        assert_eq!(DOCKER_KILL_TIMEOUT, Duration::from_secs(2));
        assert_eq!(DOCKER_RM_TIMEOUT, Duration::from_secs(3));
        for step in &steps {
            assert!(
                step.budget > Duration::ZERO,
                "step {} must carry a non-zero positive budget",
                step.action
            );
        }
        let total_budget: Duration = steps.iter().map(|step| step.budget).sum();
        assert!(
            total_budget <= Duration::from_secs(5),
            "combined reap budgets must stay within a five-second window"
        );
    }

    #[tokio::test]
    async fn forced_removal_keeps_its_full_budget_after_a_starved_kill() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let name = format!("{DOCKER_CONTAINER_NAME_PREFIX}{}", uuid::Uuid::new_v4());
        // Keep the production step order and commands, but give the kill step a
        // tiny window and the removal step a wide one, so the starvation
        // scenario runs quickly without becoming timing-sensitive.
        let mut steps = docker_reap_steps(&name);
        steps[0].budget = Duration::from_millis(40);
        steps[1].budget = Duration::from_secs(1);
        let kill_finished = AtomicBool::new(false);
        let rm_finished = AtomicBool::new(false);
        let mut observed: Vec<(&'static str, Duration)> = Vec::new();
        let started = std::time::Instant::now();
        drive_docker_reap_steps(steps, |step| {
            observed.push((step.action, step.budget));
            let finished = if step.action == "kill" {
                &kill_finished
            } else {
                &rm_finished
            };
            // The kill step outlives its whole budget; the removal step stays
            // well inside its own.
            let work = if step.action == "kill" {
                Duration::from_secs(30)
            } else {
                Duration::from_millis(20)
            };
            async move {
                tokio::time::sleep(work).await;
                finished.store(true, Ordering::SeqCst);
            }
        })
        .await;
        assert_eq!(
            observed,
            vec![
                ("kill", Duration::from_millis(40)),
                ("rm", Duration::from_secs(1)),
            ]
        );
        // The hung kill burned its entire window and was cut off...
        assert!(!kill_finished.load(Ordering::SeqCst));
        // ...yet forced removal still started and finished under its own,
        // untouched budget, so removal was never starved.
        assert!(rm_finished.load(Ordering::SeqCst));
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "reap took {:?}",
            started.elapsed()
        );
    }

    #[cfg(unix)]
    fn remote_process_is_not_running(pid: u32) -> bool {
        let pid = pid.to_string();
        let alive = std::process::Command::new("kill")
            .arg("-0")
            .arg(&pid)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success());
        if !alive {
            return true;
        }
        std::process::Command::new("ps")
            .args(["-o", "stat=", "-p"])
            .arg(&pid)
            .output()
            .is_ok_and(|output| {
                !output.status.success()
                    || String::from_utf8_lossy(&output.stdout)
                        .trim()
                        .starts_with('Z')
            })
    }

    #[cfg(unix)]
    async fn assert_remote_process_terminated(pid: u32) {
        for _ in 0..50 {
            if remote_process_is_not_running(pid) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("remote client child {pid} remained alive after cleanup");
    }

    #[cfg(unix)]
    fn remote_pid(path: &Path) -> Option<u32> {
        std::fs::read_to_string(path).ok()?.trim().parse().ok()
    }

    #[cfg(unix)]
    async fn wait_for_remote_pid(path: &Path) -> u32 {
        for _ in 0..100 {
            if let Some(pid) = remote_pid(path) {
                return pid;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!(
            "remote client did not publish its child PID at {}",
            path.display()
        );
    }

    #[cfg(unix)]
    fn remote_sleep_argv(pid_path: &Path) -> Vec<String> {
        let pid_file = posix_single_quote(&pid_path.display().to_string());
        vec![
            "sh".to_owned(),
            "-c".to_owned(),
            format!("sleep 60 & printf '%s' \"$!\" > {pid_file}; wait"),
        ]
    }

    #[cfg(unix)]
    async fn assert_remote_timeout_cleanup(backend: &str) {
        let directory = tempdir().unwrap();
        let pid_path = directory.path().join("timeout-child.pid");
        let argv = remote_sleep_argv(&pid_path);
        let req = request("");
        let output = tokio::time::timeout(
            Duration::from_secs(6),
            run_remote_argv(&argv, &req, 1, 4096, backend, None),
        )
        .await
        .expect("remote timeout cleanup hung")
        .unwrap();
        assert!(output.timed_out);
        assert_eq!(output.exit_code, -1);
        let pid = remote_pid(&pid_path).expect("remote client child PID was not written");
        assert_remote_process_terminated(pid).await;
    }

    #[cfg(unix)]
    async fn assert_remote_cancellation_cleanup(backend: &str) {
        let directory = tempdir().unwrap();
        let pid_path = directory.path().join("cancel-child.pid");
        let argv = remote_sleep_argv(&pid_path);
        let req = request("");
        let mut execution = Box::pin(run_remote_argv(&argv, &req, 30, 4096, backend, None));
        let pid = tokio::select! {
            result = &mut execution => {
                panic!("{backend} execution ended before cancellation: {result:?}");
            }
            pid = wait_for_remote_pid(&pid_path) => pid,
        };
        drop(execution);
        assert_remote_process_terminated(pid).await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn ssh_timeout_and_cancellation_kill_the_client_process_group() {
        let argv = SshTerminal::new("ops@example.com")
            .build_argv(&request("sleep 60"))
            .unwrap();
        assert_eq!(argv.get(1).map(String::as_str), Some("-T"));
        assert!(!argv.iter().any(|argument| argument == "-tt"));
        assert_remote_timeout_cleanup("ssh").await;
        assert_remote_cancellation_cleanup("ssh").await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn kubernetes_timeout_and_cancellation_kill_the_client_process_group() {
        assert_remote_timeout_cleanup("kubernetes").await;
        assert_remote_cancellation_cleanup("kubernetes").await;
    }

    #[tokio::test]
    async fn kubernetes_spawn_and_exec_failures_redact_secrets() {
        let spawn_secret = "synthetic-spawn-val";
        let mut spawn_scope = SecretScope::in_memory();
        spawn_scope
            .set("KUBERNETES_SPAWN_TOKEN", spawn_secret)
            .unwrap();
        let spawn_argv = vec![format!("definitely-missing-{spawn_secret}")];
        let spawn_error = run_remote_argv(
            &spawn_argv,
            &request(""),
            5,
            4096,
            "kubernetes",
            Some(Arc::new(spawn_scope)),
        )
        .await
        .unwrap_err();
        let spawn_message = spawn_error.to_string();
        assert!(
            !spawn_message.contains(spawn_secret),
            "spawn error leaked its secret: {spawn_message}"
        );

        let exec_val = ["exec-fix-", "val-", "919"].concat();
        let mut exec_scope = SecretScope::in_memory();
        exec_scope.set("KUBERNETES_EXEC_TOKEN", &exec_val).unwrap();
        let exec_argv = vec![
            "sh".to_owned(),
            "-c".to_owned(),
            format!("printf '%s' {} >&2; exit 19", posix_single_quote(&exec_val)),
        ];
        let output = run_remote_argv(
            &exec_argv,
            &request(""),
            5,
            4096,
            "kubernetes",
            Some(Arc::new(exec_scope)),
        )
        .await
        .unwrap();
        assert_eq!(output.exit_code, 19);
        assert!(!output.stderr.contains(&exec_val));
        assert_eq!(output.stderr, "[REDACTED]");
    }

    #[tokio::test]
    async fn docker_reap_is_bounded_and_best_effort_without_a_daemon() {
        let name = format!("{DOCKER_CONTAINER_NAME_PREFIX}{}", uuid::Uuid::new_v4());
        validate_docker_container_name(&name).unwrap();
        let started = std::time::Instant::now();
        // With no matching container (or no daemon at all) the reap must simply
        // log and return rather than fail or hang past its bounded window.
        reap_docker_container(&name).await;
        let bound = DOCKER_KILL_TIMEOUT + DOCKER_RM_TIMEOUT + std::time::Duration::from_secs(5);
        assert!(
            started.elapsed() < bound,
            "reap ran unbounded for {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn container_reap_guard_stays_armed_until_explicit_disarm() {
        let name = format!("{DOCKER_CONTAINER_NAME_PREFIX}{}", uuid::Uuid::new_v4());
        let mut reap = ContainerReapGuard::new(name.clone());
        // Borrowing the name must never disarm the guard.
        assert_eq!(reap.name(), Some(name.as_str()));
        assert_eq!(reap.name(), Some(name.as_str()));
        // Disarming once yields the name and disarms the guard for good.
        assert_eq!(reap.disarm(), Some(name));
        assert_eq!(reap.name(), None);
        assert_eq!(reap.disarm(), None);
    }

    #[test]
    fn wait_child_bounded_kills_and_reaps_a_hung_child() {
        let mut child = std::process::Command::new("sh")
            .args(["-c", "sleep 10"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawning the sleeping reap child");
        let started = std::time::Instant::now();
        // A 100ms deadline must kill and reap the 10s sleeper, never wait it out.
        wait_child_bounded(&mut child, Duration::from_millis(100));
        let elapsed = started.elapsed();
        let status = child.try_wait().expect("reaping the killed child");
        assert!(status.is_some(), "child must be reaped by the bounded wait");
        assert!(
            elapsed < Duration::from_secs(2),
            "bounded wait ran for {elapsed:?}"
        );
    }

    #[test]
    fn ssh_remote_command_rejects_ascii_controls_except_newline_and_tab() {
        let terminal = SshTerminal::new("ops@example.com");
        for command in [
            "echo nul\0byte",
            "echo carriage\rreturn",
            "echo escape\x1b",
            "echo delete\x7f",
        ] {
            assert!(
                matches!(
                    terminal.remote_command(&request(command)),
                    Err(TerminalErr::InvalidRequest(_))
                ),
                "accepted command {command:?}"
            );
        }

        let command = "printf first\nsecond\tend";
        assert_eq!(
            terminal.remote_command(&request(command)).unwrap(),
            format!("sh -c '{command}'")
        );
    }

    #[test]
    fn docker_mount_blocklist_folds_ascii_case_and_covers_new_sensitive_paths() {
        for blocked in [
            "/Private/Etc",
            "/private/ETC/ssh",
            "/users/alice",
            "/USERS/alice",
            "/home",
            "/Users",
            "/var/home",
            "/VAR/HOME",
            "/var/home/.",
            "/var/home/alice",
            "/VAR/HOME/alice",
            "/tmp/work/.azure",
            "/tmp/work/.Gcloud",
            "/tmp/work/.Terraform.D",
            "/tmp/work/.PKI",
            "/tmp/work/.Config",
        ] {
            assert!(
                matches!(
                    check_docker_mount_blocklist_with_home(Path::new(blocked), None),
                    Err(HermesError::Security(_))
                ),
                "blocklist accepted {blocked:?}"
            );
        }

        let home = Path::new("/data/users/alice");
        for blocked in ["/data", "/data/users", "/DATA/USERS", "/data/users/alice"] {
            assert!(
                matches!(
                    check_docker_mount_blocklist_with_home(Path::new(blocked), Some(home)),
                    Err(HermesError::Security(_))
                ),
                "accepted HOME ancestor {blocked:?}"
            );
        }
        assert!(
            check_docker_mount_blocklist_with_home(
                Path::new("/data/users/alice/projects/app"),
                Some(home),
            )
            .is_ok()
        );
    }

    #[cfg(unix)]
    #[test]
    fn docker_mount_revalidation_checks_world_writable_ancestor_modes() {
        use std::os::unix::fs::PermissionsExt;

        let workspace = tempdir().unwrap();
        set_test_dir_mode(workspace.path(), 0o755);
        let project = workspace.path().join("project");
        std::fs::create_dir(&project).unwrap();
        set_test_dir_mode(&project, 0o755);
        let terminal = DockerTerminal::new("alpine:3.20")
            .with_workspace_mount(&project, true)
            .unwrap();

        let mut permissions = std::fs::metadata(&project).unwrap().permissions();
        permissions.set_mode(0o777);
        std::fs::set_permissions(&project, permissions.clone()).unwrap();
        assert!(matches!(terminal.validate(), Err(HermesError::Security(_))));

        permissions.set_mode(0o1777);
        std::fs::set_permissions(&project, permissions).unwrap();
        terminal.validate().unwrap();
        assert!(terminal.build_argv(&request("pwd")).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn docker_mount_ancestor_predicates_reject_untrusted_modes_and_owners() {
        for safe in [0o700, 0o755, 0o1755, 0o1775, 0o1777] {
            assert!(
                docker_mount_ancestor_mode_is_safe(safe),
                "rejected safe ancestor mode {safe:o}"
            );
        }
        for unsafe_mode in [0o770, 0o775, 0o777, 0o757, 0o707] {
            assert!(
                !docker_mount_ancestor_mode_is_safe(unsafe_mode),
                "accepted unsafe ancestor mode {unsafe_mode:o}"
            );
        }

        assert!(docker_mount_ancestor_owner_is_safe(0, 1000));
        assert!(docker_mount_ancestor_owner_is_safe(1000, 1000));
        assert!(!docker_mount_ancestor_owner_is_safe(1001, 1000));
    }

    #[cfg(unix)]
    #[test]
    fn docker_mount_revalidation_rejects_group_writable_and_symlinked_ancestors() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let workspace = tempdir().unwrap();
        let mut workspace_permissions = std::fs::metadata(workspace.path()).unwrap().permissions();
        workspace_permissions.set_mode(0o700);
        std::fs::set_permissions(workspace.path(), workspace_permissions).unwrap();
        let parent = workspace.path().join("parent");
        let project = parent.join("project");
        std::fs::create_dir_all(&project).unwrap();
        set_test_dir_mode(&parent, 0o755);
        let mut project_permissions = std::fs::metadata(&project).unwrap().permissions();
        project_permissions.set_mode(0o755);
        std::fs::set_permissions(&project, project_permissions).unwrap();
        let terminal = DockerTerminal::new("alpine:3.20")
            .with_workspace_mount(&project, true)
            .unwrap();

        let mut permissions = std::fs::metadata(&parent).unwrap().permissions();
        permissions.set_mode(0o775);
        std::fs::set_permissions(&parent, permissions.clone()).unwrap();
        assert!(matches!(terminal.validate(), Err(HermesError::Security(_))));

        permissions.set_mode(0o1775);
        std::fs::set_permissions(&parent, permissions).unwrap();
        terminal.validate().unwrap();

        let real = workspace.path().join("real");
        std::fs::create_dir(&real).unwrap();
        let nested = real.join("nested");
        std::fs::create_dir(&nested).unwrap();
        let alias = workspace.path().join("alias");
        symlink(&real, &alias).unwrap();
        assert!(matches!(
            validate_docker_mount_ancestors(&alias),
            Err(HermesError::Security(_))
        ));
        assert!(matches!(
            validate_docker_mount_ancestors(&alias.join("nested")),
            Err(HermesError::Security(_))
        ));
    }

    #[test]
    fn terminal_with_limits_clamps_zero_timeout_and_output_to_one() {
        let docker = DockerTerminal::with_limits("alpine:3.20", 0, 0);
        assert_eq!(docker.default_timeout_secs, 1);
        assert_eq!(docker.default_max_output_bytes, 1);

        let ssh = SshTerminal::with_limits("ops@example.com", 0, 0);
        assert_eq!(ssh.default_timeout_secs, 1);
        assert_eq!(ssh.default_max_output_bytes, 1);

        let kubernetes = KubernetesTerminal::with_limits("sandbox", "runner-1", 0, 0);
        assert_eq!(kubernetes.default_timeout_secs, 1);
        assert_eq!(kubernetes.default_max_output_bytes, 1);
    }

    #[tokio::test]
    async fn run_remote_argv_clamps_zero_output_limit_to_one_byte() {
        use crate::bounded::TRUNCATION_MARKER;

        let mut req = request("");
        req.max_output_bytes = Some(0);
        let argv = vec!["sh".to_owned(), "-c".to_owned(), "printf ab".to_owned()];
        let output = run_remote_argv(&argv, &req, 5, 64, "ssh", None)
            .await
            .unwrap();
        assert_eq!(output.exit_code, 0);
        assert!(output.truncated);
        assert_eq!(output.stdout.replace(TRUNCATION_MARKER, ""), "b");
    }

    #[test]
    fn docker_reap_command_forwards_only_its_environment_allowlist() {
        use std::ffi::{OsStr, OsString};

        let ambient = BTreeMap::from([
            ("PATH", OsString::from("/usr/bin:/bin")),
            ("HOME", OsString::from("/tmp/reap-home")),
            ("LD_PRELOAD", OsString::from("/tmp/injected.so")),
            ("CUSTOM_REAP_SECRET", OsString::from("must-not-leak")),
        ]);
        let steps = docker_reap_steps("hermes-exec-00000000-0000-4000-8000-000000000000");
        for step in &steps {
            let command = step
                .command_with_environment(|key| ambient.get(key).cloned())
                .unwrap();
            let forwarded = |key: &str| {
                command
                    .get_envs()
                    .find(|(k, _)| *k == OsStr::new(key))
                    .and_then(|(_, v)| v)
            };
            assert_eq!(forwarded("PATH"), Some(OsStr::new("/usr/bin:/bin")));
            assert_eq!(forwarded("HOME"), Some(OsStr::new("/tmp/reap-home")));
            assert!(forwarded("LD_PRELOAD").is_none());
            assert!(forwarded("CUSTOM_REAP_SECRET").is_none());
            assert_eq!(command.get_envs().count(), 2);
        }
    }

    #[test]
    fn ssh_target_rejects_uris_and_paths() {
        for target in ["ssh://attacker@169.254.169.254:2222", "host/path"] {
            let error = validate_ssh_target(target).unwrap_err();
            assert!(
                matches!(
                    error,
                    TerminalErr::InvalidRequest(message)
                        if message == "ssh target must be [user@]host, not a URI"
                ),
                "accepted SSH target {target:?}"
            );
        }
    }

    #[test]
    fn detached_reap_slot_reservations_are_bounded_and_released() {
        let initial = ACTIVE_DETACHED_REAPS.load(Ordering::Acquire);
        assert!(initial < MAX_DETACHED_REAPS);
        let mut reservations = Vec::with_capacity(MAX_DETACHED_REAPS - initial);
        for _ in initial..MAX_DETACHED_REAPS {
            reservations.push(DetachedReapSlot::reserve().unwrap());
        }
        assert_eq!(
            ACTIVE_DETACHED_REAPS.load(Ordering::Acquire),
            MAX_DETACHED_REAPS
        );
        assert!(DetachedReapSlot::reserve().is_none());

        drop(reservations.pop().unwrap());
        assert_eq!(
            ACTIVE_DETACHED_REAPS.load(Ordering::Acquire),
            MAX_DETACHED_REAPS - 1
        );
        reservations.push(DetachedReapSlot::reserve().unwrap());
        drop(reservations);
        assert_eq!(ACTIVE_DETACHED_REAPS.load(Ordering::Acquire), initial);
    }

    #[test]
    fn validation_errors_do_not_echo_untrusted_inputs() {
        let secret = "Secret-pre-redaction-value";
        for error in [
            validate_kubernetes_namespace(secret).unwrap_err(),
            validate_kubernetes_pod(secret).unwrap_err(),
            validate_kubernetes_container(secret).unwrap_err(),
        ] {
            assert!(!error.to_string().contains(secret));
        }

        let workspace = tempdir().unwrap();
        let mount = workspace.path().join(secret);
        let error = validate_docker_mount_source(&mount).unwrap_err();
        assert!(!error.to_string().contains(secret));
    }
}
