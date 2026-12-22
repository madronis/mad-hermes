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
use std::path::{Path, PathBuf};

use hermes_core::{HermesError, HermesResult};

/// Docker label selecting Hermes workspace containers.
const WORKSPACE_LABEL: &str = "hermes-workspace";

/// Docker label every Hermes-managed container carries.
const AGENT_LABEL: &str = "hermes-agent";

/// Prefix for throwaway ownership-strip containers.
const HANDBACK_CONTAINER_PREFIX: &str = "hermes-handback-";

/// Script that re-chowns each regular file to its own UID, clearing file
/// capabilities without changing ownership.
const SAME_OWNER_CHOWN: &str = "uids=$(\"$@\" -type f -exec stat -c %u -- {} +) || exit; \
for u in $(printf \"%s\\n\" \"$uids\" | sort -u); do \"$@\" -type f -user \"$u\" -exec chown -h \"$u\" {} + || exit; done";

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
}

impl DockerCommandOutput {
    /// Create a captured command result.
    #[must_use]
    pub fn new(success: bool, stdout: impl Into<String>) -> Self {
        Self {
            success,
            stdout: stdout.into(),
        }
    }

    /// Whether Docker exited successfully.
    #[must_use]
    pub fn succeeded(&self) -> bool {
        self.success
    }

    /// Captured standard output.
    #[must_use]
    pub fn stdout(&self) -> &str {
        &self.stdout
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
#[derive(Debug, Clone, Copy, Default)]
pub struct ProcessDockerCli;

impl DockerCliRunner for ProcessDockerCli {
    fn run(&mut self, argv: &[String]) -> HermesResult<DockerCommandOutput> {
        let Some((program, arguments)) = argv.split_first() else {
            return Err(HermesError::Validation(
                "Docker command argv must not be empty".to_owned(),
            ));
        };
        let output = std::process::Command::new(program)
            .args(arguments)
            .output()
            .map_err(HermesError::Io)?;
        Ok(DockerCommandOutput::new(
            output.status.success(),
            String::from_utf8_lossy(&output.stdout).into_owned(),
        ))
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

    /// `find` argv run inside the throwaway container.
    ///
    /// The prune list is always empty here (upstream PR #174336): live-only
    /// mounts are not mounted in the throwaway, so pruning them would skip the
    /// sandbox files underneath those paths.
    #[must_use]
    pub fn walk_argv(&self) -> Vec<String> {
        let mut walk = sandbox_find_argv(&self.mounts, &[], &[]);
        if let Some(program) = walk.first_mut() {
            "find".clone_into(program);
        }
        walk
    }

    /// Complete argv for the throwaway container, including the walk command.
    #[must_use]
    pub fn throwaway_argv(&self, docker_exe: &str) -> Vec<String> {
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
            "--cap-drop".to_owned(),
            "ALL".to_owned(),
            "--cap-add".to_owned(),
            "CHOWN".to_owned(),
            "--cap-add".to_owned(),
            "DAC_OVERRIDE".to_owned(),
            "--cap-add".to_owned(),
            "FOWNER".to_owned(),
            "--security-opt".to_owned(),
            "no-new-privileges".to_owned(),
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
        ];
        for mount in &self.mounts {
            argv.push("--mount".to_owned());
            argv.push(format!(
                "type=bind,src={},dst={}",
                mount.source.display(),
                mount.target
            ));
        }
        argv.push("--entrypoint".to_owned());
        argv.push(String::new());
        argv.push(self.image.clone());
        if self.may_set_file_caps {
            argv.push("/bin/sh".to_owned());
            argv.push("-c".to_owned());
            argv.push(SAME_OWNER_CHOWN.to_owned());
            argv.push("sh".to_owned());
            argv.extend(self.walk_argv());
        } else {
            argv.extend(self.walk_argv());
            argv.extend([
                "-type".to_owned(),
                "f".to_owned(),
                "-perm".to_owned(),
                "/6000".to_owned(),
                "-exec".to_owned(),
                "chmod".to_owned(),
                "ug-s".to_owned(),
                "{}".to_owned(),
                "+".to_owned(),
            ]);
        }
        argv
    }
}

/// Strip sandbox privileges for one stopped container.
///
/// Returns `true` when the throwaway container exited successfully and `false`
/// when Docker reported a nonzero exit. A spawn/transport failure is returned
/// as an error. An empty mount list performs no work and returns `false`.
pub fn strip_sandbox_privileges(
    runner: &mut dyn DockerCliRunner,
    docker_exe: &str,
    request: &StripSandboxPrivileges,
) -> HermesResult<bool> {
    if request.mounts.is_empty() {
        return Ok(false);
    }
    let output = runner.run(&request.throwaway_argv(docker_exe))?;
    Ok(output.succeeded())
}

/// Build a `find` argv that walks sandbox mounts without following symlinks.
///
/// `prune_mounts` prunes only mount points nested beneath one of the walked
/// targets. The privilege-strip path deliberately passes an empty list; this
/// helper remains public so the distinction is covered directly by tests.
#[must_use]
pub fn sandbox_find_argv(
    mounts: &[SandboxMount],
    prune_mounts: &[String],
    tail: &[String],
) -> Vec<String> {
    let targets: Vec<String> = mounts
        .iter()
        .map(|mount| {
            let trimmed = mount.target.trim_end_matches('/');
            if trimmed.is_empty() {
                "/".to_owned()
            } else {
                trimmed.to_owned()
            }
        })
        .collect();
    let mut prune_points = BTreeSet::new();
    for point in prune_mounts {
        let normalized = point.trim_end_matches('/');
        if targets
            .iter()
            .any(|target| target == "/" || normalized.starts_with(&format!("{target}/")))
        {
            prune_points.insert(normalized.to_owned());
        }
    }

    let mut argv = vec!["/usr/bin/find".to_owned(), "-P".to_owned()];
    argv.extend(targets);
    argv.push("-xdev".to_owned());
    if !prune_points.is_empty() {
        argv.push("(".to_owned());
        for (index, point) in prune_points.iter().enumerate() {
            if index > 0 {
                argv.push("-o".to_owned());
            }
            argv.push("-path".to_owned());
            argv.push(escape_find_glob(point));
        }
        argv.push(")".to_owned());
        argv.push("-prune".to_owned());
        argv.push("-o".to_owned());
    }
    argv.extend(tail.iter().cloned());
    argv
}

/// Remove every Hermes container bound to a recreated workspace.
///
/// For each container ID listed by Docker the sequence is:
///
/// 1. `docker stop -t 0 <cid>`; a failed stop leaves that container untouched
///    so a concurrently restarted container is not removed mid-write;
/// 2. `strip` (normally [`strip_sandbox_privileges`]) while the stopped
///    container's binds are still inspectable;
/// 3. `docker rm -v <cid>` with no `-f`.
///
/// A privilege-strip failure is logged and does not block removal, matching the
/// best-effort upstream handback. Returns the number of containers removed.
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
            tracing::debug!(%error, container = container_id, "sandbox privilege strip failed");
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
        responses: VecDeque<DockerCommandOutput>,
    }

    impl FakeDocker {
        fn new(responses: impl IntoIterator<Item = DockerCommandOutput>) -> Self {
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
            })
        }
    }

    fn successful(stdout: &str) -> DockerCommandOutput {
        DockerCommandOutput::new(true, stdout)
    }

    fn failed() -> DockerCommandOutput {
        DockerCommandOutput::new(false, "")
    }

    #[test]
    fn throwaway_walk_does_not_prune_live_only_mounts() {
        let mounts = vec![
            SandboxMount::new("/sandbox/home", "/root"),
            SandboxMount::new("/sandbox/workspace", "/workspace"),
        ];
        let live_only = vec![
            "/root/.hermes/skills".to_owned(),
            "/workspace/shared".to_owned(),
        ];
        let request = StripSandboxPrivileges::new(
            "0123456789abcdef",
            "sha256:example",
            mounts.clone(),
            live_only.clone(),
            false,
        );

        let walk = request.walk_argv();
        assert_eq!(walk.first().map(String::as_str), Some("find"));
        assert_eq!(
            walk.iter().filter(|argument| *argument == "-path").count(),
            0
        );
        for live in &live_only {
            assert_eq!(
                walk.iter().filter(|argument| *argument == live).count(),
                0,
                "live-only mount must not prune the throwaway walk: {live}"
            );
        }

        // The generic helper still prunes when asked; the regression is that
        // the strip path explicitly asks for an empty prune list.
        let pruned = sandbox_find_argv(&mounts, &live_only, &[]);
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
        let mounts = vec![SandboxMount::new("/sandbox/home", "/root")];
        let request = StripSandboxPrivileges::new(
            "0123456789abcdef",
            "sha256:example",
            mounts,
            vec!["/root/.hermes/skills".to_owned()],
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
        assert_eq!(
            argv.iter()
                .filter(|argument| *argument == "/root/.hermes/skills")
                .count(),
            0
        );
        assert!(
            argv.iter().filter(|argument| *argument == "/root").count() > 0,
            "the throwaway walk must still target the sandbox mount"
        );
        assert_eq!(
            argv.iter()
                .filter(|argument| *argument == "type=bind,src=/sandbox/home,dst=/root")
                .count(),
            1
        );
    }

    #[test]
    fn workspace_removal_stops_strips_then_removes_without_force() {
        let mut runner = FakeDocker::new([
            successful("0123456789ab\n"),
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
                    vec![SandboxMount::new("/sandbox/home", "/root")],
                    vec!["/root/.hermes/skills".to_owned()],
                    false,
                );
                strip_sandbox_privileges(runner, "docker", &request)?;
                Ok(())
            },
        )
        .unwrap_or_else(|error| panic!("workspace removal failed: {error}"));

        assert_eq!(removed, 1);
        assert_eq!(stripped, vec!["0123456789ab"]);
        assert_eq!(runner.calls.len(), 4);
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
            vec!["docker", "stop", "-t", "0", "0123456789ab"]
        );
        assert_eq!(runner.calls[2].get(1).map(String::as_str), Some("run"));
        assert_eq!(
            runner.calls[2]
                .iter()
                .filter(|argument| *argument == "-path")
                .count(),
            0
        );
        assert_eq!(
            runner.calls[2]
                .iter()
                .filter(|argument| *argument == "type=bind,src=/sandbox/home,dst=/root")
                .count(),
            1
        );
        assert_eq!(runner.calls[3], vec!["docker", "rm", "-v", "0123456789ab"]);
        assert_eq!(
            runner.calls[3]
                .iter()
                .filter(|argument| *argument == "-f")
                .count(),
            0
        );
    }

    #[test]
    fn workspace_removal_keeps_container_when_stop_fails() {
        let mut runner = FakeDocker::new([successful("0123456789ab\n"), failed()]);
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
        assert_eq!(runner.calls.len(), 2);
        assert_eq!(
            runner.calls[1],
            vec!["docker", "stop", "-t", "0", "0123456789ab"]
        );
    }

    #[test]
    fn workspace_removal_still_removes_when_strip_reports_an_error() {
        let mut runner =
            FakeDocker::new([successful("0123456789ab\n"), successful(""), successful("")]);
        let removed = remove_workspace_containers(
            &mut runner,
            "docker",
            "workspace-digest",
            &mut |_runner, _container_id| Err(HermesError::Security("strip failed".to_owned())),
        )
        .unwrap_or_else(|error| panic!("workspace removal failed: {error}"));

        assert_eq!(removed, 1);
        assert_eq!(runner.calls.len(), 3);
        assert_eq!(runner.calls[2], vec!["docker", "rm", "-v", "0123456789ab"]);
    }
}
