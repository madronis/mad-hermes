//! Verification evidence tied to working-tree contents rather than Git commits.
//!
//! A check proves something only about the files which existed when it ran.
//! Staging or committing those same bytes does not weaken that proof. Any later
//! content change, including one made outside Hermes and then committed, does.

#![forbid(unsafe_code)]

use std::io::{Read as _, Seek as _, SeekFrom};
use std::path::Path;
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

const GIT_TIMEOUT: Duration = Duration::from_secs(15);
const GIT_POLL_INTERVAL: Duration = Duration::from_millis(10);
const SAFE_INHERITED_ENVIRONMENT: &[&str] = &["PATH", "HOME", "TMPDIR", "SystemRoot"];

const RUN_LEFTOVERS: &[&str] = &[
    ":(exclude,glob)**/__pycache__/**",
    ":(exclude,glob)**/.pytest_cache/**",
    ":(exclude,glob)**/.mypy_cache/**",
    ":(exclude,glob)**/.ruff_cache/**",
    ":(exclude,glob)**/.coverage",
];

/// The result a completed verification recorded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VerificationOutcome {
    /// The verification command proved success.
    Passed,
    /// The verification command proved failure.
    Failed,
}

/// Verification evidence and the workspace content it describes.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct VerificationEvidence {
    /// Result of the completed verification.
    pub outcome: VerificationOutcome,
    /// Fingerprint returned by [`workspace_content`] after the run, when Git could supply one.
    pub content: Option<String>,
    mutation_epoch: u64,
}

impl VerificationEvidence {
    /// Capture evidence for `outcome` and a previously captured content fingerprint.
    #[must_use]
    pub const fn new(outcome: VerificationOutcome, content: Option<String>) -> Self {
        Self::at_mutation_epoch(outcome, content, 0)
    }

    /// Capture evidence at the agent's current workspace mutation epoch.
    #[must_use]
    pub const fn at_mutation_epoch(
        outcome: VerificationOutcome,
        content: Option<String>,
        mutation_epoch: u64,
    ) -> Self {
        Self {
            outcome,
            content,
            mutation_epoch,
        }
    }

    /// Report this evidence against the workspace's current fingerprint.
    #[must_use]
    pub fn status(&self, current_content: Option<&str>) -> VerificationStatus {
        self.status_at(current_content, self.mutation_epoch)
    }

    /// Report this evidence against the current fingerprint and mutation epoch.
    ///
    /// Losing a previously known fingerprint, changing known contents, or any
    /// later mutating tool execution makes the evidence stale. When no
    /// fingerprint is available, the epoch still prevents later tool mutations
    /// from being treated as covered by the earlier verification.
    #[must_use]
    pub fn status_at(
        &self,
        current_content: Option<&str>,
        current_mutation_epoch: u64,
    ) -> VerificationStatus {
        let changed = current_mutation_epoch != self.mutation_epoch
            || match (self.content.as_deref(), current_content) {
                (Some(recorded), Some(current)) => recorded != current,
                (Some(_), None) => true,
                _ => false,
            };
        if changed {
            VerificationStatus::Stale
        } else {
            match self.outcome {
                VerificationOutcome::Passed => VerificationStatus::Passed,
                VerificationOutcome::Failed => VerificationStatus::Failed,
            }
        }
    }
}

/// Current usability of recorded verification evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VerificationStatus {
    /// A passing verification still describes the current file contents.
    Passed,
    /// A failing verification still describes the current file contents.
    Failed,
    /// File contents changed after the verification, in either direction.
    Stale,
}

/// Hash the files currently under `root`, including untracked non-ignored files.
///
/// The fingerprint is based on Git's staged blob identities after applying the
/// working tree to a fresh temporary index. The real index is never read as an
/// input or modified, and new blobs go to a temporary object directory with the
/// real object database used read-only as an alternate. Consequently `git add`
/// and `git commit` elsewhere leave the fingerprint unchanged, while editing
/// contents changes it. Submodule commit entries are omitted because moving a
/// submodule pointer is not a working-file content edit in the parent.
///
/// `None` means `root` is not a usable Git worktree or Git could not complete
/// the read-only projection. Evidence callers also track mutation epochs so a
/// later mutating tool cannot be treated as covered without a fingerprint.
#[must_use]
pub fn workspace_content(root: &Path) -> Option<String> {
    if git(root, &[], &["rev-parse", "--is-inside-work-tree"])?
        .stdout
        .as_slice()
        != b"true\n"
    {
        return None;
    }
    let objects = git(
        root,
        &[],
        &[
            "rev-parse",
            "--path-format=absolute",
            "--git-path",
            "objects",
        ],
    )?;
    let objects = String::from_utf8(objects.stdout).ok()?;
    let objects = objects.trim();
    if objects.is_empty() {
        return None;
    }
    let has_head = git(root, &[], &["rev-parse", "--verify", "HEAD"]).is_some();
    let scratch = tempfile::Builder::new()
        .prefix("hermes-content-")
        .tempdir()
        .ok()?;
    let index = scratch.path().join("index");
    let object_store = scratch.path().join("objects");
    std::fs::create_dir(&object_store).ok()?;
    let index_value = index.as_os_str().to_os_string();
    let object_value = object_store.as_os_str().to_os_string();
    let environment = [
        ("GIT_INDEX_FILE", index_value),
        ("GIT_OBJECT_DIRECTORY", object_value),
        (
            "GIT_ALTERNATE_OBJECT_DIRECTORIES",
            std::ffi::OsString::from(objects),
        ),
    ];
    let environment_refs = environment
        .iter()
        .map(|(key, value)| (*key, value.as_os_str()))
        .collect::<Vec<_>>();
    if has_head {
        git(root, &environment_refs, &["read-tree", "HEAD"])?;
    } else {
        git(root, &environment_refs, &["read-tree", "--empty"])?;
    }
    let mut add_arguments = vec!["add", "-A", "--", "."];
    add_arguments.extend(RUN_LEFTOVERS.iter().copied());
    git(root, &environment_refs, &add_arguments)?;
    let listed = git(
        root,
        &environment_refs,
        &["ls-files", "-s", "-z", "--", "."],
    )?;
    let content = listed
        .stdout
        .split(|byte| *byte == 0)
        .filter(|entry| !entry.is_empty() && !entry.starts_with(b"160000 "))
        .collect::<Vec<_>>()
        .join(&0);
    Some(format!("{:x}", Sha256::digest(&content)))
}

fn git(
    root: &Path,
    environment: &[(&str, &std::ffi::OsStr)],
    arguments: &[&str],
) -> Option<Output> {
    run_git(Command::new("git"), root, environment, arguments)
}

fn run_git(
    command: Command,
    root: &Path,
    environment: &[(&str, &std::ffi::OsStr)],
    arguments: &[&str],
) -> Option<Output> {
    run_git_with_timeout(command, root, environment, arguments, GIT_TIMEOUT)
}

fn run_git_with_timeout(
    mut command: Command,
    root: &Path,
    environment: &[(&str, &std::ffi::OsStr)],
    arguments: &[&str],
    timeout: Duration,
) -> Option<Output> {
    let inherited = SAFE_INHERITED_ENVIRONMENT
        .iter()
        .filter_map(|key| std::env::var_os(key).map(|value| (*key, value)))
        .collect::<Vec<_>>();
    command
        .arg("-C")
        .arg(root)
        .arg("-c")
        .arg("core.fsmonitor=false")
        .arg("-c")
        .arg("maintenance.auto=0")
        .arg("-c")
        .arg("gc.auto=0")
        .args(arguments)
        .env_clear();
    for (key, value) in inherited {
        command.env(key, value);
    }
    command
        .env("LC_ALL", "C")
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_OPTIONAL_LOCKS", "0")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", "/dev/null");
    for (key, value) in environment {
        command.env(key, value);
    }

    // Files instead of pipes keep a child or its descendants from blocking
    // output collection after the bounded process wait has finished.
    let mut stdout = tempfile::tempfile().ok()?;
    let mut stderr = tempfile::tempfile().ok()?;
    command
        .stdin(Stdio::null())
        .stdout(Stdio::from(stdout.try_clone().ok()?))
        .stderr(Stdio::from(stderr.try_clone().ok()?));
    let mut child = command.spawn().ok()?;
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                let now = Instant::now();
                if now >= deadline {
                    let _ = child.kill();
                    child.wait().ok()?;
                    return None;
                }
                std::thread::sleep(GIT_POLL_INTERVAL.min(deadline.saturating_duration_since(now)));
            }
            Err(_) => {
                let _ = child.kill();
                child.wait().ok()?;
                return None;
            }
        }
    };
    stdout.seek(SeekFrom::Start(0)).ok()?;
    stderr.seek(SeekFrom::Start(0)).ok()?;
    let mut stdout_bytes = Vec::new();
    let mut stderr_bytes = Vec::new();
    stdout.read_to_end(&mut stdout_bytes).ok()?;
    stderr.read_to_end(&mut stderr_bytes).ok()?;
    let output = Output {
        status,
        stdout: stdout_bytes,
        stderr: stderr_bytes,
    };
    output.status.success().then_some(output)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    use super::{
        VerificationEvidence, VerificationOutcome, VerificationStatus, run_git,
        run_git_with_timeout, workspace_content,
    };

    fn git(root: &Path, arguments: &[&str]) {
        let status = Command::new("git")
            .arg("-c")
            .arg("user.name=fixture")
            .arg("-c")
            .arg("user.email=fixture@example.invalid")
            .arg("-C")
            .arg(root)
            .args(arguments)
            .status()
            .unwrap();
        assert!(status.success(), "{arguments:?}");
    }

    fn file_tree(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
        fn visit(root: &Path, directory: &Path, files: &mut BTreeMap<PathBuf, Vec<u8>>) {
            let mut entries = fs::read_dir(directory)
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .collect::<Vec<_>>();
            entries.sort();
            for path in entries {
                if path.is_dir() {
                    visit(root, &path, files);
                } else {
                    files.insert(
                        path.strip_prefix(root).unwrap().to_owned(),
                        fs::read(path).unwrap(),
                    );
                }
            }
        }

        let mut files = BTreeMap::new();
        visit(root, root, &mut files);
        files
    }

    #[cfg(unix)]
    fn fake_git(root: &Path, body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt as _;

        let script = root.join("fake-git.sh");
        fs::write(&script, format!("#!/bin/sh\n{body}\n")).unwrap();
        let mut permissions = fs::metadata(&script).unwrap().permissions();
        permissions.set_mode(0o700);
        fs::set_permissions(&script, permissions).unwrap();
        script
    }

    #[test]
    fn changed_contents_missing_fingerprints_and_mutation_epochs_invalidate_evidence() {
        let passing =
            VerificationEvidence::new(VerificationOutcome::Passed, Some("before".to_owned()));
        let failing =
            VerificationEvidence::new(VerificationOutcome::Failed, Some("before".to_owned()));
        assert_eq!(passing.status(Some("after")), VerificationStatus::Stale);
        assert_eq!(failing.status(Some("after")), VerificationStatus::Stale);
        assert_eq!(passing.status(Some("before")), VerificationStatus::Passed);
        assert_eq!(failing.status(None), VerificationStatus::Stale);
        assert_eq!(
            VerificationEvidence::new(VerificationOutcome::Passed, None).status(Some("after")),
            VerificationStatus::Passed
        );
        let without_git =
            VerificationEvidence::at_mutation_epoch(VerificationOutcome::Passed, None, 7);
        assert_eq!(without_git.status_at(None, 7), VerificationStatus::Passed);
        assert_eq!(without_git.status_at(None, 8), VerificationStatus::Stale);
        assert_eq!(passing.status_at(None, 0), VerificationStatus::Stale);
    }

    #[test]
    fn staging_and_committing_keep_a_pass_but_later_file_changes_end_it() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        git(root, &["init", "-q"]);
        fs::write(root.join("app.js"), "initial\n").unwrap();
        git(root, &["add", "-A"]);
        git(root, &["commit", "-qm", "start"]);

        let source = root.join("app.js");
        fs::write(&source, "checked\n").unwrap();
        let recorded = workspace_content(root).unwrap();
        let evidence = VerificationEvidence::new(VerificationOutcome::Passed, Some(recorded));
        let status = || evidence.status(workspace_content(root).as_deref());
        let index = fs::read(root.join(".git/index")).unwrap();
        assert_eq!(status(), VerificationStatus::Passed);
        assert_eq!(fs::read(root.join(".git/index")).unwrap(), index);

        git(root, &["add", "-A"]);
        assert_eq!(status(), VerificationStatus::Passed);
        git(root, &["commit", "-qm", "checked work"]);
        assert_eq!(status(), VerificationStatus::Passed);

        fs::write(&source, "unchecked\n").unwrap();
        assert_eq!(status(), VerificationStatus::Stale);
        git(root, &["commit", "-qam", "unchecked work"]);
        assert_eq!(status(), VerificationStatus::Stale);
    }

    #[test]
    fn new_files_count_and_test_cache_leftovers_do_not() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        git(root, &["init", "-q"]);
        fs::write(root.join("tracked.txt"), "one\n").unwrap();
        git(root, &["add", "-A"]);
        git(root, &["commit", "-qm", "start"]);
        let before = workspace_content(root).unwrap();

        fs::create_dir(root.join(".pytest_cache")).unwrap();
        fs::write(root.join(".pytest_cache/state"), "generated").unwrap();
        fs::write(root.join(".coverage"), "generated").unwrap();
        assert_eq!(workspace_content(root).unwrap(), before);

        fs::write(root.join("new.txt"), "new\n").unwrap();
        assert_ne!(workspace_content(root).unwrap(), before);
    }

    #[test]
    fn deletion_invalidates_a_pass_without_touching_the_real_index_or_objects() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        git(root, &["init", "-q"]);
        fs::write(root.join("keep.txt"), "keep\n").unwrap();
        fs::write(root.join("remove.txt"), "remove\n").unwrap();
        git(root, &["add", "-A"]);
        git(root, &["commit", "-qm", "start"]);
        let index_before = fs::read(root.join(".git/index")).unwrap();
        let objects_before = file_tree(&root.join(".git/objects"));
        let evidence =
            VerificationEvidence::new(VerificationOutcome::Passed, workspace_content(root));
        assert_eq!(
            evidence.status(workspace_content(root).as_deref()),
            VerificationStatus::Passed
        );
        assert_eq!(fs::read(root.join(".git/index")).unwrap(), index_before);
        assert_eq!(file_tree(&root.join(".git/objects")), objects_before);

        fs::remove_file(root.join("remove.txt")).unwrap();
        assert_eq!(
            evidence.status(workspace_content(root).as_deref()),
            VerificationStatus::Stale
        );
        assert_eq!(fs::read(root.join(".git/index")).unwrap(), index_before);
        assert_eq!(file_tree(&root.join(".git/objects")), objects_before);
    }

    #[cfg(unix)]
    #[test]
    fn git_clears_ambient_controls_and_adds_only_explicit_temporary_state() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        let script = fake_git(
            root,
            "printf '%s' \"$*\" > \"$2/observed-arguments\"\nexec /usr/bin/env > \"$2/observed-environment\"",
        );
        let mut command = Command::new(script);
        for key in [
            "GIT_DIR",
            "GIT_WORK_TREE",
            "GIT_COMMON_DIR",
            "GIT_NAMESPACE",
            "GIT_CONFIG_COUNT",
            "GIT_CONFIG_PARAMETERS",
            "GIT_CEILING_DIRECTORIES",
            "GIT_CONFIG",
            "GIT_SSH_COMMAND",
        ] {
            command.env(key, "poisoned");
        }
        command.env("AMBIENT_SECRET", "must-not-leak");
        let environment = [
            ("GIT_INDEX_FILE", std::ffi::OsStr::new("temporary-index")),
            (
                "GIT_OBJECT_DIRECTORY",
                std::ffi::OsStr::new("temporary-objects"),
            ),
        ];
        assert!(run_git(command, root, &environment, &["rev-parse"]).is_some());
        let observed_arguments = fs::read_to_string(root.join("observed-arguments")).unwrap();
        assert!(observed_arguments.contains("-c core.fsmonitor=false"));
        let observed = fs::read_to_string(root.join("observed-environment")).unwrap();
        for prohibited in [
            "GIT_DIR=",
            "GIT_WORK_TREE=",
            "GIT_COMMON_DIR=",
            "GIT_NAMESPACE=",
            "GIT_CONFIG_COUNT=",
            "GIT_CONFIG_PARAMETERS=",
            "GIT_CEILING_DIRECTORIES=",
            "GIT_CONFIG=",
            "GIT_SSH_COMMAND=",
            "AMBIENT_SECRET=",
        ] {
            assert!(
                !observed
                    .lines()
                    .any(|line| line == prohibited || line.starts_with(prohibited)),
                "ambient variable leaked: {prohibited}"
            );
        }
        for required in [
            "LC_ALL=C",
            "GIT_TERMINAL_PROMPT=0",
            "GIT_OPTIONAL_LOCKS=0",
            "GIT_CONFIG_NOSYSTEM=1",
            "GIT_CONFIG_GLOBAL=/dev/null",
            "GIT_INDEX_FILE=temporary-index",
            "GIT_OBJECT_DIRECTORY=temporary-objects",
        ] {
            assert!(
                observed.lines().any(|line| line == required),
                "missing {required}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn git_timeout_kills_and_reaps_the_child() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        // The fake Git writes its PID to an absolute path before `exec`-ing the
        // sleeper, so the marker never depends on how the harness orders the
        // child's arguments. The path is escaped for the shell literal.
        let pid_file = root.join("fake-git.pid");
        let pid_path = pid_file.to_string_lossy().replace('\'', r"'\''");
        let script = fake_git(
            root,
            &format!("printf '%s' \"$$\" > '{pid_path}'\nexec /bin/sleep 30"),
        );
        let started = std::time::Instant::now();
        assert!(
            run_git_with_timeout(
                Command::new(script),
                root,
                &[],
                &["rev-parse"],
                std::time::Duration::from_secs(3),
            )
            .is_none()
        );
        assert!(started.elapsed() < std::time::Duration::from_secs(10));
        let pid = fs::read_to_string(&pid_file).unwrap();
        let status = Command::new("ps")
            .arg("-p")
            .arg(pid.trim())
            .status()
            .unwrap();
        assert!(!status.success(), "timed-out child {pid} is still running");
    }

    #[test]
    fn a_directory_outside_git_has_no_content_fingerprint() {
        let directory = tempfile::tempdir().unwrap();
        assert_eq!(workspace_content(directory.path()), None);
    }
}
