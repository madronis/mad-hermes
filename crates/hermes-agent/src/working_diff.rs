//! Worktree-wide working diff for agent diff and status surfaces.
//!
//! Tracked changes are evaluated from the caller's directory so user pathspecs
//! retain normal git semantics. Untracked discovery runs from the canonical
//! worktree root instead. Paths travel through NUL-delimited git output, are
//! confined before use, and never pass through line trimming.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use hermes_core::SecretScope;
use hermes_security::Redactor;

/// Maximum bytes returned for one collected working diff.
const MAX_WORKING_DIFF_BYTES: usize = 16 * 1024 * 1024;

const WORKING_DIFF_TRUNCATION_MARKER: &str = "\n[working diff truncated]";

/// Maximum bytes accepted from one git invocation's standard output.
const MAX_GIT_OUTPUT_BYTES: usize = MAX_WORKING_DIFF_BYTES;

/// Maximum bytes retained from git standard error while draining it.
const MAX_GIT_STDERR_BYTES: usize = 64 * 1024;

/// Sanity cap on untracked files rendered before the note.
const MAX_UNTRACKED_FILES: usize = 50;

/// Wall-clock deadline for each git invocation.
const GIT_TIMEOUT: Duration = Duration::from_secs(10);

/// Aggregate wall-clock deadline for one working-diff collection.
const WORKING_DIFF_TIMEOUT: Duration = Duration::from_secs(15);

/// Deadline for collecting a reader thread's result after the process exits.
const GIT_READER_TIMEOUT: Duration = Duration::from_millis(500);

/// Delay between nonblocking child status checks.
const GIT_POLL_INTERVAL: Duration = Duration::from_millis(10);

#[cfg(windows)]
const NULL_DEVICE: &str = "NUL";

#[cfg(not(windows))]
const NULL_DEVICE: &str = "/dev/null";

/// One collected working diff.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkingDiff {
    /// Whether every git command needed for the requested mode succeeded.
    pub success: bool,
    /// Unified diff text, empty when there are no changes.
    pub diff: String,
    /// Failure text when `success` is false.
    pub error: Option<String>,
    /// Untracked files included in the diff, as worktree-root-relative paths.
    pub untracked: Vec<String>,
    /// Whether the worktree has no tracked or untracked changes.
    pub empty: bool,
}

impl WorkingDiff {
    /// Build a successful, scoped and generically redacted, bounded diff.
    fn ok(diff: &str, untracked: Vec<String>, secrets: Option<&SecretScope>) -> Self {
        let diff = clip(Redactor::redact_text(diff, secrets));
        let untracked = untracked
            .into_iter()
            .map(|path| Redactor::redact_text(&path, secrets))
            .collect::<Vec<_>>();
        let empty = diff.is_empty() && untracked.is_empty();
        Self {
            success: true,
            diff,
            error: None,
            untracked,
            empty,
        }
    }

    /// Build a failed diff with a bounded, redacted explanatory message.
    fn failed(error: impl Into<String>, secrets: Option<&SecretScope>) -> Self {
        let error = error.into();
        Self {
            success: false,
            diff: String::new(),
            error: Some(Redactor::redact_text(&error, secrets)),
            untracked: Vec::new(),
            empty: false,
        }
    }
}

/// Diff pathspec exclusions for credential stores and private keys.
const SENSITIVE_PATHSPEC_EXCLUSIONS: &[&str] = &[
    ":(exclude,glob,icase)**/.env",
    ":(exclude,glob,icase)**/.env.*",
    ":(exclude,glob,icase)**/.envrc",
    ":(exclude,glob,icase)**/.netrc",
    ":(exclude,glob,icase)**/.npmrc",
    ":(exclude,glob,icase)**/.pypirc",
    ":(exclude,glob,icase)**/.git-credentials",
    ":(exclude,glob,icase)**/credentials*",
    ":(exclude,glob,icase)**/id_rsa",
    ":(exclude,glob,icase)**/id_dsa",
    ":(exclude,glob,icase)**/id_ecdsa",
    ":(exclude,glob,icase)**/id_ed25519",
    ":(exclude,glob,icase)**/id_x25519",
    ":(exclude,glob,icase)**/known_hosts",
    ":(exclude,glob,icase)**/*.pem",
    ":(exclude,glob,icase)**/*.key",
    ":(exclude,glob,icase)**/*.p12",
    ":(exclude,glob,icase)**/*.pfx",
    ":(exclude,glob,icase)**/*.ppk",
    ":(exclude,glob,icase)**/*.kdbx",
];

/// Collect the working diff for `mode` (`working`, `staged`, or `all`).
///
/// `paths` are literal git pathspecs interpreted from `cwd`, matching `git
/// diff`. Untracked discovery runs with `git -C <worktree-root>` and no
/// synthetic `:/` pathspec, so an empty path list covers the complete worktree
/// even from a subdirectory. Absolute paths and every parent traversal are
/// refused. Sensitive-looking tracked and untracked files are omitted, and all
/// rendered output receives credential redaction.
#[must_use]
pub fn collect_working_diff(cwd: &Path, mode: &str, paths: &[String]) -> WorkingDiff {
    collect_working_diff_with_secrets(cwd, mode, paths, None)
}

/// Collect a working diff with configured secrets redacted before clipping.
#[must_use]
pub fn collect_working_diff_with_secrets(
    cwd: &Path,
    mode: &str,
    paths: &[String],
    secrets: Option<&SecretScope>,
) -> WorkingDiff {
    let base_args: &[&str] = match mode {
        "working" => &["diff", "--no-ext-diff", "--no-textconv", "--no-color", "--"],
        "staged" => &[
            "diff",
            "--cached",
            "--no-ext-diff",
            "--no-textconv",
            "--no-color",
            "--",
        ],
        "all" => &[
            "diff",
            "HEAD",
            "--no-ext-diff",
            "--no-textconv",
            "--no-color",
            "--",
        ],
        _ => {
            return WorkingDiff::failed(
                format!("unknown diff mode '{mode}'; expected working, staged, or all"),
                secrets,
            );
        }
    };
    if let Err(error) = validate_user_pathspecs(paths) {
        return WorkingDiff::failed(error, secrets);
    }
    let deadline = Instant::now() + WORKING_DIFF_TIMEOUT;
    let worktree_root = match worktree_root(cwd, deadline) {
        Ok(root) => root,
        Err(error) => return WorkingDiff::failed(error, secrets),
    };
    let mut diff_args = base_args
        .iter()
        .map(|arg| (*arg).to_owned())
        .collect::<Vec<_>>();
    diff_args.extend(paths.iter().map(|path| format!(":(literal){path}")));
    diff_args.extend(
        SENSITIVE_PATHSPEC_EXCLUSIONS
            .iter()
            .map(|pathspec| (*pathspec).to_owned()),
    );
    let tracked = match run_git(cwd, &diff_args, deadline) {
        Ok(output) => output,
        Err(error) => return WorkingDiff::failed(error, secrets),
    };
    if !tracked.difference_or_success() {
        return WorkingDiff::failed("git diff failed", secrets);
    }
    let mut combined = String::from_utf8_lossy(&tracked.stdout).into_owned();
    if mode == "staged" {
        return WorkingDiff::ok(&combined, Vec::new(), secrets);
    }
    let untracked = match untracked_files(&worktree_root, cwd, paths, deadline) {
        Ok(files) => files,
        Err(error) => return WorkingDiff::failed(error, secrets),
    };
    let untracked_diff = match untracked_diff(&worktree_root, &untracked, deadline) {
        Ok(diff) => diff,
        Err(error) => return WorkingDiff::failed(error, secrets),
    };
    if !untracked_diff.is_empty() {
        if !combined.is_empty() && !combined.ends_with('\n') {
            combined.push('\n');
        }
        combined.push_str(&untracked_diff);
    }
    WorkingDiff::ok(&combined, untracked, secrets)
}

/// One git output gated by its exit status.
struct GitOutput {
    status: ExitStatus,
    stdout: Vec<u8>,
}

impl GitOutput {
    /// Whether the command succeeded or reported differences (`git diff` uses 1).
    fn difference_or_success(&self) -> bool {
        self.status.success() || self.status.code() == Some(1)
    }
}

/// Result from one continuously drained, bounded output reader.
type BoundedReaderResult = std::io::Result<(Vec<u8>, bool)>;

/// Run one git command with a cleared environment and bounded, timed output.
fn run_git(cwd: &Path, args: &[String], deadline: Instant) -> Result<GitOutput, String> {
    let timeout = GIT_TIMEOUT.min(deadline.saturating_duration_since(Instant::now()));
    if timeout.is_zero() {
        return Err(format!(
            "working diff exceeded its {}-second deadline",
            WORKING_DIFF_TIMEOUT.as_secs()
        ));
    }
    let mut command = Command::new("git");
    command.args([
        "--no-replace-objects",
        "-c",
        "core.fsmonitor=false",
        "-c",
        if cfg!(windows) {
            "core.hooksPath=NUL"
        } else {
            "core.hooksPath=/dev/null"
        },
        "-c",
        "protocol.allow=never",
        "-c",
        "protocol.ext.allow=never",
        "-c",
        "protocol.file.allow=never",
        "-c",
        "core.askPass=false",
        "-c",
        "core.pager=cat",
        "-c",
        "core.editor=false",
        "-c",
        "core.sshCommand=false",
        "-c",
        "credential.helper=",
        "-c",
        "diff.external=",
        "-c",
        "submodule.recurse=false",
        "-c",
        "maintenance.auto=false",
        "-c",
        "gc.auto=0",
    ]);
    command
        .args(args)
        .current_dir(cwd)
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("LC_ALL", "C")
        .env("GIT_LITERAL_PATHSPECS", "0")
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", NULL_DEVICE)
        .env("GIT_ATTR_NOSYSTEM", "1")
        .env("GIT_OPTIONAL_LOCKS", "0")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    if let Some(system_root) = std::env::var_os("SystemRoot") {
        command.env("SystemRoot", system_root);
    }

    let mut child = command
        .spawn()
        .map_err(|error| format!("git could not start: {error}"))?;
    let pipes = child.stdout.take().zip(child.stderr.take());
    let Some((stdout, stderr)) = pipes else {
        terminate_child(&mut child);
        return Err("git output pipes were unavailable".to_owned());
    };
    let stdout_reader = match spawn_bounded_reader(stdout, MAX_GIT_OUTPUT_BYTES) {
        Ok(reader) => reader,
        Err(error) => {
            terminate_child(&mut child);
            return Err(error);
        }
    };
    let stderr_reader = match spawn_bounded_reader(stderr, MAX_GIT_STDERR_BYTES) {
        Ok(reader) => reader,
        Err(error) => {
            terminate_child(&mut child);
            return Err(error);
        }
    };

    let started = Instant::now();
    let (status, timed_out) = loop {
        match child.try_wait() {
            Ok(Some(status)) => break (Some(status), false),
            Ok(None) => {}
            Err(error) => {
                terminate_child(&mut child);
                return Err(format!("git could not be waited for: {error}"));
            }
        }
        if started.elapsed() >= timeout {
            terminate_child(&mut child);
            break (None, true);
        }
        thread::sleep(GIT_POLL_INTERVAL.min(timeout.saturating_sub(started.elapsed())));
    };
    let stdout = receive_bounded_reader(&stdout_reader, "stdout")?;
    let _stderr = receive_bounded_reader(&stderr_reader, "stderr")?;
    if timed_out {
        if Instant::now() >= deadline {
            return Err(format!(
                "working diff exceeded its {}-second deadline",
                WORKING_DIFF_TIMEOUT.as_secs()
            ));
        }
        return Err(format!(
            "git command timed out after {} seconds",
            GIT_TIMEOUT.as_secs()
        ));
    }
    if stdout.1 {
        return Err(format!(
            "git stdout exceeded its {MAX_GIT_OUTPUT_BYTES}-byte limit"
        ));
    }
    let Some(status) = status else {
        return Err("git command ended without an exit status".to_owned());
    };
    Ok(GitOutput {
        status,
        stdout: stdout.0,
    })
}

/// Start a thread that drains a pipe fully while retaining at most `maximum + 1` bytes.
fn spawn_bounded_reader<R>(
    mut reader: R,
    maximum: usize,
) -> Result<mpsc::Receiver<BoundedReaderResult>, String>
where
    R: Read + Send + 'static,
{
    let (sender, receiver) = mpsc::sync_channel(1);
    thread::Builder::new()
        .name("working-diff-git-output".to_owned())
        .spawn(move || {
            let result = read_bounded(&mut reader, maximum);
            let _send_result = sender.send(result);
        })
        .map_err(|error| format!("git output reader could not start: {error}"))?;
    Ok(receiver)
}

/// Drain one output stream without allowing its retained bytes to grow past the cap.
fn read_bounded(reader: &mut impl Read, maximum: usize) -> BoundedReaderResult {
    let mut captured = Vec::with_capacity(maximum.min(8_192));
    let mut chunk = [0_u8; 8_192];
    let mut exceeded = false;
    loop {
        let read = reader.read(&mut chunk)?;
        if read == 0 {
            break;
        }
        let retained = maximum
            .saturating_add(1)
            .saturating_sub(captured.len())
            .min(read);
        captured.extend_from_slice(&chunk[..retained]);
        exceeded |= read > retained;
    }
    Ok((captured, exceeded))
}

/// Receive a reader result within the bounded post-process drain window.
fn receive_bounded_reader(
    receiver: &mpsc::Receiver<BoundedReaderResult>,
    stream: &str,
) -> Result<(Vec<u8>, bool), String> {
    match receiver.recv_timeout(GIT_READER_TIMEOUT) {
        Ok(Ok(output)) => Ok(output),
        Ok(Err(error)) => Err(format!("git {stream} could not be read: {error}")),
        Err(error) => Err(format!("git {stream} reader did not finish: {error}")),
    }
}

/// Terminate and reap a direct git child after an error or deadline.
fn terminate_child(child: &mut Child) {
    let _kill_result = child.kill();
    let _wait_result = child.wait();
}

/// Reject user pathspecs that could escape their invocation directory.
fn validate_user_pathspecs(paths: &[String]) -> Result<(), String> {
    for path in paths {
        validate_relative_path(path)?;
    }
    Ok(())
}

/// Translate cwd-relative literal pathspecs into root-relative pathspecs.
fn untracked_pathspecs(
    worktree_root: &Path,
    cwd: &Path,
    paths: &[String],
) -> Result<Vec<String>, String> {
    let canonical_cwd = std::fs::canonicalize(cwd)
        .map_err(|error| format!("working directory could not be read: {error}"))?;
    let relative_cwd = canonical_cwd.strip_prefix(worktree_root).map_err(|_| {
        format!(
            "working directory '{}' is outside the worktree",
            canonical_cwd.display()
        )
    })?;
    paths
        .iter()
        .map(|path| {
            relative_cwd
                .join(path)
                .to_str()
                .map(|joined| format!(":(literal){joined}"))
                .ok_or_else(|| "a diff path is not valid UTF-8".to_owned())
        })
        .collect()
}

/// Return untracked files as validated worktree-root-relative paths.
fn untracked_files(
    worktree_root: &Path,
    cwd: &Path,
    paths: &[String],
    deadline: Instant,
) -> Result<Vec<String>, String> {
    let pathspecs = untracked_pathspecs(worktree_root, cwd, paths)?;
    let mut args = vec![
        "-C".to_owned(),
        worktree_root
            .to_str()
            .ok_or_else(|| "worktree root is not valid UTF-8".to_owned())?
            .to_owned(),
        "ls-files".to_owned(),
        "--others".to_owned(),
        "--exclude-standard".to_owned(),
        "-z".to_owned(),
        "--".to_owned(),
    ];
    args.extend(pathspecs);
    let output = run_git(worktree_root, &args, deadline)?;
    if !output.status.success() {
        return Err("git ls-files failed".to_owned());
    }
    let mut files = Vec::new();
    for raw in output.stdout.split(|byte| *byte == 0) {
        if raw.is_empty() {
            continue;
        }
        let path = String::from_utf8(raw.to_vec())
            .map_err(|_| "an untracked path is not valid UTF-8".to_owned())?;
        validate_untracked_path(worktree_root, &path)?;
        if !sensitive_untracked_path(Path::new(&path)) {
            files.push(path);
        }
    }
    Ok(files)
}

/// Resolve and canonicalize the worktree top from `cwd`.
fn worktree_root(cwd: &Path, deadline: Instant) -> Result<PathBuf, String> {
    let args = vec!["rev-parse".to_owned(), "--show-toplevel".to_owned()];
    let output = run_git(cwd, &args, deadline)?;
    if !output.status.success() {
        return Err("git rev-parse --show-toplevel failed".to_owned());
    }
    let text = std::str::from_utf8(&output.stdout)
        .map_err(|_| "worktree root is not valid UTF-8".to_owned())?;
    let path = text.trim_end_matches(['\r', '\n']);
    if path.is_empty() {
        return Err("git returned an empty worktree root".to_owned());
    }
    std::fs::canonicalize(path).map_err(|error| format!("worktree root could not be read: {error}"))
}

/// Check lexical path rules before any filesystem resolution.
fn validate_relative_path(raw: &str) -> Result<(), String> {
    if raw.is_empty() || raw.starts_with('/') {
        return Err("diff paths must be nonempty worktree-relative paths".to_owned());
    }
    for component in Path::new(raw).components() {
        match component {
            Component::Normal(_) => {}
            Component::ParentDir => {
                return Err(format!(
                    "diff path '{raw}' must not contain parent-directory traversal"
                ));
            }
            Component::CurDir | Component::Prefix(_) | Component::RootDir => {
                return Err(format!(
                    "diff path '{raw}' must be a normalized relative path"
                ));
            }
        }
    }
    Ok(())
}

/// Reject traversal and links resolving outside the canonical worktree root.
fn validate_untracked_path(worktree_root: &Path, raw: &str) -> Result<(), String> {
    validate_relative_path(raw)?;
    let resolved = std::fs::canonicalize(worktree_root.join(raw))
        .map_err(|error| format!("untracked path '{raw}' could not be resolved: {error}"))?;
    if !resolved.starts_with(worktree_root) {
        return Err(format!(
            "untracked path '{raw}' resolves outside the worktree"
        ));
    }
    Ok(())
}

/// Return whether a path looks like a credential store or private key.
fn sensitive_untracked_path(path: &Path) -> bool {
    path.components().any(|component| {
        let Component::Normal(name) = component else {
            return false;
        };
        let name = name.to_string_lossy().to_ascii_lowercase();
        name == ".env"
            || name.starts_with(".env.")
            || name == ".envrc"
            || name == ".netrc"
            || name == ".npmrc"
            || name == ".pypirc"
            || name == ".git-credentials"
            || name.starts_with("credentials")
            || matches!(
                name.as_str(),
                "id_rsa" | "id_dsa" | "id_ecdsa" | "id_ed25519" | "id_x25519" | "known_hosts"
            )
            || [".pem", ".key", ".p12", ".pfx", ".ppk", ".kdbx"]
                .iter()
                .any(|suffix| name.ends_with(suffix))
    })
}

/// Render untracked files as new-file diffs from the worktree top.
fn untracked_diff(toplevel: &Path, files: &[String], deadline: Instant) -> Result<String, String> {
    let mut combined = String::new();
    for file in files.iter().take(MAX_UNTRACKED_FILES) {
        let canonical = std::fs::canonicalize(toplevel.join(file))
            .map_err(|error| format!("untracked path '{file}' could not be re-read: {error}"))?;
        if !canonical.starts_with(toplevel) {
            return Err(format!(
                "untracked path '{file}' resolves outside the worktree"
            ));
        }
        let args = vec![
            "diff".to_owned(),
            "--no-index".to_owned(),
            "--no-ext-diff".to_owned(),
            "--no-textconv".to_owned(),
            "--no-color".to_owned(),
            "--".to_owned(),
            NULL_DEVICE.to_owned(),
            file.clone(),
        ];
        let output = run_git(toplevel, &args, deadline)?;
        if !output.difference_or_success() {
            return Err(format!(
                "git diff --no-index failed for untracked file '{file}'"
            ));
        }
        if !combined.is_empty() && !combined.ends_with('\n') {
            combined.push('\n');
        }
        combined.push_str(&String::from_utf8_lossy(&output.stdout));
        if combined.len() > MAX_WORKING_DIFF_BYTES {
            break;
        }
    }
    if files.len() > MAX_UNTRACKED_FILES {
        let omitted = files.len().saturating_sub(MAX_UNTRACKED_FILES);
        if !combined.is_empty() && !combined.ends_with('\n') {
            combined.push('\n');
        }
        let _ = write!(combined, "... ({omitted} more untracked files not shown)");
    }
    Ok(combined)
}

/// Clip a diff, including its truncation marker, to the working-diff budget.
fn clip(mut diff: String) -> String {
    if diff.len() <= MAX_WORKING_DIFF_BYTES {
        return diff;
    }
    let content_limit = MAX_WORKING_DIFF_BYTES - WORKING_DIFF_TRUNCATION_MARKER.len();
    diff.truncate(diff.floor_char_boundary(content_limit));
    diff.push_str(WORKING_DIFF_TRUNCATION_MARKER);
    diff
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::fs;

    use super::*;

    fn git(cwd: &Path, args: &[&str]) {
        let status = Command::new("git")
            .args(args)
            .current_dir(cwd)
            .env("GIT_AUTHOR_NAME", "test")
            .env("GIT_AUTHOR_EMAIL", "test@example.invalid")
            .env("GIT_COMMITTER_NAME", "test")
            .env("GIT_COMMITTER_EMAIL", "test@example.invalid")
            .status()
            .unwrap();
        assert!(status.success(), "git {args:?}");
    }

    fn repository() -> tempfile::TempDir {
        let directory = tempfile::tempdir().unwrap();
        git(directory.path(), &["init", "--quiet"]);
        directory
    }

    #[test]
    fn untracked_files_cover_the_worktree_from_a_subdirectory_without_trimming_names() {
        let directory = repository();
        let root = directory.path();
        fs::create_dir_all(root.join("sub")).unwrap();
        fs::write(root.join("tracked.txt"), "one\n").unwrap();
        git(root, &["add", "."]);
        git(root, &["commit", "--quiet", "-m", "initial"]);
        fs::write(root.join("tracked.txt"), "two\n").unwrap();
        fs::write(root.join("sub/inside.txt"), "inside\n").unwrap();
        fs::write(root.join("outside.txt"), "outside\n").unwrap();
        fs::write(root.join(" padded.txt"), "padded\n").unwrap();
        #[cfg(unix)]
        fs::write(root.join("line\nbreak.txt"), "newline\n").unwrap();

        let diff = collect_working_diff(&root.join("sub"), "working", &[]);
        assert!(diff.success, "{diff:?}");
        let mut expected = vec![
            " padded.txt".to_owned(),
            "outside.txt".to_owned(),
            "sub/inside.txt".to_owned(),
        ];
        #[cfg(unix)]
        expected.insert(1, "line\nbreak.txt".to_owned());
        assert_eq!(diff.untracked, expected);
        assert!(diff.diff.contains("a/tracked.txt"), "{}", diff.diff);
        assert!(diff.diff.contains("outside.txt"), "{}", diff.diff);
        assert!(diff.diff.contains("inside.txt"), "{}", diff.diff);
        #[cfg(unix)]
        assert!(diff.diff.contains("break.txt"), "{}", diff.diff);
    }

    #[test]
    fn a_pathspec_keeps_untracked_files_inside_it() {
        let directory = repository();
        let root = directory.path();
        fs::create_dir_all(root.join("sub")).unwrap();
        fs::write(root.join("sub/included.txt"), "included\n").unwrap();
        fs::write(root.join("excluded.txt"), "excluded\n").unwrap();

        let diff = collect_working_diff(&root.join("sub"), "working", &["included.txt".to_owned()]);
        assert!(diff.success, "{diff:?}");
        assert_eq!(diff.untracked, vec!["sub/included.txt".to_owned()]);
        assert!(diff.diff.contains("included.txt"), "{}", diff.diff);
        assert!(!diff.diff.contains("excluded.txt"), "{}", diff.diff);
    }

    #[test]
    fn parent_traversal_is_refused_before_any_git_diff_runs() {
        let directory = repository();
        let diff = collect_working_diff(directory.path(), "working", &["../secret".to_owned()]);
        assert!(!diff.success, "{diff:?}");
        assert!(
            diff.error
                .as_deref()
                .is_some_and(|error| error.contains("parent-directory")),
            "{diff:?}"
        );
        assert!(diff.diff.is_empty());
        assert!(diff.untracked.is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn a_leading_space_is_preserved_as_a_literal_path_component() {
        let directory = repository();
        let root = directory.path();
        fs::create_dir_all(root.join(" ..")).unwrap();
        fs::write(root.join(" ../secret"), "leading-space-is-literal\n").unwrap();

        let diff = collect_working_diff(root, "working", &[" ../secret".to_owned()]);
        assert!(diff.success, "{diff:?}");
        assert_eq!(diff.untracked, vec![" ../secret".to_owned()]);
        assert!(diff.diff.contains("leading-space-is-literal"));
    }

    #[test]
    fn a_scoped_secret_straddling_the_clip_boundary_is_redacted_before_clipping() {
        let secret = "working-diff-secret-crossing-the-clip-boundary";
        let secret_start =
            MAX_WORKING_DIFF_BYTES - WORKING_DIFF_TRUNCATION_MARKER.len() - secret.len() / 2;
        let raw = format!(
            "{}{}{}",
            "p".repeat(secret_start),
            secret,
            "s".repeat(MAX_WORKING_DIFF_BYTES)
        );
        let mut secrets = SecretScope::in_memory();
        secrets.set("WORKING_DIFF_TEST_SECRET", secret).unwrap();

        let diff = WorkingDiff::ok(&raw, Vec::new(), Some(&secrets));

        assert!(diff.success);
        assert!(!diff.diff.contains(secret));
        assert!(!diff.diff.contains(&secret[..secret.len() / 2]));
        let retained = &diff.diff[..MAX_WORKING_DIFF_BYTES - WORKING_DIFF_TRUNCATION_MARKER.len()];
        assert!(retained.contains("[REDACTED]"));
        assert!(diff.diff.ends_with(WORKING_DIFF_TRUNCATION_MARKER));
        assert_eq!(diff.diff.len(), MAX_WORKING_DIFF_BYTES);
    }

    #[test]
    fn sensitive_untracked_files_are_omitted_and_diff_content_is_redacted() {
        let directory = repository();
        let root = directory.path();
        let env_secret = "dotenv-secret-must-not-render-918273";
        for (name, contents) in [
            (".env", env_secret),
            (".env.local", "local-secret-918273"),
            ("private.pem", "pem-secret-918273"),
            ("id_ed25519", "key-secret-918273"),
            ("credentials.json", "credential-secret-918273"),
        ] {
            fs::write(root.join(name), contents).unwrap();
        }
        let diff_secret = "diff-secret-918273645";
        fs::write(
            root.join("safe.txt"),
            format!("api_key = \"{diff_secret}\"\n"),
        )
        .unwrap();

        let diff = collect_working_diff(root, "working", &[]);
        assert!(diff.success, "{diff:?}");
        assert_eq!(diff.untracked, vec!["safe.txt".to_owned()]);
        assert!(!diff.diff.contains(env_secret), "{}", diff.diff);
        assert!(!diff.diff.contains(diff_secret), "{}", diff.diff);
        assert!(diff.diff.contains("[REDACTED]"), "{}", diff.diff);
        assert!(!diff.diff.contains("private.pem"), "{}", diff.diff);
    }

    #[test]
    fn modified_tracked_credential_files_are_excluded_from_the_diff() {
        let directory = repository();
        let root = directory.path();
        let env_secret = "tracked-env-secret-must-not-render-817263";
        fs::write(root.join(".env"), "INITIAL=value\n").unwrap();
        fs::write(root.join("nested.pem"), "initial\n").unwrap();
        fs::write(root.join("safe.txt"), "initial\n").unwrap();
        git(root, &["add", "."]);
        git(root, &["commit", "--quiet", "-m", "initial"]);
        fs::write(root.join(".env"), format!("TOKEN={env_secret}\n")).unwrap();
        fs::write(root.join("nested.pem"), "private-key-material\n").unwrap();
        fs::write(root.join("safe.txt"), "changed\n").unwrap();

        let diff = collect_working_diff(root, "working", &[]);
        assert!(diff.success, "{diff:?}");
        assert!(diff.diff.contains("safe.txt"), "{}", diff.diff);
        assert!(diff.diff.contains("changed"), "{}", diff.diff);
        assert!(!diff.diff.contains(".env"), "{}", diff.diff);
        assert!(!diff.diff.contains("nested.pem"), "{}", diff.diff);
        assert!(!diff.diff.contains(env_secret), "{}", diff.diff);
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_escaping_the_worktree_is_refused() {
        let directory = repository();
        let outside = tempfile::tempdir().unwrap();
        fs::write(outside.path().join("secret.txt"), "outside-secret").unwrap();
        std::os::unix::fs::symlink(
            outside.path().join("secret.txt"),
            directory.path().join("escape.txt"),
        )
        .unwrap();

        let diff = collect_working_diff(directory.path(), "working", &[]);
        assert!(!diff.success, "{diff:?}");
        assert!(
            diff.error
                .as_deref()
                .is_some_and(|error| error.contains("outside the worktree")),
            "{diff:?}"
        );
        assert!(!diff.diff.contains("outside-secret"));
    }

    #[test]
    fn malicious_fsmonitor_configuration_is_neutralized() {
        let directory = repository();
        let root = directory.path();
        let marker = root.join("fsmonitor-ran");
        let script = root.join("fsmonitor.sh");
        fs::write(
            &script,
            format!("#!/bin/sh\ntouch '{}'\n", marker.display()),
        )
        .unwrap();
        git(
            root,
            &["config", "core.fsmonitor", script.to_str().unwrap()],
        );
        fs::write(root.join("safe.txt"), "safe\n").unwrap();

        let diff = collect_working_diff(root, "working", &[]);
        assert!(diff.success, "{diff:?}");
        assert!(!marker.exists(), "repository fsmonitor hook executed");
    }
}
