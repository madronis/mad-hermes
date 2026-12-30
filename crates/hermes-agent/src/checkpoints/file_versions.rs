//! Checked history and restoration for one regular file in a checkpoint store.

#![forbid(unsafe_code)]

use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{ErrorKind, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use hermes_core::HermesError;
use sha2::{Digest, Sha256};
use thiserror::Error;
use uuid::Uuid;

use super::{
    CheckpointEntry, CheckpointManager, CheckpointStoreGuard, GitInvocation, TemporaryFile,
    build_git_command, is_stage_excluded_rel_path, is_valid_oid, list_locked, prune_locked,
    resolve_git_binary, run_command_capped_with_differences, run_git_output, sanitize_session_id,
    validate_workspace,
};

const REGULAR_MODES: &[&str] = &["100644", "100755"];
const MAX_FILE_CONTENT_BYTES: usize = 16 * 1024 * 1024;
const MAX_HISTORY_OUTPUT_BYTES: usize = 4 * 1024 * 1024;
const MAX_DIFF_OUTPUT_BYTES: usize = 16 * 1024 * 1024;
/// Longest a user-requested restore waits for another checkpoint operation.
const RESTORE_LOCK_WAIT: Duration = Duration::from_secs(15);
const RESTORE_LOCK_BUSY: &str = "checkpoint store is busy";

/// One retained file content, named by the first checkpoint that contains it.
#[derive(Debug, Clone, PartialEq)]
pub struct FileVersion {
    /// Full checkpoint commit object identifier.
    pub hash: String,
    /// Checkpoint creation time as Unix epoch seconds.
    pub timestamp: f64,
    /// Human-readable checkpoint reason.
    pub reason: String,
    /// Full Git blob object identifier for the retained content.
    pub blob: String,
}

/// The selected version's whole preview, or a reason one part is unavailable.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FileVersionPreview {
    /// UTF-8 selected content, when previewable as text.
    pub text: Option<String>,
    /// A PNG, JPEG, GIF, or WebP data URL, when the content is a raster image.
    pub image: Option<String>,
    /// Unified current-to-selected diff, empty when the text contents are equal.
    pub diff: Option<String>,
    /// Why the preview or its diff cannot be shown.
    pub unavailable: Option<String>,
}

/// One file's retained history, current digest, match, and optional selected preview.
#[derive(Debug, Clone, PartialEq)]
pub struct FileHistory {
    /// SHA-256 of the current bytes on disk.
    pub current_hash: String,
    /// Retained contents ordered newest first.
    pub versions: Vec<FileVersion>,
    /// Hash of the newest version matching the current bytes, when one exists.
    pub matches: Option<String>,
    /// Preview requested by the caller, absent when no hash was selected.
    pub preview: Option<FileVersionPreview>,
}

/// A user-facing refusal or storage failure for a checkpointed file operation.
#[derive(Debug, Error)]
pub enum FileVersionError {
    /// The supplied path is empty, contains NUL or traversal, or is otherwise invalid.
    #[error("This is not a valid file path.")]
    InvalidPath,
    /// The supplied path escapes the session workspace.
    #[error("This file is outside the session's folder.")]
    OutsideSession,
    /// A path component is a symbolic link.
    #[error("Symbolic links have no file versions.")]
    Symlink,
    /// The target or one of its parents no longer exists.
    #[error("This file is no longer on disk.")]
    Missing,
    /// The target is not a regular file.
    #[error("Only regular files have versions.")]
    NotRegular,
    /// The selected commit is not in the session's retained history for this path.
    #[error("This version is no longer kept. Reload the file's versions.")]
    VersionGone,
    /// The on-disk digest differs from the digest the viewer compared.
    #[error("The file changed on disk since you opened this version. Compare it again.")]
    Changed,
    /// The current bytes cannot be recovered from a retained checkpoint.
    #[error("The current file could not be backed up, so it was not replaced.")]
    BackupFailed,
    /// The checkpoint store, Git, or filesystem operation failed.
    #[error("Checkpoint storage is unavailable: {0}")]
    Storage(String),
}

impl FileVersionError {
    fn storage(error: impl std::fmt::Display) -> Self {
        Self::Storage(error.to_string())
    }
}

/// A regular file resolved to the nested checkpoint store that owns it.
#[derive(Debug)]
pub struct CheckpointedFile<'a> {
    manager: &'a CheckpointManager,
    session_root: PathBuf,
    session_relative: PathBuf,
    root: PathBuf,
    relative: String,
    path: PathBuf,
    shadow_dir: PathBuf,
}

impl<'a> CheckpointedFile<'a> {
    /// Resolve `path` under `working_dir` and select its nearest checkpoint owner.
    ///
    /// Absolute paths must be inside the session workspace. Every path component is
    /// checked without following symbolic links, and a parent store is never used
    /// to widen access beyond that workspace. A leading `~` names this host's home
    /// directory, as the file reads do, and must still resolve inside the workspace.
    pub fn new(
        manager: &'a CheckpointManager,
        working_dir: &Path,
        path: &str,
    ) -> Result<Self, FileVersionError> {
        let session_root = validate_workspace(working_dir).map_err(|error| match error {
            HermesError::NotFound(_) => FileVersionError::Missing,
            HermesError::Security(_) | HermesError::Validation(_) => FileVersionError::InvalidPath,
            other => FileVersionError::storage(other),
        })?;
        let session_relative = relative_name(&session_root, working_dir, path)?;
        let path = session_root.join(&session_relative);
        let shadow_dir = manager.shadow_dir_path(&session_root);
        let mut file = Self {
            manager,
            session_root: session_root.clone(),
            session_relative,
            root: session_root.clone(),
            relative: String::new(),
            path,
            shadow_dir,
        };
        let _ = file.regular_metadata()?;

        let owner = manager
            .working_dir_for_path(&file.path)
            .map_err(FileVersionError::storage)?;
        file.root = if owner.starts_with(&session_root) {
            owner
        } else {
            session_root
        };
        file.relative = file
            .path
            .strip_prefix(&file.root)
            .map_err(|_| FileVersionError::OutsideSession)
            .and_then(git_relative_name)?;
        if is_stage_excluded_rel_path(Path::new(&file.relative)) {
            return Err(FileVersionError::InvalidPath);
        }
        file.shadow_dir = manager.shadow_dir_path(&file.root);
        Ok(file)
    }

    /// Return the target's current size, refusing missing, linked, and non-regular paths.
    pub fn size(&self) -> Result<u64, FileVersionError> {
        self.regular_metadata().map(|metadata| metadata.len())
    }

    /// List each retained content newest first for one owning session.
    pub async fn versions(&self, session_id: &str) -> Result<Vec<FileVersion>, FileVersionError> {
        if self
            .manager
            .initialized_shadow_dir(&self.root)
            .map_err(FileVersionError::storage)?
            .is_none()
        {
            return Ok(Vec::new());
        }
        let _guard = self
            .manager
            .lock_store(&self.root)
            .await
            .map_err(FileVersionError::storage)?;
        self.versions_locked(session_id).await
    }

    #[allow(clippy::cast_precision_loss)]
    async fn versions_locked(
        &self,
        session_id: &str,
    ) -> Result<Vec<FileVersion>, FileVersionError> {
        let Some((git, entries)) = self.session_entries(session_id).await? else {
            return Ok(Vec::new());
        };
        let Some(latest) = entries.first() else {
            return Ok(Vec::new());
        };
        let output = self
            .git_output(
                &git,
                vec![
                    OsString::from("log"),
                    OsString::from(&latest.info.commit),
                    OsString::from("--root"),
                    OsString::from("--raw"),
                    OsString::from("--no-abbrev"),
                    OsString::from("--no-renames"),
                    OsString::from("--no-color"),
                    OsString::from("--format=%x00%H %at %s"),
                    OsString::from("--"),
                    OsString::from(&self.relative),
                ],
                "log",
                MAX_HISTORY_OUTPUT_BYTES,
            )
            .await?;
        let log = String::from_utf8_lossy(&output);
        let mut found = Vec::new();
        for entry in log.split('\0').skip(1) {
            let Some((header, changes)) = entry.split_once('\n') else {
                continue;
            };
            // Git ends its own lines in `\n`; trimming `\r` as well keeps the
            // header parse correct if a build emits `\r\n` instead.
            let Some(commit) = header.trim_end_matches('\r').split(' ').next() else {
                continue;
            };
            let Some(info) = entries
                .iter()
                .find(|candidate| candidate.info.commit == commit)
                .map(|candidate| &candidate.info)
            else {
                // Parent commits pruned from the session's ref inventory are ancestors,
                // not retained versions, even while the newest commit still reaches them.
                continue;
            };
            let Some(raw) = changes.lines().find(|line| line.starts_with(':')) else {
                continue;
            };
            let fields = raw.split('\t').next().map_or_else(Vec::new, |prefix| {
                prefix.split_whitespace().collect::<Vec<_>>()
            });
            if fields.len() < 5
                || !REGULAR_MODES.contains(&fields[1])
                || fields[2] == fields[3]
                || !is_valid_oid(fields[3])
            {
                continue;
            }
            found.push(FileVersion {
                hash: info.commit.clone(),
                timestamp: info.created_at_epoch_secs as f64,
                reason: info.summary.clone(),
                blob: fields[3].to_owned(),
            });
        }
        Ok(found)
    }

    /// Select one full checkpoint hash from a previously returned version list.
    pub fn select(
        &self,
        versions: &[FileVersion],
        commit_hash: &str,
    ) -> Result<FileVersion, FileVersionError> {
        versions
            .iter()
            .find(|version| version.hash == commit_hash)
            .cloned()
            .ok_or(FileVersionError::VersionGone)
    }

    /// Return the stored blob size before checkout filters are applied.
    pub async fn stored_size(&self, version: &FileVersion) -> Result<u64, FileVersionError> {
        Self::validate_blob(&version.blob)?;
        let git = resolve_git_binary().map_err(FileVersionError::storage)?;
        let output = self
            .git_output(
                &git,
                vec![
                    OsString::from("cat-file"),
                    OsString::from("-s"),
                    OsString::from(&version.blob),
                ],
                "cat-file",
                256 * 1024,
            )
            .await?;
        let text = std::str::from_utf8(&output).map_err(|_| {
            FileVersionError::Storage("git cat-file returned non-UTF-8 output".into())
        })?;
        text.trim()
            .parse::<u64>()
            .map_err(|_| FileVersionError::Storage("git cat-file returned an invalid size".into()))
    }

    /// Return blob bytes as a checkout at this path would write them.
    pub async fn content(&self, blob: &str) -> Result<Vec<u8>, FileVersionError> {
        Self::validate_blob(blob)?;
        let git = resolve_git_binary().map_err(FileVersionError::storage)?;
        self.git_output(
            &git,
            vec![
                OsString::from("cat-file"),
                OsString::from("--filters"),
                OsString::from(format!("--path={}", self.relative)),
                OsString::from(blob),
            ],
            "cat-file",
            MAX_FILE_CONTENT_BYTES,
        )
        .await
    }

    /// Find the newest retained version whose filtered bytes match `digest`.
    pub async fn matching(
        &self,
        versions: &[FileVersion],
        digest: &str,
    ) -> Result<Option<FileVersion>, FileVersionError> {
        if versions.is_empty() {
            return Ok(None);
        }
        let _ = self.size()?;
        let git = resolve_git_binary().map_err(FileVersionError::storage)?;
        // The command runs from `self.root`, so the file is named relative to
        // it. `self.relative` is already validated to sit inside that root
        // without traversal, and an absolute spelling would carry the
        // verbatim `\\?\` prefix Windows puts on canonical paths, which Git
        // for Windows refuses as a `hash-object` operand.
        let output = self
            .git_output(
                &git,
                vec![
                    OsString::from("hash-object"),
                    OsString::from(format!("--path={}", self.relative)),
                    OsString::from("--"),
                    OsString::from(&self.relative),
                ],
                "hash-object",
                256 * 1024,
            )
            .await?;
        let blob = String::from_utf8_lossy(&output).trim().to_owned();
        let Some(version) = versions.iter().find(|version| version.blob == blob) else {
            return Ok(None);
        };
        let matches = digest_bytes(&self.content(&blob).await?) == digest;
        Ok(matches.then(|| version.clone()))
    }

    /// Compute the SHA-256 digest of the regular file currently on disk.
    pub fn digest(&self) -> Result<String, FileVersionError> {
        let _ = self.regular_metadata()?;
        let mut options = fs::OpenOptions::new();
        options.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.custom_flags(super::unix_o_nofollow());
        }
        let mut file = options.open(&self.path).map_err(|error| {
            if error.kind() == ErrorKind::NotFound {
                FileVersionError::Missing
            } else {
                FileVersionError::storage(sanitize_kind("open file version", error.kind()))
            }
        })?;
        let metadata = file.metadata().map_err(|error| {
            FileVersionError::storage(sanitize_kind("inspect opened file version", error.kind()))
        })?;
        if !metadata.is_file() {
            return Err(FileVersionError::NotRegular);
        }
        let mut hasher = Sha256::new();
        let mut buffer = vec![0_u8; 64 * 1024];
        loop {
            let read = file.read(&mut buffer).map_err(|error| {
                FileVersionError::storage(sanitize_kind("read file version", error.kind()))
            })?;
            if read == 0 {
                break;
            }
            hasher.update(&buffer[..read]);
        }
        Ok(format!("{:x}", hasher.finalize()))
    }

    /// Build a unified diff that transforms `current` into `selected`.
    pub async fn diff(&self, current: &[u8], selected: &[u8]) -> Result<String, FileVersionError> {
        if current == selected {
            return Ok(String::new());
        }
        let scratch = tempfile::Builder::new()
            .prefix("hermes-file-version-")
            .tempdir()
            .map_err(|error| {
                FileVersionError::storage(sanitize_kind("create diff directory", error.kind()))
            })?;
        fs::write(scratch.path().join("current"), current)
            .and_then(|()| fs::write(scratch.path().join("selected"), selected))
            .map_err(|error| {
                FileVersionError::storage(sanitize_kind("write diff input", error.kind()))
            })?;
        let git = resolve_git_binary().map_err(FileVersionError::storage)?;
        let invocation = GitInvocation {
            binary: &git,
            shadow_dir: &self.shadow_dir,
            workspace: None,
            cwd: scratch.path(),
            index_file: None,
            args: vec![
                OsString::from("diff"),
                OsString::from("--no-index"),
                OsString::from("--no-ext-diff"),
                OsString::from("--no-textconv"),
                OsString::from("--no-color"),
                OsString::from("--text"),
                OsString::from("--"),
                OsString::from("current"),
                OsString::from("selected"),
            ],
        };
        let mut command = build_git_command(&invocation);
        command
            .env("GIT_LITERAL_PATHSPECS", "1")
            .env(
                "GIT_CEILING_DIRECTORIES",
                scratch.path().parent().unwrap_or(scratch.path()),
            )
            .stdin(Stdio::null());
        let (output, exceeded) =
            run_command_capped_with_differences(&mut command, "diff", MAX_DIFF_OUTPUT_BYTES, true)
                .await
                .map_err(FileVersionError::storage)?;
        if exceeded {
            return Err(FileVersionError::Storage(
                "git diff stdout exceeded its byte limit".to_owned(),
            ));
        }
        let output = String::from_utf8(output).map_err(|_| {
            FileVersionError::Storage("git diff returned non-UTF-8 output".to_owned())
        })?;
        // A hunk header starts a line, so the slice begins at `@@` itself.
        // Whether the line before it ended in `\n` or `\r\n`, no stray `\r`
        // survives and the first header is never skipped.
        let start = output
            .find("\n@@ ")
            .map(|newline| newline + 1)
            .or_else(|| output.starts_with("@@ ").then_some(0));
        let Some(start) = start else {
            return Ok(String::new());
        };
        Ok(format!(
            "--- a/{}\n+++ b/{}\n{}",
            self.relative,
            self.relative,
            &output[start..]
        ))
    }

    /// Acquire the store lock for one user-requested restore.
    ///
    /// Other checkpoint callers keep their fail-fast behavior. A restore waits
    /// up to [`RESTORE_LOCK_WAIT`] because the user asked for this one write
    /// and the current digest is rechecked only after the lock is held.
    ///
    /// The process mutex is awaited cooperatively, and
    /// [`CheckpointManager::lock_store`] acquires the cross-process file lock on
    /// a [`tokio::task::spawn_blocking`] thread. A restore that is waiting for
    /// another chat's snapshot or a periodic prune therefore does not occupy an
    /// async runtime worker or delay unrelated requests.
    async fn lock_store_for_restore(&self) -> Result<CheckpointStoreGuard<'_>, FileVersionError> {
        let acquired =
            tokio::time::timeout(RESTORE_LOCK_WAIT, self.manager.lock_store(&self.root)).await;
        match acquired {
            Ok(Ok(guard)) => Ok(guard),
            Ok(Err(error)) => Err(FileVersionError::storage(error)),
            Err(_) => Err(FileVersionError::Storage(RESTORE_LOCK_BUSY.to_owned())),
        }
    }

    /// Restore one retained version after proving that current work is safely retained.
    pub async fn restore(
        &self,
        session_id: &str,
        commit_hash: &str,
        current_hash: &str,
    ) -> Result<(), FileVersionError> {
        if self
            .manager
            .initialized_shadow_dir(&self.root)
            .map_err(FileVersionError::storage)?
            .is_none()
        {
            self.refuse_changed(current_hash)?;
            return Err(FileVersionError::VersionGone);
        }
        let _guard = self.lock_store_for_restore().await?;
        self.refuse_changed(current_hash)?;
        let versions = self.versions_locked(session_id).await?;
        let selected = self.select(&versions, commit_hash)?;
        let selected_bytes = self.content(&selected.blob).await?;
        let wanted = digest_bytes(&selected_bytes);
        if wanted == current_hash {
            return Ok(());
        }

        let short_hash = commit_hash.get(..8).unwrap_or(commit_hash);
        let reason = format!(
            "pre-rollback snapshot (restoring {} to {short_hash})",
            self.relative
        );
        let _ = self
            .manager
            .take(&self.root, session_id, &reason, false)
            .await
            .map_err(FileVersionError::storage)?;
        if !self.backed_up(session_id, current_hash).await? {
            return Err(FileVersionError::BackupFailed);
        }

        self.atomic_replace(&selected_bytes, current_hash)?;
        if self.digest()? != wanted {
            return Err(FileVersionError::Storage(
                "the restored file does not match the selected version".to_owned(),
            ));
        }
        self.prune_after_restore(session_id).await
    }

    /// Read at most `maximum` current bytes, returning `None` if the file grows past it.
    pub(crate) fn read_current(&self, maximum: usize) -> Result<Option<Vec<u8>>, FileVersionError> {
        let _ = self.regular_metadata()?;
        let mut options = fs::OpenOptions::new();
        options.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.custom_flags(super::unix_o_nofollow());
        }
        let mut file = options.open(&self.path).map_err(|error| {
            if error.kind() == ErrorKind::NotFound {
                FileVersionError::Missing
            } else {
                FileVersionError::storage(sanitize_kind("open file version", error.kind()))
            }
        })?;
        let metadata = file.metadata().map_err(FileVersionError::storage)?;
        if !metadata.is_file() {
            return Err(FileVersionError::NotRegular);
        }
        let maximum_u64 = u64::try_from(maximum).unwrap_or(u64::MAX);
        if metadata.len() > maximum_u64 {
            return Ok(None);
        }
        let capacity = usize::try_from(metadata.len()).unwrap_or(0).min(maximum);
        let mut bytes = Vec::with_capacity(capacity);
        let mut limited = std::io::Read::by_ref(&mut file).take(maximum_u64.saturating_add(1));
        limited
            .read_to_end(&mut bytes)
            .map_err(FileVersionError::storage)?;
        if bytes.len() > maximum {
            return Ok(None);
        }
        Ok(Some(bytes))
    }

    fn regular_metadata(&self) -> Result<fs::Metadata, FileVersionError> {
        let mut target = self.session_root.clone();
        for component in self.session_relative.components() {
            let Component::Normal(part) = component else {
                return Err(FileVersionError::InvalidPath);
            };
            target.push(part);
            let metadata = fs::symlink_metadata(&target).map_err(|error| {
                if error.kind() == ErrorKind::NotFound {
                    FileVersionError::Missing
                } else {
                    FileVersionError::storage(sanitize_kind("inspect file version", error.kind()))
                }
            })?;
            if metadata.file_type().is_symlink() {
                return Err(FileVersionError::Symlink);
            }
        }
        let metadata = fs::symlink_metadata(&self.path).map_err(|error| {
            if error.kind() == ErrorKind::NotFound {
                FileVersionError::Missing
            } else {
                FileVersionError::storage(sanitize_kind("inspect file version", error.kind()))
            }
        })?;
        if metadata.file_type().is_symlink() {
            return Err(FileVersionError::Symlink);
        }
        if !metadata.is_file() {
            return Err(FileVersionError::NotRegular);
        }
        let canonical = fs::canonicalize(&self.path).map_err(FileVersionError::storage)?;
        if !canonical.starts_with(&self.session_root) {
            return Err(FileVersionError::OutsideSession);
        }
        Ok(metadata)
    }

    async fn session_entries(
        &self,
        session_id: &str,
    ) -> Result<Option<(PathBuf, Vec<CheckpointEntry>)>, FileVersionError> {
        let sanitized = sanitize_session_id(session_id).map_err(FileVersionError::storage)?;
        let Some(shadow_dir) = self
            .manager
            .initialized_shadow_dir(&self.root)
            .map_err(FileVersionError::storage)?
        else {
            return Ok(None);
        };
        let git = resolve_git_binary().map_err(FileVersionError::storage)?;
        let entries = list_locked(&git, &shadow_dir, &self.root, session_id, &sanitized)
            .await
            .map_err(FileVersionError::storage)?;
        Ok(Some((git, entries)))
    }

    async fn git_output(
        &self,
        git: &Path,
        args: Vec<OsString>,
        label: &str,
        maximum: usize,
    ) -> Result<Vec<u8>, FileVersionError> {
        let invocation = GitInvocation {
            binary: git,
            shadow_dir: &self.shadow_dir,
            workspace: Some(&self.root),
            cwd: &self.root,
            index_file: None,
            args,
        };
        let mut command = build_git_command(&invocation);
        command.env("GIT_LITERAL_PATHSPECS", "1");
        run_git_output(&mut command, label, maximum)
            .await
            .map_err(FileVersionError::storage)
    }

    async fn backed_up(
        &self,
        session_id: &str,
        current_hash: &str,
    ) -> Result<bool, FileVersionError> {
        let Some((git, entries)) = self.session_entries(session_id).await? else {
            return Ok(false);
        };
        let Some(tip) = entries.first() else {
            return Ok(false);
        };
        let output = self
            .git_output(
                &git,
                vec![
                    OsString::from("ls-tree"),
                    OsString::from(&tip.info.commit),
                    OsString::from("--"),
                    OsString::from(&self.relative),
                ],
                "ls-tree",
                256 * 1024,
            )
            .await?;
        let listing = String::from_utf8_lossy(&output);
        let Some(line) = listing.lines().next() else {
            return Ok(false);
        };
        let metadata = line.split('\t').next().map_or_else(Vec::new, |prefix| {
            prefix.split_whitespace().collect::<Vec<_>>()
        });
        if metadata.len() != 3
            || !REGULAR_MODES.contains(&metadata[0])
            || metadata[1] != "blob"
            || !is_valid_oid(metadata[2])
        {
            return Ok(false);
        }
        Ok(digest_bytes(&self.content(metadata[2]).await?) == current_hash)
    }

    fn refuse_changed(&self, current_hash: &str) -> Result<(), FileVersionError> {
        if fs::symlink_metadata(&self.path).is_ok_and(|metadata| metadata.file_type().is_symlink())
        {
            return Err(FileVersionError::Changed);
        }
        match self.digest() {
            Ok(actual) if actual == current_hash => Ok(()),
            Ok(_) | Err(FileVersionError::Missing | FileVersionError::Symlink) => {
                Err(FileVersionError::Changed)
            }
            Err(error) => Err(error),
        }
    }

    fn atomic_replace(&self, contents: &[u8], current_hash: &str) -> Result<(), FileVersionError> {
        let original = self.regular_metadata()?;
        let parent = self.path.parent().ok_or(FileVersionError::InvalidPath)?;
        let file_name = self
            .path
            .file_name()
            .and_then(OsStr::to_str)
            .ok_or(FileVersionError::InvalidPath)?;
        let temporary_path = parent.join(format!(".{file_name}.{}.tmp", Uuid::new_v4()));
        let mut temporary = TemporaryFile {
            path: temporary_path,
            renamed: false,
        };
        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600).custom_flags(super::unix_o_nofollow());
        }
        let mut file = options.open(&temporary.path).map_err(|error| {
            FileVersionError::storage(sanitize_kind("create restore temporary file", error.kind()))
        })?;
        file.write_all(contents).map_err(|error| {
            FileVersionError::storage(sanitize_kind("write restore temporary file", error.kind()))
        })?;
        file.sync_all().map_err(|error| {
            FileVersionError::storage(sanitize_kind("flush restore temporary file", error.kind()))
        })?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::{MetadataExt, PermissionsExt};
            std::os::unix::fs::chown(&temporary.path, Some(original.uid()), Some(original.gid()))
                .map_err(|error| {
                FileVersionError::storage(sanitize_kind(
                    "preserve restored file owner",
                    error.kind(),
                ))
            })?;
            file.set_permissions(fs::Permissions::from_mode(original.mode()))
                .map_err(|error| {
                    FileVersionError::storage(sanitize_kind(
                        "preserve restored file mode",
                        error.kind(),
                    ))
                })?;
        }
        #[cfg(not(unix))]
        file.set_permissions(original.permissions())
            .map_err(FileVersionError::storage)?;
        drop(file);

        // This is deliberately the last operation before rename: a write that raced
        // the preview or safety snapshot fails closed with the target still untouched.
        self.refuse_changed(current_hash)?;
        fs::rename(&temporary.path, &self.path).map_err(|error| {
            #[cfg(not(unix))]
            {
                // Windows refuses to replace a read-only target and to delete
                // a read-only file. The temporary copy wears the target's
                // permissions, so its read-only bit must go before the
                // cleanup below can remove it; the target itself is never
                // touched.
                allow_removal(&temporary.path);
            }
            FileVersionError::storage(sanitize_kind("replace restored file", error.kind()))
        })?;
        temporary.renamed = true;
        #[cfg(unix)]
        fs::File::open(parent)
            .and_then(|directory| directory.sync_all())
            .map_err(|error| {
                FileVersionError::storage(sanitize_kind("flush restored directory", error.kind()))
            })?;
        Ok(())
    }

    async fn prune_after_restore(&self, session_id: &str) -> Result<(), FileVersionError> {
        let sanitized = sanitize_session_id(session_id).map_err(FileVersionError::storage)?;
        let git = resolve_git_binary().map_err(FileVersionError::storage)?;
        let shadow_dir = self
            .manager
            .initialized_shadow_dir(&self.root)
            .map_err(FileVersionError::storage)?
            .ok_or_else(|| {
                FileVersionError::Storage("checkpoint store disappeared during restore".to_owned())
            })?;
        let _ = prune_locked(
            &git,
            &shadow_dir,
            &self.root,
            session_id,
            &sanitized,
            self.manager.max_checkpoints(),
        )
        .await
        .map_err(FileVersionError::storage)?;
        Ok(())
    }

    fn validate_blob(blob: &str) -> Result<(), FileVersionError> {
        if is_valid_oid(blob) {
            Ok(())
        } else {
            Err(FileVersionError::VersionGone)
        }
    }
}

/// Digest selected bytes with the same SHA-256 representation used for disk content.
pub(crate) fn digest_bytes(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn sanitize_kind(action: &str, kind: ErrorKind) -> HermesError {
    HermesError::Io(std::io::Error::new(kind, format!("{action}: {kind}")))
}

/// Clear the read-only bit of a temporary copy so its cleanup can remove it.
///
/// Windows refuses to delete a read-only file. The restore's temporary copy
/// wears the target's permissions, so a refused replace of a read-only target
/// would otherwise strand that copy next to the untouched target.
#[cfg(not(unix))]
fn allow_removal(path: &Path) {
    let Ok(metadata) = fs::metadata(path) else {
        return;
    };
    let mut permissions = metadata.permissions();
    permissions.set_readonly(false);
    let _ = fs::set_permissions(path, permissions);
}

/// Resolve this host's home directory for a leading `~`, without panicking.
///
/// `HOME` is the only source on Unix and the lookup fails closed: an unset,
/// empty, or relative `HOME` yields `None` with no passwd fallback, so a `~`
/// path stays unexpanded and is refused instead of being guessed.
#[cfg(not(windows))]
fn current_home_dir() -> Option<PathBuf> {
    env_home_dir("HOME")
}

/// Resolve this host's home directory for a leading `~`, without panicking.
///
/// Sources are tried in order: `USERPROFILE` first, then `HOME` for Windows
/// shells that provide it, then `HOMEDRIVE` + `HOMEPATH` for profiles that
/// expose only the split form. Each source must name an absolute directory,
/// so the lookup fails closed when none qualifies.
#[cfg(windows)]
fn current_home_dir() -> Option<PathBuf> {
    env_home_dir("USERPROFILE")
        .or_else(|| env_home_dir("HOME"))
        .or_else(windows_drive_home)
}

/// Read one environment variable as an absolute home directory.
///
/// Empty and relative values are ignored: expanding `~` against them could
/// place the result inside the session folder instead of the user's home.
fn env_home_dir(name: &str) -> Option<PathBuf> {
    let home = PathBuf::from(std::env::var_os(name)?);
    home.is_absolute().then_some(home)
}

/// Join Windows' split `HOMEDRIVE` and `HOMEPATH` into one home directory.
#[cfg(windows)]
fn windows_drive_home() -> Option<PathBuf> {
    let drive = std::env::var_os("HOMEDRIVE")?;
    let homepath = std::env::var_os("HOMEPATH")?;
    let home = PathBuf::from(drive).join(homepath);
    home.is_absolute().then_some(home)
}

/// True when `path` begins with the literal `~` path component.
fn starts_with_tilde(path: &Path) -> bool {
    matches!(
        path.components().next(),
        Some(Component::Normal(first)) if first == OsStr::new("~")
    )
}

/// True when any component of `path` names a parent directory.
fn has_parent_dir(path: &Path) -> bool {
    path.components()
        .any(|component| matches!(component, Component::ParentDir))
}

/// Expand a leading literal `~` component to `home`.
///
/// Only the first component is considered, so `~other/notes.md` and
/// `foo/~/bar` stay relative names. A `~` without an absolute `home` is
/// returned unchanged, and [`relative_name_with_home`] then refuses it
/// instead of resolving `~` as a directory inside the session.
fn expand_tilde_path(raw: &Path, home: Option<&Path>) -> PathBuf {
    if !starts_with_tilde(raw) {
        return raw.to_path_buf();
    }
    let Some(home) = home else {
        return raw.to_path_buf();
    };
    if !home.is_absolute() {
        return raw.to_path_buf();
    }
    let mut expanded = home.to_path_buf();
    for component in raw.components().skip(1) {
        expanded.push(component.as_os_str());
    }
    expanded
}

fn relative_name(
    session_root: &Path,
    working_dir: &Path,
    path: &str,
) -> Result<PathBuf, FileVersionError> {
    let home = current_home_dir();
    relative_name_with_home(session_root, working_dir, path, home.as_deref())
}

fn relative_name_with_home(
    session_root: &Path,
    working_dir: &Path,
    path: &str,
    home: Option<&Path>,
) -> Result<PathBuf, FileVersionError> {
    if path.is_empty() || path.contains('\0') {
        return Err(FileVersionError::InvalidPath);
    }
    let raw = Path::new(path);
    // Traversal is refused before expansion so `~/../escape.md` never reaches
    // the filesystem walk, and again after it for a home that carries `..`.
    if has_parent_dir(raw) {
        return Err(FileVersionError::InvalidPath);
    }
    let expanded = expand_tilde_path(raw, home);
    if starts_with_tilde(&expanded) {
        // `~` names this host's home, but none could be resolved, so there is
        // no safe absolute path to check against the session boundary.
        return Err(FileVersionError::InvalidPath);
    }
    if has_parent_dir(&expanded) {
        return Err(FileVersionError::InvalidPath);
    }
    let raw = expanded.as_path();
    let relative = if raw.is_absolute() {
        strip_same_root_prefix(raw, session_root)
            .or_else(|| strip_same_root_prefix(raw, working_dir))
            .ok_or(FileVersionError::OutsideSession)?
    } else {
        raw.to_path_buf()
    };
    let mut normalized = PathBuf::new();
    for component in relative.components() {
        match component {
            Component::Normal(part) => normalized.push(part),
            Component::CurDir => {}
            Component::Prefix(_) | Component::RootDir | Component::ParentDir => {
                return Err(FileVersionError::InvalidPath);
            }
        }
    }
    if normalized.as_os_str().is_empty() {
        return Err(FileVersionError::InvalidPath);
    }

    let mut target = session_root.to_path_buf();
    for component in normalized.components() {
        target.push(component.as_os_str());
        let metadata = fs::symlink_metadata(&target).map_err(|error| {
            if error.kind() == ErrorKind::NotFound {
                FileVersionError::Missing
            } else {
                FileVersionError::storage(sanitize_kind("inspect file path", error.kind()))
            }
        })?;
        if metadata.file_type().is_symlink() {
            return Err(FileVersionError::Symlink);
        }
    }
    let real = fs::canonicalize(&target).map_err(FileVersionError::storage)?;
    real.strip_prefix(session_root)
        .map(Path::to_path_buf)
        .map_err(|_| FileVersionError::OutsideSession)
}

/// Strip `base` from an absolute `path` that names a location below it.
///
/// Windows spells a canonical path with a verbatim `\\?\` prefix, so an
/// absolute path the caller spelled without it names the same root while
/// comparing as a different prefix. Both spellings are tried before the path
/// is refused as outside the session. This is only the lexical pre-filter:
/// the symlink walk and the canonical containment check at the end of
/// [`relative_name`] still decide what is inside.
fn strip_same_root_prefix(path: &Path, base: &Path) -> Option<PathBuf> {
    if let Ok(relative) = path.strip_prefix(base) {
        return Some(relative.to_path_buf());
    }
    #[cfg(windows)]
    {
        if let Ok(relative) =
            without_verbatim_prefix(path).strip_prefix(without_verbatim_prefix(base))
        {
            return Some(relative.to_path_buf());
        }
    }
    None
}

/// Drop the verbatim `\\?\` prefix Windows puts on a canonical path.
///
/// `\\?\UNC\server\share` is the verbatim spelling of `\\server\share`, so the
/// UNC form is restored for it. A path without the prefix is returned as is.
#[cfg(windows)]
fn without_verbatim_prefix(path: &Path) -> PathBuf {
    use std::os::windows::ffi::{OsStrExt, OsStringExt};

    // `\`, `\\?\`, and `UNC\` as UTF-16 code units, so the path text itself
    // is never re-encoded.
    const BACKSLASH: u16 = 0x5c;
    const VERBATIM: [u16; 4] = [BACKSLASH, BACKSLASH, 0x3f, BACKSLASH];
    const UNC: [u16; 4] = [0x55, 0x4e, 0x43, BACKSLASH];
    let wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    let Some(rest) = wide.strip_prefix(&VERBATIM) else {
        return path.to_path_buf();
    };
    if let Some(server) = rest.strip_prefix(&UNC) {
        let mut unc = Vec::with_capacity(server.len().saturating_add(2));
        unc.extend_from_slice(&[BACKSLASH, BACKSLASH]);
        unc.extend_from_slice(server);
        return PathBuf::from(OsString::from_wide(&unc));
    }
    PathBuf::from(OsString::from_wide(rest))
}

fn git_relative_name(path: &Path) -> Result<String, FileVersionError> {
    let mut parts = Vec::new();
    for component in path.components() {
        if let Component::Normal(part) = component {
            parts.push(part.to_str().ok_or(FileVersionError::InvalidPath)?);
        } else {
            return Err(FileVersionError::InvalidPath);
        }
    }
    if parts.is_empty() {
        return Err(FileVersionError::InvalidPath);
    }
    Ok(parts.join("/"))
}

#[cfg(all(test, windows))]
mod tests {
    use super::{strip_same_root_prefix, without_verbatim_prefix};
    use std::path::{Path, PathBuf};

    #[test]
    fn verbatim_and_plain_spellings_name_the_same_root() {
        let root = PathBuf::from(r"C:\work\project");
        let verbatim_root = PathBuf::from(r"\\?\C:\work\project");
        let file = Path::new(r"C:\work\project\src\a[1].txt");
        let relative = Some(PathBuf::from(r"src\a[1].txt"));

        assert_eq!(without_verbatim_prefix(&root), root);
        assert_eq!(without_verbatim_prefix(&verbatim_root), root);
        assert_eq!(strip_same_root_prefix(file, &root), relative);
        assert_eq!(strip_same_root_prefix(file, &verbatim_root), relative);
        assert_eq!(
            strip_same_root_prefix(Path::new(r"\\?\C:\work\project\src\a[1].txt"), &root),
            relative
        );
        assert_eq!(
            without_verbatim_prefix(Path::new(r"\\?\UNC\server\share\dir")),
            PathBuf::from(r"\\server\share\dir")
        );
    }

    #[test]
    fn a_path_outside_the_root_stays_outside_in_either_spelling() {
        let root = PathBuf::from(r"C:\work\project");
        let verbatim_root = PathBuf::from(r"\\?\C:\work\project");
        for outside in [
            Path::new(r"C:\work\other\a.txt"),
            Path::new(r"D:\work\project\a.txt"),
            Path::new(r"\\?\D:\work\project\a.txt"),
        ] {
            assert_eq!(strip_same_root_prefix(outside, &root), None);
            assert_eq!(strip_same_root_prefix(outside, &verbatim_root), None);
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod restore_wait_tests {
    use super::{CheckpointManager, CheckpointedFile, digest_bytes};
    use std::fs;
    use std::time::Duration;
    use tempfile::tempdir;

    const SESSION: &str = "restore-waits";

    #[tokio::test(flavor = "current_thread")]
    async fn restore_waits_for_store_without_stalling_other_tasks() {
        let directory = tempdir().unwrap();
        let workspace = directory.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        let target = workspace.join("tracked.txt");
        fs::write(&target, b"one\n").unwrap();
        let manager = CheckpointManager::new(directory.path().join("home"), 50).unwrap();
        let taken = manager
            .snapshot(&workspace, SESSION, 1, "before write")
            .await
            .unwrap();
        assert!(taken.is_some(), "the fixture needs one retained version");

        let file = CheckpointedFile::new(&manager, &workspace, "tracked.txt").unwrap();
        let version = file
            .versions(SESSION)
            .await
            .unwrap()
            .into_iter()
            .next()
            .unwrap();
        fs::write(&target, b"current\n").unwrap();
        let current_hash = digest_bytes(b"current\n");

        let held = manager.lock_store(&workspace).await.unwrap();
        let restore = file.restore(SESSION, &version.hash, &current_hash);
        tokio::pin!(restore);
        let blocked = tokio::time::timeout(Duration::from_millis(50), &mut restore).await;
        assert!(
            blocked.is_err(),
            "restore must wait instead of failing or finishing while the store is held"
        );
        drop(held);
        restore.await.unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"one\n");
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tilde_home_tests {
    use super::{FileVersionError, expand_tilde_path, relative_name_with_home};
    use std::fs;
    use std::path::{Component, Path, PathBuf};
    use tempfile::{TempDir, tempdir};

    /// Create a canonical home directory inside a kept temporary root.
    fn home_directory() -> (TempDir, PathBuf) {
        let directory = tempdir().unwrap();
        let home = directory.path().join("home");
        fs::create_dir_all(&home).unwrap();
        (directory, fs::canonicalize(home).unwrap())
    }

    fn assert_relative(result: Result<PathBuf, FileVersionError>, wanted: &Path) {
        match result {
            Ok(relative) => assert_eq!(relative, wanted),
            Err(error) => panic!("expected {wanted:?}, got {error}"),
        }
    }

    #[test]
    fn tilde_home_file_in_a_home_rooted_session_resolves() {
        let (_directory, home) = home_directory();
        fs::write(home.join("notes.md"), b"notes\n").unwrap();
        assert_relative(
            relative_name_with_home(&home, &home, "~/notes.md", Some(&home)),
            Path::new("notes.md"),
        );
    }

    #[test]
    fn tilde_home_file_in_a_session_below_home_resolves() {
        let (_directory, home) = home_directory();
        let session = home.join("session");
        fs::create_dir_all(&session).unwrap();
        fs::write(session.join("notes.md"), b"notes\n").unwrap();
        assert_relative(
            relative_name_with_home(&session, &session, "~/session/notes.md", Some(&home)),
            Path::new("notes.md"),
        );
    }

    #[test]
    fn tilde_home_file_outside_the_session_is_refused() {
        let (_directory, home) = home_directory();
        let session = home.join("session");
        fs::create_dir_all(&session).unwrap();
        fs::write(home.join("outside.md"), b"outside\n").unwrap();
        assert!(matches!(
            relative_name_with_home(&session, &session, "~/outside.md", Some(&home)),
            Err(FileVersionError::OutsideSession)
        ));
    }

    #[test]
    fn tilde_home_traversal_is_refused_before_and_after_expansion() {
        let (directory, home) = home_directory();
        assert!(matches!(
            relative_name_with_home(&home, &home, "~/../escape.md", Some(&home)),
            Err(FileVersionError::InvalidPath)
        ));
        // The fixture is built from the non-canonical temporary root: on
        // Windows a canonicalized home is a verbatim `\\?\` path, and pushing
        // onto a verbatim path collapses `..` away, which would leave the
        // fixture without the parent directory the post-expansion refusal
        // needs. The component assertion proves the fixture carries a real
        // `..` on every OS.
        let dotted_home = directory.path().join("nested").join("..");
        assert!(
            dotted_home
                .components()
                .any(|component| matches!(component, Component::ParentDir))
        );
        assert!(matches!(
            relative_name_with_home(&dotted_home, &dotted_home, "~/notes.md", Some(&dotted_home)),
            Err(FileVersionError::InvalidPath)
        ));
    }

    #[test]
    fn a_lookalike_tilde_component_is_not_the_users_home() {
        let (_directory, home) = home_directory();
        let session = home.join("session");
        let lookalike = session.join("~other");
        fs::create_dir_all(&lookalike).unwrap();
        fs::write(lookalike.join("notes.md"), b"notes\n").unwrap();
        let wanted = Path::new("~other").join("notes.md");
        assert_relative(
            relative_name_with_home(&session, &session, "~other/notes.md", Some(&home)),
            wanted.as_path(),
        );
        assert_eq!(
            expand_tilde_path(Path::new("foo/~/bar"), Some(&home)),
            PathBuf::from("foo").join("~").join("bar")
        );
    }

    #[test]
    fn a_bare_tilde_is_refused_without_panicking() {
        let (_directory, home) = home_directory();
        assert!(matches!(
            relative_name_with_home(&home, &home, "~", Some(&home)),
            Err(FileVersionError::InvalidPath | FileVersionError::OutsideSession)
        ));
    }

    #[test]
    fn a_tilde_without_a_home_fails_closed() {
        let (_directory, home) = home_directory();
        assert!(matches!(
            relative_name_with_home(&home, &home, "~/notes.md", None),
            Err(FileVersionError::InvalidPath)
        ));
        assert!(matches!(
            relative_name_with_home(&home, &home, "~", None),
            Err(FileVersionError::InvalidPath)
        ));
        assert_eq!(
            expand_tilde_path(Path::new("~/notes.md"), None),
            PathBuf::from("~/notes.md")
        );
    }

    #[test]
    fn only_a_leading_tilde_component_expands() {
        let (_directory, home) = home_directory();
        assert_eq!(expand_tilde_path(Path::new("~"), Some(&home)), home);
        assert_eq!(
            expand_tilde_path(Path::new("~/notes.md"), Some(&home)),
            home.join("notes.md")
        );
        assert_eq!(
            expand_tilde_path(Path::new("~other/notes.md"), Some(&home)),
            PathBuf::from("~other").join("notes.md")
        );
    }

    #[cfg(windows)]
    #[test]
    fn a_windows_backslash_tilde_expands() {
        let (_directory, home) = home_directory();
        assert_eq!(
            expand_tilde_path(Path::new("~\\notes.md"), Some(&home)),
            home.join("notes.md")
        );
    }
}
