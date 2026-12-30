//! Dashboard editor saves, browser tab isolation, owner-scoped pin writes, and
//! safe review reverts.
//!
//! Unix editor saves use the hardened workspace path walker to pin every parent
//! directory, then perform leaf operations relative to that descriptor. Staged
//! files remain private until their rename. Metadata is restored after the text
//! is written and, for an existing file's owner and set-id bits, only after the
//! rename so a sticky directory cannot strand the staged file.

#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::fmt;
use std::io;
use std::io::Read as _;
#[cfg(all(unix, target_os = "linux"))]
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use hermes_security::{PathPolicy, Redactor};
use sha2::{Digest, Sha256};
use thiserror::Error;
use uuid::Uuid;

/// Result of one completed editor save.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EditorSaveOutcome {
    /// UTF-8 bytes committed to the target.
    pub bytes_written: usize,
    /// Whether a mount-like target had to be rewritten instead of renamed over.
    pub rewrote_in_place: bool,
}

/// Save UTF-8 text atomically in the exact parent directory supplied by `target`.
///
/// The caller remains responsible for authorizing the target. This function
/// pins the path it was given rather than resolving it a second time through a
/// potentially replaced ancestor. Existing symbolic links at the leaf are
/// replaced or refused rather than followed. A link in any ancestor is refused on Unix,
/// except for the three trusted top-level macOS OS aliases.
///
/// New files use mode `0o644`. Existing files keep their owner and mode where
/// the operating system permits it. Metadata failures after a successful write
/// never discard or misreport the saved text.
pub fn save_text_in_pinned_folder(target: &Path, text: &str) -> io::Result<EditorSaveOutcome> {
    save_bytes_in_pinned_folder(target, text.as_bytes())
}

/// Byte-oriented form of [`save_text_in_pinned_folder`].
pub fn save_bytes_in_pinned_folder(target: &Path, bytes: &[u8]) -> io::Result<EditorSaveOutcome> {
    validate_editor_target(target)?;
    let rewrote_in_place = save_on_platform(target, bytes)?;
    Ok(EditorSaveOutcome {
        bytes_written: bytes.len(),
        rewrote_in_place,
    })
}

fn validate_editor_target(target: &Path) -> io::Result<()> {
    if target.as_os_str().is_empty()
        || target.file_name().is_none()
        || target
            .components()
            .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "editor save target must be one normal file path without parent traversal",
        ));
    }
    Ok(())
}

fn editor_target_parent(target: &Path) -> &Path {
    target
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

#[cfg(unix)]
fn save_on_platform(target: &Path, bytes: &[u8]) -> io::Result<bool> {
    unix_save::save(target, bytes)
}

#[cfg(not(unix))]
fn save_on_platform(target: &Path, bytes: &[u8]) -> io::Result<bool> {
    let name = target.file_name().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "editor save target has no file name",
        )
    })?;
    let policy = PathPolicy::new(editor_target_parent(target)).map_err(hermes_error_to_io)?;
    policy
        .write_atomic(Path::new(name), bytes, false)
        .map_err(hermes_error_to_io)?;
    Ok(false)
}

fn hermes_error_to_io(error: hermes_core::HermesError) -> io::Error {
    match error {
        hermes_core::HermesError::Io(error) => error,
        hermes_core::HermesError::Security(message) => {
            io::Error::new(io::ErrorKind::PermissionDenied, message)
        }
        other => io::Error::other(other.to_string()),
    }
}

#[cfg(all(unix, target_os = "linux"))]
mod unix_save {
    use std::fs::{self, File, OpenOptions};
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt, fchown};

    use super::{Path, PathBuf, PathPolicy, Uuid, Write, io};

    const O_NOFOLLOW: i32 = 0x0002_0000;

    #[derive(Debug, Clone, Copy)]
    struct PreservedMetadata {
        mode: u32,
        uid: u32,
        gid: u32,
    }

    struct StagedEntry {
        path: PathBuf,
        armed: bool,
    }

    impl StagedEntry {
        fn new(path: PathBuf) -> Self {
            Self { path, armed: true }
        }

        fn disarm(&mut self) {
            self.armed = false;
        }
    }

    impl Drop for StagedEntry {
        fn drop(&mut self) {
            if self.armed {
                let _ = fs::remove_file(&self.path);
            }
        }
    }

    pub(super) fn save(target: &Path, bytes: &[u8]) -> io::Result<bool> {
        save_with_hooks(
            target,
            bytes,
            |from, to| fs::rename(from, to),
            |file, mode| file.set_permissions(fs::Permissions::from_mode(mode)),
        )
    }

    fn save_with_hooks<R, C>(
        target: &Path,
        bytes: &[u8],
        mut rename: R,
        mut chmod: C,
    ) -> io::Result<bool>
    where
        R: FnMut(&Path, &Path) -> io::Result<()>,
        C: FnMut(&File, u32) -> io::Result<()>,
    {
        let parent = super::editor_target_parent(target);
        let leaf = target.file_name().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "editor save target has no file name",
            )
        })?;
        let (anchor, relative_parent) = if parent.is_absolute() {
            (
                Path::new("/"),
                parent.strip_prefix("/").map_err(io::Error::other)?,
            )
        } else {
            let current = std::env::current_dir()?;
            return save_relative(current, parent, leaf, bytes, &mut rename, &mut chmod);
        };
        let policy = PathPolicy::new(anchor).map_err(super::hermes_error_to_io)?;
        let (directory, _) = policy
            .open_dir(relative_parent)
            .map_err(super::hermes_error_to_io)?;
        save_in_open_directory(&directory, leaf, bytes, &mut rename, &mut chmod)
    }

    fn save_relative<R, C>(
        current: PathBuf,
        relative_parent: &Path,
        leaf: &std::ffi::OsStr,
        bytes: &[u8],
        rename: &mut R,
        chmod: &mut C,
    ) -> io::Result<bool>
    where
        R: FnMut(&Path, &Path) -> io::Result<()>,
        C: FnMut(&File, u32) -> io::Result<()>,
    {
        let policy = PathPolicy::new(current).map_err(super::hermes_error_to_io)?;
        let (directory, _) = policy
            .open_dir(relative_parent)
            .map_err(super::hermes_error_to_io)?;
        save_in_open_directory(&directory, leaf, bytes, rename, chmod)
    }

    fn save_in_open_directory<R, C>(
        directory: &std::os::fd::OwnedFd,
        leaf: &std::ffi::OsStr,
        bytes: &[u8],
        rename: &mut R,
        chmod: &mut C,
    ) -> io::Result<bool>
    where
        R: FnMut(&Path, &Path) -> io::Result<()>,
        C: FnMut(&File, u32) -> io::Result<()>,
    {
        let descriptor_path = PathBuf::from(format!("/proc/self/fd/{}", directory.as_raw_fd()));
        let target_path = descriptor_path.join(leaf);
        let preserved = match fs::symlink_metadata(&target_path) {
            Ok(metadata) if metadata.file_type().is_file() => Some(PreservedMetadata {
                mode: metadata.mode() & 0o7_777,
                uid: metadata.uid(),
                gid: metadata.gid(),
            }),
            Ok(_) => None,
            Err(error) if error.kind() == io::ErrorKind::NotFound => None,
            Err(error) => return Err(error),
        };
        let final_mode = preserved.map_or(0o644, |metadata| metadata.mode);

        let (stage_name, mut stage) = create_staged_file(&descriptor_path)?;
        let stage_path = descriptor_path.join(stage_name);
        let mut staged_entry = StagedEntry::new(stage_path.clone());
        stage.write_all(bytes)?;
        stage.flush()?;
        stage.sync_all()?;

        let rewrote_in_place = match rename(&stage_path, &target_path) {
            Ok(()) => {
                staged_entry.disarm();
                false
            }
            Err(error) if matches!(error.raw_os_error(), Some(16 | 18)) => {
                rewrite_mounted_target(&target_path, bytes, preserved, final_mode, chmod)?;
                true
            }
            Err(error) => return Err(error),
        };

        if !rewrote_in_place {
            restore_committed_metadata(&stage, preserved, final_mode, chmod);
        }
        Ok(rewrote_in_place)
    }

    fn create_staged_file(parent: &Path) -> io::Result<(String, File)> {
        for _ in 0..16 {
            let name = format!(".tmp_{}.tmp", Uuid::new_v4().simple());
            let path = parent.join(&name);
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .custom_flags(O_NOFOLLOW)
                .open(path)
            {
                Ok(file) => return Ok((name, file)),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error),
            }
        }
        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "could not allocate a private editor staging file",
        ))
    }

    fn rewrite_mounted_target<C>(
        target_path: &Path,
        bytes: &[u8],
        preserved: Option<PreservedMetadata>,
        final_mode: u32,
        chmod: &mut C,
    ) -> io::Result<()>
    where
        C: FnMut(&File, u32) -> io::Result<()>,
    {
        let mut target = OpenOptions::new()
            .write(true)
            .truncate(true)
            .create(false)
            .custom_flags(O_NOFOLLOW)
            .open(target_path)?;
        target.write_all(bytes)?;
        target.flush()?;
        restore_committed_metadata(&target, preserved, final_mode, chmod);
        // The text already landed. A close or sync refusal on a network
        // filesystem must not turn that successful save into a reported failure.
        let _ = target.sync_all();
        Ok(())
    }

    fn restore_committed_metadata<C>(
        file: &File,
        preserved: Option<PreservedMetadata>,
        final_mode: u32,
        chmod: &mut C,
    ) where
        C: FnMut(&File, u32) -> io::Result<()>,
    {
        if let Some(metadata) = preserved {
            let _ = fchown(file, Some(metadata.uid), Some(metadata.gid));
        }
        let _ = chmod(file, final_mode);
    }

    #[cfg(test)]
    pub(super) fn save_with_hooks_for_test<R, C>(
        target: &Path,
        bytes: &[u8],
        rename: R,
        chmod: C,
    ) -> io::Result<bool>
    where
        R: FnMut(&Path, &Path) -> io::Result<()>,
        C: FnMut(&File, u32) -> io::Result<()>,
    {
        save_with_hooks(target, bytes, rename, chmod)
    }
}

#[cfg(any(target_os = "macos", test))]
fn is_macos_trusted_os_symlink(path: &Path, target: &Path) -> bool {
    let expected = if path == Path::new("/var") {
        Path::new("private/var")
    } else if path == Path::new("/tmp") {
        Path::new("private/tmp")
    } else if path == Path::new("/etc") {
        Path::new("private/etc")
    } else {
        return false;
    };
    target == expected
        || target
            .strip_prefix("/")
            .is_ok_and(|target| target == expected)
}

/// Largest regular file fingerprinted whole for one approval snapshot (8 MiB).
pub const EDITOR_TARGET_DIGEST_MAX_BYTES: u64 = 8 * 1024 * 1024;

/// Content state of one approval target as an approval captured it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EditorTargetState {
    /// No entry of any kind exists at the captured name.
    Absent,
    /// A regular file whose bytes hash to this SHA-256 digest.
    Digest(String),
    /// An entry that is not a regular file, so no edit of its text applies.
    NotAFile,
    /// Content the snapshot could not verify: an unreadable file, or one too
    /// large to fingerprint whole.
    Unverifiable,
}

/// What one approval captured about a file an edit will change: where a link
/// at the name points, and what opens through the name.
///
/// Before an approved edit applies, the target is captured again and compared
/// with this snapshot; any difference refuses the edit fail-closed instead of
/// overwriting a file that moved under the approval.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EditorTargetSnapshot {
    link_target: Option<PathBuf>,
    state: EditorTargetState,
}

impl EditorTargetSnapshot {
    /// Where a symbolic link at the captured name points, if it is one.
    #[must_use]
    pub fn link_target(&self) -> Option<&Path> {
        self.link_target.as_deref()
    }

    /// The captured content state.
    #[must_use]
    pub const fn state(&self) -> &EditorTargetState {
        &self.state
    }

    /// Whether `other` captured the same verifiable on-disk state as `self`.
    ///
    /// Fail-closed: an [`EditorTargetState::Unverifiable`] capture can never
    /// pass for another one, not even for an identical snapshot of itself.
    /// What could not be read then cannot be proven to be what opens now, so
    /// the comparison refuses instead of waving the target through.
    #[must_use]
    pub fn verifiably_equal(&self, other: &Self) -> bool {
        self.state != EditorTargetState::Unverifiable
            && other.state != EditorTargetState::Unverifiable
            && self == other
    }
}

/// Capture what is on disk now at `target`, for an approval to compare against
/// before it applies.
///
/// A link counts twice, the way an edit meets it: by the name it points at and
/// by what opens through it. Content too large to fingerprint whole, or
/// unreadable, captures as [`EditorTargetState::Unverifiable`], so a later
/// readable capture can never pass for the same state.
#[must_use]
pub fn capture_editor_target(target: &Path) -> EditorTargetSnapshot {
    let link_target = match std::fs::symlink_metadata(target) {
        Ok(metadata) if metadata.file_type().is_symlink() => std::fs::read_link(target).ok(),
        _ => None,
    };
    EditorTargetSnapshot {
        link_target,
        state: opened_target_state(target),
    }
}

/// Whether `target` still matches the state an approval captured.
///
/// Fail-closed: a capture that could not be verified then, or a target that
/// cannot be verified now, never counts as unchanged.
#[must_use]
pub fn editor_target_unchanged(target: &Path, snapshot: &EditorTargetSnapshot) -> bool {
    capture_editor_target(target).verifiably_equal(snapshot)
}

/// The content state of what opens at `target`, links followed.
fn opened_target_state(target: &Path) -> EditorTargetState {
    let metadata = match std::fs::metadata(target) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return EditorTargetState::Absent;
        }
        Err(_) => return EditorTargetState::Unverifiable,
    };
    if !metadata.is_file() {
        return EditorTargetState::NotAFile;
    }
    if metadata.len() > EDITOR_TARGET_DIGEST_MAX_BYTES {
        return EditorTargetState::Unverifiable;
    }
    let Ok(file) = std::fs::File::open(target) else {
        return EditorTargetState::Unverifiable;
    };
    let mut bytes = Vec::new();
    let limit = EDITOR_TARGET_DIGEST_MAX_BYTES.saturating_add(1);
    if file.take(limit).read_to_end(&mut bytes).is_err() {
        return EditorTargetState::Unverifiable;
    }
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > EDITOR_TARGET_DIGEST_MAX_BYTES {
        return EditorTargetState::Unverifiable;
    }
    EditorTargetState::Digest(Redactor::sha256_hex(&bytes))
}

#[cfg(all(unix, not(target_os = "linux")))]
mod unix_save {
    use std::fs::{File, Permissions};
    use std::os::fd::OwnedFd;
    use std::os::unix::fs::{MetadataExt, PermissionsExt, fchown};

    use super::{Path, PathPolicy, io};

    #[derive(Debug, Clone, Copy)]
    struct PreservedMetadata {
        mode: u32,
        uid: u32,
        gid: u32,
    }

    pub(super) fn save(target: &Path, bytes: &[u8]) -> io::Result<bool> {
        let leaf = target
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "editor save target needs a valid UTF-8 file name",
                )
            })?;
        let directory = open_target_directory(target)?;
        let existing = PathPolicy::open_regular_read_in_dir(&directory, leaf)?;
        let preserved = existing
            .as_ref()
            .map(File::metadata)
            .transpose()?
            .map(|metadata| PreservedMetadata {
                mode: metadata.mode() & 0o7_777,
                uid: metadata.uid(),
                gid: metadata.gid(),
            });
        let final_mode = preserved.map_or(0o644, |metadata| metadata.mode);

        PathPolicy::write_atomic_in_dir(&directory, leaf, bytes)?;
        if let Ok(Some(committed)) = PathPolicy::open_regular_read_in_dir(&directory, leaf) {
            restore_committed_metadata(&committed, preserved, final_mode);
        }
        Ok(false)
    }

    #[cfg(target_os = "macos")]
    fn normalize_macos_trusted_os_prefix(path: &Path) -> io::Result<std::path::PathBuf> {
        for (prefix, private_prefix) in [
            ("/var", "/private/var"),
            ("/tmp", "/private/tmp"),
            ("/etc", "/private/etc"),
        ] {
            let prefix = Path::new(prefix);
            let Ok(suffix) = path.strip_prefix(prefix) else {
                continue;
            };
            let metadata = std::fs::symlink_metadata(prefix)?;
            if !metadata.file_type().is_symlink() {
                return Ok(path.to_path_buf());
            }
            let target = std::fs::read_link(prefix)?;
            if super::is_macos_trusted_os_symlink(prefix, &target) {
                return Ok(Path::new(private_prefix).join(suffix));
            }
            return Ok(path.to_path_buf());
        }
        Ok(path.to_path_buf())
    }

    fn open_target_directory(target: &Path) -> io::Result<OwnedFd> {
        let parent = super::editor_target_parent(target);
        let parent = {
            #[cfg(target_os = "macos")]
            {
                normalize_macos_trusted_os_prefix(parent)?
            }
            #[cfg(not(target_os = "macos"))]
            {
                parent.to_path_buf()
            }
        };
        let (policy, relative_parent) = if parent.is_absolute() {
            (
                PathPolicy::new("/").map_err(super::hermes_error_to_io)?,
                parent.strip_prefix("/").map_err(io::Error::other)?,
            )
        } else {
            (
                PathPolicy::new(std::env::current_dir()?).map_err(super::hermes_error_to_io)?,
                parent.as_path(),
            )
        };
        let (directory, _) = policy
            .open_dir(relative_parent)
            .map_err(super::hermes_error_to_io)?;
        Ok(directory)
    }

    fn restore_committed_metadata(
        file: &File,
        preserved: Option<PreservedMetadata>,
        final_mode: u32,
    ) {
        if let Some(metadata) = preserved {
            let _ = fchown(file, Some(metadata.uid), Some(metadata.gid));
        }
        let _ = file.set_permissions(Permissions::from_mode(final_mode));
    }
}

/// The driver and opaque tab owner selected for one browser execution.
#[derive(Clone, PartialEq, Eq)]
pub struct BrowserTabRoute {
    driver_name: String,
    tab_owner: Option<String>,
    record_owner_on_driver: bool,
}

impl fmt::Debug for BrowserTabRoute {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BrowserTabRoute")
            .field("driver_name", &self.driver_name)
            .field("tab_owner", &self.tab_owner.as_ref().map(|_| "<redacted>"))
            .field("record_owner_on_driver", &self.record_owner_on_driver)
            .finish()
    }
}

impl BrowserTabRoute {
    /// Shared or named driver process selected for the call.
    #[must_use]
    pub fn driver_name(&self) -> &str {
        &self.driver_name
    }

    /// Opaque tab owner to export to the harness, if one is needed.
    #[must_use]
    pub fn tab_owner(&self) -> Option<&str> {
        self.tab_owner.as_deref()
    }

    /// Whether teardown bookkeeping should retain this owner on the driver.
    #[must_use]
    pub const fn record_owner_on_driver(&self) -> bool {
        self.record_owner_on_driver
    }
}

/// Errors in an explicitly named browser session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrowserSessionNameError {
    reason: &'static str,
}

impl fmt::Display for BrowserSessionNameError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.reason)
    }
}

impl std::error::Error for BrowserSessionNameError {}

/// Allocate a tab without retaining per-conversation state on a shared driver.
///
/// An unnamed call uses the stable session id before the per-turn task id. The
/// owner is a truncated SHA-256 digest so conversation identifiers never become
/// visible in a page title. Named sessions deliberately share their owner across
/// parent and child conversations. An API client keeps its tab by supplying the
/// same session id (for example, its session-key header) on every request.
pub fn browser_tab_route(
    explicit_session: Option<&str>,
    session_id: Option<&str>,
    task_id: Option<&str>,
) -> Result<BrowserTabRoute, BrowserSessionNameError> {
    if let Some(session) = explicit_session.filter(|session| !session.is_empty()) {
        validate_browser_session_name(session)?;
        return Ok(BrowserTabRoute {
            driver_name: session.to_owned(),
            tab_owner: Some(session.to_owned()),
            record_owner_on_driver: true,
        });
    }
    let conversation = session_id
        .filter(|value| !value.is_empty())
        .or_else(|| task_id.filter(|value| !value.is_empty()));
    Ok(BrowserTabRoute {
        driver_name: "default".to_owned(),
        tab_owner: conversation.map(hash_tab_owner),
        record_owner_on_driver: false,
    })
}

fn validate_browser_session_name(session: &str) -> Result<(), BrowserSessionNameError> {
    let mut bytes = session.bytes();
    let valid = (1..=64).contains(&session.len())
        && bytes
            .next()
            .is_some_and(|byte| byte.is_ascii_alphanumeric())
        && bytes.all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'));
    if valid {
        Ok(())
    } else {
        Err(BrowserSessionNameError {
            reason: "browser session names need 1-64 ASCII letters, digits, dashes, or underscores and must start with a letter or digit",
        })
    }
}

fn hash_tab_owner(conversation: &str) -> String {
    let digest = Sha256::digest(conversation.as_bytes());
    let mut owner = String::with_capacity(20);
    for byte in digest.iter().take(10) {
        use std::fmt::Write as _;
        let _ = write!(owner, "{byte:02x}");
    }
    owner
}

/// Connection and profile owning a chat. Session ids are not unique outside it.
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SessionOwner {
    connection: String,
    profile: String,
}

impl SessionOwner {
    /// Capture the owner from the row the user clicked.
    #[must_use]
    pub fn new(connection: impl Into<String>, profile: impl Into<String>) -> Self {
        Self {
            connection: connection.into(),
            profile: profile.into(),
        }
    }

    /// Selected connection identifier.
    #[must_use]
    pub fn connection(&self) -> &str {
        &self.connection
    }

    /// Selected profile identifier.
    #[must_use]
    pub fn profile(&self) -> &str {
        &self.profile
    }
}

impl fmt::Debug for SessionOwner {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SessionOwner")
            .field("connection", &"<redacted>")
            .field("profile", &"<redacted>")
            .finish()
    }
}

/// One chat permanently scoped to the connection and profile that supplied it.
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ScopedChat {
    owner: SessionOwner,
    session_id: String,
}

impl ScopedChat {
    /// Construct the immutable destination of pin mutations.
    #[must_use]
    pub fn new(owner: SessionOwner, session_id: impl Into<String>) -> Self {
        Self {
            owner,
            session_id: session_id.into(),
        }
    }

    /// Owner captured from the clicked row.
    #[must_use]
    pub const fn owner(&self) -> &SessionOwner {
        &self.owner
    }

    /// Session id, unique only inside [`Self::owner`].
    #[must_use]
    pub fn session_id(&self) -> &str {
        &self.session_id
    }
}

impl fmt::Debug for ScopedChat {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ScopedChat")
            .field("owner", &self.owner)
            .field("session_id", &"<redacted>")
            .finish()
    }
}

/// Revision fence read immediately before one mutation attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionRevision {
    /// Runtime row revision.
    pub revision: u64,
    /// Runtime process generation.
    pub generation: u64,
}

/// Fresh request identity and precondition sent with one attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionMutationIdentity {
    /// Unique per attempt, never replayed after a conflict.
    pub request_id: String,
    /// Expected runtime row revision.
    pub expected_revision: u64,
    /// Expected runtime process generation.
    pub expected_generation: u64,
}

/// Number of additional reads and writes allowed for a bare pin mutation.
pub const STALE_PRECONDITION_RETRIES: usize = 2;

/// Immutable user intent for a pin toggle.
#[derive(Clone)]
pub struct PinWriteRequest {
    chat: ScopedChat,
    pinned: bool,
}

impl PinWriteRequest {
    /// Capture the exact row and flag from a click.
    #[must_use]
    pub const fn new(chat: ScopedChat, pinned: bool) -> Self {
        Self { chat, pinned }
    }

    /// Immutable mutation destination.
    #[must_use]
    pub const fn chat(&self) -> &ScopedChat {
        &self.chat
    }

    /// Requested pinned state.
    #[must_use]
    pub const fn pinned(&self) -> bool {
        self.pinned
    }
}

impl fmt::Debug for PinWriteRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PinWriteRequest")
            .field("chat", &self.chat)
            .field("pinned", &self.pinned)
            .finish()
    }
}

/// Whether a payload is exactly one real boolean `pinned` field.
///
/// Archive/update payloads that also carry `pinned` must not receive pin retry
/// semantics because replaying the whole payload could be destructive.
#[must_use]
pub fn is_pin_only_mutation(field_names: &[&str], pinned: Option<bool>) -> bool {
    field_names.len() == 1 && field_names.first() == Some(&"pinned") && pinned.is_some()
}

/// Only a definite stale precondition is safe to retry. Network failures are
/// ambiguous because the original write may already have committed.
#[must_use]
pub fn is_stale_precondition_rejection(error: &str) -> bool {
    error.contains("revision_conflict") || error.contains("stale_generation")
}

/// A pin write ended without applying an older intent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinWriteSuperseded;

impl fmt::Display for PinWriteSuperseded {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("session_mutation_superseded")
    }
}

impl std::error::Error for PinWriteSuperseded {}

/// Terminal outcome of a fenced pin write.
#[derive(Debug)]
pub enum PinWriteError<E> {
    /// A newer click replaced this intent before a retry could commit.
    Superseded,
    /// Snapshot read or backend write failed.
    Backend(E),
}

impl<E: fmt::Display> fmt::Display for PinWriteError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Superseded => formatter.write_str("session_mutation_superseded"),
            Self::Backend(error) => error.fmt(formatter),
        }
    }
}

impl<E: fmt::Debug + fmt::Display> std::error::Error for PinWriteError<E> {}

/// Run a bare pin write with fresh, owner-scoped fences on definite conflicts.
///
/// The attempt budget is `1 + STALE_PRECONDITION_RETRIES`. Each retry re-reads
/// the snapshot and mints a new request id. `still_current` is checked both
/// before a retry and again after its read, closing the window where a newer
/// unpin could commit while the older pin's snapshot was in flight.
pub fn write_pin_fenced<T, E, R, S, C>(
    request: &PinWriteRequest,
    mut read: R,
    mut send: S,
    mut still_current: C,
) -> Result<T, PinWriteError<E>>
where
    E: fmt::Display,
    R: FnMut(&ScopedChat) -> Result<SessionRevision, E>,
    S: FnMut(&ScopedChat, &SessionMutationIdentity, bool) -> Result<T, E>,
    C: FnMut() -> bool,
{
    let mut remaining = STALE_PRECONDITION_RETRIES;
    let mut is_retry = false;
    loop {
        let revision = read(request.chat()).map_err(PinWriteError::Backend)?;
        if is_retry && !still_current() {
            return Err(PinWriteError::Superseded);
        }
        let identity = SessionMutationIdentity {
            request_id: Uuid::new_v4().simple().to_string(),
            expected_revision: revision.revision,
            expected_generation: revision.generation,
        };
        match send(request.chat(), &identity, request.pinned()) {
            Ok(result) => return Ok(result),
            Err(error) if remaining > 0 && is_stale_precondition_rejection(&error.to_string()) => {
                if !still_current() {
                    return Err(PinWriteError::Superseded);
                }
                remaining -= 1;
                is_retry = true;
            }
            Err(error) => return Err(PinWriteError::Backend(error)),
        }
    }
}

#[derive(Clone)]
struct PendingPinIntent {
    ticket_id: String,
}

/// A handle proving whether one click is still the latest intent for its owner.
#[derive(Clone)]
pub struct PinTicket {
    chat: ScopedChat,
    ticket_id: String,
    pinned: bool,
}

impl fmt::Debug for PinTicket {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PinTicket")
            .field("chat", &self.chat)
            .field("ticket_id", &"<redacted>")
            .field("pinned", &self.pinned)
            .finish()
    }
}

impl PinTicket {
    /// Requested pinned state, suitable as a retry gate closure input.
    #[must_use]
    pub const fn pinned(&self) -> bool {
        self.pinned
    }
}

/// In-memory pending intents keyed by `(connection, profile, session id)`.
#[derive(Default)]
pub struct PinWriteJournal {
    pending: HashMap<ScopedChat, PendingPinIntent>,
}

impl fmt::Debug for PinWriteJournal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PinWriteJournal")
            .field("pending_count", &self.pending.len())
            .finish_non_exhaustive()
    }
}

impl PinWriteJournal {
    /// Create an empty owner-qualified journal.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a click as the latest word for only this exact owner-qualified chat.
    pub fn begin(&mut self, chat: ScopedChat, pinned: bool) -> PinTicket {
        let ticket_id = Uuid::new_v4().simple().to_string();
        self.pending.insert(
            chat.clone(),
            PendingPinIntent {
                ticket_id: ticket_id.clone(),
            },
        );
        PinTicket {
            chat,
            ticket_id,
            pinned,
        }
    }

    /// Whether this ticket may still re-fence and replay its intent.
    #[must_use]
    pub fn is_current(&self, ticket: &PinTicket) -> bool {
        self.pending
            .get(&ticket.chat)
            .is_some_and(|intent| intent.ticket_id == ticket.ticket_id)
    }

    /// Settle only the same intent; a late completion cannot evict a newer click.
    pub fn settle(&mut self, ticket: &PinTicket) {
        if self.is_current(ticket) {
            self.pending.remove(&ticket.chat);
        }
    }

    /// Pending count, with no same-id cross-profile accounting.
    #[must_use]
    pub fn len(&self) -> usize {
        self.pending.len()
    }

    /// Whether no writes are pending.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }
}

/// Git worktree metadata whose presence means an operation is still in
/// progress, so discarding every change could destroy its state.
const GIT_IN_PROGRESS_MARKERS: [&str; 6] = [
    "MERGE_HEAD",
    "CHERRY_PICK_HEAD",
    "REVERT_HEAD",
    "rebase-merge",
    "rebase-apply",
    "sequencer",
];

/// Pathspec characters at most passed to one `git clean -fdx` (8,000), so a
/// long list of staged additions stays within a platform's command line.
const CLEAN_BATCH_MAX_CHARS: usize = 8_000;

/// Wall-clock budget for one git command of a review revert.
const REVIEW_REVERT_GIT_TIMEOUT: Duration = Duration::from_secs(60);

/// Characters at most reported from one failed git command's standard error.
const MAX_REVERT_STDERR_CHARS: usize = 500;

/// What one review revert changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReviewRevertOutcome {
    /// Paths the index held for the selection before the revert unstaged them.
    pub unstaged_paths: usize,
    /// Previously staged additions that an ignore rule matched and that were
    /// removed from disk.
    pub removed_ignored_additions: usize,
    /// Rename sources whose staged deletion the revert undid.
    pub restored_rename_sources: usize,
}

/// Why a review revert refused or failed. Nothing is reported as reverted.
#[derive(Debug, Error)]
pub enum ReviewRevertError {
    /// The selected row was blank or contained a NUL byte.
    #[error("the revert selection must be a non-empty path")]
    InvalidSelection,
    /// A merge, rebase, cherry-pick, or revert is in progress.
    #[error(
        "Cannot revert all changes while a git merge, rebase, cherry-pick, or revert is in progress"
    )]
    OperationInProgress,
    /// A file or symbolic link occupies the parent directory of a rename
    /// source, so restoring it would replace that entry.
    #[error("Cannot restore renamed source \"{path}\": path parent is obstructed")]
    ObstructedRenameSource {
        /// Rename source whose parent directory cannot hold it.
        path: String,
    },
    /// Git could not be started.
    #[error("git is not available: {source}")]
    GitUnavailable {
        /// Startup failure reported by the operating system.
        #[source]
        source: io::Error,
    },
    /// Git exited non-zero.
    #[error("git {command} failed with {status}: {message}")]
    GitFailed {
        /// Git subcommand that failed.
        command: String,
        /// Exit status git reported.
        status: String,
        /// Redacted standard error, or a note that git printed none.
        message: String,
    },
    /// A git command did not finish inside the revert budget.
    #[error("git {command} timed out")]
    TimedOut {
        /// Git subcommand that did not finish.
        command: String,
    },
    /// A filesystem inspection failed.
    #[error("{action}: {source}")]
    Inspect {
        /// What the inspection was for.
        action: &'static str,
        /// Error the operating system reported.
        #[source]
        source: io::Error,
    },
}

/// One staged rename pair, as `git diff --cached --name-status -M` reports it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct StagedRename {
    source: OsString,
    destination: OsString,
}

/// What a revert needs to know before it mutates the repository.
struct RevertPlan {
    /// `--` followed by the pathspec the revert is limited to.
    target: Vec<OsString>,
    /// Paths the index held for that pathspec before the revert.
    staged_before: Vec<OsString>,
    /// Sources of the staged renames whose destinations the revert removes.
    rename_sources: Vec<OsString>,
    /// Absolute path of the repository's work tree.
    top: PathBuf,
}

/// Discard uncommitted changes in the repository at `cwd` back to the
/// committed state.
///
/// `file_path` selects one Review row by its path from the repository root;
/// `None` discards every change in the repository, which is refused while a
/// merge, rebase, cherry-pick, or revert is in progress.
///
/// The selection is literal, so a row named `a[1].txt` never also discards
/// `a1.txt`, and it is anchored at the repository root, so a row selected from
/// a subdirectory still names the file the listing showed. Staged paths are
/// unstaged first, because `git checkout` cannot restore a staged new file and
/// `git clean` skips whatever the index holds; the paths the index still holds
/// are then restored from `HEAD` and untracked files inside the selection are
/// removed. A staged new file that an ignore rule matched (force-added) is
/// removed as well, while unrelated ignored files and a directory replacing a
/// previously staged file are kept. Both ends of a staged rename are restored,
/// and a recreated source file is never overwritten.
///
/// Every non-zero git exit fails the revert instead of reporting success.
pub async fn review_revert(
    cwd: &Path,
    file_path: Option<&str>,
) -> Result<ReviewRevertOutcome, ReviewRevertError> {
    let file_path = match file_path {
        Some(path) if path.trim().is_empty() || path.contains('\0') => {
            return Err(ReviewRevertError::InvalidSelection);
        }
        Some(path) => Some(path),
        None => None,
    };
    let plan = plan_revert(cwd, file_path).await?;
    apply_revert(cwd, &plan).await
}

/// Collect the index state and rename pairs a revert needs, before anything is
/// modified, and refuse a revert whose plan cannot be completed.
async fn plan_revert(cwd: &Path, file_path: Option<&str>) -> Result<RevertPlan, ReviewRevertError> {
    if file_path.is_none() {
        assert_no_git_operation_in_progress(cwd).await?;
    }
    // Literal and top-anchored: Review rows carry repository-root paths, and a
    // row named `a[1].txt` must never also discard `a1.txt`.
    let target = revert_target(file_path);
    let staged_before = list_index_paths(cwd, &target).await?;
    let staged_set: HashSet<OsString> = staged_before.iter().cloned().collect();
    let rename_sources = staged_rename_sources(cwd, file_path, &staged_set).await?;
    let top = if rename_sources.is_empty() && staged_before.is_empty() {
        cwd.to_path_buf()
    } else {
        let output = run_git(
            cwd,
            "rev-parse",
            &revert_args(&["rev-parse", "--show-toplevel"]),
        )
        .await?;
        let top = git_path(strip_line_end(&output));
        if top.is_empty() {
            cwd.to_path_buf()
        } else {
            PathBuf::from(top)
        }
    };
    assert_rename_sources_unobstructed(&top, &rename_sources, &staged_set)?;
    Ok(RevertPlan {
        target,
        staged_before,
        rename_sources,
        top,
    })
}

/// Unstage, restore, and clean the selection, then repair the rename pairs.
async fn apply_revert(
    cwd: &Path,
    plan: &RevertPlan,
) -> Result<ReviewRevertOutcome, ReviewRevertError> {
    // Unstage first: `checkout` cannot restore a staged new file (it is not
    // in HEAD) and `clean` skips whatever the index holds, so reverting one
    // did nothing. A repository without commits just ends with an empty index.
    let mut reset = revert_args(&["reset", "-q"]);
    reset.extend_from_slice(&plan.target);
    run_git(cwd, "reset", &reset).await?;
    // Only paths the index now holds (i.e. HEAD has) can be restored; a new
    // file is left for `clean` to remove.
    let tracked_after = list_index_paths(cwd, &plan.target).await?;
    if !tracked_after.is_empty() {
        let mut checkout = revert_args(&["checkout", "HEAD"]);
        checkout.extend_from_slice(&plan.target);
        run_git(cwd, "checkout", &checkout).await?;
    }
    let mut clean = revert_args(&["clean", "-fd"]);
    clean.extend_from_slice(&plan.target);
    run_git(cwd, "clean", &clean).await?;

    // A force-added (`git add -f`) staged new file matches `.gitignore`, so
    // plain `clean -fd` leaves it on disk after reset. Remove only those exact
    // staged additions, without touching unrelated ignored files, and only
    // while a non-directory entry still sits at the path: a replacement
    // directory must keep the ignored files inside it.
    let tracked_after: HashSet<OsString> = tracked_after.into_iter().collect();
    let mut remaining_additions = Vec::new();
    for entry in &plan.staged_before {
        if tracked_after.contains(entry) {
            continue;
        }
        match std::fs::symlink_metadata(plan.top.join(entry)) {
            Ok(metadata) if !metadata.is_dir() => {
                remaining_additions.push(top_literal_pathspec(entry));
            }
            Ok(_) => {}
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
                ) => {}
            Err(source) => {
                return Err(ReviewRevertError::Inspect {
                    action: "inspect staged addition",
                    source,
                });
            }
        }
    }
    for batch in batch_pathspecs(&remaining_additions, CLEAN_BATCH_MAX_CHARS) {
        let mut clean = revert_args(&["clean", "-fdx", "--"]);
        clean.extend_from_slice(&batch);
        run_git(cwd, "clean", &clean).await?;
    }

    // Restore the source end of any staged rename pair so reverting the renamed
    // destination never leaves the original staged as deleted. Existence is
    // checked after `clean` removed the destination, which handles case-only
    // renames on both case-insensitive and case-sensitive filesystems as well
    // as recreated files, hardlinks, and symlinks: any distinct entry still on
    // disk is preserved.
    for source in &plan.rename_sources {
        let mut reset = revert_args(&["reset", "-q", "HEAD", "--"]);
        reset.push(top_literal_pathspec(source));
        run_git(cwd, "reset", &reset).await?;
        if !entry_exists_on_disk(&plan.top.join(source))? {
            let mut checkout = revert_args(&["checkout", "HEAD", "--"]);
            checkout.push(top_literal_pathspec(source));
            run_git(cwd, "checkout", &checkout).await?;
        }
    }
    Ok(ReviewRevertOutcome {
        unstaged_paths: plan.staged_before.len(),
        removed_ignored_additions: remaining_additions.len(),
        restored_rename_sources: plan.rename_sources.len(),
    })
}

/// Refuse a full revert while git holds state for an operation in progress.
async fn assert_no_git_operation_in_progress(cwd: &Path) -> Result<(), ReviewRevertError> {
    for marker in GIT_IN_PROGRESS_MARKERS {
        let output = run_git(
            cwd,
            "rev-parse",
            &revert_args(&["rev-parse", "--git-path", marker]),
        )
        .await?;
        let raw = git_path(strip_line_end(&output));
        if raw.is_empty() {
            continue;
        }
        let full = if Path::new(&raw).is_absolute() {
            PathBuf::from(raw)
        } else {
            cwd.join(raw)
        };
        if full.exists() {
            return Err(ReviewRevertError::OperationInProgress);
        }
    }
    Ok(())
}

/// Sources of the staged renames whose destinations the revert removes.
///
/// A single-row revert restores the rename that ends at that row; a full
/// revert restores every rename ending at a path the index held. Only the
/// index is compared, so no working-tree clean filter runs.
async fn staged_rename_sources(
    cwd: &Path,
    file_path: Option<&str>,
    staged: &HashSet<OsString>,
) -> Result<Vec<OsString>, ReviewRevertError> {
    let raw = run_git(
        cwd,
        "diff",
        &revert_args(&[
            "diff",
            "--cached",
            "--no-relative",
            "--name-status",
            "-M",
            "-z",
        ]),
    )
    .await?;
    let selected = file_path.map(OsStr::new);
    Ok(parse_diff_cached_renames(&raw)
        .into_iter()
        .filter(|rename| match selected {
            Some(path) => rename.destination.as_os_str() == path,
            None => staged.contains(&rename.destination),
        })
        .map(|rename| rename.source)
        .collect())
}

/// Refuse a rename source whose parent directory cannot receive it.
///
/// Every parent of `source` is inspected from the work tree root down, without
/// following symbolic links: one that is a file or a link would be replaced by
/// the restore. A parent that is itself a staged destination is never
/// inspected, because the revert removes it first, and a missing parent ends
/// the walk, because nothing can exist below it.
fn assert_rename_sources_unobstructed(
    top: &Path,
    sources: &[OsString],
    selected: &HashSet<OsString>,
) -> Result<(), ReviewRevertError> {
    for source in sources {
        let mut parents: Vec<&Path> = Path::new(source).ancestors().skip(1).collect();
        parents.reverse();
        for parent in parents {
            if selected.contains(parent.as_os_str()) {
                break;
            }
            match std::fs::symlink_metadata(top.join(parent)) {
                Ok(metadata) if !metadata.is_dir() => {
                    return Err(ReviewRevertError::ObstructedRenameSource {
                        path: source.to_string_lossy().into_owned(),
                    });
                }
                Ok(_) => {}
                Err(error) if error.kind() == io::ErrorKind::NotFound => break,
                Err(source_error) => {
                    return Err(ReviewRevertError::Inspect {
                        action: "inspect rename source parent",
                        source: source_error,
                    });
                }
            }
        }
    }
    Ok(())
}

/// Whether any entry, including a link, exists at `path` without following it.
fn entry_exists_on_disk(path: &Path) -> Result<bool, ReviewRevertError> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(source) => Err(ReviewRevertError::Inspect {
            action: "inspect renamed source",
            source,
        }),
    }
}

/// The paths the index holds for one pathspec, in index order.
async fn list_index_paths(
    cwd: &Path,
    target: &[OsString],
) -> Result<Vec<OsString>, ReviewRevertError> {
    let mut list = revert_args(&["ls-files", "--full-name", "-z"]);
    list.extend_from_slice(target);
    let output = run_git(cwd, "ls-files", &list).await?;
    Ok(split_nul_paths(&output))
}

/// Parse `git diff --cached --name-status -M -z` output into its rename pairs.
///
/// A record starting with `R` or `C` is followed by the source and the
/// destination; copies are skipped, because only a rename stages the removal
/// of its source. Truncated trailing records yield no pair.
fn parse_diff_cached_renames(raw: &[u8]) -> Vec<StagedRename> {
    let records: Vec<&[u8]> = raw.split(|&byte| byte == 0).collect();
    let mut pairs = Vec::new();
    let mut index = 0;
    while index < records.len() {
        let status = records[index];
        index += 1;
        if status.is_empty() {
            continue;
        }
        if status.starts_with(b"R") || status.starts_with(b"C") {
            let source = records.get(index).copied().unwrap_or(&[]);
            let destination = records.get(index + 1).copied().unwrap_or(&[]);
            index += 2;
            if status.starts_with(b"R") && !source.is_empty() && !destination.is_empty() {
                pairs.push(StagedRename {
                    source: git_path(source),
                    destination: git_path(destination),
                });
            }
        } else {
            index += 1;
        }
    }
    pairs
}

/// Split pathspecs into batches of at most `max_chars` characters, counting
/// one separator per pathspec. A pathspec longer than the budget on its own
/// forms a batch by itself, so nothing is ever dropped.
fn batch_pathspecs(pathspecs: &[OsString], max_chars: usize) -> Vec<Vec<OsString>> {
    let mut batches: Vec<Vec<OsString>> = Vec::new();
    let mut current: Vec<OsString> = Vec::new();
    let mut chars = 0_usize;
    for pathspec in pathspecs {
        let cost = pathspec.to_string_lossy().chars().count() + 1;
        if !current.is_empty() && chars + cost > max_chars {
            batches.push(std::mem::take(&mut current));
            chars = 0;
        }
        current.push(pathspec.clone());
        chars += cost;
    }
    if !current.is_empty() {
        batches.push(current);
    }
    batches
}

/// `--` followed by the revert's pathspec: the selected row, anchored at the
/// work tree root and matched literally, or the whole work tree.
fn revert_target(file_path: Option<&str>) -> Vec<OsString> {
    let pathspec = match file_path {
        Some(path) => top_literal_pathspec(OsStr::new(path)),
        None => OsString::from("."),
    };
    vec![OsString::from("--"), pathspec]
}

/// A pathspec that matches `path` exactly, from the work tree root whatever
/// the current directory is and whatever wildcard characters `path` holds.
fn top_literal_pathspec(path: &OsStr) -> OsString {
    let mut pathspec = OsString::from(":(top,literal)");
    pathspec.push(path);
    pathspec
}

fn revert_args(items: &[&str]) -> Vec<OsString> {
    items.iter().copied().map(OsString::from).collect()
}

/// Decode one NUL-delimited git path: raw bytes on Unix, UTF-8 elsewhere.
fn git_path(bytes: &[u8]) -> OsString {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStringExt;
        OsString::from_vec(bytes.to_vec())
    }
    #[cfg(not(unix))]
    {
        OsString::from(String::from_utf8_lossy(bytes).into_owned())
    }
}

fn split_nul_paths(output: &[u8]) -> Vec<OsString> {
    output
        .split(|&byte| byte == 0)
        .filter(|entry| !entry.is_empty())
        .map(git_path)
        .collect()
}

fn strip_line_end(mut bytes: &[u8]) -> &[u8] {
    while bytes
        .last()
        .is_some_and(|byte| matches!(byte, b'\n' | b'\r'))
    {
        bytes = &bytes[..bytes.len() - 1];
    }
    bytes
}

/// Run one git command in `cwd`, returning its standard output.
///
/// A command that exits non-zero fails with the exit status and the redacted
/// standard error; one that exceeds the revert budget is killed.
async fn run_git(cwd: &Path, label: &str, args: &[OsString]) -> Result<Vec<u8>, ReviewRevertError> {
    let output = tokio::process::Command::new("git")
        .args(args)
        .current_dir(cwd)
        .kill_on_drop(true)
        .output();
    let output = match tokio::time::timeout(REVIEW_REVERT_GIT_TIMEOUT, output).await {
        Ok(Ok(output)) => output,
        Ok(Err(source)) => return Err(ReviewRevertError::GitUnavailable { source }),
        Err(_) => {
            return Err(ReviewRevertError::TimedOut {
                command: label.to_owned(),
            });
        }
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let redacted = Redactor::redact_text(stderr.trim(), None);
        let clipped: String = redacted.chars().take(MAX_REVERT_STDERR_CHARS).collect();
        let message = if clipped.is_empty() {
            "git printed no diagnostic".to_owned()
        } else {
            clipped
        };
        return Err(ReviewRevertError::GitFailed {
            command: label.to_owned(),
            status: output.status.to_string(),
            message,
        });
    }
    Ok(output.stdout)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::assert_is_empty
)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;

    #[test]
    fn macos_trusted_os_symlinks_require_exact_paths_and_targets() {
        for (alias, target) in [
            ("/var", "private/var"),
            ("/tmp", "private/tmp"),
            ("/etc", "private/etc"),
        ] {
            assert!(is_macos_trusted_os_symlink(
                Path::new(alias),
                Path::new(target)
            ));
            assert!(is_macos_trusted_os_symlink(
                Path::new(alias),
                Path::new(&format!("/{target}"))
            ));
        }
        for (path, target) in [
            ("/var/evil", "private/var"),
            ("/tmp/link", "private/tmp"),
            ("/var", "private/tmp"),
            ("/etc", "/private/etc/child"),
        ] {
            assert!(!is_macos_trusted_os_symlink(
                Path::new(path),
                Path::new(target)
            ));
        }
    }

    #[cfg(all(unix, target_os = "linux"))]
    #[test]
    fn editor_save_replaces_leaf_symlink_without_touching_its_target() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        let pinned = directory.path().join("pinned");
        let outside = directory.path().join("outside");
        std::fs::create_dir(&pinned).unwrap();
        std::fs::create_dir(&outside).unwrap();
        let secret = outside.join("note.txt");
        std::fs::write(&secret, "outside").unwrap();
        let leaf = pinned.join("note.txt");
        symlink(&secret, &leaf).unwrap();

        let outcome = save_text_in_pinned_folder(&leaf, "edited").unwrap();
        assert_eq!(outcome.bytes_written, 6);
        assert!(!outcome.rewrote_in_place);
        assert_eq!(std::fs::read_to_string(&leaf).unwrap(), "edited");
        assert_eq!(std::fs::read_to_string(&secret).unwrap(), "outside");
        assert!(!std::fs::symlink_metadata(&leaf).unwrap().is_symlink());
    }

    #[cfg(all(unix, target_os = "linux"))]
    #[test]
    fn editor_save_refuses_an_ancestor_symlink_escape() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        let workspace = directory.path().join("workspace");
        let outside = directory.path().join("outside");
        std::fs::create_dir(&workspace).unwrap();
        std::fs::create_dir(&outside).unwrap();
        let outside_file = outside.join("note.txt");
        std::fs::write(&outside_file, "outside").unwrap();
        let link = workspace.join("docs");
        symlink(&outside, &link).unwrap();

        let error = save_text_in_pinned_folder(&link.join("note.txt"), "edited").unwrap_err();
        assert!(matches!(
            error.kind(),
            io::ErrorKind::PermissionDenied | io::ErrorKind::InvalidInput
        ));
        assert_eq!(std::fs::read_to_string(&outside_file).unwrap(), "outside");
        assert_eq!(std::fs::read_dir(&outside).unwrap().count(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn editor_save_creates_new_file_then_applies_final_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("note.txt");
        let outcome = save_text_in_pinned_folder(&target, "new text").unwrap();
        assert!(!outcome.rewrote_in_place);
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "new text");
        assert_eq!(
            std::fs::metadata(&target).unwrap().permissions().mode() & 0o7_777,
            0o644
        );
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
    }

    #[cfg(all(unix, target_os = "linux"))]
    #[test]
    fn editor_save_preserves_mode_and_stages_no_public_partial_text() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("note.txt");
        std::fs::write(&target, "old").unwrap();
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o4640)).unwrap();

        let mut staged_mode = None;
        unix_save::save_with_hooks_for_test(
            &target,
            b"new text",
            |from, to| {
                staged_mode = Some(std::fs::metadata(from).unwrap().permissions().mode() & 0o7_777);
                assert_eq!(std::fs::read_to_string(from).unwrap(), "new text");
                std::fs::rename(from, to)
            },
            |file, mode| file.set_permissions(std::fs::Permissions::from_mode(mode)),
        )
        .unwrap();
        assert_eq!(staged_mode, Some(0o600));
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "new text");
        assert_eq!(
            std::fs::metadata(&target).unwrap().permissions().mode() & 0o7_777,
            0o4640
        );
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
    }

    #[cfg(all(unix, target_os = "linux"))]
    #[test]
    fn chmod_eperm_after_a_landed_save_does_not_undo_the_save() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("note.txt");
        std::fs::write(&target, "old").unwrap();
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o640)).unwrap();
        let mut chmod_called = false;
        unix_save::save_with_hooks_for_test(
            &target,
            b"edited",
            |from, to| std::fs::rename(from, to),
            |_file, mode| {
                chmod_called = true;
                assert_eq!(mode, 0o640);
                assert_eq!(std::fs::read_to_string(&target).unwrap(), "edited");
                Err(io::Error::new(io::ErrorKind::PermissionDenied, "not owner"))
            },
        )
        .unwrap();
        assert!(chmod_called);
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "edited");
        assert_eq!(
            std::fs::metadata(&target).unwrap().permissions().mode() & 0o7_777,
            0o600
        );
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
    }

    #[test]
    fn bare_relative_editor_target_uses_the_current_directory() {
        assert_eq!(editor_target_parent(Path::new("note.txt")), Path::new("."));
    }

    #[test]
    fn unnamed_tabs_follow_stable_conversation_and_use_opaque_owners() {
        let first = browser_tab_route(None, Some("chat-a"), Some("turn-1")).unwrap();
        let next_turn = browser_tab_route(None, Some("chat-a"), Some("turn-2")).unwrap();
        let other = browser_tab_route(None, Some("chat-b"), Some("turn-3")).unwrap();
        let task_fallback = browser_tab_route(None, None, Some("turn-3")).unwrap();
        assert_eq!(first.tab_owner(), next_turn.tab_owner());
        assert_ne!(first.tab_owner(), other.tab_owner());
        assert_ne!(first.tab_owner(), task_fallback.tab_owner());
        assert_eq!(first.driver_name(), "default");
        assert_eq!(first.tab_owner().unwrap().len(), 20);
        assert!(
            first
                .tab_owner()
                .unwrap()
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit())
        );
        assert!(!first.tab_owner().unwrap().contains("chat-a"));
        assert!(!first.record_owner_on_driver());
        assert!(!format!("{first:?}").contains("chat-a"));
    }

    #[test]
    fn named_sessions_share_one_tab_and_only_named_sessions_record_owners() {
        let parent = browser_tab_route(Some("shop"), Some("parent"), None).unwrap();
        let child = browser_tab_route(Some("shop"), Some("child"), None).unwrap();
        assert_eq!(parent, child);
        assert_eq!(parent.driver_name(), "shop");
        assert!(parent.record_owner_on_driver());
        assert!(browser_tab_route(Some(""), None, Some("turn")).is_ok());
        for invalid in ["contains space", "a/b", "toolong&", "-session", "_session"] {
            assert!(
                browser_tab_route(Some(invalid), None, None).is_err(),
                "{invalid}"
            );
        }
        let too_long = "x".repeat(65);
        assert!(browser_tab_route(Some(&too_long), None, None).is_err());
    }

    fn chat(connection: &str, profile: &str) -> ScopedChat {
        ScopedChat::new(SessionOwner::new(connection, profile), "same-id")
    }

    #[test]
    fn revision_conflict_re_reads_and_mints_a_fresh_fence() {
        let request = PinWriteRequest::new(chat("local", "default"), false);
        let revisions = Arc::new(Mutex::new(vec![12, 13].into_iter()));
        let mut writes = Vec::new();
        let result = write_pin_fenced(
            &request,
            {
                let revisions = Arc::clone(&revisions);
                move |_| {
                    Ok(SessionRevision {
                        revision: revisions.lock().unwrap().next().unwrap(),
                        generation: 8,
                    })
                }
            },
            |_, identity, pinned| {
                assert!(!pinned);
                writes.push(identity.clone());
                if writes.len() == 1 {
                    Err("revision_conflict")
                } else {
                    Ok("committed")
                }
            },
            || true,
        )
        .unwrap();
        assert_eq!(result, "committed");
        assert_eq!(writes.len(), 2);
        assert_eq!(writes[0].expected_revision, 12);
        assert_eq!(writes[1].expected_revision, 13);
        assert_ne!(writes[0].request_id, writes[1].request_id);
    }

    #[test]
    fn pin_retry_budget_is_bounded_and_only_stale_refusals_retry() {
        let request = PinWriteRequest::new(chat("local", "default"), true);
        let mut reads = 0;
        let mut writes = 0;
        let error = write_pin_fenced(
            &request,
            |_| {
                reads += 1;
                Ok(SessionRevision {
                    revision: 7,
                    generation: 1,
                })
            },
            |_, _, _| {
                writes += 1;
                Err::<(), _>("revision_conflict")
            },
            || true,
        )
        .unwrap_err();
        assert!(matches!(error, PinWriteError::Backend("revision_conflict")));
        assert_eq!((reads, writes), (3, 3));

        for refusal in ["permission_denied", "connection lost after send"] {
            let mut attempts = 0;
            let error = write_pin_fenced(
                &request,
                |_| {
                    Ok(SessionRevision {
                        revision: 1,
                        generation: 1,
                    })
                },
                |_, _, _| {
                    attempts += 1;
                    Err::<(), _>(refusal)
                },
                || true,
            )
            .unwrap_err();
            assert!(matches!(error, PinWriteError::Backend(_)));
            assert_eq!(attempts, 1, "{refusal}");
        }
    }

    #[test]
    fn newer_click_supersedes_retry_and_same_id_other_owner_is_isolated() {
        let first_chat = chat("remote", "work");
        let other_chat = chat("remote", "default");
        let mut journal = PinWriteJournal::new();
        let older = journal.begin(first_chat.clone(), true);
        let unrelated = journal.begin(other_chat, false);
        let newer = journal.begin(first_chat.clone(), false);
        assert!(!journal.is_current(&older));
        assert!(journal.is_current(&newer));
        assert!(journal.is_current(&unrelated));
        assert_eq!(journal.len(), 2);

        let request = PinWriteRequest::new(first_chat, true);
        let mut reads = 0;
        let error = write_pin_fenced(
            &request,
            |_| {
                reads += 1;
                Ok(SessionRevision {
                    revision: 12,
                    generation: 8,
                })
            },
            |_, _, _| Err::<(), _>("stale_generation"),
            || journal.is_current(&older),
        )
        .unwrap_err();
        assert!(matches!(error, PinWriteError::Superseded));
        assert_eq!(reads, 1);
        journal.settle(&older);
        assert!(journal.is_current(&unrelated));
    }

    #[test]
    fn only_a_bare_boolean_pin_payload_gets_pin_semantics() {
        assert!(is_pin_only_mutation(&["pinned"], Some(false)));
        assert!(is_pin_only_mutation(&["pinned"], Some(true)));
        assert!(!is_pin_only_mutation(&["archived", "pinned"], Some(false)));
        assert!(!is_pin_only_mutation(&["title"], None));
        assert!(!is_pin_only_mutation(&[], None));
        assert!(!is_pin_only_mutation(&["pinned"], None));
        assert!(is_stale_precondition_rejection("stale_generation"));
        assert!(!is_stale_precondition_rejection("permission_denied"));
    }

    #[test]
    fn scoped_chat_debug_does_not_disclose_owner_or_session_values() {
        let scoped = chat("sensitive-connection", "sensitive-profile");
        let rendered = format!("{scoped:?}");
        assert!(!rendered.contains("sensitive-connection"));
        assert!(!rendered.contains("sensitive-profile"));
        assert!(!rendered.contains("same-id"));
    }

    #[test]
    fn an_unchanged_target_matches_its_approval_snapshot() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("note.txt");
        std::fs::write(&target, "approved over this\n").unwrap();

        let snapshot = capture_editor_target(&target);
        assert_eq!(
            snapshot.state(),
            &EditorTargetState::Digest(Redactor::sha256_hex(b"approved over this\n"))
        );
        assert_eq!(snapshot.link_target(), None);
        assert!(editor_target_unchanged(&target, &snapshot));

        // Saving exactly what was approved keeps the snapshot valid: the save
        // replaces the inode, so the digest is what proves the content, not
        // the identity of the file.
        save_text_in_pinned_folder(&target, "approved over this\n").unwrap();
        assert!(editor_target_unchanged(&target, &snapshot));

        std::fs::write(&target, "someone else edited this\n").unwrap();
        assert!(!editor_target_unchanged(&target, &snapshot));
    }

    #[test]
    fn a_target_created_deleted_or_replaced_refuses_a_stale_approval() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        let created = root.join("created.txt");
        let snapshot_of_absent = capture_editor_target(&created);
        assert_eq!(snapshot_of_absent.state(), &EditorTargetState::Absent);
        std::fs::write(&created, "new\n").unwrap();
        assert!(!editor_target_unchanged(&created, &snapshot_of_absent));

        let removed = root.join("removed.txt");
        std::fs::write(&removed, "doomed\n").unwrap();
        let snapshot_of_present = capture_editor_target(&removed);
        std::fs::remove_file(&removed).unwrap();
        assert!(!editor_target_unchanged(&removed, &snapshot_of_present));

        let directory_target = root.join("folder");
        std::fs::create_dir(&directory_target).unwrap();
        let snapshot_of_directory = capture_editor_target(&directory_target);
        assert_eq!(snapshot_of_directory.state(), &EditorTargetState::NotAFile);
        assert!(!editor_target_unchanged(
            &directory_target,
            &snapshot_of_absent
        ));
    }

    #[cfg(unix)]
    #[test]
    fn a_retargeted_link_refuses_a_stale_approval_even_around_the_same_file() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        let first = root.join("first.txt");
        let second = root.join("second.txt");
        std::fs::write(&first, "first\n").unwrap();
        std::fs::write(&second, "second\n").unwrap();
        let link = root.join("alias.txt");
        symlink(&first, &link).unwrap();

        let snapshot = capture_editor_target(&link);
        assert_eq!(snapshot.link_target(), Some(first.as_path()));
        assert_eq!(
            snapshot.state(),
            &EditorTargetState::Digest(Redactor::sha256_hex(b"first\n"))
        );
        assert!(editor_target_unchanged(&link, &snapshot));

        // The edit follows the link, so what opens through it is what counts.
        std::fs::write(&first, "edited through the link\n").unwrap();
        assert!(!editor_target_unchanged(&link, &snapshot));

        // A link pointed somewhere else is a change of its own, even before
        // anything opens through it.
        std::fs::write(&first, "first\n").unwrap();
        std::fs::remove_file(&link).unwrap();
        symlink(&second, &link).unwrap();
        assert!(!editor_target_unchanged(&link, &snapshot));
    }

    #[test]
    fn an_unverifiable_capture_never_passes_for_unchanged() {
        let directory = tempfile::tempdir().unwrap();

        // A name with an interior NUL byte cannot be stated at all on any
        // platform, which captures as Unverifiable.
        let unstatable = Path::new("unstatable\0name");
        let snapshot = capture_editor_target(unstatable);
        assert_eq!(snapshot.state(), &EditorTargetState::Unverifiable);

        // Two captures of the same unstatable name are both Unverifiable,
        // yet neither counts as unchanged: what could not be read then
        // cannot be proven to be what opens now.
        assert!(!snapshot.verifiably_equal(&snapshot));
        assert!(!editor_target_unchanged(unstatable, &snapshot));

        // An unverifiable snapshot refuses against a perfectly readable
        // target too.
        let readable = directory.path().join("note.txt");
        std::fs::write(&readable, "readable\n").unwrap();
        assert!(!editor_target_unchanged(&readable, &snapshot));
    }

    fn review_git(cwd: &Path, args: &[&str]) -> String {
        let output = std::process::Command::new("git")
            .args([
                "-c",
                "user.name=tester",
                "-c",
                "user.email=tester@local",
                "-c",
                "init.defaultBranch=main",
            ])
            .args(args)
            .current_dir(cwd)
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env(
                "GIT_CONFIG_GLOBAL",
                if cfg!(windows) { "NUL" } else { "/dev/null" },
            )
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8_lossy(&output.stdout)
            .trim_end_matches(['\r', '\n'])
            .to_owned()
    }

    fn review_git_available() -> bool {
        std::process::Command::new("git")
            .arg("--version")
            .output()
            .is_ok_and(|output| output.status.success())
    }

    /// A committed repository holding `tracked.txt` at its root.
    fn review_repo() -> tempfile::TempDir {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        review_git(root, &["init", "--quiet"]);
        review_git(root, &["config", "core.autocrlf", "false"]);
        std::fs::write(root.join("tracked.txt"), "tracked\n").unwrap();
        review_git(root, &["add", "tracked.txt"]);
        review_git(root, &["commit", "--quiet", "-m", "init"]);
        directory
    }

    fn review_status(root: &Path) -> Vec<String> {
        review_git(root, &["status", "--porcelain"])
            .lines()
            .map(str::to_owned)
            .collect()
    }

    fn review_text(root: &Path, relative: &str) -> String {
        std::fs::read_to_string(root.join(relative)).unwrap()
    }

    fn nul_records(parts: &[&str]) -> Vec<u8> {
        let mut raw = Vec::new();
        for part in parts {
            raw.extend_from_slice(part.as_bytes());
            raw.push(0);
        }
        raw
    }

    fn rename(source: &str, destination: &str) -> StagedRename {
        StagedRename {
            source: OsString::from(source),
            destination: OsString::from(destination),
        }
    }

    #[tokio::test]
    async fn review_revert_refuses_a_blank_or_nul_selection() {
        for file_path in ["", "   ", "a\u{0}b"] {
            let error = review_revert(Path::new("."), Some(file_path))
                .await
                .unwrap_err();
            assert!(
                matches!(error, ReviewRevertError::InvalidSelection),
                "{file_path:?}: {error}"
            );
        }
    }

    #[tokio::test]
    async fn review_revert_discards_a_staged_new_file_and_leaves_other_rows() {
        if !review_git_available() {
            return;
        }
        let directory = review_repo();
        let root = directory.path();
        std::fs::write(root.join("new.txt"), "fresh\n").unwrap();
        std::fs::write(root.join("tracked.txt"), "changed\n").unwrap();
        review_git(root, &["add", "new.txt"]);
        assert_eq!(review_status(root), vec!["A  new.txt", " M tracked.txt"]);

        let outcome = review_revert(root, Some("new.txt")).await.unwrap();

        assert_eq!(outcome.unstaged_paths, 1);
        assert!(!root.join("new.txt").exists());
        assert_eq!(review_status(root), vec![" M tracked.txt"]);
        assert_eq!(review_text(root, "tracked.txt"), "changed\n");
    }

    #[tokio::test]
    async fn review_revert_all_discards_staged_additions_next_to_a_tracked_edit() {
        if !review_git_available() {
            return;
        }
        let directory = review_repo();
        let root = directory.path();
        std::fs::write(root.join("tracked.txt"), "changed\n").unwrap();
        std::fs::write(root.join("new.txt"), "fresh\n").unwrap();
        review_git(root, &["add", "-A"]);

        review_revert(root, None).await.unwrap();

        assert_eq!(review_status(root), Vec::<String>::new());
        assert_eq!(review_text(root, "tracked.txt"), "tracked\n");
        assert!(!root.join("new.txt").exists());
    }

    #[tokio::test]
    async fn review_revert_works_in_a_repository_without_commits() {
        if !review_git_available() {
            return;
        }
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        review_git(root, &["init", "--quiet"]);
        review_git(root, &["config", "core.autocrlf", "false"]);
        std::fs::write(root.join("new.txt"), "fresh\n").unwrap();
        review_git(root, &["add", "new.txt"]);

        review_revert(root, None).await.unwrap();

        assert_eq!(review_status(root), Vec::<String>::new());
        assert!(!root.join("new.txt").exists());
    }

    #[tokio::test]
    async fn review_revert_removes_force_added_ignored_files_and_keeps_other_ignored_files() {
        if !review_git_available() {
            return;
        }
        let directory = review_repo();
        let root = directory.path();
        std::fs::write(root.join(".gitignore"), "*.ignored\n").unwrap();
        review_git(root, &["add", ".gitignore"]);
        review_git(root, &["commit", "--quiet", "-m", "add gitignore"]);
        std::fs::write(root.join("keep.ignored"), "keep\n").unwrap();
        std::fs::write(root.join("single.ignored"), "drop one\n").unwrap();
        review_git(root, &["add", "-f", "single.ignored"]);

        let single = review_revert(root, Some("single.ignored")).await.unwrap();

        assert_eq!(single.removed_ignored_additions, 1);
        assert_eq!(review_status(root), Vec::<String>::new());
        assert!(!root.join("single.ignored").exists());
        assert!(root.join("keep.ignored").exists());

        std::fs::write(root.join("bulk.ignored"), "drop all\n").unwrap();
        review_git(root, &["add", "-f", "bulk.ignored"]);

        let all = review_revert(root, None).await.unwrap();

        assert_eq!(all.removed_ignored_additions, 1);
        assert_eq!(review_status(root), Vec::<String>::new());
        assert!(!root.join("bulk.ignored").exists());
        assert!(root.join("keep.ignored").exists());
    }

    #[tokio::test]
    async fn review_revert_keeps_a_replacement_directory_and_its_ignored_children() {
        if !review_git_available() {
            return;
        }
        let directory = review_repo();
        let root = directory.path();
        std::fs::write(root.join(".gitignore"), "*.ignored\n").unwrap();
        std::fs::write(root.join("conf"), "staged\n").unwrap();
        review_git(root, &["add", "conf", ".gitignore"]);
        review_git(
            root,
            &[
                "commit",
                "--quiet",
                "-m",
                "ignore local files",
                "--",
                ".gitignore",
            ],
        );
        std::fs::remove_file(root.join("conf")).unwrap();
        std::fs::create_dir(root.join("conf")).unwrap();
        std::fs::write(root.join("conf").join("local.ignored"), "keep\n").unwrap();

        review_revert(root, None).await.unwrap();

        assert_eq!(review_text(root, "conf/local.ignored"), "keep\n");
        assert_eq!(review_status(root), Vec::<String>::new());
    }

    #[tokio::test]
    async fn review_revert_all_restores_a_file_that_held_untracked_children() {
        if !review_git_available() {
            return;
        }
        let directory = review_repo();
        let root = directory.path();
        std::fs::write(root.join("mod"), "original\n").unwrap();
        review_git(root, &["add", "mod"]);
        review_git(root, &["commit", "--quiet", "-m", "file"]);
        std::fs::remove_file(root.join("mod")).unwrap();
        std::fs::create_dir(root.join("mod")).unwrap();
        std::fs::write(root.join("mod").join("index"), "nested\n").unwrap();
        review_git(root, &["add", "-A"]);

        review_revert(root, None).await.unwrap();

        assert_eq!(review_text(root, "mod"), "original\n");
        assert_eq!(review_status(root), Vec::<String>::new());
    }

    #[tokio::test]
    async fn review_revert_restores_both_ends_of_a_staged_rename_and_keeps_recreated_sources() {
        if !review_git_available() {
            return;
        }
        let directory = review_repo();
        let root = directory.path();
        let tracked = root.join("tracked.txt");
        let renamed = root.join("renamed.txt");
        review_git(root, &["mv", "tracked.txt", "renamed.txt"]);

        let outcome = review_revert(root, Some("renamed.txt")).await.unwrap();

        assert_eq!(outcome.restored_rename_sources, 1);
        assert_eq!(review_status(root), Vec::<String>::new());
        assert!(!renamed.exists());
        assert_eq!(review_text(root, "tracked.txt"), "tracked\n");

        // A recreated source keeps the content written after the rename.
        review_git(root, &["mv", "tracked.txt", "renamed.txt"]);
        std::fs::write(&tracked, "recreated\n").unwrap();
        review_revert(root, Some("renamed.txt")).await.unwrap();
        assert!(!renamed.exists());
        assert_eq!(review_text(root, "tracked.txt"), "recreated\n");
        assert_eq!(review_status(root), vec![" M tracked.txt"]);

        #[cfg(unix)]
        {
            // A hardlink to the destination is a distinct entry and is preserved.
            review_git(root, &["checkout", "HEAD", "--", "tracked.txt"]);
            review_git(root, &["mv", "tracked.txt", "renamed.txt"]);
            std::fs::write(&renamed, "hardlinked edit\n").unwrap();
            std::fs::hard_link(&renamed, &tracked).unwrap();
            review_revert(root, Some("renamed.txt")).await.unwrap();
            assert!(!renamed.exists());
            assert_eq!(review_text(root, "tracked.txt"), "hardlinked edit\n");

            // A symbolic link to the destination is preserved as well.
            std::fs::remove_file(&tracked).unwrap();
            review_git(root, &["checkout", "HEAD", "--", "tracked.txt"]);
            review_git(root, &["mv", "tracked.txt", "renamed.txt"]);
            std::os::unix::fs::symlink(&renamed, &tracked).unwrap();
            review_revert(root, Some("renamed.txt")).await.unwrap();
            assert!(!renamed.exists());
            assert!(
                std::fs::symlink_metadata(&tracked)
                    .unwrap()
                    .file_type()
                    .is_symlink()
            );

            // On a case-sensitive filesystem a case-differing source is preserved.
            std::fs::remove_file(&tracked).unwrap();
            review_git(root, &["checkout", "HEAD", "--", "tracked.txt"]);
            review_git(root, &["mv", "tracked.txt", "Tracked.txt"]);
            if !tracked.exists() {
                std::fs::write(&tracked, "case recreated\n").unwrap();
                review_revert(root, Some("Tracked.txt")).await.unwrap();
                assert!(!root.join("Tracked.txt").exists());
                assert_eq!(review_text(root, "tracked.txt"), "case recreated\n");
            }
        }
    }

    #[tokio::test]
    async fn review_revert_refuses_to_replace_a_file_at_a_rename_source_parent() {
        if !review_git_available() {
            return;
        }
        let directory = review_repo();
        let root = directory.path();
        std::fs::create_dir(root.join("run")).unwrap();
        std::fs::write(root.join("run").join("a"), "original\n").unwrap();
        review_git(root, &["add", "run/a"]);
        review_git(root, &["commit", "--quiet", "-m", "nested file"]);
        review_git(root, &["mv", "run/a", "a"]);
        std::fs::remove_dir(root.join("run")).unwrap();
        std::fs::write(root.join("run"), "keep\n").unwrap();

        let error = review_revert(root, Some("a")).await.unwrap_err();

        assert!(
            matches!(error, ReviewRevertError::ObstructedRenameSource { .. }),
            "{error}"
        );
        assert_eq!(review_text(root, "run"), "keep\n");
        assert!(root.join("a").exists());
        assert_eq!(review_status(root), vec!["R  run/a -> a", "?? run"]);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn review_revert_refuses_to_replace_a_link_at_a_rename_source_parent() {
        if !review_git_available() {
            return;
        }
        let directory = review_repo();
        let root = directory.path();
        std::fs::create_dir(root.join("run")).unwrap();
        std::fs::write(root.join("run").join("a"), "original\n").unwrap();
        review_git(root, &["add", "run/a"]);
        review_git(root, &["commit", "--quiet", "-m", "nested file"]);
        review_git(root, &["mv", "run/a", "a"]);
        std::fs::remove_dir(root.join("run")).unwrap();
        std::fs::create_dir(root.join("other")).unwrap();
        std::os::unix::fs::symlink(root.join("other"), root.join("run")).unwrap();

        let error = review_revert(root, Some("a")).await.unwrap_err();

        assert!(
            matches!(error, ReviewRevertError::ObstructedRenameSource { .. }),
            "{error}"
        );
        assert!(
            std::fs::symlink_metadata(root.join("run"))
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert!(root.join("a").exists());
    }

    #[tokio::test]
    async fn review_revert_all_refuses_while_a_merge_or_sequencer_operation_is_in_progress() {
        if !review_git_available() {
            return;
        }
        let directory = review_repo();
        let root = directory.path();
        std::fs::write(root.join("incoming.txt"), "theirs\n").unwrap();
        review_git(root, &["add", "incoming.txt"]);
        let git_dir = root.join(".git");
        std::fs::write(git_dir.join("MERGE_HEAD"), format!("{}\n", "0".repeat(40))).unwrap();

        let error = review_revert(root, None).await.unwrap_err();
        assert!(
            matches!(error, ReviewRevertError::OperationInProgress),
            "{error}"
        );
        assert!(root.join("incoming.txt").exists());

        std::fs::remove_file(git_dir.join("MERGE_HEAD")).unwrap();
        std::fs::create_dir(git_dir.join("sequencer")).unwrap();

        let error = review_revert(root, None).await.unwrap_err();
        assert!(
            matches!(error, ReviewRevertError::OperationInProgress),
            "{error}"
        );
        assert!(root.join("incoming.txt").exists());
    }

    #[tokio::test]
    async fn review_revert_reports_a_git_failure_instead_of_succeeding() {
        if !review_git_available() {
            return;
        }
        let directory = review_repo();
        let root = directory.path();
        std::fs::write(root.join("tracked.txt"), "changed\n").unwrap();
        std::fs::write(root.join(".git").join("index.lock"), "").unwrap();

        for file_path in [Some("tracked.txt"), None] {
            let error = review_revert(root, file_path).await.unwrap_err();
            assert!(
                matches!(error, ReviewRevertError::GitFailed { ref message, .. } if message.contains("index.lock")),
                "{error}"
            );
            assert_eq!(review_text(root, "tracked.txt"), "changed\n");
        }
    }

    #[tokio::test]
    async fn review_revert_keeps_a_bracketed_row_name_literal() {
        if !review_git_available() {
            return;
        }
        let directory = review_repo();
        let root = directory.path();
        std::fs::write(root.join("a[1].txt"), "drop\n").unwrap();
        std::fs::write(root.join("a1.txt"), "keep\n").unwrap();
        review_git(root, &["add", "a[1].txt", "a1.txt"]);

        review_revert(root, Some("a[1].txt")).await.unwrap();

        assert!(!root.join("a[1].txt").exists());
        assert_eq!(review_text(root, "a1.txt"), "keep\n");
        assert_eq!(review_status(root), vec!["A  a1.txt"]);
    }

    #[tokio::test]
    async fn review_revert_from_a_subdirectory_uses_the_root_path_of_the_row() {
        if !review_git_available() {
            return;
        }
        let directory = review_repo();
        let root = directory.path();
        let sub = root.join("sub");
        std::fs::create_dir(&sub).unwrap();
        std::fs::write(root.join("new.py"), "discard\n").unwrap();
        std::fs::write(sub.join("new.py"), "keep\n").unwrap();
        review_git(root, &["add", "new.py", "sub/new.py"]);

        review_revert(&sub, Some("new.py")).await.unwrap();

        assert!(!root.join("new.py").exists());
        assert_eq!(review_text(&sub, "new.py"), "keep\n");
        assert_eq!(review_status(root), vec!["A  sub/new.py"]);
    }

    #[tokio::test]
    async fn review_revert_restores_a_staged_rename_from_a_subdirectory_under_diff_relative() {
        if !review_git_available() {
            return;
        }
        let directory = review_repo();
        let root = directory.path();
        let sub = root.join("sub");
        std::fs::create_dir(&sub).unwrap();
        std::fs::write(sub.join("old.txt"), "nested\n").unwrap();
        review_git(root, &["add", "sub/old.txt"]);
        review_git(root, &["commit", "--quiet", "-m", "add nested"]);
        review_git(root, &["config", "diff.relative", "true"]);
        review_git(root, &["mv", "sub/old.txt", "sub/new.txt"]);

        review_revert(&sub, Some("sub/new.txt")).await.unwrap();

        assert_eq!(review_status(root), Vec::<String>::new());
        assert!(!sub.join("new.txt").exists());
        assert_eq!(review_text(&sub, "old.txt"), "nested\n");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn review_revert_cleans_staged_ignored_additions_in_bounded_batches() {
        if !review_git_available() {
            return;
        }
        let directory = review_repo();
        let root = directory.path();
        std::fs::write(root.join(".gitignore"), "*.ignored\n").unwrap();
        review_git(root, &["add", ".gitignore"]);
        review_git(root, &["commit", "--quiet", "-m", "add gitignore"]);
        std::fs::write(root.join("keep.ignored"), "keep\n").unwrap();

        // Each pathspec is over 800 characters, so the ten of them cannot
        // fit in one batch.
        let segment = "d".repeat(200);
        let folder = std::iter::repeat_n(segment.as_str(), 4)
            .collect::<Vec<_>>()
            .join("/");
        std::fs::create_dir_all(root.join(&folder)).unwrap();
        for index in 0..10 {
            let relative = format!("{folder}/file-{index}.ignored");
            std::fs::write(root.join(&relative), "drop\n").unwrap();
            review_git(root, &["add", "-f", &relative]);
        }

        let outcome = review_revert(root, None).await.unwrap();

        assert_eq!(outcome.removed_ignored_additions, 10);
        for index in 0..10 {
            assert!(!root.join(format!("{folder}/file-{index}.ignored")).exists());
        }
        assert!(root.join("keep.ignored").exists());
        assert_eq!(review_status(root), Vec::<String>::new());
    }

    #[test]
    fn batch_pathspecs_splits_on_the_character_budget() {
        let specs = |names: &[&str]| -> Vec<OsString> {
            names.iter().copied().map(OsString::from).collect()
        };
        assert_eq!(
            batch_pathspecs(&specs(&["a", "bb", "ccc"]), 8),
            vec![specs(&["a", "bb"]), specs(&["ccc"])]
        );
        assert_eq!(batch_pathspecs(&specs(&["a"]), 8), vec![specs(&["a"])]);
        assert_eq!(
            batch_pathspecs(&specs(&["a-spec-longer-than-the-budget"]), 3),
            vec![specs(&["a-spec-longer-than-the-budget"])]
        );
        assert_eq!(batch_pathspecs(&specs(&[]), 8), Vec::<Vec<OsString>>::new());
    }

    #[test]
    fn parse_diff_cached_renames_reads_rename_pairs_only() {
        let pairs = parse_diff_cached_renames(&nul_records(&[
            "R100",
            "old.txt",
            "new.txt",
            "M",
            "mod.txt",
            "C075",
            "copy.txt",
            "copy-dest.txt",
            "A",
            "added.txt",
        ]));
        assert_eq!(pairs, vec![rename("old.txt", "new.txt")]);
        // A trailing rename without its destination yields no pair.
        assert_eq!(
            parse_diff_cached_renames(&nul_records(&["R90", "only-source"])),
            Vec::<StagedRename>::new()
        );
        assert_eq!(
            parse_diff_cached_renames(&nul_records(&["R", "s", "d", "R", "t", "u"])).len(),
            2
        );
        assert_eq!(parse_diff_cached_renames(b""), Vec::<StagedRename>::new());
    }

    #[test]
    fn line_ends_are_stripped_from_git_paths() {
        assert_eq!(strip_line_end(b"/repo\r\n"), b"/repo");
        assert_eq!(strip_line_end(b"/repo"), b"/repo");
        assert_eq!(strip_line_end(b"\n"), b"");
        assert_eq!(strip_line_end(b""), b"");
    }
}
