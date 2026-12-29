//! Sandbox, connector, computer-use, and worktree confinement guards.
//!
//! Ports the fail-closed boundaries from upstream #176175, #176176, #176199,
//! #174338, and #176201. Connector pulls resolve and pin their destination
//! folder, reject symlink escapes, and refuse to overwrite entries. Backup
//! restores never follow links below a terminal sandbox task folder, while
//! still allowing ordinary links elsewhere inside the Hermes home. Computer-use
//! providers that are disabled stay omitted from choices and cannot be loaded
//! or silently replaced by another backend; a sandboxed screen always keeps
//! `cua-driver` inside the sandbox and refuses a host-only capability manifest.
//! Git worktree base refs are validated before any git command runs, and `--`
//! always separates options from positional paths and refs.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, VecDeque};
use std::ffi::OsString;
use std::fmt;
use std::fs;
use std::io;
#[cfg(not(unix))]
use std::io::Write;
use std::path::{Component, Path, PathBuf};

use serde_json::{Map, Value};

/// Failure code for a connector path/symlink escape or refused pull target.
pub const PATH_ESCAPE_CODE: &str = "PULL_TARGET_NOT_ALLOWED";
/// Failure code for a pinned destination replaced during a pull.
pub const DESTINATION_CHANGED_CODE: &str = "DOWNLOAD_FAILED";
/// Failure code for a disabled or unavailable computer-use provider.
pub const PROVIDER_UNAVAILABLE_CODE: &str = "COMPUTER_USE_PROVIDER_UNAVAILABLE";
/// Failure code for refused computer-use driver placement or manifest use.
pub const DRIVER_PLACEMENT_REFUSED_CODE: &str = "COMPUTER_USE_PLACEMENT_REFUSED";
/// Failure code for an invalid worktree base ref, path, or command shape.
pub const INVALID_WORKTREE_REF_CODE: &str = "INVALID_WORKTREE_BASE_REF";

/// Refusal for a restore member that resolves outside the Hermes home.
pub const RESTORE_TRAVERSAL_REFUSAL: &str = "path traversal blocked";
/// Refusal for a restore through a link inside a terminal sandbox task folder.
pub const RESTORE_SANDBOX_LINK_REFUSAL: &str =
    "not restored, a link has replaced part of this sandbox path";

/// Default computer-use backend name when config leaves it unset.
pub const DEFAULT_COMPUTER_USE_BACKEND: &str = "cua";

/// Maximum accepted byte length of a git worktree base ref.
pub const MAX_WORKTREE_BASE_REF_BYTES: usize = 1024;

const PATH_RESOLUTION_CODE: &str = "PATH_RESOLUTION_FAILED";
#[cfg(not(windows))]
const MAX_SYMLINK_EXPANSIONS: usize = 40;
const MAX_PULL_RELATIVE_BYTES: usize = 1024;
const MAX_PULL_SEGMENTS: usize = 32;
const MAX_PULL_SEGMENT_BYTES: usize = 255;

/// Failure returned by a sandbox, connector, computer-use, or worktree guard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardError {
    /// Stable machine-readable refusal code.
    pub code: &'static str,
    /// Human-readable refusal reason.
    pub message: String,
}

impl GuardError {
    fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

impl fmt::Display for GuardError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for GuardError {}

fn target_refusal(message: impl Into<String>) -> GuardError {
    GuardError::new(PATH_ESCAPE_CODE, message)
}

fn path_resolution_error(message: impl Into<String>) -> GuardError {
    GuardError::new(PATH_RESOLUTION_CODE, message)
}

fn placement_refusal(message: impl Into<String>) -> GuardError {
    GuardError::new(DRIVER_PLACEMENT_REFUSED_CODE, message)
}

fn invalid_worktree_ref(base_ref: &str) -> GuardError {
    GuardError::new(
        INVALID_WORKTREE_REF_CODE,
        format!("invalid worktree base ref: {base_ref:?}"),
    )
}

/// Whether metadata describes a symbolic link or a Windows reparse point.
///
/// Windows junctions and mount points are directories with the reparse-point
/// attribute rather than symlink file types, so the attribute bit is checked
/// alongside `is_symlink()` to refuse them identically.
#[cfg(windows)]
fn metadata_is_link_or_reparse(metadata: &fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;

    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

    metadata.file_type().is_symlink()
        || metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
}

/// Whether metadata describes a symbolic link on platforms without reparse points.
#[cfg(not(windows))]
fn metadata_is_link_or_reparse(metadata: &fs::Metadata) -> bool {
    metadata.file_type().is_symlink()
}

enum ResolveStep {
    Normal(OsString),
    Parent,
}

/// Resolve every existing symbolic link below an absolute path while keeping
/// missing trailing components lexical, like Python's non-strict resolve.
fn resolve_lenient(path: &Path) -> Result<PathBuf, GuardError> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|error| {
                path_resolution_error(format!("cannot resolve relative path: {error}"))
            })?
            .join(path)
    };
    let mut resolved = PathBuf::new();
    let mut pending = VecDeque::new();
    for component in absolute.components() {
        match component {
            Component::Prefix(prefix) => resolved.push(prefix.as_os_str()),
            Component::RootDir => resolved.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => pending.push_back(ResolveStep::Parent),
            Component::Normal(part) => pending.push_back(ResolveStep::Normal(part.to_os_string())),
        }
    }
    #[cfg(not(windows))]
    let mut expansions = 0_usize;
    while let Some(step) = pending.pop_front() {
        match step {
            ResolveStep::Parent => {
                let _ = resolved.pop();
            }
            ResolveStep::Normal(part) => {
                let candidate = resolved.join(&part);
                match fs::symlink_metadata(&candidate) {
                    Ok(metadata) if metadata_is_link_or_reparse(&metadata) => {
                        #[cfg(windows)]
                        {
                            return Err(path_resolution_error(
                                "cannot traverse a symbolic link or reparse point while resolving path",
                            ));
                        }
                        #[cfg(not(windows))]
                        {
                            expansions += 1;
                            if expansions > MAX_SYMLINK_EXPANSIONS {
                                return Err(path_resolution_error(
                                    "too many symbolic links while resolving path",
                                ));
                            }
                            let target = fs::read_link(&candidate).map_err(|error| {
                                path_resolution_error(format!(
                                    "cannot read symbolic link while resolving path: {error}"
                                ))
                            })?;
                            if target.is_absolute() {
                                resolved.clear();
                            }
                            let mut steps = VecDeque::new();
                            for component in target.components() {
                                match component {
                                    Component::Prefix(prefix) => {
                                        resolved.push(prefix.as_os_str());
                                    }
                                    Component::RootDir => {
                                        resolved.push(component.as_os_str());
                                    }
                                    Component::CurDir => {}
                                    Component::ParentDir => {
                                        steps.push_back(ResolveStep::Parent);
                                    }
                                    Component::Normal(link_part) => {
                                        steps.push_back(ResolveStep::Normal(
                                            link_part.to_os_string(),
                                        ));
                                    }
                                }
                            }
                            while let Some(link_step) = steps.pop_back() {
                                pending.push_front(link_step);
                            }
                        }
                    }
                    Ok(_) => resolved.push(part),
                    Err(error)
                        if error.kind() == io::ErrorKind::NotFound
                            || error.kind() == io::ErrorKind::NotADirectory =>
                    {
                        resolved.push(part);
                    }
                    Err(error) => {
                        return Err(path_resolution_error(format!(
                            "cannot inspect path while resolving: {error}"
                        )));
                    }
                }
            }
        }
    }
    Ok(resolved)
}

#[cfg(any(unix, windows))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DirectoryIdentity(hermes_security::FileIdentity);

#[cfg(not(any(unix, windows)))]
#[derive(Debug, Clone, PartialEq, Eq)]
struct DirectoryIdentity {
    modified: Option<std::time::SystemTime>,
    len: u64,
}

#[cfg(unix)]
fn path_policy_error_to_io(error: hermes_core::HermesError) -> io::Error {
    match error {
        hermes_core::HermesError::Io(error) => error,
        other => io::Error::other(other.to_string()),
    }
}

#[cfg(unix)]
fn open_directory_nofollow(path: &Path) -> io::Result<fs::File> {
    let fd = hermes_security::PathPolicy::open_existing_dir_nofollow(path)
        .map_err(path_policy_error_to_io)?;
    let file = fs::File::from(fd);
    if !file.metadata()?.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::NotADirectory,
            "destination folder is not a directory",
        ));
    }
    Ok(file)
}

#[cfg(windows)]
fn open_directory_nofollow(path: &Path) -> io::Result<fs::File> {
    use std::os::windows::fs::OpenOptionsExt;

    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;

    let mut options = fs::OpenOptions::new();
    options.read(true);
    options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS);
    let file = options.open(path)?;
    let metadata = file.metadata()?;
    if metadata_is_link_or_reparse(&metadata) || !metadata.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::NotADirectory,
            "destination folder is a link or not a directory",
        ));
    }
    Ok(file)
}

#[cfg(not(any(unix, windows)))]
fn open_directory_nofollow(path: &Path) -> io::Result<fs::File> {
    let metadata = fs::symlink_metadata(path)?;
    if metadata_is_link_or_reparse(&metadata) || !metadata.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::NotADirectory,
            "destination folder is not a directory",
        ));
    }
    fs::File::open(path)
}

#[cfg(any(unix, windows))]
fn directory_identity_from_file(file: &fs::File) -> io::Result<DirectoryIdentity> {
    hermes_security::file_identity(file).map(DirectoryIdentity)
}

#[cfg(not(any(unix, windows)))]
fn directory_identity_from_file(file: &fs::File) -> io::Result<DirectoryIdentity> {
    let metadata = file.metadata()?;
    Ok(DirectoryIdentity {
        modified: metadata.modified().ok(),
        len: metadata.len(),
    })
}

fn destination_changed() -> GuardError {
    GuardError::new(
        DESTINATION_CHANGED_CODE,
        "Destination changed during download.",
    )
}

#[cfg(unix)]
fn resolve_guard_error(error: hermes_core::HermesError) -> GuardError {
    match error {
        hermes_core::HermesError::Security(_) => {
            target_refusal("download path passes through a symbolic link")
        }
        hermes_core::HermesError::Io(io_error)
            if io_error.kind() == io::ErrorKind::NotADirectory =>
        {
            target_refusal("download parent is not a directory")
        }
        other => target_refusal(format!("cannot inspect download path: {other}")),
    }
}

#[cfg(unix)]
fn publish_guard_error(error: hermes_core::HermesError) -> GuardError {
    match error {
        hermes_core::HermesError::Io(io_error)
            if io_error.kind() == io::ErrorKind::AlreadyExists =>
        {
            target_refusal("destination file already exists")
        }
        hermes_core::HermesError::Security(message) => {
            if message.contains("symlink") {
                target_refusal("download path passes through a symbolic link")
            } else {
                target_refusal(format!("download path refused: {message}"))
            }
        }
        hermes_core::HermesError::Io(io_error) => {
            target_refusal(format!("cannot create download file: {io_error}"))
        }
        other => target_refusal(format!("cannot create download file: {other}")),
    }
}

/// A destination folder resolved and pinned before a connector pull writes to it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinnedFolder {
    root: PathBuf,
    identity: DirectoryIdentity,
}

impl PinnedFolder {
    /// Resolve an existing directory and pin it without following a final symlink.
    pub fn open(path: &Path) -> Result<Self, GuardError> {
        if path.as_os_str().is_empty() {
            return Err(target_refusal("destination folder is empty"));
        }
        let metadata = fs::symlink_metadata(path)
            .map_err(|error| target_refusal(format!("cannot open destination folder: {error}")))?;
        if metadata_is_link_or_reparse(&metadata) {
            return Err(target_refusal(
                "destination folder passes through a symbolic link or reparse point",
            ));
        }
        if !metadata.is_dir() {
            return Err(target_refusal("destination folder is not a directory"));
        }
        let root = fs::canonicalize(resolve_lenient(path)?).map_err(|error| {
            path_resolution_error(format!("cannot canonicalize destination folder: {error}"))
        })?;
        let opened_path = open_directory_nofollow(path)
            .map_err(|error| target_refusal(format!("cannot pin destination folder: {error}")))?;
        let opened_identity = directory_identity_from_file(&opened_path).map_err(|error| {
            target_refusal(format!("cannot identify destination folder: {error}"))
        })?;
        let opened_root = open_directory_nofollow(&root)
            .map_err(|error| target_refusal(format!("cannot pin destination folder: {error}")))?;
        let root_identity = directory_identity_from_file(&opened_root).map_err(|error| {
            target_refusal(format!("cannot identify destination folder: {error}"))
        })?;
        if opened_identity != root_identity {
            return Err(target_refusal(
                "destination folder changed while it was pinned",
            ));
        }
        Ok(Self {
            root,
            identity: root_identity,
        })
    }

    /// The canonical pinned folder path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.root
    }

    /// Verify the pinned folder still resolves to the exact directory that was opened.
    pub fn verify_unchanged(&self) -> Result<(), GuardError> {
        let current = resolve_lenient(&self.root).map_err(|_| destination_changed())?;
        if current != self.root {
            return Err(destination_changed());
        }
        let handle = match open_directory_nofollow(&self.root) {
            Ok(handle) => handle,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                return Err(target_refusal(format!(
                    "pinned destination folder is gone: {error}"
                )));
            }
            Err(_) => return Err(destination_changed()),
        };
        let identity = directory_identity_from_file(&handle).map_err(|_| destination_changed())?;
        if identity != self.identity {
            return Err(destination_changed());
        }
        Ok(())
    }

    #[cfg(unix)]
    fn pinned_policy(&self) -> Result<hermes_security::PathPolicy, GuardError> {
        self.verify_unchanged()?;
        let policy =
            hermes_security::PathPolicy::new(&self.root).map_err(|_| destination_changed())?;
        let (root_fd, _) = policy
            .open_dir(&self.root)
            .map_err(|_| destination_changed())?;
        let root_file = fs::File::from(root_fd);
        let identity =
            directory_identity_from_file(&root_file).map_err(|_| destination_changed())?;
        if identity != self.identity {
            return Err(destination_changed());
        }
        Ok(policy)
    }

    /// Resolve one relative pull target under the pinned folder, never following a link.
    pub fn resolve_relative(&self, relative: &str) -> Result<PathBuf, GuardError> {
        let parts = validate_pull_relative_path(relative)?;
        #[cfg(unix)]
        {
            self.resolve_relative_unix(&parts)
        }
        #[cfg(not(unix))]
        {
            self.resolve_relative_portable(&parts)
        }
    }

    #[cfg(unix)]
    fn resolve_relative_unix(&self, parts: &[&str]) -> Result<PathBuf, GuardError> {
        let policy = self.pinned_policy()?;
        let mut current = self.root.clone();
        for (index, part) in parts.iter().enumerate() {
            current.push(part);
            match policy.open_dir(&current) {
                Ok(_) => {}
                Err(error) => {
                    if matches!(
                        &error,
                        hermes_core::HermesError::Io(io_error)
                            if io_error.kind() == io::ErrorKind::NotFound
                    ) {
                        for rest in &parts[index.saturating_add(1)..] {
                            current.push(rest);
                        }
                        return Ok(current);
                    }
                    if index.saturating_add(1) == parts.len()
                        && let Ok((_file, resolved)) = policy.open_read_resolved(&current)
                    {
                        return Ok(resolved);
                    }
                    return Err(resolve_guard_error(error));
                }
            }
        }
        Ok(current)
    }

    #[cfg(not(unix))]
    fn canonicalize_confined(&self, path: &Path) -> Result<PathBuf, GuardError> {
        let root = fs::canonicalize(&self.root).map_err(|_| destination_changed())?;
        let root = hermes_security::strip_windows_verbatim_drive(&root);
        let canonical = fs::canonicalize(path).map_err(|error| {
            target_refusal(format!("cannot canonicalize download path: {error}"))
        })?;
        let canonical = hermes_security::strip_windows_verbatim_drive(&canonical);
        if !canonical.starts_with(&root) {
            return Err(target_refusal(
                "download path escapes the pinned destination folder",
            ));
        }
        Ok(canonical)
    }

    #[cfg(not(unix))]
    fn verify_existing_ancestor_confined(&self, path: &Path) -> Result<(), GuardError> {
        let mut existing = path.to_path_buf();
        loop {
            match fs::symlink_metadata(&existing) {
                Ok(metadata) => {
                    if metadata_is_link_or_reparse(&metadata) {
                        return Err(target_refusal(
                            "download path passes through a symbolic link or reparse point",
                        ));
                    }
                    break;
                }
                Err(error)
                    if error.kind() == io::ErrorKind::NotFound
                        || error.kind() == io::ErrorKind::NotADirectory =>
                {
                    if !existing.pop() {
                        return Err(target_refusal(
                            "download path escapes the pinned destination folder",
                        ));
                    }
                }
                Err(error) => {
                    return Err(target_refusal(format!(
                        "cannot inspect download path: {error}"
                    )));
                }
            }
        }
        let _ = self.canonicalize_confined(&existing)?;
        Ok(())
    }

    #[cfg(not(unix))]
    fn resolve_relative_portable(&self, parts: &[&str]) -> Result<PathBuf, GuardError> {
        self.verify_unchanged()?;
        let mut current = self.root.clone();
        for part in parts {
            current.push(part);
            match fs::symlink_metadata(&current) {
                Ok(metadata) if metadata_is_link_or_reparse(&metadata) => {
                    return Err(target_refusal(
                        "download path passes through a symbolic link or reparse point",
                    ));
                }
                Ok(_) => {}
                Err(error)
                    if error.kind() == io::ErrorKind::NotFound
                        || error.kind() == io::ErrorKind::NotADirectory => {}
                Err(error) => {
                    return Err(target_refusal(format!(
                        "cannot inspect download path: {error}"
                    )));
                }
            }
        }
        let resolved = resolve_lenient(&current)?;
        if !resolved.starts_with(&self.root) {
            return Err(target_refusal(
                "download path escapes the pinned destination folder",
            ));
        }
        self.verify_existing_ancestor_confined(&current)?;
        Ok(current)
    }

    /// Publish a new file under the pinned folder without following links or overwriting entries.
    pub fn publish_new_file(&self, relative: &str, bytes: &[u8]) -> Result<PathBuf, GuardError> {
        let parts = validate_pull_relative_path(relative)?;
        #[cfg(unix)]
        {
            self.publish_new_file_unix(relative, &parts, bytes)
        }
        #[cfg(not(unix))]
        {
            self.publish_new_file_portable(&parts, bytes)
        }
    }

    #[cfg(unix)]
    fn publish_new_file_unix(
        &self,
        relative: &str,
        parts: &[&str],
        bytes: &[u8],
    ) -> Result<PathBuf, GuardError> {
        use hermes_security::PathPolicy;
        use std::os::fd::OwnedFd;

        let Some(leaf) = parts.last().copied() else {
            return Err(target_refusal("invalid relative file path"));
        };
        let policy = self.pinned_policy()?;
        let relative_path = Path::new(relative);
        let published = policy
            .write_new_atomic(relative_path, bytes, true)
            .map_err(publish_guard_error)?;
        let (parent_fd, _) = policy
            .ensure_dir_and_open_parent(relative_path, false)
            .map_err(publish_guard_error)?;
        let parent_file = fs::File::from(parent_fd);
        let parent_identity = match directory_identity_from_file(&parent_file) {
            Ok(identity) => identity,
            Err(error) => {
                let parent_fd = OwnedFd::from(parent_file);
                let _ = PathPolicy::unlink_regular_in_dir(&parent_fd, leaf);
                return Err(target_refusal(format!(
                    "cannot verify published download parent: {error}"
                )));
            }
        };
        let parent_fd = OwnedFd::from(parent_file);
        if parts.len() == 1 && parent_identity != self.identity {
            let _ = PathPolicy::unlink_regular_in_dir(&parent_fd, leaf);
            return Err(destination_changed());
        }
        if let Err(error) = self.verify_unchanged() {
            let _ = PathPolicy::unlink_regular_in_dir(&parent_fd, leaf);
            return Err(error);
        }
        let opened = match PathPolicy::open_regular_read_in_dir(&parent_fd, leaf) {
            Ok(Some(file)) => file,
            Ok(None) => {
                let _ = PathPolicy::unlink_regular_in_dir(&parent_fd, leaf);
                return Err(target_refusal("published download file vanished"));
            }
            Err(error) => {
                let _ = PathPolicy::unlink_regular_in_dir(&parent_fd, leaf);
                return Err(target_refusal(format!(
                    "cannot verify published download file: {error}"
                )));
            }
        };
        let metadata = match opened.metadata() {
            Ok(metadata) => metadata,
            Err(error) => {
                drop(opened);
                let _ = PathPolicy::unlink_regular_in_dir(&parent_fd, leaf);
                return Err(target_refusal(format!(
                    "cannot verify published download file: {error}"
                )));
            }
        };
        let expected_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        if !metadata.is_file() || metadata.len() != expected_len {
            drop(opened);
            let _ = PathPolicy::unlink_regular_in_dir(&parent_fd, leaf);
            return Err(target_refusal(
                "published download file changed into a link or non-file",
            ));
        }
        Ok(published)
    }

    #[cfg(not(unix))]
    fn publish_new_file_portable(
        &self,
        parts: &[&str],
        bytes: &[u8],
    ) -> Result<PathBuf, GuardError> {
        let relative = parts.join("/");
        self.verify_unchanged()?;
        let target = self.resolve_relative(&relative)?;
        if fs::symlink_metadata(&target).is_ok() {
            return Err(target_refusal("destination file already exists"));
        }
        let mut parent = self.root.clone();
        let parent_parts = &parts[..parts.len().saturating_sub(1)];
        for part in parent_parts {
            parent.push(part);
            match fs::symlink_metadata(&parent) {
                Ok(metadata) if metadata_is_link_or_reparse(&metadata) => {
                    return Err(target_refusal(
                        "download path passes through a symbolic link or reparse point",
                    ));
                }
                Ok(metadata) if !metadata.is_dir() => {
                    return Err(target_refusal("download parent is not a directory"));
                }
                Ok(_) => {}
                Err(error) if error.kind() == io::ErrorKind::NotFound => {
                    match fs::create_dir(&parent) {
                        Ok(()) => {}
                        Err(create_error)
                            if create_error.kind() == io::ErrorKind::AlreadyExists =>
                        {
                            let metadata =
                                fs::symlink_metadata(&parent).map_err(|metadata_error| {
                                    target_refusal(format!(
                                        "cannot inspect created download folder: {metadata_error}"
                                    ))
                                })?;
                            if metadata_is_link_or_reparse(&metadata) || !metadata.is_dir() {
                                return Err(target_refusal(
                                    "download parent changed into a link or non-directory",
                                ));
                            }
                        }
                        Err(create_error) => {
                            return Err(target_refusal(format!(
                                "cannot create download folder: {create_error}"
                            )));
                        }
                    }
                }
                Err(error) => {
                    return Err(target_refusal(format!(
                        "cannot inspect download folder: {error}"
                    )));
                }
            }
        }
        self.verify_unchanged()?;
        let parent_resolved = resolve_lenient(&parent)?;
        if !parent_resolved.starts_with(&self.root) {
            return Err(target_refusal(
                "download parent escapes the pinned destination folder",
            ));
        }
        let parent_canonical = self.canonicalize_confined(&parent)?;
        let parent_handle = open_directory_nofollow(&parent)
            .map_err(|error| target_refusal(format!("cannot pin download parent: {error}")))?;
        let parent_identity = directory_identity_from_file(&parent_handle)
            .map_err(|error| target_refusal(format!("cannot identify download parent: {error}")))?;
        drop(parent_handle);
        if parent == self.root && parent_identity != self.identity {
            return Err(destination_changed());
        }
        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        let mut file = match options.open(&target) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                return Err(target_refusal("destination file already exists"));
            }
            Err(error) => {
                return Err(target_refusal(format!(
                    "cannot create download file: {error}"
                )));
            }
        };
        if let Err(error) = file.write_all(bytes) {
            drop(file);
            let _ = fs::remove_file(&target);
            return Err(target_refusal(format!(
                "cannot write download file: {error}"
            )));
        }
        if let Err(error) = file.flush() {
            drop(file);
            let _ = fs::remove_file(&target);
            return Err(target_refusal(format!(
                "cannot flush download file: {error}"
            )));
        }
        if let Err(error) = self.verify_unchanged() {
            drop(file);
            let _ = fs::remove_file(&target);
            return Err(error);
        }
        match self.canonicalize_confined(&parent) {
            Ok(current_parent) if current_parent == parent_canonical => {}
            Ok(_) => {
                drop(file);
                let _ = fs::remove_file(&target);
                return Err(destination_changed());
            }
            Err(error) => {
                drop(file);
                let _ = fs::remove_file(&target);
                return Err(error);
            }
        }
        let parent_unchanged = open_directory_nofollow(&parent)
            .and_then(|handle| directory_identity_from_file(&handle))
            .is_ok_and(|identity| identity == parent_identity);
        if !parent_unchanged {
            drop(file);
            let _ = fs::remove_file(&target);
            return Err(destination_changed());
        }
        let metadata = match fs::symlink_metadata(&target) {
            Ok(metadata) => metadata,
            Err(error) => {
                drop(file);
                let _ = fs::remove_file(&target);
                return Err(target_refusal(format!(
                    "cannot verify published download file: {error}"
                )));
            }
        };
        if metadata_is_link_or_reparse(&metadata) || !metadata.is_file() {
            drop(file);
            let _ = fs::remove_file(&target);
            return Err(target_refusal(
                "published download file changed into a link or non-file",
            ));
        }
        let expected_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        if metadata.len() != expected_len {
            drop(file);
            let _ = fs::remove_file(&target);
            return Err(target_refusal(
                "published download file changed while writing",
            ));
        }
        let resolved_target = match resolve_lenient(&target) {
            Ok(resolved) => resolved,
            Err(error) => {
                drop(file);
                let _ = fs::remove_file(&target);
                return Err(error);
            }
        };
        if !resolved_target.starts_with(&self.root) {
            drop(file);
            let _ = fs::remove_file(&target);
            return Err(target_refusal(
                "published download file escapes the pinned destination folder",
            ));
        }
        Ok(target)
    }
}

fn validate_pull_relative_path(relative: &str) -> Result<Vec<&str>, GuardError> {
    if relative.is_empty()
        || relative.len() > MAX_PULL_RELATIVE_BYTES
        || relative.starts_with('/')
        || relative.contains('\\')
    {
        return Err(target_refusal("invalid relative file path"));
    }
    let mut parts = Vec::new();
    for part in relative.split('/') {
        if invalid_pull_segment(part) || parts.len() >= MAX_PULL_SEGMENTS {
            return Err(target_refusal("invalid relative file path"));
        }
        parts.push(part);
    }
    Ok(parts)
}

fn invalid_pull_segment(part: &str) -> bool {
    part.is_empty()
        || part == "."
        || part == ".."
        || part.len() > MAX_PULL_SEGMENT_BYTES
        || part.ends_with('.')
        || part.ends_with(' ')
        || is_reserved_windows_segment(part)
        || part.chars().any(|character| {
            character.is_control()
                || matches!(
                    character,
                    '<' | '>' | '"' | '|' | '?' | '*' | '\\' | ':' | '/'
                )
        })
}

fn is_reserved_windows_segment(segment: &str) -> bool {
    let stem = segment.split('.').next().unwrap_or(segment).trim_end();
    let upper = stem.to_ascii_uppercase();
    if matches!(upper.as_str(), "CON" | "PRN" | "AUX" | "NUL") {
        return true;
    }
    ["COM", "LPT"].iter().any(|prefix| {
        upper.strip_prefix(prefix).is_some_and(|suffix| {
            let mut characters = suffix.chars();
            matches!(
                (characters.next(), characters.next()),
                (Some(character), None) if matches!(character, '1'..='9')
            )
        })
    })
}

/// Refuse a backup restore member that resolves outside the home or through a
/// link inside a terminal sandbox task folder.
///
/// The host folders `sandboxes/<backend>/<task>/workspace` and `home` are a
/// sandbox container's `/workspace` and `/root`; the container can replace any
/// entry below the task folder with a link, so nothing below that folder is
/// restored through a link even when the link still resolves inside the home.
/// Links above the task folder are the user's own layout and remain followed.
#[must_use]
pub fn backup_restore_refusal(root: &Path, parts: &[&str]) -> Option<&'static str> {
    if parts.iter().any(|part| invalid_backup_part(part)) {
        return Some(RESTORE_TRAVERSAL_REFUSAL);
    }
    let Ok(home) = resolve_lenient(root) else {
        return Some(RESTORE_TRAVERSAL_REFUSAL);
    };
    let mut joined = root.to_path_buf();
    for part in parts {
        joined.push(part);
    }
    let Ok(resolved) = resolve_lenient(&joined) else {
        return Some(RESTORE_TRAVERSAL_REFUSAL);
    };
    if !resolved.starts_with(&home) {
        return Some(RESTORE_TRAVERSAL_REFUSAL);
    }
    let folded: Vec<String> = parts.iter().map(|part| part.to_lowercase()).collect();
    let entry = if folded.len() >= 3
        && folded
            .first()
            .is_some_and(|first| first.as_str() == "profiles")
    {
        folded.get(2).map(String::as_str)
    } else {
        folded.first().map(String::as_str)
    };
    if entry != Some("sandboxes") {
        return None;
    }
    let below_task = if folded
        .first()
        .is_some_and(|first| first.as_str() == "profiles")
    {
        5
    } else {
        3
    };
    let prefix_len = below_task.min(parts.len());
    let mut prefix = root.to_path_buf();
    for part in &parts[..prefix_len] {
        prefix.push(part);
    }
    let Ok(prefix_resolved) = resolve_lenient(&prefix) else {
        return Some(RESTORE_TRAVERSAL_REFUSAL);
    };
    let mut expected = prefix_resolved;
    for part in &parts[prefix_len..] {
        expected.push(part);
    }
    if resolved == expected {
        None
    } else {
        Some(RESTORE_SANDBOX_LINK_REFUSAL)
    }
}

fn invalid_backup_part(part: &str) -> bool {
    part.is_empty()
        || part == "."
        || part == ".."
        || part.contains('/')
        || part.contains('\\')
        || part.chars().any(char::is_control)
}

/// A discoverable computer-use provider plugin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputerUseProviderSpec {
    /// Provider directory name used by `computer_use.backend`.
    pub name: String,
    /// Short description shown in provider choices.
    pub description: String,
    /// Whether the provider ships bundled and therefore cannot be disabled.
    pub bundled: bool,
}

impl ComputerUseProviderSpec {
    /// Construct a provider description.
    #[must_use]
    pub fn new(name: impl Into<String>, description: impl Into<String>, bundled: bool) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            bundled,
        }
    }
}

fn provider_is_disabled(provider: &ComputerUseProviderSpec, disabled: &[String]) -> bool {
    !provider.bundled
        && disabled
            .iter()
            .any(|entry| entry.trim().eq_ignore_ascii_case(&provider.name))
}

/// Return provider choices in discovery order, omitting disabled user providers.
///
/// Bundled providers win name collisions with user providers and stay visible
/// even when `plugins.disabled` names them.
#[must_use]
pub fn visible_computer_use_providers(
    providers: &[ComputerUseProviderSpec],
    disabled: &[String],
) -> Vec<ComputerUseProviderSpec> {
    let mut unique: Vec<&ComputerUseProviderSpec> = Vec::new();
    for provider in providers {
        if let Some(existing) = unique.iter_mut().find(|seen| seen.name == provider.name) {
            if provider.bundled && !existing.bundled {
                *existing = provider;
            }
            continue;
        }
        unique.push(provider);
    }
    unique
        .into_iter()
        .filter(|provider| !provider_is_disabled(provider, disabled))
        .cloned()
        .collect()
}

/// Load the configured computer-use provider, refusing disabled or missing ones.
///
/// There is no fallback driver: a configured provider that `plugins.disabled`
/// turned off stays selected but fails to load with the available choices named.
pub fn load_computer_use_provider<'a>(
    providers: &'a [ComputerUseProviderSpec],
    disabled: &[String],
    name: &str,
) -> Result<&'a ComputerUseProviderSpec, GuardError> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err(GuardError::new(
            PROVIDER_UNAVAILABLE_CODE,
            "computer_use.backend is empty",
        ));
    }
    let available = visible_computer_use_providers(providers, disabled);
    let available_names = available
        .iter()
        .map(|provider| provider.name.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    let selected = providers
        .iter()
        .find(|provider| provider.name.as_str() == trimmed && provider.bundled)
        .or_else(|| {
            providers
                .iter()
                .find(|provider| provider.name.as_str() == trimmed)
        });
    match selected {
        Some(provider) if provider_is_disabled(provider, disabled) => Err(GuardError::new(
            PROVIDER_UNAVAILABLE_CODE,
            format!(
                "computer_use.backend is {trimmed:?}, but plugins.disabled turns that computer-use provider off (available: {available_names}). Choose another backend explicitly with `hermes tools`."
            ),
        )),
        Some(provider) => Ok(provider),
        None => Err(GuardError::new(
            PROVIDER_UNAVAILABLE_CODE,
            format!(
                "computer_use.backend is {trimmed:?}, but that computer-use provider is not installed (available: {available_names}). Choose another backend explicitly with `hermes tools`."
            ),
        )),
    }
}

/// Provider chooser state with disabled providers omitted and a parked selection preserved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputerUseProviderPicker {
    /// Visible provider choices in discovery order.
    pub choices: Vec<ComputerUseProviderSpec>,
    /// Configured backend absent from the visible choices, if any.
    pub parked_backend: Option<String>,
}

impl ComputerUseProviderPicker {
    /// Build a picker from discovered providers, disabled names, and the configured backend.
    #[must_use]
    pub fn new(
        providers: &[ComputerUseProviderSpec],
        disabled: &[String],
        configured_backend: Option<&str>,
    ) -> Self {
        let choices = visible_computer_use_providers(providers, disabled);
        let parked_backend = configured_backend
            .map(str::trim)
            .filter(|backend| !backend.is_empty())
            .filter(|backend| {
                !choices
                    .iter()
                    .any(|provider| provider.name.as_str() == *backend)
            })
            .map(str::to_owned);
        Self {
            choices,
            parked_backend,
        }
    }

    /// Automatic single-provider shortcut, disabled whenever the backend is parked.
    #[must_use]
    pub fn automatic_choice(&self) -> Option<&str> {
        if self.parked_backend.is_some() || self.choices.len() != 1 {
            return None;
        }
        self.choices.first().map(|provider| provider.name.as_str())
    }

    /// Index of the skip/keep-current row that follows the visible choices.
    #[must_use]
    pub fn skip_index(&self) -> usize {
        self.choices.len()
    }

    /// Whether the default picker action keeps a parked backend instead of switching.
    #[must_use]
    pub fn keep_current_is_default(&self) -> bool {
        self.parked_backend.is_some()
    }

    /// Apply the user's picker choice; only an explicit visible row switches backends.
    #[must_use]
    pub fn apply_choice(
        &self,
        configured_backend: &str,
        choice: Option<usize>,
    ) -> ProviderSelection {
        let configured = configured_backend.trim();
        let configured = if configured.is_empty() {
            DEFAULT_COMPUTER_USE_BACKEND
        } else {
            configured
        };
        if let Some(index) = choice
            && let Some(provider) = self.choices.get(index)
        {
            return ProviderSelection::Switch {
                backend: provider.name.clone(),
            };
        }
        ProviderSelection::KeepCurrent {
            backend: configured.to_owned(),
        }
    }
}

/// Result of resolving the computer-use provider chooser.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProviderSelection {
    /// User explicitly selected a visible provider.
    Switch {
        /// Provider backend name to save.
        backend: String,
    },
    /// User kept the current backend, including a disabled parked one.
    KeepCurrent {
        /// Current configured backend name, unchanged.
        backend: String,
    },
}

/// Where the desktop screen is hosted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DesktopPlacement {
    /// Gateway-hosted desktop; the host driver runs locally.
    Gateway,
    /// Desktop screen inside the terminal backend sandbox.
    Terminal,
    /// Placement refused by the runtime; there is no host fallback.
    Refused,
}

/// Host that executes `cua-driver`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriverHost {
    /// Gateway host process.
    Gateway,
    /// Process inside the terminal backend sandbox.
    Sandbox,
}

/// Requested `cua-driver` permission mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriverPermissionMode {
    /// Standard sandboxed MCP mode.
    Standard,
    /// Bounded mode that requires a host capability manifest.
    Bounded,
    /// Unrestricted private-daemon mode.
    Unrestricted,
}

/// Effective `cua-driver` host and permission mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DriverPlacement {
    /// Host that runs the driver.
    pub host: DriverHost,
    /// Effective permission mode.
    pub permission_mode: DriverPermissionMode,
}

/// Resolve where `cua-driver` runs for a desktop placement.
///
/// Placement is authoritative: a terminal-placed screen always runs the driver
/// inside the sandbox in `standard` mode, whatever permission mode was requested,
/// and a missing screen, stopped sandbox, refused placement, or applicable host
/// manifest fails instead of falling back to a gateway-host driver.
pub fn resolve_driver_placement(
    placement: DesktopPlacement,
    sandbox_running: bool,
    published_display: Option<&str>,
    manifest_applies: bool,
    requested_permission_mode: DriverPermissionMode,
) -> Result<DriverPlacement, GuardError> {
    match placement {
        DesktopPlacement::Gateway => Ok(DriverPlacement {
            host: DriverHost::Gateway,
            permission_mode: requested_permission_mode,
        }),
        DesktopPlacement::Refused => Err(placement_refusal(
            "computer-use placement is refused; the host driver is never the fallback for a sandboxed screen",
        )),
        DesktopPlacement::Terminal => {
            if published_display.is_none_or(|display| display.trim().is_empty()) {
                return Err(placement_refusal(
                    "the screen inside the terminal backend's sandbox is gone; start it again",
                ));
            }
            if !sandbox_running {
                return Err(placement_refusal(
                    "the terminal backend's sandbox is not running, so there is nowhere to run cua-driver",
                ));
            }
            if manifest_applies {
                return Err(placement_refusal(
                    "computer_use.capability_manifest cannot be applied to the cua-driver inside the terminal backend's sandbox (the manifest is a file on the gateway host); remove the manifest and permission_mode: bounded, or set bot_desktop.placement: gateway",
                ));
            }
            Ok(DriverPlacement {
                host: DriverHost::Sandbox,
                permission_mode: DriverPermissionMode::Standard,
            })
        }
    }
}

/// Filter the local sandbox client environment for a sandboxed driver launch.
///
/// Removes the gateway's Wayland and session-type variables so a client that
/// forwards its environment does not point the sandboxed driver at this seat.
/// Callers still strip Hermes secrets from the returned environment.
#[must_use]
pub fn sandbox_client_env(env: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    env.iter()
        .filter(|(key, _)| !matches!(key.as_str(), "WAYLAND_DISPLAY" | "XDG_SESSION_TYPE"))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

/// Remove sandbox-local filesystem paths from a driver reply when it ran in the sandbox.
pub fn sanitize_sandboxed_driver_reply(host: DriverHost, reply: &mut Map<String, Value>) {
    if host == DriverHost::Sandbox {
        let _ = reply.remove("screenshot_file_path");
    }
}

/// Whether a path in a driver reply names a file on this host that may be opened.
#[must_use]
pub fn driver_reply_may_open_host_path(host: DriverHost) -> bool {
    matches!(host, DriverHost::Gateway)
}

/// Validate a git worktree base ref before it is passed to git.
///
/// Rejects leading-dash option injection, NUL and control characters,
/// whitespace, `..` traversal, `@{` syntax, git's forbidden ref characters, and
/// invalid ref path segments.
pub fn validate_worktree_base_ref(base_ref: &str) -> Result<&str, GuardError> {
    if base_ref.is_empty()
        || base_ref.len() > MAX_WORKTREE_BASE_REF_BYTES
        || base_ref.starts_with('-')
        || base_ref == "@"
        || base_ref.contains("..")
        || base_ref.contains("@{")
        || base_ref.starts_with('/')
        || base_ref.ends_with('/')
        || base_ref.contains("//")
        || base_ref.ends_with('.')
    {
        return Err(invalid_worktree_ref(base_ref));
    }
    if base_ref.chars().any(|character| {
        character.is_control()
            || character.is_whitespace()
            || matches!(character, '~' | '^' | ':' | '?' | '*' | '[' | '\\')
    }) {
        return Err(invalid_worktree_ref(base_ref));
    }
    for segment in base_ref.split('/') {
        if segment.is_empty()
            || segment.starts_with('.')
            || segment.ends_with('.')
            || Path::new(segment)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("lock"))
        {
            return Err(invalid_worktree_ref(base_ref));
        }
    }
    Ok(base_ref)
}

/// Build fail-closed arguments for `git worktree add`.
///
/// Options always end with `--` before the positional worktree path and
/// optional base ref, so a positional value can never be parsed as an option.
pub fn worktree_add_args(path: &str, base_ref: Option<&str>) -> Result<Vec<String>, GuardError> {
    if path.is_empty() || path.chars().any(char::is_control) {
        return Err(GuardError::new(
            INVALID_WORKTREE_REF_CODE,
            format!("invalid worktree path: {path:?}"),
        ));
    }
    let mut args = vec![
        "worktree".to_owned(),
        "add".to_owned(),
        "--".to_owned(),
        path.to_owned(),
    ];
    if let Some(base) = base_ref {
        validate_worktree_base_ref(base)?;
        args.push(base.to_owned());
    }
    Ok(args)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::collections::BTreeMap;
    use std::fs;

    use serde_json::{Map, Value};
    use tempfile::TempDir;

    use super::*;

    #[test]
    fn pinned_folder_publishes_files_without_escaping() {
        let temp = TempDir::new().unwrap();
        let root = temp.path().join("out");
        fs::create_dir(&root).unwrap();
        let pinned = PinnedFolder::open(&root).unwrap();
        assert_eq!(
            pinned.path().to_path_buf(),
            fs::canonicalize(&root).unwrap()
        );
        let published = pinned
            .publish_new_file("inbox/notes.txt", b"download")
            .unwrap();
        assert!(published.starts_with(pinned.path()));
        assert_eq!(fs::read(&published).unwrap(), b"download");
        let error = pinned
            .publish_new_file("inbox/notes.txt", b"changed")
            .unwrap_err();
        assert_eq!(error.code, PATH_ESCAPE_CODE);
        assert_eq!(fs::read(&published).unwrap(), b"download");
        pinned.verify_unchanged().unwrap();
    }

    #[test]
    fn pinned_folder_rejects_invalid_and_escaping_relative_paths() {
        let temp = TempDir::new().unwrap();
        let pinned = PinnedFolder::open(temp.path()).unwrap();
        for relative in [
            "",
            "..",
            "../escape.txt",
            "a/../../escape.txt",
            "/absolute.txt",
            "a\\b.txt",
            "a/./b.txt",
            "a/../b.txt",
            "nested/",
            "nested//file.txt",
            "CON.txt",
            "lpt1",
            "name.",
            "bad\0name.txt",
        ] {
            assert!(
                pinned.resolve_relative(relative).is_err(),
                "accepted {relative:?}"
            );
            assert!(
                pinned.publish_new_file(relative, b"x").is_err(),
                "published {relative:?}"
            );
        }
    }

    #[test]
    fn pinned_folder_open_requires_existing_directory() {
        let temp = TempDir::new().unwrap();
        let missing = temp.path().join("missing");
        assert_eq!(
            PinnedFolder::open(&missing).unwrap_err().code,
            PATH_ESCAPE_CODE
        );
        let file = temp.path().join("file.txt");
        fs::write(&file, b"file").unwrap();
        assert_eq!(
            PinnedFolder::open(&file).unwrap_err().code,
            PATH_ESCAPE_CODE
        );
    }

    #[cfg(unix)]
    #[test]
    fn pinned_folder_open_rejects_symlink_target() {
        use std::os::unix::fs::symlink;

        let temp = TempDir::new().unwrap();
        let target = temp.path().join("target");
        fs::create_dir(&target).unwrap();
        let link = temp.path().join("link");
        symlink(&target, &link).unwrap();
        assert_eq!(
            PinnedFolder::open(&link).unwrap_err().code,
            PATH_ESCAPE_CODE
        );
    }

    #[cfg(unix)]
    #[test]
    fn pinned_folder_rejects_symlinked_children_and_relinked_root() {
        use std::os::unix::fs::symlink;

        let temp = TempDir::new().unwrap();
        let root = temp.path().join("out");
        let outside = temp.path().join("outside");
        fs::create_dir(&root).unwrap();
        fs::create_dir(&outside).unwrap();
        let pinned = PinnedFolder::open(&root).unwrap();
        symlink(&outside, root.join("escape")).unwrap();
        assert_eq!(
            pinned.resolve_relative("escape/file.txt").unwrap_err().code,
            PATH_ESCAPE_CODE
        );
        assert!(pinned.publish_new_file("escape/file.txt", b"no").is_err());
        assert!(!outside.join("file.txt").exists());
        symlink(outside.join("missing.txt"), root.join("dangling.txt")).unwrap();
        assert!(pinned.resolve_relative("dangling.txt").is_err());
        assert!(pinned.publish_new_file("dangling.txt", b"no").is_err());

        let aside = temp.path().join("aside");
        fs::rename(&root, &aside).unwrap();
        let elsewhere = temp.path().join("elsewhere");
        fs::create_dir(&elsewhere).unwrap();
        symlink(&elsewhere, &root).unwrap();
        assert_eq!(
            pinned.verify_unchanged().unwrap_err().code,
            DESTINATION_CHANGED_CODE
        );
        assert_eq!(
            pinned.resolve_relative("file.txt").unwrap_err().code,
            DESTINATION_CHANGED_CODE
        );
        assert!(pinned.publish_new_file("file.txt", b"no").is_err());
        assert!(!elsewhere.join("file.txt").exists());
    }

    #[test]
    fn pinned_folder_rejects_replaced_real_root_at_same_path() {
        let temp = TempDir::new().unwrap();
        let root = temp.path().join("out");
        fs::create_dir(&root).unwrap();
        let pinned = PinnedFolder::open(&root).unwrap();

        let aside = temp.path().join("aside");
        fs::rename(&root, &aside).unwrap();
        fs::create_dir(&root).unwrap();

        assert_eq!(
            pinned.verify_unchanged().unwrap_err().code,
            DESTINATION_CHANGED_CODE
        );
        assert_eq!(
            pinned.resolve_relative("file.txt").unwrap_err().code,
            DESTINATION_CHANGED_CODE
        );
        assert_eq!(
            pinned.publish_new_file("file.txt", b"no").unwrap_err().code,
            DESTINATION_CHANGED_CODE
        );
        assert!(!root.join("file.txt").exists());
        assert!(!aside.join("file.txt").exists());
    }

    #[test]
    fn backup_restore_blocks_traversal_and_allows_normal_paths() {
        let temp = TempDir::new().unwrap();
        let home = temp.path();
        assert_eq!(
            backup_restore_refusal(home, &["..", "outside"]),
            Some(RESTORE_TRAVERSAL_REFUSAL)
        );
        assert_eq!(
            backup_restore_refusal(home, &["notes", "..", "outside"]),
            Some(RESTORE_TRAVERSAL_REFUSAL)
        );
        assert_eq!(
            backup_restore_refusal(home, &[""]),
            Some(RESTORE_TRAVERSAL_REFUSAL)
        );
        assert_eq!(
            backup_restore_refusal(home, &["nested/file.txt"]),
            Some(RESTORE_TRAVERSAL_REFUSAL)
        );
        assert_eq!(
            backup_restore_refusal(
                home,
                &[
                    "sandboxes",
                    "docker",
                    "default",
                    "workspace",
                    "notes",
                    "a.txt"
                ],
            ),
            None
        );
        assert_eq!(
            backup_restore_refusal(
                home,
                &[
                    "profiles",
                    "work",
                    "sandboxes",
                    "docker",
                    "default",
                    "workspace",
                    "notes",
                    "a.txt",
                ],
            ),
            None
        );
        assert_eq!(
            backup_restore_refusal(home, &["skills", "demo", "SKILL.md"]),
            None
        );
    }

    #[cfg(unix)]
    #[test]
    fn backup_restore_refuses_links_below_a_sandbox_task_folder() {
        use std::os::unix::fs::symlink;

        let temp = TempDir::new().unwrap();
        let home = temp.path();
        let workspace = home.join("sandboxes/docker/default/workspace");
        fs::create_dir_all(workspace.join("assets")).unwrap();
        fs::create_dir(home.join("cron")).unwrap();
        fs::write(home.join("cron/jobs.json"), b"host file").unwrap();
        symlink(home.join("cron/jobs.json"), workspace.join("jobs.json")).unwrap();
        symlink("../../../..", workspace.join("assets/escape")).unwrap();
        assert_eq!(
            backup_restore_refusal(
                home,
                &["sandboxes", "docker", "default", "workspace", "jobs.json"],
            ),
            Some(RESTORE_SANDBOX_LINK_REFUSAL)
        );
        assert_eq!(
            backup_restore_refusal(
                home,
                &[
                    "sandboxes",
                    "docker",
                    "default",
                    "workspace",
                    "assets",
                    "escape",
                    "handler.py",
                ],
            ),
            Some(RESTORE_SANDBOX_LINK_REFUSAL)
        );
        let task_home = home.join("sandboxes/docker/default/home");
        symlink(home.join("cron"), &task_home).unwrap();
        assert_eq!(
            backup_restore_refusal(home, &["sandboxes", "docker", "default", "home", "new.txt"]),
            Some(RESTORE_SANDBOX_LINK_REFUSAL)
        );
        assert_eq!(
            backup_restore_refusal(
                home,
                &[
                    "profiles",
                    "work",
                    "sandboxes",
                    "docker",
                    "default",
                    "workspace",
                    "jobs.json",
                ],
            ),
            None
        );
    }

    #[cfg(unix)]
    #[test]
    fn backup_restore_handles_user_links_and_case_folded_sandbox_names() {
        use std::os::unix::fs::symlink;

        let temp = TempDir::new().unwrap();
        let home = temp.path().join("home");
        fs::create_dir(&home).unwrap();
        let shared = home.join("shared-skills");
        fs::create_dir(&shared).unwrap();
        symlink(&shared, home.join("skills")).unwrap();
        assert_eq!(
            backup_restore_refusal(&home, &["skills", "demo", "SKILL.md"]),
            None
        );
        let moved = home.join("moved");
        fs::create_dir(&moved).unwrap();
        fs::create_dir_all(moved.join("docker/default/workspace/notes")).unwrap();
        symlink(&moved, home.join("sandboxes")).unwrap();
        assert_eq!(
            backup_restore_refusal(
                &home,
                &[
                    "sandboxes",
                    "docker",
                    "default",
                    "workspace",
                    "notes",
                    "a.txt"
                ],
            ),
            None
        );

        let outside = temp.path().join("outside");
        fs::create_dir(&outside).unwrap();
        fs::write(outside.join("note.txt"), b"outside").unwrap();
        fs::create_dir_all(home.join("profiles/work")).unwrap();
        symlink(&outside, home.join("profiles/work/escape")).unwrap();
        assert_eq!(
            backup_restore_refusal(&home, &["profiles", "work", "escape", "note.txt"]),
            Some(RESTORE_TRAVERSAL_REFUSAL)
        );

        let upper = home.join("Profiles/work/Sandboxes/docker/default/workspace");
        fs::create_dir_all(&upper).unwrap();
        symlink(home.join("cron/jobs.json"), upper.join("jobs.json")).unwrap();
        assert_eq!(
            backup_restore_refusal(
                &home,
                &[
                    "Profiles",
                    "work",
                    "Sandboxes",
                    "docker",
                    "default",
                    "workspace",
                    "jobs.json",
                ],
            ),
            Some(RESTORE_SANDBOX_LINK_REFUSAL)
        );
    }

    fn provider(name: &str, bundled: bool) -> ComputerUseProviderSpec {
        ComputerUseProviderSpec::new(name, format!("{name} description"), bundled)
    }

    #[test]
    fn disabled_computer_use_providers_are_omitted_and_not_loaded() {
        let providers = vec![
            provider("cua", true),
            provider("cu-alpha", false),
            provider("cu-beta", false),
        ];
        let disabled = vec!["cu-alpha".to_owned(), "cua".to_owned()];
        let visible = visible_computer_use_providers(&providers, &disabled);
        let names: Vec<&str> = visible.iter().map(|item| item.name.as_str()).collect();
        assert_eq!(names, vec!["cua", "cu-beta"]);
        let error = load_computer_use_provider(&providers, &disabled, "cu-alpha").unwrap_err();
        assert_eq!(error.code, PROVIDER_UNAVAILABLE_CODE);
        assert!(error.message.contains("plugins.disabled"));
        assert!(error.message.contains("available: cua, cu-beta"));
        assert_eq!(
            load_computer_use_provider(&providers, &disabled, "cua")
                .unwrap()
                .name,
            "cua"
        );
        let upper_disabled = vec!["CU-ALPHA".to_owned()];
        assert!(load_computer_use_provider(&providers, &upper_disabled, "cu-alpha").is_err());
        assert_eq!(
            load_computer_use_provider(&providers, &[], "cu-alpha")
                .unwrap()
                .name,
            "cu-alpha"
        );
        let missing = load_computer_use_provider(&providers, &[], "missing").unwrap_err();
        assert_eq!(missing.code, PROVIDER_UNAVAILABLE_CODE);
        assert!(
            missing
                .message
                .contains("available: cua, cu-alpha, cu-beta")
        );
    }

    #[test]
    fn bundled_provider_wins_duplicates_and_cannot_be_disabled() {
        let providers = vec![provider("cua", false), provider("cua", true)];
        let disabled = vec!["cua".to_owned()];
        let visible = visible_computer_use_providers(&providers, &disabled);
        assert_eq!(visible.len(), 1);
        assert!(visible[0].bundled);
        assert!(load_computer_use_provider(&providers, &disabled, "cua").is_ok());
    }

    #[test]
    fn parked_provider_requires_explicit_switch_away() {
        let providers = vec![provider("cua", true), provider("cu-alpha", false)];
        let disabled = vec!["cu-alpha".to_owned()];
        let picker = ComputerUseProviderPicker::new(&providers, &disabled, Some("cu-alpha"));
        assert_eq!(picker.choices.len(), 1);
        assert_eq!(picker.choices[0].name, "cua");
        assert_eq!(picker.parked_backend.as_deref(), Some("cu-alpha"));
        assert_eq!(picker.automatic_choice(), None);
        assert!(picker.keep_current_is_default());
        assert_eq!(picker.skip_index(), 1);
        assert_eq!(
            picker.apply_choice("cu-alpha", Some(picker.skip_index())),
            ProviderSelection::KeepCurrent {
                backend: "cu-alpha".to_owned()
            }
        );
        assert_eq!(
            picker.apply_choice("cu-alpha", None),
            ProviderSelection::KeepCurrent {
                backend: "cu-alpha".to_owned()
            }
        );
        assert_eq!(
            picker.apply_choice("cu-alpha", Some(5)),
            ProviderSelection::KeepCurrent {
                backend: "cu-alpha".to_owned()
            }
        );
        assert_eq!(
            picker.apply_choice("cu-alpha", Some(0)),
            ProviderSelection::Switch {
                backend: "cua".to_owned()
            }
        );
    }

    #[test]
    fn single_visible_provider_shortcuts_only_when_not_parked() {
        let providers = vec![provider("cu-alpha", false)];
        let picker = ComputerUseProviderPicker::new(&providers, &[], Some("cu-alpha"));
        assert!(picker.parked_backend.is_none());
        assert_eq!(picker.automatic_choice(), Some("cu-alpha"));
        assert!(!picker.keep_current_is_default());
        let disabled = vec!["cu-alpha".to_owned()];
        let parked = ComputerUseProviderPicker::new(&providers, &disabled, Some("cu-alpha"));
        assert_eq!(parked.choices.len(), 0);
        assert_eq!(parked.automatic_choice(), None);
        assert!(parked.keep_current_is_default());
        assert_eq!(parked.skip_index(), 0);
        assert_eq!(
            parked.apply_choice("cu-alpha", Some(0)),
            ProviderSelection::KeepCurrent {
                backend: "cu-alpha".to_owned()
            }
        );
        let default_picker = ComputerUseProviderPicker::new(&providers, &[], None);
        assert!(default_picker.parked_backend.is_none());
        assert_eq!(
            default_picker.apply_choice("", None),
            ProviderSelection::KeepCurrent {
                backend: "cua".to_owned()
            }
        );
    }

    #[test]
    fn sandbox_placement_keeps_driver_in_sandbox_for_every_permission_mode() {
        for mode in [
            DriverPermissionMode::Standard,
            DriverPermissionMode::Bounded,
            DriverPermissionMode::Unrestricted,
        ] {
            let placement = resolve_driver_placement(
                DesktopPlacement::Terminal,
                true,
                Some(":20"),
                false,
                mode,
            )
            .unwrap();
            assert_eq!(placement.host, DriverHost::Sandbox);
            assert_eq!(placement.permission_mode, DriverPermissionMode::Standard);
        }
    }

    #[test]
    fn sandbox_placement_requires_screen_and_refuses_manifest_without_host_fallback() {
        let missing_display = resolve_driver_placement(
            DesktopPlacement::Terminal,
            true,
            None,
            false,
            DriverPermissionMode::Standard,
        )
        .unwrap_err();
        assert_eq!(missing_display.code, DRIVER_PLACEMENT_REFUSED_CODE);
        assert!(missing_display.message.contains("screen"));
        assert!(
            resolve_driver_placement(
                DesktopPlacement::Terminal,
                true,
                Some("  "),
                false,
                DriverPermissionMode::Standard,
            )
            .is_err()
        );
        assert!(
            resolve_driver_placement(
                DesktopPlacement::Terminal,
                false,
                Some(":20"),
                false,
                DriverPermissionMode::Standard,
            )
            .is_err()
        );
        let manifest = resolve_driver_placement(
            DesktopPlacement::Terminal,
            true,
            Some(":20"),
            true,
            DriverPermissionMode::Bounded,
        )
        .unwrap_err();
        assert_eq!(manifest.code, DRIVER_PLACEMENT_REFUSED_CODE);
        assert!(manifest.message.contains("placement: gateway"));
        let refused = resolve_driver_placement(
            DesktopPlacement::Refused,
            true,
            Some(":20"),
            false,
            DriverPermissionMode::Standard,
        )
        .unwrap_err();
        assert_eq!(refused.code, DRIVER_PLACEMENT_REFUSED_CODE);
    }

    #[test]
    fn gateway_placement_keeps_requested_permission_mode() {
        for mode in [
            DriverPermissionMode::Standard,
            DriverPermissionMode::Bounded,
            DriverPermissionMode::Unrestricted,
        ] {
            let placement =
                resolve_driver_placement(DesktopPlacement::Gateway, false, None, true, mode)
                    .unwrap();
            assert_eq!(placement.host, DriverHost::Gateway);
            assert_eq!(placement.permission_mode, mode);
        }
    }

    #[test]
    fn sandbox_client_env_strips_gateway_seat_and_replies_never_open_host_paths() {
        let env = BTreeMap::from([
            ("PATH".to_owned(), "/bin".to_owned()),
            ("DOCKER_HOST".to_owned(), "unix:///sandbox.sock".to_owned()),
            ("WAYLAND_DISPLAY".to_owned(), "wayland-0".to_owned()),
            ("XDG_SESSION_TYPE".to_owned(), "wayland".to_owned()),
            ("SAFE_MARKER".to_owned(), "kept".to_owned()),
        ]);
        let filtered = sandbox_client_env(&env);
        assert_eq!(filtered.get("PATH").map(String::as_str), Some("/bin"));
        assert_eq!(
            filtered.get("DOCKER_HOST").map(String::as_str),
            Some("unix:///sandbox.sock")
        );
        assert!(filtered.contains_key("SAFE_MARKER"));
        assert!(!filtered.contains_key("WAYLAND_DISPLAY"));
        assert!(!filtered.contains_key("XDG_SESSION_TYPE"));

        let mut sandbox_reply = Map::new();
        sandbox_reply.insert(
            "screenshot_file_path".to_owned(),
            Value::String("/gateway/shot.png".to_owned()),
        );
        sandbox_reply.insert(
            "screenshot_png_b64".to_owned(),
            Value::String("inline-png-bytes".to_owned()),
        );
        sanitize_sandboxed_driver_reply(DriverHost::Sandbox, &mut sandbox_reply);
        assert!(!sandbox_reply.contains_key("screenshot_file_path"));
        assert_eq!(
            sandbox_reply
                .get("screenshot_png_b64")
                .and_then(Value::as_str),
            Some("inline-png-bytes")
        );
        let mut gateway_reply = Map::new();
        gateway_reply.insert(
            "screenshot_file_path".to_owned(),
            Value::String("/host/shot.png".to_owned()),
        );
        sanitize_sandboxed_driver_reply(DriverHost::Gateway, &mut gateway_reply);
        assert!(gateway_reply.contains_key("screenshot_file_path"));
        assert!(driver_reply_may_open_host_path(DriverHost::Gateway));
        assert!(!driver_reply_may_open_host_path(DriverHost::Sandbox));
    }

    #[test]
    fn worktree_base_ref_accepts_safe_git_refs() {
        for reference in [
            "main",
            "HEAD",
            "feature/x",
            "v1.0.0",
            "refs/heads/main",
            "release-1.2",
        ] {
            assert_eq!(validate_worktree_base_ref(reference).unwrap(), reference);
        }
    }

    #[test]
    fn worktree_base_ref_rejects_options_traversal_and_bad_syntax() {
        for reference in [
            "",
            "-b",
            "--lock",
            "--upload-pack=evil",
            " main",
            "main ",
            "main\nnext",
            "main\rnext",
            "main\0next",
            "main\x7fnext",
            "main..next",
            "../main",
            "feature/../x",
            "refs//heads/main",
            "/main",
            "main/",
            ".hidden",
            "feature/.hidden",
            "main.lock",
            "main.",
            "main~1",
            "main^1",
            "main:path",
            "main?",
            "main*",
            "main[0]",
            "main\\path",
            "main@{0}",
            "@",
        ] {
            let error = validate_worktree_base_ref(reference).unwrap_err();
            assert_eq!(
                error.code, INVALID_WORKTREE_REF_CODE,
                "accepted {reference:?}"
            );
            assert!(error.message.contains("invalid worktree base ref"));
        }
    }

    #[test]
    fn worktree_add_args_separate_options_before_path_and_base_ref() {
        let args = worktree_add_args("work/feature", Some("main")).unwrap();
        assert_eq!(args.len(), 5);
        assert_eq!(args[0].as_str(), "worktree");
        assert_eq!(args[1].as_str(), "add");
        assert_eq!(args[2].as_str(), "--");
        assert_eq!(args[3].as_str(), "work/feature");
        assert_eq!(args[4].as_str(), "main");
        let path_only = worktree_add_args("-weird-path", None).unwrap();
        assert_eq!(path_only.len(), 4);
        assert_eq!(path_only[2].as_str(), "--");
        assert_eq!(path_only[3].as_str(), "-weird-path");
        let error = worktree_add_args("work/feature", Some("--lock")).unwrap_err();
        assert_eq!(error.code, INVALID_WORKTREE_REF_CODE);
        assert!(worktree_add_args("", None).is_err());
        assert!(worktree_add_args("bad\0path", None).is_err());
        assert!(worktree_add_args("work", Some("")).is_err());
    }
}
