#![forbid(unsafe_code)]

//! Workspace path confinement.
//!
//! [`PathPolicy`] pins a canonical workspace root (and, on Unix, an open
//! `O_RDONLY | O_DIRECTORY | O_CLOEXEC` directory descriptor for it) and
//! resolves every read or write target inside it.
//!
//! Prefer the descriptor-relative helpers ([`PathPolicy::open_read`],
//! [`PathPolicy::open_read_resolved`], [`PathPolicy::write_atomic`],
//! [`PathPolicy::write_atomic_with_status`], [`PathPolicy::update_file_atomic`],
//! and [`PathPolicy::walk_files_read`]) whenever opening or mutating files: on
//! Unix they traverse every component via `openat(..., O_NOFOLLOW)` anchored to
//! the pinned root descriptor, eliminating check-to-open symlink TOCTOU races
//! and refusing non-regular files (such as FIFOs) without blocking.

use std::ffi::OsStr;
#[cfg(unix)]
use std::ffi::OsString;
use std::fs::File;
use std::io::{Read, Write};
use std::ops::ControlFlow;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(unix)]
use std::time::Duration;
use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(unix)]
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
#[cfg(unix)]
use std::os::unix::ffi::{OsStrExt, OsStringExt};
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
#[cfg(unix)]
use std::sync::Arc;

#[cfg(unix)]
use rustix::fs::{
    AtFlags, CWD, Dir, FileType as RustixFileType, Mode, OFlags, fchmod, fstat, fsync, linkat,
    mkdirat, openat, readlinkat, renameat, statat, symlinkat, unlinkat,
};
#[cfg(any(target_os = "linux", target_os = "macos"))]
use rustix::fs::{RenameFlags, renameat_with};
#[cfg(unix)]
use rustix::io::Errno;

#[cfg(unix)]
use hermes_core::paths::split_trusted_os_prefix;
use hermes_core::{HermesError, HermesResult};

use crate::SecurityViolation;
use crate::outbound_safety::strip_windows_verbatim_drive;

/// Maximum directory nesting depth visited by [`PathPolicy::walk_files_read`].
const MAX_WALK_DEPTH: usize = 256;

/// Maximum number of entries accepted from one directory during a walk.
const MAX_WALK_DIR_ENTRIES: usize = 65_536;

/// Maximum cumulative number of entries accepted during one walk.
const MAX_WALK_TOTAL_ENTRIES: usize = 262_144;

/// Maximum number of path components accepted for one confined path.
#[cfg(unix)]
const MAX_PATH_COMPONENTS: usize = 256;

/// Maximum attempts when creating a unique sibling temporary file.
const TEMP_FILE_MAX_ATTEMPTS: usize = 16;

/// Default input-size limit for [`PathPolicy::update_file_atomic`].
const UPDATE_FILE_DEFAULT_MAX_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum retries for a concurrent `openat`/`mkdirat` race on one component.
#[cfg(unix)]
const MKDIR_RACE_MAX_ATTEMPTS: usize = 4;

/// Process-local monotonic counter disambiguating atomic-write temp files.
static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

#[cfg(unix)]
fn nofollow_dir_flags() -> OFlags {
    OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC
}

#[cfg(unix)]
fn nofollow_read_flags() -> OFlags {
    OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC
}

#[cfg(unix)]
fn nofollow_error_is_link(error: Errno) -> bool {
    error == Errno::LOOP
}

/// Result metadata produced by [`PathPolicy::write_atomic_with_status`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriteOutcome {
    /// Resolved path of the written file anchored under [`PathPolicy::root`].
    pub path: PathBuf,
    /// `true` when the target file did not exist prior to the atomic rename.
    pub created: bool,
}

/// Windows `FILE_ATTRIBUTE_REPARSE_POINT` bit: entries carrying it (symlinks
/// and mount points among them) are refused for file identity.
#[cfg(windows)]
const FILE_ATTRIBUTE_REPARSE_POINT: u64 = 0x0000_0400;

/// Windows `FILE_ATTRIBUTE_REPARSE_POINT` attribute bit as reported by
/// [`std::os::windows::fs::MetadataExt::file_attributes`]: entries carrying
/// it (junctions and mount points among them) must be refused like symbolic
/// links by path-name-based fallback operations.
#[cfg(any(windows, test))]
const WINDOWS_FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

/// Whether Windows file attributes mark the entry as a reparse point.
#[cfg(any(windows, test))]
fn windows_reparse_bits(attributes: u32) -> bool {
    attributes & WINDOWS_FILE_ATTRIBUTE_REPARSE_POINT != 0
}

/// Whether a Windows file identity can distinguish an open file.
///
/// Both the volume serial number and the file index must be present; a zero
/// in either half is not a usable identity and must fail closed rather than
/// yield a comparable value that every missing field would share.
#[cfg(any(windows, test))]
fn windows_identity_is_usable(volume_serial_number: u64, file_index: u64) -> bool {
    volume_serial_number != 0 && file_index != 0
}

/// Stable operating-system identity of an open file, used to detect a
/// concurrent replacement of the entry the caller already opened.
///
/// Unix derives the identity from the device and inode numbers of the open
/// descriptor's own metadata. Windows derives it from the volume serial
/// number and file index reported for the open handle. Comparing the
/// identities of two open handles proves they name the same file even after
/// a concurrent rename or hard-link swap, without relying on spoofable size
/// and timestamp pairs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileIdentity {
    /// Device holding the file (`st_dev`).
    #[cfg(unix)]
    device: u64,
    /// Inode number of the file (`st_ino`).
    #[cfg(unix)]
    index: u64,
    /// Serial number of the volume holding the file.
    #[cfg(windows)]
    volume_serial_number: u64,
    /// Volume-unique file index of the file.
    #[cfg(windows)]
    file_index: u64,
}

/// Capture the operating-system identity of an already open file.
///
/// Windows additionally requires the handle to name a plain disk file and
/// refuses reparse points. Platforms without a stable identity for open
/// files return an error, so callers fail closed instead of falling back to
/// comparable-but-spoofable metadata.
pub fn file_identity(file: &File) -> std::io::Result<FileIdentity> {
    #[cfg(unix)]
    {
        let meta = file.metadata()?;
        Ok(FileIdentity {
            device: meta.dev(),
            index: meta.ino(),
        })
    }
    #[cfg(windows)]
    {
        let information = winapi_util::file::information(file)?;
        if !winapi_util::file::typ(file)?.is_disk() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "file identity requires a disk file",
            ));
        }
        if information.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "file identity refuses reparse points",
            ));
        }
        let volume_serial_number = information.volume_serial_number();
        let file_index = information.file_index();
        if !windows_identity_is_usable(volume_serial_number, file_index) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "file identity unavailable: missing volume serial number or file index",
            ));
        }
        Ok(FileIdentity {
            volume_serial_number,
            file_index,
        })
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = file;
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "platform lacks stable file identity verification",
        ))
    }
}

/// Windows `FILE_FLAG_BACKUP_SEMANTICS` (`0x02000000`): the access flag under
/// which `std::fs::OpenOptions` is allowed to open a directory handle at all.
#[cfg(windows)]
const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;

/// Operating-system identity of the existing directory at `path` as a string.
///
/// Unix reports `<device>:<inode>` from the directory's own metadata; Windows
/// reports `<volume serial number>:<file index>` from a read handle opened
/// with `FILE_FLAG_BACKUP_SEMANTICS`, the only flag under which Windows opens
/// a directory handle. Like [`file_identity`], the identity travels with a
/// rename, so callers can follow a renamed directory without path-name
/// comparisons. An empty string is returned when `path` cannot be opened, the
/// filesystem numbers no directories (inode 0), either half of a Windows
/// identity is zero (a comparable identity needs both, per
/// `windows_identity_is_usable`), or the platform exposes no stable identity.
#[must_use]
pub fn directory_identity_string(path: &Path) -> String {
    #[cfg(unix)]
    {
        let Ok(metadata) = std::fs::metadata(path) else {
            return String::new();
        };
        if metadata.ino() == 0 {
            return String::new();
        }
        format!("{}:{}", metadata.dev(), metadata.ino())
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;

        let Ok(handle) = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
            .open(path)
        else {
            return String::new();
        };
        let Ok(information) = winapi_util::file::information(&handle) else {
            return String::new();
        };
        let volume_serial_number = information.volume_serial_number();
        let file_index = information.file_index();
        if !windows_identity_is_usable(volume_serial_number, file_index) {
            return String::new();
        }
        format!("{volume_serial_number}:{file_index}")
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = path;
        String::new()
    }
}

/// Metadata for one directory entry inspected without following symbolic links.
#[cfg(unix)]
#[derive(Debug)]
pub struct PinnedDirEntry {
    name: OsString,
    is_regular_file: bool,
    is_dir: bool,
    byte_len: u64,
    modified: SystemTime,
}

#[cfg(unix)]
impl PinnedDirEntry {
    /// Return the entry's file name within its pinned parent directory.
    #[must_use]
    pub fn name(&self) -> &OsStr {
        &self.name
    }

    /// Report whether no-follow metadata identifies a regular file.
    ///
    /// Symbolic links always report `false`, even when their target is a
    /// regular file.
    #[must_use]
    pub fn is_regular_file(&self) -> bool {
        self.is_regular_file
    }

    /// Report whether no-follow metadata identifies a directory.
    ///
    /// Symbolic links always report `false`, even when their target is a
    /// directory.
    #[must_use]
    pub fn is_dir(&self) -> bool {
        self.is_dir
    }

    /// Return the entry size captured by the no-follow metadata lookup.
    #[must_use]
    pub fn byte_len(&self) -> u64 {
        self.byte_len
    }

    /// Return the entry modification time, clamped to the Unix epoch if necessary.
    #[must_use]
    pub fn modified(&self) -> SystemTime {
        self.modified
    }
}

/// Filesystem sandbox confining reads and writes to one canonical root directory.
#[derive(Debug, Clone)]
pub struct PathPolicy {
    root: PathBuf,
    #[cfg(unix)]
    root_dir: Arc<OwnedFd>,
}

/// Open directory stack anchored beneath [`PathPolicy::root_dir`].
#[cfg(unix)]
type DirStack = Vec<(OsString, OwnedFd)>;

/// Relative path step produced after validating confinement boundaries.
#[cfg(unix)]
#[derive(Debug, Clone)]
enum WalkStep {
    Normal(OsString),
    Parent,
}

/// Identity of an existing write target compared immediately before the
/// descriptor-anchored `renameat` on Unix.
#[cfg(unix)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StatIdentity {
    dev: u64,
    ino: u64,
    size: i64,
    mtime: i64,
    mtime_nsec: i64,
    ctime: i64,
    ctime_nsec: i64,
}

impl PathPolicy {
    /// Create a policy rooted at `root`, which must already exist as a directory.
    ///
    /// The root is canonicalized once and, on Unix, opened as a pinned directory
    /// descriptor so later descriptor-relative operations cannot be escaped even
    /// if ancestor directories or the root path are renamed. Any exact Windows
    /// local-drive verbatim prefix added by `std::fs::canonicalize` (`\\?\C:\...`)
    /// is removed, so [`PathPolicy::root`], [`PathPolicy::check_read`], and
    /// [`PathPolicy::check_write`] report the plain `C:\...` drive form that
    /// other path guards compare against.
    pub fn new(root: impl Into<PathBuf>) -> HermesResult<Self> {
        let raw = root.into();
        let canonical = std::fs::canonicalize(&raw).map_err(|err| {
            SecurityViolation::PathEscape(format!(
                "workspace root '{}' cannot be canonicalized: {err}",
                raw.display()
            ))
        })?;
        let canonical = strip_windows_verbatim_drive(&canonical);
        #[cfg(unix)]
        {
            let root_dir =
                openat(CWD, &canonical, nofollow_dir_flags(), Mode::empty()).map_err(|err| {
                    SecurityViolation::PathEscape(format!(
                        "workspace root '{}' cannot be opened as a directory: {err}",
                        canonical.display()
                    ))
                })?;
            Ok(Self {
                root: canonical,
                root_dir: Arc::new(root_dir),
            })
        }
        #[cfg(not(unix))]
        {
            if !canonical.is_dir() {
                return Err(SecurityViolation::PathEscape(format!(
                    "workspace root '{}' is not a directory",
                    canonical.display()
                ))
                .into());
            }
            Ok(Self { root: canonical })
        }
    }

    /// The canonical workspace root every checked path must stay under.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Report whether metadata describes a symbolic link or another Windows
    /// reparse point (a junction or mount point among them).
    ///
    /// Windows junctions and mount points are directories carrying the
    /// reparse-point attribute rather than symlink file types, so the
    /// attribute bit is inspected alongside `is_symlink()` to refuse them
    /// identically. Every other platform, Unix included, has no reparse
    /// points and reports plain symlink metadata only. Callers use this for
    /// path-name-based fallback operations that must not traverse, open, or
    /// replace such an entry.
    #[must_use]
    pub fn metadata_is_link_or_reparse(meta: &std::fs::Metadata) -> bool {
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;

            meta.file_type().is_symlink() || windows_reparse_bits(meta.file_attributes())
        }
        #[cfg(not(windows))]
        {
            meta.file_type().is_symlink()
        }
    }

    /// Resolve `path` for reading and return its canonical, confined form.
    ///
    /// Relative paths resolve against the root. The target must exist and its
    /// canonical form must stay under the root, which refuses symlinks (or symlink
    /// chains) that escape the workspace.
    pub fn check_read(&self, path: &Path) -> HermesResult<PathBuf> {
        let resolved = strip_windows_verbatim_drive(&self.root.join(path));
        #[cfg(not(unix))]
        self.reject_symlinked_components_under_root(&resolved)?;
        let canonical = std::fs::canonicalize(&resolved).map_err(|err| {
            SecurityViolation::PathEscape(format!(
                "read target '{}' cannot be resolved: {err}",
                resolved.display()
            ))
        })?;
        let canonical = strip_windows_verbatim_drive(&canonical);
        self.ensure_inside_root(&canonical)
    }

    /// Resolve `path` for writing and return its canonical, confined form.
    ///
    /// The path may name a not-yet-existing file: the nearest existing ancestor is
    /// canonicalized and the remaining tail is reattached. `..` components are
    /// rejected outright, a symlink sitting at the target is refused, and any parent
    /// (existing or dangling) whose canonical location escapes the root is refused.
    pub fn check_write(&self, path: &Path) -> HermesResult<PathBuf> {
        if path.components().any(|c| matches!(c, Component::ParentDir)) {
            return Err(SecurityViolation::PathEscape(format!(
                "write target '{}' must not contain '..' components",
                path.display()
            ))
            .into());
        }

        let resolved = strip_windows_verbatim_drive(&self.root.join(path));
        #[cfg(not(unix))]
        self.reject_symlinked_components_under_root(&resolved)?;
        // The target already exists.
        if let Ok(meta) = std::fs::symlink_metadata(&resolved) {
            if Self::metadata_is_link_or_reparse(&meta) {
                tracing::warn!(target = %resolved.display(), "write to symlink target refused");
                return Err(SecurityViolation::PathEscape(format!(
                    "write target '{}' is a symlink",
                    resolved.display()
                ))
                .into());
            }
            let canonical = std::fs::canonicalize(&resolved).map_err(|err| {
                SecurityViolation::PathEscape(format!(
                    "write target '{}' cannot be resolved: {err}",
                    resolved.display()
                ))
            })?;
            let canonical = strip_windows_verbatim_drive(&canonical);
            return self.ensure_inside_root(&canonical);
        }

        // The target does not exist yet (or a component is missing): anchor on the
        // nearest existing ancestor, then reattach the missing tail.
        let mut anchor = resolved.as_path();
        while !anchor.exists() {
            let Some(parent) = anchor.parent() else {
                return Err(SecurityViolation::PathEscape(format!(
                    "write target '{}' has no existing ancestor",
                    resolved.display()
                ))
                .into());
            };
            anchor = parent;
        }
        let canonical_anchor = std::fs::canonicalize(anchor).map_err(|err| {
            SecurityViolation::PathEscape(format!(
                "ancestor '{}' of write target cannot be resolved: {err}",
                anchor.display()
            ))
        })?;
        let canonical_anchor = strip_windows_verbatim_drive(&canonical_anchor);
        let mut probe = self.ensure_inside_root(&canonical_anchor)?;
        let tail = resolved.strip_prefix(anchor).map_err(|err| {
            SecurityViolation::PathEscape(format!(
                "write tail extraction failed for '{}': {err}",
                resolved.display()
            ))
        })?;
        // Refuse symlinks hiding inside the not-yet-existing tail (e.g. dangling
        // links that would be followed on a later write).
        for component in tail.components() {
            probe.push(component);
            if let Ok(meta) = std::fs::symlink_metadata(&probe)
                && Self::metadata_is_link_or_reparse(&meta)
            {
                tracing::warn!(target = %probe.display(), "symlink in write path refused");
                return Err(SecurityViolation::PathEscape(format!(
                    "write path '{}' traverses a symlink",
                    probe.display()
                ))
                .into());
            }
        }
        Ok(probe)
    }

    /// Open a regular file for reading relative to the pinned workspace root.
    ///
    /// On Unix, every directory component and the final component are opened
    /// with `O_NOFOLLOW` (plus `O_NONBLOCK` on the final file so FIFOs never
    /// stall the caller) and `metadata().is_file()` is verified on the opened
    /// descriptor.
    pub fn open_read(&self, path: &Path) -> HermesResult<File> {
        self.open_read_resolved(path).map(|(file, _)| file)
    }

    /// Open a regular file for reading relative to the pinned workspace root,
    /// returning both the open [`File`] and its resolved path under [`Self::root`].
    pub fn open_read_resolved(&self, path: &Path) -> HermesResult<(File, PathBuf)> {
        #[cfg(unix)]
        {
            let steps = self.parse_steps(path, true, true, "read target")?;
            let (stack, final_name) = self.walk_read_parent(&steps, path, "read target")?;
            let Some(file_name) = final_name else {
                return Err(SecurityViolation::PathEscape(format!(
                    "read target '{}' is not a regular file",
                    path.display()
                ))
                .into());
            };
            let resolved = self.path_from_stack(&stack, Some(&file_name));
            let parent_fd = stack
                .last()
                .map_or_else(|| self.root_dir.as_fd(), |(_, fd)| fd.as_fd());
            let file = open_regular_file_at(parent_fd, &file_name, &resolved, "read target")?;
            Ok((file, resolved))
        }
        #[cfg(not(unix))]
        {
            validate_raw_path(path, true, "read target")?;
            let resolved = match self.check_read(path) {
                Ok(resolved) => resolved,
                Err(refusal) => return Err(self.missing_read_target(path).unwrap_or(refusal)),
            };
            let not_regular = || -> HermesError {
                SecurityViolation::PathEscape(format!(
                    "read target '{}' is not a regular file",
                    resolved.display()
                ))
                .into()
            };
            let meta = std::fs::symlink_metadata(&resolved)?;
            if Self::metadata_is_link_or_reparse(&meta) {
                return Err(SecurityViolation::PathEscape(format!(
                    "read target '{}' is a symlink",
                    resolved.display()
                ))
                .into());
            }
            // Refuse a directory by metadata: Windows cannot open one as a file, so the
            // open below would report a permission error instead.
            if !meta.is_file() {
                return Err(not_regular());
            }
            let file = File::open(&resolved)?;
            if !file.metadata()?.is_file() {
                return Err(not_regular());
            }
            Ok((file, resolved))
        }
    }

    /// Report a confined read target that does not exist as `NotFound`.
    ///
    /// [`PathPolicy::check_read`] refuses every path it cannot canonicalize. This tells an
    /// absent file from a refused path, as the descriptor walk does on Unix, and returns
    /// `None` when the original refusal stands.
    #[cfg(not(unix))]
    fn missing_read_target(&self, path: &Path) -> Option<HermesError> {
        let confined = self.check_write(path).ok()?;
        let error = std::fs::symlink_metadata(confined).err()?;
        (error.kind() == std::io::ErrorKind::NotFound).then(|| error.into())
    }

    /// Open an existing directory under the pinned workspace root using
    /// descriptor-relative `openat(..., O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)`
    /// traversal, returning both the pinned [`OwnedFd`] and its resolved path.
    ///
    /// Every directory component (including the final target) is opened with
    /// `O_NOFOLLOW`, preventing check-to-use symlink escapes. `fstat` verifies
    /// that the opened descriptor is a directory before returning.
    #[cfg(unix)]
    pub fn open_dir(&self, path: &Path) -> HermesResult<(OwnedFd, PathBuf)> {
        let steps = self.parse_steps(path, true, false, "directory target")?;
        let (mut stack, final_name) = self.walk_read_parent(&steps, path, "directory target")?;
        let resolved = self.path_from_stack(&stack, final_name.as_deref());
        let flags = nofollow_dir_flags();
        let dir_fd = if let Some(name) = final_name {
            let parent_fd = stack
                .last()
                .map_or_else(|| self.root_dir.as_fd(), |(_, fd)| fd.as_fd());
            openat(parent_fd, &name, flags, Mode::empty()).map_err(|err| {
                classify_open_error(parent_fd, &name, &resolved, "directory target", err)
            })?
        } else {
            match stack.pop() {
                Some((_, fd)) => fd,
                None => openat(self.root_dir.as_fd(), ".", flags, Mode::empty())
                    .map_err(std::io::Error::from)?,
            }
        };
        drop(stack);
        let stat = fstat(dir_fd.as_fd()).map_err(std::io::Error::from)?;
        if RustixFileType::from_raw_mode(stat.st_mode) != RustixFileType::Directory {
            return Err(SecurityViolation::PathEscape(format!(
                "directory target '{}' is not a directory",
                resolved.display()
            ))
            .into());
        }
        Ok((dir_fd, resolved))
    }

    /// Tighten an open directory to owner-only permissions through its descriptor.
    ///
    /// # Errors
    ///
    /// Returns an error when the pinned directory cannot be changed to mode `0o700`.
    #[cfg(unix)]
    pub fn make_dir_private(dir_fd: &OwnedFd) -> std::io::Result<()> {
        fchmod(dir_fd, Mode::from_raw_mode(0o700)).map_err(std::io::Error::from)
    }

    /// Open or create `path` as a mode-0700 directory without following any
    /// symbolic link below its trusted OS-level prefix or at its leaf.
    ///
    /// Trailing separators are stripped before splitting the parent and leaf so a
    /// symlink cannot hide behind a trailing slash. The filesystem root `/` is
    /// rejected outright. Parent components are walked one step at a time below
    /// the anchor chosen by [`split_trusted_os_prefix`]: a standard OS directory
    /// such as macOS `/var` (a link to `/private/var`), otherwise `/` for absolute
    /// paths or the current directory for relative ones. Every step uses
    /// `openat(..., O_DIRECTORY | O_NOFOLLOW)`, creating missing components with
    /// `mkdirat(..., 0o700)` and re-opening on an `EEXIST` race. The final leaf is
    /// opened or created with mode `0o700`, verified to be owned by the current
    /// effective UID, tightened with `fchmod(0o700)`, and verified to carry no
    /// group or other permission bits.
    ///
    /// # Errors
    ///
    /// Returns [`HermesError::Security`] when the leaf is owned by another UID,
    /// retains group or other permission bits, or traverses/names a symbolic
    /// link, [`HermesError::Validation`] when `path` is empty, names `/`, has a
    /// non-normal leaf or a `..` parent component, or is not a directory, and
    /// [`HermesError::Io`] for every other filesystem failure.
    #[cfg(unix)]
    pub fn open_or_create_private_dir(path: &Path) -> HermesResult<OwnedFd> {
        match Self::open_or_create_private_dir_io(path) {
            Ok(dir_fd) => Ok(dir_fd),
            Err(error) => match error.kind() {
                std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::InvalidData => {
                    Err(HermesError::Security(error.to_string()))
                }
                std::io::ErrorKind::InvalidInput | std::io::ErrorKind::NotADirectory => {
                    Err(HermesError::Validation(error.to_string()))
                }
                _ => Err(HermesError::Io(error)),
            },
        }
    }

    #[cfg(unix)]
    fn open_or_create_private_dir_io(path: &Path) -> std::io::Result<OwnedFd> {
        let bytes = path.as_os_str().as_bytes();
        let mut trimmed_len = bytes.len();
        while trimmed_len > 1 && bytes[trimmed_len - 1] == b'/' {
            trimmed_len -= 1;
        }
        let cleaned = Path::new(OsStr::from_bytes(&bytes[..trimmed_len]));
        let invalid_path = || {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "private directory path '{}' has no normal leaf",
                    path.display()
                ),
            )
        };
        if cleaned.as_os_str().is_empty() || cleaned == Path::new("/") {
            return Err(invalid_path());
        }

        let raw = cleaned.as_os_str().as_bytes();
        let leaf_start = raw
            .iter()
            .rposition(|byte| *byte == b'/')
            .map_or(0, |index| index + 1);
        let raw_leaf = &raw[leaf_start..];
        if raw_leaf.is_empty()
            || raw_leaf == b"."
            || raw_leaf == b".."
            || !matches!(cleaned.components().next_back(), Some(Component::Normal(_)))
        {
            return Err(invalid_path());
        }
        let Some(leaf) = OsStr::from_bytes(raw_leaf).to_str() else {
            return Err(invalid_path());
        };
        validate_at_file_name(leaf, "private directory leaf")?;
        let parent = match cleaned.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent,
            _ => Path::new("."),
        };

        let dir_flags = nofollow_dir_flags();
        let (anchor, parent_tail) = split_trusted_os_prefix(parent);
        let mut ancestor_fd =
            openat(CWD, &anchor, dir_flags, Mode::empty()).map_err(std::io::Error::from)?;
        let mut parent_components = 0_usize;
        for component in parent_tail.components() {
            match component {
                Component::RootDir | Component::CurDir => {}
                Component::Normal(name) => {
                    parent_components += 1;
                    if parent_components > MAX_PATH_COMPONENTS {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidInput,
                            format!(
                                "private directory path '{}' exceeds the maximum parent depth of {MAX_PATH_COMPONENTS}",
                                path.display()
                            ),
                        ));
                    }
                    ancestor_fd =
                        open_or_create_private_parent_at(ancestor_fd.as_fd(), name, path)?;
                }
                Component::ParentDir | Component::Prefix(_) => return Err(invalid_path()),
            }
        }

        let parent_fd = ancestor_fd.as_fd();
        let leaf_name = OsStr::new(leaf);
        let open_leaf = || {
            openat(parent_fd, leaf_name, dir_flags, Mode::empty())
                .map_err(|error| private_dir_component_error(parent_fd, leaf_name, path, error))
        };
        let dir_fd = match open_leaf() {
            Ok(fd) => fd,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                match mkdirat(parent_fd, leaf_name, Mode::from_raw_mode(0o700)) {
                    Ok(()) | Err(Errno::EXIST) => {}
                    Err(error) => {
                        return Err(private_dir_component_error(
                            parent_fd, leaf_name, path, error,
                        ));
                    }
                }
                open_leaf()?
            }
            Err(error) => return Err(error),
        };
        let stat = fstat(dir_fd.as_fd()).map_err(std::io::Error::from)?;
        if RustixFileType::from_raw_mode(stat.st_mode) != RustixFileType::Directory {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotADirectory,
                format!(
                    "private directory leaf '{}' is not a directory",
                    path.display()
                ),
            ));
        }
        let dir_file = File::from(dir_fd);
        let metadata = dir_file.metadata()?;
        let actual_uid = metadata.uid();
        let dir_fd = OwnedFd::from(dir_file);
        let current_uid = rustix::process::geteuid().as_raw();
        if !private_dir_owner_matches(actual_uid, current_uid) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                format!(
                    "private directory leaf '{}' is owned by uid {actual_uid}, not the current effective uid {current_uid}",
                    path.display()
                ),
            ));
        }
        fchmod(dir_fd.as_fd(), Mode::from_raw_mode(0o700)).map_err(std::io::Error::from)?;
        let stat = fstat(dir_fd.as_fd()).map_err(std::io::Error::from)?;
        if stat.st_mode & 0o077 != 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "private directory retains group or other permissions",
            ));
        }
        Ok(dir_fd)
    }

    /// Open an existing directory at `path` without following a symbolic link
    /// at its leaf, returning the pinned [`OwnedFd`].
    ///
    /// Trailing `/` separators are stripped first (preserving `"/"` itself) so
    /// a trailing slash cannot make the kernel follow a leaf symlink. The
    /// directory is then opened directly with
    /// `openat(..., O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)` and
    /// verified through `fstat`, so there is no metadata-inspection-then-pin
    /// window in which a concurrent symlink swap of `path` could redirect the
    /// descriptor outside the intended directory.
    ///
    /// # Errors
    ///
    /// Returns [`HermesError::Security`] when `path` names a symbolic link
    /// (including a symlink to a non-directory surfaced as `ENOTDIR`),
    /// [`HermesError::Validation`] when `path` names an existing
    /// non-directory, and [`HermesError::Io`] for every other failure
    /// (including a missing path).
    #[cfg(unix)]
    pub fn open_existing_dir_nofollow(path: &Path) -> HermesResult<OwnedFd> {
        let bytes = path.as_os_str().as_bytes();
        let mut trimmed_len = bytes.len();
        while trimmed_len > 1 && bytes[trimmed_len - 1] == b'/' {
            trimmed_len -= 1;
        }
        let cleaned = Path::new(OsStr::from_bytes(&bytes[..trimmed_len]));
        let flags = nofollow_dir_flags();
        let dir_fd = match openat(CWD, cleaned, flags, Mode::empty()) {
            Ok(dir_fd) => dir_fd,
            Err(error) if nofollow_error_is_link(error) => {
                return Err(SecurityViolation::PathEscape(format!(
                    "path '{}' names a symlink",
                    path.display()
                ))
                .into());
            }
            Err(Errno::NOTDIR) => {
                // A leaf symlink to a non-directory may surface as ENOTDIR
                // rather than ELOOP; classify by no-follow metadata so it
                // still reports a security refusal. The pin already failed,
                // so this inspection cannot introduce a use-after-check race.
                let is_symlink = std::fs::symlink_metadata(cleaned)
                    .is_ok_and(|meta| Self::metadata_is_link_or_reparse(&meta));
                if is_symlink {
                    return Err(SecurityViolation::PathEscape(format!(
                        "path '{}' names a symlink",
                        path.display()
                    ))
                    .into());
                }
                return Err(HermesError::Validation(format!(
                    "path '{}' is not a directory",
                    path.display()
                )));
            }
            Err(err) => return Err(HermesError::Io(std::io::Error::from(err))),
        };
        let stat = fstat(dir_fd.as_fd()).map_err(std::io::Error::from)?;
        if RustixFileType::from_raw_mode(stat.st_mode) != RustixFileType::Directory {
            return Err(HermesError::Validation(format!(
                "path '{}' is not a directory",
                path.display()
            )));
        }
        Ok(dir_fd)
    }

    /// Open or create a regular lock file directly beneath a pinned directory.
    ///
    /// The returned file is opened read-write, non-blocking, and with close-on-exec
    /// enabled. Symbolic links and non-regular entries are refused.
    ///
    /// # Errors
    ///
    /// Returns an error if `file_name` is invalid, the entry cannot be opened
    /// without following a symbolic link, or it is not a regular file.
    #[cfg(unix)]
    pub fn open_lock_file_in_dir(dir_fd: &OwnedFd, file_name: &str) -> std::io::Result<File> {
        validate_at_file_name(file_name, "lock file name")?;
        let fd = match openat(
            dir_fd,
            file_name,
            OFlags::CREATE | OFlags::RDWR | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
            Mode::from_raw_mode(0o600),
        ) {
            Ok(fd) => fd,
            Err(error) if nofollow_error_is_link(error) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "pinned lock file entry is a symlink",
                ));
            }
            Err(error) => return Err(std::io::Error::from(error)),
        };
        let file = File::from(fd);
        if !file.metadata()?.is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "pinned lock file entry is not a regular file",
            ));
        }
        Ok(file)
    }

    /// Read a pinned directory and inspect each entry with `SYMLINK_NOFOLLOW`.
    ///
    /// No entry is opened by an absolute or root-derived pathname. The returned
    /// metadata describes symbolic links themselves rather than their targets.
    ///
    /// # Errors
    ///
    /// Returns an error when the directory cannot be scanned or an entry cannot
    /// be inspected through the pinned descriptor. Entries removed between
    /// enumeration and inspection are skipped.
    #[cfg(unix)]
    pub fn read_dir_entries_in_dir(dir_fd: &OwnedFd) -> std::io::Result<Vec<PinnedDirEntry>> {
        Self::read_dir_entries_in_dir_bounded(dir_fd, usize::MAX)
            .map(|(entries, _truncated)| entries)
    }

    /// Read at most `max_entries` pinned directory entries and report truncation.
    ///
    /// Scanning stops as soon as one entry beyond `max_entries` is observed, so a
    /// directory with an unbounded number of children can never force unbounded
    /// work. The second tuple element is `true` exactly when the directory holds
    /// more than `max_entries` entries.
    ///
    /// Every entry is inspected with `fstatat(..., AT_SYMLINK_NOFOLLOW)` through
    /// the pinned descriptor, so symbolic links report `is_regular_file = false`
    /// and `is_dir = false` and are never traversed.
    ///
    /// # Errors
    ///
    /// Returns an error when the directory cannot be scanned or an entry cannot
    /// be inspected through the pinned descriptor. Entries removed between
    /// enumeration and inspection are skipped.
    #[cfg(unix)]
    pub fn read_dir_entries_in_dir_bounded(
        dir_fd: &OwnedFd,
        max_entries: usize,
    ) -> std::io::Result<(Vec<PinnedDirEntry>, bool)> {
        let scan_fd = openat(
            dir_fd,
            ".",
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(std::io::Error::from)?;
        let mut reader = Dir::read_from(scan_fd.as_fd()).map_err(std::io::Error::from)?;
        let mut entries = Vec::new();
        let mut truncated = false;
        while let Some(entry) = reader.read() {
            let entry = entry.map_err(std::io::Error::from)?;
            let name_bytes = entry.file_name().to_bytes();
            if name_bytes == b"." || name_bytes == b".." {
                continue;
            }
            if entries.len() >= max_entries {
                truncated = true;
                break;
            }
            let name = OsStr::from_bytes(name_bytes);
            let stat = match statat(dir_fd, name, AtFlags::SYMLINK_NOFOLLOW) {
                Ok(stat) => stat,
                Err(Errno::NOENT) => continue,
                Err(error) => return Err(std::io::Error::from(error)),
            };
            let byte_len = u64::try_from(stat.st_size).map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "pinned directory entry has a negative size",
                )
            })?;
            let seconds = u64::try_from(stat.st_mtime).unwrap_or(0);
            let nanoseconds = u32::try_from(stat.st_mtime_nsec)
                .unwrap_or(0)
                .min(999_999_999);
            let modified = UNIX_EPOCH
                .checked_add(Duration::new(seconds, nanoseconds))
                .unwrap_or(UNIX_EPOCH);
            let file_type = RustixFileType::from_raw_mode(stat.st_mode);
            entries.push(PinnedDirEntry {
                name: name.to_os_string(),
                is_regular_file: file_type == RustixFileType::RegularFile,
                is_dir: file_type == RustixFileType::Directory,
                byte_len,
                modified,
            });
        }
        Ok((entries, truncated))
    }

    /// Unlink a regular file directly beneath a pinned directory.
    ///
    /// Returns `false` when the entry is already absent. Symbolic links and all
    /// other non-regular entries are refused rather than unlinked.
    ///
    /// # Errors
    ///
    /// Returns an error if `file_name` is invalid, metadata cannot be read, the
    /// entry is not a regular file, or the descriptor-relative unlink fails.
    #[cfg(unix)]
    pub fn unlink_regular_in_dir(dir_fd: &OwnedFd, file_name: &str) -> std::io::Result<bool> {
        validate_at_file_name(file_name, "unlink file name")?;
        let stat = match statat(dir_fd, file_name, AtFlags::SYMLINK_NOFOLLOW) {
            Ok(stat) => stat,
            Err(Errno::NOENT) => return Ok(false),
            Err(error) => return Err(std::io::Error::from(error)),
        };
        if RustixFileType::from_raw_mode(stat.st_mode) != RustixFileType::RegularFile {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "pinned unlink entry is not a regular file",
            ));
        }
        match unlinkat(dir_fd, file_name, AtFlags::empty()) {
            Ok(()) => Ok(true),
            Err(Errno::NOENT) => Ok(false),
            Err(error) => Err(std::io::Error::from(error)),
        }
    }

    /// Unlink a regular file beneath a pinned directory only while it still
    /// carries a pinned device and inode identity.
    ///
    /// The entry is inspected with `fstatat(..., AT_SYMLINK_NOFOLLOW)` and the
    /// unlink runs only when the entry is still a regular file whose device
    /// and inode match an identity captured from a still-open descriptor, so
    /// an entry replaced after that descriptor was opened is left untouched
    /// instead of being removed by mistake. Holding the descriptor open across
    /// the call keeps the kernel from recycling the pinned inode while the
    /// comparison runs. The comparison and the `unlinkat` remain two separate
    /// kernel calls, and neither POSIX nor a pinned descriptor offers an
    /// unlink-by-inode primitive: a process that does not cooperate with the
    /// caller's cross-process lock and swaps the entry between them still
    /// has the replacement unlinked by name. Processes that do cooperate are
    /// serialized by that lock and cannot interleave such a swap. Returns
    /// `false` when the entry is absent or no longer carries the pinned
    /// identity.
    ///
    /// # Errors
    ///
    /// Returns an error if `file_name` is invalid, metadata cannot be read, the
    /// entry is not a regular file, or the descriptor-relative unlink fails.
    #[cfg(unix)]
    pub fn unlink_matching_regular_in_dir(
        dir_fd: &OwnedFd,
        file_name: &str,
        expected_dev: u64,
        expected_ino: u64,
    ) -> std::io::Result<bool> {
        validate_at_file_name(file_name, "unlink file name")?;
        let stat = match statat(dir_fd, file_name, AtFlags::SYMLINK_NOFOLLOW) {
            Ok(stat) => stat,
            Err(Errno::NOENT) => return Ok(false),
            Err(error) => return Err(std::io::Error::from(error)),
        };
        if RustixFileType::from_raw_mode(stat.st_mode) != RustixFileType::RegularFile {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "pinned unlink entry is not a regular file",
            ));
        }
        if stat_device_and_inode(&stat) != (expected_dev, expected_ino) {
            return Ok(false);
        }
        match unlinkat(dir_fd, file_name, AtFlags::empty()) {
            Ok(()) => Ok(true),
            Err(Errno::NOENT) => Ok(false),
            Err(error) => Err(std::io::Error::from(error)),
        }
    }

    /// Report whether `file_name` is positively absent directly beneath a
    /// pinned directory.
    ///
    /// The entry is inspected with `fstatat(..., AT_SYMLINK_NOFOLLOW)`; only a
    /// reported `ENOENT` proves absence. Any entry that is present (a
    /// directory, regular file, or symbolic link alike) reports `false`, and
    /// every inspection failure other than `ENOENT` (such as `EACCES` or
    /// `EIO`) also reports `false`, so a caller never mistakes an unreadable
    /// entry for proof that nothing is there.
    ///
    /// # Errors
    ///
    /// Returns an error only when `file_name` is not one normal file name.
    #[cfg(unix)]
    pub fn entry_missing_in_dir(dir_fd: &OwnedFd, file_name: &str) -> std::io::Result<bool> {
        validate_at_file_name(file_name, "entry name")?;
        match statat(dir_fd, file_name, AtFlags::SYMLINK_NOFOLLOW) {
            Err(Errno::NOENT) => Ok(true),
            Err(_) | Ok(_) => Ok(false),
        }
    }

    /// Remove one empty directory directly beneath a pinned directory.
    ///
    /// The entry is inspected with `SYMLINK_NOFOLLOW` and then removed with
    /// `unlinkat(..., AT_REMOVEDIR)` relative to `dir_fd`, so a symbolic link is
    /// never traversed and a concurrently-created symlink is refused by the
    /// kernel. Returns `false` when the entry is already absent.
    ///
    /// # Errors
    ///
    /// Returns an error if `dir_name` is invalid, the entry is not a directory,
    /// the directory is not empty, or the descriptor-relative removal fails.
    #[cfg(unix)]
    pub fn remove_empty_dir_in_dir(dir_fd: &OwnedFd, dir_name: &str) -> std::io::Result<bool> {
        validate_at_file_name(dir_name, "directory name")?;
        let stat = match statat(dir_fd, dir_name, AtFlags::SYMLINK_NOFOLLOW) {
            Ok(stat) => stat,
            Err(Errno::NOENT) => return Ok(false),
            Err(error) => return Err(std::io::Error::from(error)),
        };
        if RustixFileType::from_raw_mode(stat.st_mode) != RustixFileType::Directory {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "pinned directory entry is not a directory",
            ));
        }
        match unlinkat(dir_fd, dir_name, AtFlags::REMOVEDIR) {
            Ok(()) => Ok(true),
            Err(Errno::NOTEMPTY) => Err(std::io::Error::new(
                std::io::ErrorKind::DirectoryNotEmpty,
                "pinned directory is not empty",
            )),
            Err(error) => Err(std::io::Error::from(error)),
        }
    }

    /// Atomically replace one file beneath a pinned directory with mode `0o600`.
    ///
    /// The temporary file creation, permission change, data sync, rename, and
    /// directory sync are all relative to the pinned directory descriptor.
    ///
    /// # Errors
    ///
    /// Returns an error if `file_name` is invalid or any filesystem operation fails.
    #[cfg(unix)]
    pub fn write_atomic_in_dir(
        dir_fd: &OwnedFd,
        file_name: &str,
        bytes: &[u8],
    ) -> std::io::Result<()> {
        validate_at_file_name(file_name, "atomic write file name")?;
        let (temp_name, mut file) =
            create_unique_temp_at(dir_fd.as_fd(), Mode::from_raw_mode(0o600))?;
        let mut temp_guard = TempEntryGuard::new(dir_fd.as_fd(), temp_name.clone());
        let result = (|| -> std::io::Result<()> {
            fchmod(file.as_fd(), Mode::from_raw_mode(0o600)).map_err(std::io::Error::from)?;
            file.write_all(bytes)?;
            file.sync_all()?;
            drop(file);
            let _ = inspect_write_target_at(
                dir_fd.as_fd(),
                OsStr::new(file_name),
                Path::new(file_name),
            )
            .map_err(io_error_from_hermes)?;
            renameat(dir_fd, &temp_name, dir_fd, file_name).map_err(std::io::Error::from)?;
            fsync(dir_fd).map_err(std::io::Error::from)
        })();
        if result.is_ok() {
            temp_guard.disarm();
        }
        result
    }

    /// Open a regular file for reading directly beneath a pinned directory.
    ///
    /// Returns `Ok(None)` when the entry is absent. Symbolic links and non-regular
    /// entries return an error, and the non-blocking, close-on-exec open cannot
    /// stall on a FIFO.
    ///
    /// # Errors
    ///
    /// Returns an error if `file_name` is invalid, the entry cannot be opened
    /// without following a symbolic link, or it is not a regular file.
    #[cfg(unix)]
    pub fn open_regular_read_in_dir(
        dir_fd: &OwnedFd,
        file_name: &str,
    ) -> std::io::Result<Option<File>> {
        validate_at_file_name(file_name, "read file name")?;
        let fd = match openat(dir_fd, file_name, nofollow_read_flags(), Mode::empty()) {
            Ok(fd) => fd,
            Err(Errno::NOENT) => return Ok(None),
            Err(error) if nofollow_error_is_link(error) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "pinned read entry is a symlink",
                ));
            }
            Err(error) => return Err(std::io::Error::from(error)),
        };
        let file = File::from(fd);
        if !file.metadata()?.is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "pinned read entry is not a regular file",
            ));
        }
        Ok(Some(file))
    }

    /// Walk `path`'s parent directories under the pinned workspace root using
    /// `openat(..., O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)` and return the opened
    /// parent directory descriptor alongside the validated final file name.
    ///
    /// When `create_parents` is `true`, missing intermediate directories are
    /// created with `mkdirat(..., 0o755)` and any `EEXIST` race is re-opened
    /// with `O_DIRECTORY | O_NOFOLLOW` so a concurrent symlink is still refused.
    #[cfg(unix)]
    pub fn ensure_dir_and_open_parent(
        &self,
        path: &Path,
        create_parents: bool,
    ) -> HermesResult<(OwnedFd, OsString)> {
        let (stack, file_name, _) = self.open_write_parent(path, create_parents, "write target")?;
        let parent_fd = match stack.into_iter().next_back() {
            Some((_, fd)) => fd,
            None => openat(
                self.root_dir.as_fd(),
                ".",
                OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
                Mode::empty(),
            )
            .map_err(std::io::Error::from)?,
        };
        Ok((parent_fd, file_name))
    }

    /// Create a mode-0700 directory with one validated name beneath `parent_fd`.
    ///
    /// # Errors
    ///
    /// Returns an error if `name` is not a single normal path component or if
    /// the descriptor-relative directory creation fails.
    #[cfg(unix)]
    pub fn mkdir_private_at(parent_fd: &OwnedFd, name: &str) -> std::io::Result<()> {
        validate_at_file_name(name, "directory name")?;
        mkdirat(parent_fd, name, Mode::from_bits_truncate(0o700)).map_err(std::io::Error::from)
    }

    /// Read the raw target of a symbolic link named `name` beneath `parent_fd`.
    ///
    /// # Errors
    ///
    /// Returns an error if `name` is not a single normal path component or if
    /// `readlinkat` fails.
    #[cfg(unix)]
    pub fn read_link_in_dir(parent_fd: &OwnedFd, name: &str) -> std::io::Result<PathBuf> {
        validate_at_file_name(name, "symlink name")?;
        let target = readlinkat(parent_fd, name, Vec::new()).map_err(std::io::Error::from)?;
        Ok(PathBuf::from(OsString::from_vec(target.into_bytes())))
    }

    /// Create a symbolic link named `link_name` pointing to `target` beneath `parent_fd`.
    ///
    /// # Errors
    ///
    /// Returns an error if `link_name` is not a single normal path component or
    /// if `symlinkat` fails.
    #[cfg(unix)]
    pub fn symlink_in_dir(
        parent_fd: &OwnedFd,
        target: &Path,
        link_name: &str,
    ) -> std::io::Result<()> {
        validate_at_file_name(link_name, "symlink name")?;
        symlinkat(target, parent_fd, link_name).map_err(std::io::Error::from)
    }

    /// Rename one directory entry beneath `parent_fd` without replacing `new_name`.
    ///
    /// Linux and macOS use `RENAME_NOREPLACE` as one atomic operation. Other Unix
    /// targets publish regular files with an atomic `linkat` (failing with
    /// `AlreadyExists` when the target exists) followed by `unlinkat` of the old
    /// name.
    ///
    /// # Errors
    ///
    /// Returns an error if either name is not a single normal path component, if
    /// the target already exists, or if the descriptor-relative rename fails.
    #[cfg(unix)]
    pub fn rename_noreplace_at(
        parent_fd: &OwnedFd,
        old_name: &str,
        new_name: &str,
    ) -> std::io::Result<()> {
        validate_at_file_name(old_name, "old rename name")?;
        validate_at_file_name(new_name, "new rename name")?;
        rename_noreplace_os_at(
            parent_fd.as_fd(),
            OsStr::new(old_name),
            OsStr::new(new_name),
        )
    }

    /// Create a previously absent file at `path` without overwriting an existing entry.
    ///
    /// On Unix, bytes are synced to a unique sibling temporary file and published
    /// with a no-replace rename. Other platforms use an exclusive `create_new` open.
    ///
    /// # Errors
    ///
    /// Returns [`std::io::ErrorKind::AlreadyExists`] wrapped in [`HermesError::Io`]
    /// if the target is an existing regular file or appears before publication.
    /// Symlinked parents, symlink targets, and other non-regular targets are refused.
    pub fn write_new_atomic(
        &self,
        path: &Path,
        bytes: &[u8],
        create_parents: bool,
    ) -> HermesResult<PathBuf> {
        #[cfg(unix)]
        {
            let (stack, file_name, resolved) =
                self.open_write_parent(path, create_parents, "write target")?;
            let parent_fd = stack
                .last()
                .map_or_else(|| self.root_dir.as_fd(), |(_, fd)| fd.as_fd());
            if inspect_write_target_at(parent_fd, &file_name, &resolved)?.is_some() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    format!("write target '{}' already exists", resolved.display()),
                )
                .into());
            }
            let (temp_name, mut file) =
                create_unique_temp_at(parent_fd, Mode::from_raw_mode(0o644))?;
            let mut temp_guard = TempEntryGuard::new(parent_fd, temp_name.clone());
            let result = (|| -> HermesResult<()> {
                file.write_all(bytes)?;
                file.sync_all()?;
                drop(file);
                rename_noreplace_os_at(parent_fd, &temp_name, &file_name)?;
                fsync(parent_fd).map_err(std::io::Error::from)?;
                Ok(())
            })();
            if result.is_ok() {
                temp_guard.disarm();
            }
            result.map(|()| resolved)
        }
        #[cfg(not(unix))]
        {
            validate_raw_path(path, true, "write target")?;
            let resolved = self.check_write(path)?;
            match std::fs::symlink_metadata(&resolved) {
                Ok(meta) if Self::metadata_is_link_or_reparse(&meta) => {
                    return Err(SecurityViolation::PathEscape(format!(
                        "write target '{}' is a symlink",
                        resolved.display()
                    ))
                    .into());
                }
                Ok(meta) if meta.is_file() => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::AlreadyExists,
                        format!("write target '{}' already exists", resolved.display()),
                    )
                    .into());
                }
                Ok(_) => {
                    return Err(SecurityViolation::PathEscape(format!(
                        "write target '{}' is not a regular file",
                        resolved.display()
                    ))
                    .into());
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(err.into()),
            }
            if create_parents {
                let parent = resolved.parent().ok_or_else(|| {
                    SecurityViolation::PathEscape(format!(
                        "write target '{}' has no parent",
                        resolved.display()
                    ))
                })?;
                std::fs::create_dir_all(parent)?;
            }
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&resolved)?;
            file.write_all(bytes)?;
            file.sync_all()?;
            Ok(resolved)
        }
    }

    /// Atomically write `bytes` to `path` inside the pinned workspace root.
    ///
    /// Rejects `..`, symlinked parent directories, symlinked targets (including
    /// dangling links), and non-regular existing targets. When `create_parents`
    /// is `true`, missing parent directories are created step-by-step via
    /// `mkdirat`.
    pub fn write_atomic(
        &self,
        path: &Path,
        bytes: &[u8],
        create_parents: bool,
    ) -> HermesResult<()> {
        self.write_atomic_with_status(path, bytes, create_parents)
            .map(|_| ())
    }

    /// Atomically write `bytes` to `path` inside the pinned workspace root and
    /// report whether the file was newly created.
    pub fn write_atomic_with_status(
        &self,
        path: &Path,
        bytes: &[u8],
        create_parents: bool,
    ) -> HermesResult<WriteOutcome> {
        #[cfg(unix)]
        {
            let (stack, file_name, resolved) =
                self.open_write_parent(path, create_parents, "write target")?;
            let parent_fd = stack
                .last()
                .map_or_else(|| self.root_dir.as_fd(), |(_, fd)| fd.as_fd());
            let initial_stat = inspect_write_target_at(parent_fd, &file_name, &resolved)?;
            let preserve_mode = initial_stat.map(|(_, mode)| mode);
            let created = write_temp_and_rename_at(
                parent_fd,
                &file_name,
                &resolved,
                bytes,
                preserve_mode,
                PublishIntent::CreateOrReplace,
            )?;
            Ok(WriteOutcome {
                path: resolved,
                created,
            })
        }
        #[cfg(not(unix))]
        {
            validate_raw_path(path, true, "write target")?;
            let resolved = self.check_write(path)?;
            let existed = match std::fs::symlink_metadata(&resolved) {
                Ok(meta) => {
                    if Self::metadata_is_link_or_reparse(&meta) {
                        return Err(SecurityViolation::PathEscape(format!(
                            "write target '{}' is a symlink",
                            resolved.display()
                        ))
                        .into());
                    }
                    if !meta.is_file() {
                        return Err(SecurityViolation::PathEscape(format!(
                            "write target '{}' is not a regular file",
                            resolved.display()
                        ))
                        .into());
                    }
                    true
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => false,
                Err(err) => return Err(err.into()),
            };
            atomic_write_fallback(&resolved, bytes, create_parents)?;
            Ok(WriteOutcome {
                path: resolved,
                created: !existed,
            })
        }
    }

    /// Atomically write `bytes` after verifying the pinned resolved target.
    ///
    /// The `verify` callback runs after the target's parent directory and any
    /// existing target have been pinned, so it can re-validate the exact path
    /// that will be replaced; the target's identity is re-checked immediately
    /// before the temporary file is renamed into place. Passing
    /// `previous_max_bytes` asks for the existing regular file's contents to be
    /// read from the same pinned parent and handed to `verify`; a larger
    /// existing file fails closed. When the target does not exist yet, `verify`
    /// receives `None`.
    ///
    /// On Unix, an existing target is opened exactly once with `O_NOFOLLOW`:
    /// the contents handed to `verify`, the preserved mode, and the identity
    /// compared before `renameat` all come from that one descriptor, which is
    /// held open until the rename finished so its inode cannot be recycled
    /// while the entry is unlinked concurrently. POSIX `renameat` has no
    /// compare-and-swap primitive, so a target swapped inside the final
    /// check-to-rename window is detected by the immediately preceding
    /// identity comparison rather than refused by the rename itself; the
    /// pinned parent descriptors and `O_NOFOLLOW` opening still confine every
    /// step to the workspace root, so no swap can redirect the write outside
    /// it. When the target does not exist yet, the temporary file is instead
    /// published with `linkat`, which atomically fails with `EEXIST` when a
    /// concurrent writer created the entry in the race window.
    ///
    /// Other platforms have no descriptor-anchored rename: Windows in practice
    /// must resolve names with `std::fs::rename` at the moment of the call.
    /// There the existing target is opened once and held open across
    /// `verify`, every existing path component below the root is re-checked
    /// for symbolic links and reparse points before the contents are read,
    /// and the parent chain plus the target's operating-system file identity
    /// are re-verified immediately before the temporary file is created and
    /// again immediately before the replacing rename. Missing parent
    /// directories are created one component at a time, each verified as a
    /// non-symlink directory inside the root before the next one is created,
    /// and after the rename the parent chain and the replaced entry are
    /// verified once more. Those re-checks narrow, but cannot close, the
    /// window between the final check and the rename itself: a namespace
    /// change committed inside that window is detected only afterwards.
    pub fn write_atomic_with_verified_target<F>(
        &self,
        path: &Path,
        bytes: &[u8],
        create_parents: bool,
        previous_max_bytes: Option<u64>,
        verify: F,
    ) -> HermesResult<WriteOutcome>
    where
        F: FnOnce(&Path, Option<&[u8]>) -> HermesResult<()>,
    {
        #[cfg(unix)]
        {
            let (stack, file_name, resolved) =
                self.open_write_parent(path, create_parents, "write target")?;
            let parent_fd = stack
                .last()
                .map_or_else(|| self.root_dir.as_fd(), |(_, fd)| fd.as_fd());
            // Open the existing target once with `O_NOFOLLOW`: the contents
            // handed to `verify`, the preserved mode, and the identity compared
            // before the rename all come from this pinned descriptor, which is
            // held open until the rename finished so its inode cannot be
            // recycled while the entry is unlinked concurrently.
            let existing =
                open_existing_regular_file_at(parent_fd, &file_name, &resolved, "write target")?;
            let (previous, preserve_mode, intent) = match existing.as_ref() {
                Some(file) => {
                    let stat = fstat(file.as_fd()).map_err(std::io::Error::from)?;
                    let mode =
                        Mode::from_raw_mode(stat.st_mode) & (Mode::RWXU | Mode::RWXG | Mode::RWXO);
                    let previous = match previous_max_bytes {
                        Some(max_bytes) => Some(read_update_contents(file, &resolved, max_bytes)?),
                        None => None,
                    };
                    (
                        previous,
                        Some(mode),
                        PublishIntent::Replace(stat_identity(&stat)),
                    )
                }
                None => (None, None, PublishIntent::CreateExclusive),
            };
            verify(&resolved, previous.as_deref())?;
            let created = write_temp_and_rename_at(
                parent_fd,
                &file_name,
                &resolved,
                bytes,
                preserve_mode,
                intent,
            )?;
            drop(existing);
            Ok(WriteOutcome {
                path: resolved,
                created,
            })
        }
        #[cfg(not(unix))]
        {
            validate_raw_path(path, true, "write target")?;
            let resolved = self.check_write(path)?;
            // Refuse symbolic links and reparse points on every existing
            // component below the root before the target is opened.
            self.reject_symlinked_components_under_root(&resolved)?;
            let previous_handle = match std::fs::symlink_metadata(&resolved) {
                Ok(meta) => {
                    if Self::metadata_is_link_or_reparse(&meta) {
                        return Err(SecurityViolation::PathEscape(format!(
                            "write target '{}' is a symlink",
                            resolved.display()
                        ))
                        .into());
                    }
                    if !meta.is_file() {
                        return Err(SecurityViolation::PathEscape(format!(
                            "write target '{}' is not a regular file",
                            resolved.display()
                        ))
                        .into());
                    }
                    Some(File::open(&resolved)?)
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
                Err(err) => return Err(err.into()),
            };
            // The opened handle is kept until the rename finished, and its
            // operating-system identity is re-compared immediately before
            // the rename replaces the entry.
            let expected = match previous_handle.as_ref() {
                Some(file) => Some(file_identity(file)?),
                None => None,
            };
            // Re-verify the parent chain before `verify` runs; the write path
            // below re-checks it around the temporary file and the rename.
            if resolved
                .parent()
                .is_some_and(|parent| std::fs::symlink_metadata(parent).is_ok())
            {
                self.verify_confined_parent(&resolved)?;
            }
            let previous = match (previous_handle.as_ref(), previous_max_bytes) {
                (Some(file), Some(max_bytes)) => {
                    Some(read_update_contents(file, &resolved, max_bytes)?)
                }
                _ => None,
            };
            verify(&resolved, previous.as_deref())?;
            let created =
                self.atomic_write_verified_fallback(&resolved, bytes, create_parents, expected)?;
            drop(previous_handle);
            Ok(WriteOutcome {
                path: resolved,
                created,
            })
        }
    }

    /// Remove a directory tree beneath the pinned workspace root without
    /// following symbolic links. The workspace root itself is never removed.
    pub fn remove_dir_recursive(&self, path: &Path) -> HermesResult<()> {
        #[cfg(unix)]
        {
            let steps = self.parse_steps(path, false, false, "removal target")?;
            let (mut stack, final_name) = self.walk_read_parent(&steps, path, "removal target")?;
            let Some(file_name) = final_name else {
                return Err(SecurityViolation::PathEscape(
                    "refusing to remove the workspace root itself".to_owned(),
                )
                .into());
            };
            let stack_len = stack.len();
            let resolved = self.path_from_stack(&stack, Some(&file_name));
            let owned_parent = stack.pop().map(|(_, fd)| fd);
            drop(stack);
            let parent_fd = owned_parent
                .as_ref()
                .map_or_else(|| self.root_dir.as_fd(), AsFd::as_fd);
            remove_open_dir_at(parent_fd, &file_name, &resolved, stack_len, 0)
        }
        #[cfg(not(unix))]
        {
            validate_raw_path(path, false, "removal target")?;
            let resolved = strip_windows_verbatim_drive(&self.check_write(path)?);
            let root = strip_windows_verbatim_drive(&self.root);
            if resolved == root {
                return Err(SecurityViolation::PathEscape(
                    "refusing to remove the workspace root itself".to_owned(),
                )
                .into());
            }
            let meta = std::fs::symlink_metadata(&resolved)?;
            if Self::metadata_is_link_or_reparse(&meta) || !meta.is_dir() {
                return Err(SecurityViolation::PathEscape(format!(
                    "removal target '{}' is not a real directory",
                    resolved.display()
                ))
                .into());
            }
            let base_depth = resolved
                .strip_prefix(&root)
                .map_or(0, |relative| relative.components().count());
            remove_dir_bounded(&resolved, base_depth, 0)
        }
    }

    /// Read an existing confined regular file of at most 16 MiB, transform its
    /// contents with `transform`, and atomically replace it inside the same pinned
    /// parent directory.
    ///
    /// On Unix, both the read and the atomic replacement share the same verified
    /// parent descriptor and the target's seven-field `StatIdentity` (`dev`,
    /// `ino`, `size`, `mtime`, `mtime_nsec`, `ctime`, `ctime_nsec`) is checked
    /// before `renameat`, returning a conflict error if the file was replaced,
    /// modified, or removed concurrently. Returns `(resolved_path, bytes_written)`.
    pub fn update_file_atomic<F>(&self, path: &Path, transform: F) -> HermesResult<(PathBuf, usize)>
    where
        F: FnOnce(&Path, &[u8]) -> HermesResult<Vec<u8>>,
    {
        self.update_file_atomic_bounded(path, UPDATE_FILE_DEFAULT_MAX_BYTES, transform)
    }

    /// Bounded variant of [`PathPolicy::update_file_atomic`], rejecting an input
    /// or transformed output larger than `max_bytes`.
    pub fn update_file_atomic_bounded<F>(
        &self,
        path: &Path,
        max_bytes: u64,
        transform: F,
    ) -> HermesResult<(PathBuf, usize)>
    where
        F: FnOnce(&Path, &[u8]) -> HermesResult<Vec<u8>>,
    {
        self.update_file_atomic_bounded_inner(path, max_bytes, false, transform)
    }

    /// Bounded variant of [`PathPolicy::update_file_atomic`] that additionally
    /// refuses a target with more than one hard link.
    ///
    /// On Unix the link count is checked on the exact descriptor that is read
    /// and atomically replaced, so a link added between any separate check and
    /// this update cannot redirect the write through the second name.
    pub fn update_file_atomic_bounded_single_link<F>(
        &self,
        path: &Path,
        max_bytes: u64,
        transform: F,
    ) -> HermesResult<(PathBuf, usize)>
    where
        F: FnOnce(&Path, &[u8]) -> HermesResult<Vec<u8>>,
    {
        self.update_file_atomic_bounded_inner(path, max_bytes, true, transform)
    }

    fn update_file_atomic_bounded_inner<F>(
        &self,
        path: &Path,
        max_bytes: u64,
        require_single_link: bool,
        transform: F,
    ) -> HermesResult<(PathBuf, usize)>
    where
        F: FnOnce(&Path, &[u8]) -> HermesResult<Vec<u8>>,
    {
        #[cfg(unix)]
        {
            let (stack, file_name, resolved) =
                self.open_write_parent(path, false, "write target")?;
            let parent_fd = stack
                .last()
                .map_or_else(|| self.root_dir.as_fd(), |(_, fd)| fd.as_fd());
            let file = open_regular_file_at(parent_fd, &file_name, &resolved, "write target")?;
            let stat = fstat(file.as_fd()).map_err(std::io::Error::from)?;
            if require_single_link && stat.st_nlink > 1 {
                return Err(SecurityViolation::PathEscape(format!(
                    "write target '{}' has multiple hard links",
                    resolved.display()
                ))
                .into());
            }
            let expected = stat_identity(&stat);
            let mode = Mode::from_raw_mode(stat.st_mode) & (Mode::RWXU | Mode::RWXG | Mode::RWXO);
            let original = read_update_contents(&file, &resolved, max_bytes)?;

            // Keep `file` open across `transform` and `renameat` so the kernel
            // cannot recycle its inode number if the entry is unlinked concurrently.
            let updated = transform(&resolved, &original)?;
            let bytes_written = updated.len();
            if u64::try_from(bytes_written).unwrap_or(u64::MAX) > max_bytes {
                return Err(HermesError::Validation(format!(
                    "write target '{}' exceeds the {max_bytes}-byte update limit",
                    resolved.display()
                )));
            }
            write_temp_and_rename_at(
                parent_fd,
                &file_name,
                &resolved,
                &updated,
                Some(mode),
                PublishIntent::Replace(expected),
            )?;
            drop(file);
            Ok((resolved, bytes_written))
        }
        #[cfg(not(unix))]
        {
            let _ = require_single_link;
            validate_raw_path(path, true, "write target")?;
            let resolved = self.check_write(path)?;
            let meta = std::fs::symlink_metadata(&resolved)?;
            if Self::metadata_is_link_or_reparse(&meta) {
                return Err(SecurityViolation::PathEscape(format!(
                    "write target '{}' is a symbolic link or reparse point",
                    resolved.display()
                ))
                .into());
            }
            if !meta.is_file() {
                return Err(SecurityViolation::PathEscape(format!(
                    "write target '{}' is not a regular file",
                    resolved.display()
                ))
                .into());
            }
            let file = File::open(&resolved)?;
            // Pin the operating-system identity of the opened handle so the
            // entry the update replaces is proven to still be the file that
            // was read when the identity is compared immediately before the
            // replacing rename. Platforms without a stable identity fail
            // closed rather than skipping the verification.
            let expected = Some(file_identity(&file)?);
            let original = read_update_contents(&file, &resolved, max_bytes)?;
            // Windows may refuse to replace a file that is still open.
            drop(file);
            let updated = transform(&resolved, &original)?;
            let bytes_written = updated.len();
            if u64::try_from(bytes_written).unwrap_or(u64::MAX) > max_bytes {
                return Err(HermesError::Validation(format!(
                    "write target '{}' exceeds the {max_bytes}-byte update limit",
                    resolved.display()
                )));
            }
            // Replacing an existing file goes through the verified
            // fallback: the parent chain and every path component are
            // re-verified around the write, and the pinned identity is
            // compared immediately before the replacing rename.
            self.atomic_write_verified_fallback(&resolved, &updated, false, expected)?;
            Ok((resolved, bytes_written))
        }
    }

    /// Visit regular files under `path` (a single regular file or directory)
    /// without following symlinks.
    ///
    /// `skip_dir` is called on each child subdirectory's file name (not on
    /// `path` itself) and returns `true` to prune that directory without opening
    /// it. `visit` receives each file's workspace-relative path and opened
    /// read-only regular [`File`], returning [`ControlFlow::Break`] to stop
    /// early. Returns the resolved starting path under [`Self::root`].
    pub fn walk_files_read<S, V>(
        &self,
        path: &Path,
        mut skip_dir: S,
        mut visit: V,
    ) -> HermesResult<PathBuf>
    where
        S: FnMut(&OsStr) -> bool,
        V: FnMut(&Path, File) -> HermesResult<ControlFlow<()>>,
    {
        #[cfg(unix)]
        {
            let steps = self.parse_steps(path, true, false, "read target")?;
            let (mut stack, final_name) = self.walk_read_parent(&steps, path, "read target")?;
            let (start_dir, start_rel) = if let Some(name) = final_name {
                let resolved = self.path_from_stack(&stack, Some(&name));
                let rel = relative_from_stack(&stack, Some(&name));
                let parent_fd = stack
                    .last()
                    .map_or_else(|| self.root_dir.as_fd(), |(_, fd)| fd.as_fd());
                let fd = openat(parent_fd, &name, nofollow_read_flags(), Mode::empty()).map_err(
                    |err| classify_open_error(parent_fd, &name, &resolved, "read target", err),
                )?;
                let file = File::from(fd);
                let meta = file.metadata()?;
                if meta.is_file() {
                    let _ = visit(&rel, file)?;
                    return Ok(resolved);
                }
                if !meta.is_dir() {
                    return Err(SecurityViolation::PathEscape(format!(
                        "read target '{}' is not a regular file or directory",
                        resolved.display()
                    ))
                    .into());
                }
                let dir_fd = OwnedFd::from(file);
                (dir_fd, rel)
            } else {
                let rel = relative_from_stack(&stack, None);
                let dir_fd = match stack.pop() {
                    Some((_, fd)) => fd,
                    None => openat(
                        self.root_dir.as_fd(),
                        ".",
                        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
                        Mode::empty(),
                    )
                    .map_err(std::io::Error::from)?,
                };
                (dir_fd, rel)
            };

            let start_resolved = self.root.join(&start_rel);
            self.walk_directory_frames(start_dir, start_rel, &mut skip_dir, &mut visit)?;
            Ok(start_resolved)
        }
        #[cfg(not(unix))]
        {
            self.walk_files_read_fallback(path, &mut skip_dir, &mut visit)
        }
    }

    /// Visit regular files under `path` on platforms without descriptor-
    /// relative traversal.
    ///
    /// Every directory and file entry is inspected with `symlink_metadata`
    /// immediately before it is read or opened. Entries whose metadata cannot
    /// be read are skipped fail-closed, and symbolic links and other reparse
    /// points are never traversed or opened.
    #[cfg(not(unix))]
    fn walk_files_read_fallback<S, V>(
        &self,
        path: &Path,
        skip_dir: &mut S,
        visit: &mut V,
    ) -> HermesResult<PathBuf>
    where
        S: FnMut(&OsStr) -> bool,
        V: FnMut(&Path, File) -> HermesResult<ControlFlow<()>>,
    {
        validate_raw_path(path, false, "read target")?;
        let start = self.check_read(path)?;
        let start_meta = std::fs::symlink_metadata(&start)?;
        if Self::metadata_is_link_or_reparse(&start_meta) {
            return Err(SecurityViolation::PathEscape(format!(
                "read target '{}' is a symbolic link or reparse point",
                start.display()
            ))
            .into());
        }
        if start_meta.is_file() {
            let rel = start.strip_prefix(&self.root).unwrap_or(start.as_path());
            // Re-verify the entry itself immediately before the handle is
            // opened, so a link swapped in front of the open is not followed.
            match std::fs::symlink_metadata(&start) {
                Ok(meta) if Self::metadata_is_link_or_reparse(&meta) => {
                    return Err(SecurityViolation::PathEscape(format!(
                        "read target '{}' is a symbolic link or reparse point",
                        start.display()
                    ))
                    .into());
                }
                Ok(_) => {}
                Err(error) => return Err(error.into()),
            }
            let file = File::open(&start)?;
            if file.metadata()?.is_file() {
                let _ = visit(rel, file)?;
            }
            return Ok(start);
        }
        if !start_meta.is_dir() {
            return Err(SecurityViolation::PathEscape(format!(
                "read target '{}' is not a regular file or directory",
                start.display()
            ))
            .into());
        }
        let mut total_entries = 0_usize;
        let mut stack: Vec<(PathBuf, usize)> = vec![(start.clone(), 0)];
        while let Some((dir, depth)) = stack.pop() {
            // Re-verify the directory itself immediately before it is read,
            // so a link swapped in front of the read is not traversed. A
            // directory whose metadata cannot be read is skipped fail-closed.
            match std::fs::symlink_metadata(&dir) {
                Ok(meta) if Self::metadata_is_link_or_reparse(&meta) || !meta.is_dir() => {
                    tracing::warn!(
                        path = %dir.display(),
                        "skipping linked or non-directory search entry"
                    );
                    continue;
                }
                Ok(_) => {}
                Err(error) => {
                    tracing::warn!(
                        path = %dir.display(),
                        %error,
                        "skipping search entry with unreadable metadata"
                    );
                    continue;
                }
            }
            let read_dir = match std::fs::read_dir(&dir) {
                Ok(rd) => rd,
                Err(error) => {
                    tracing::warn!(path = %dir.display(), %error, "skipping unreadable search entry");
                    continue;
                }
            };
            let entries = collect_walk_directory_entries(
                read_dir,
                &dir,
                &mut total_entries,
                MAX_WALK_DIR_ENTRIES,
                MAX_WALK_TOTAL_ENTRIES,
            )?;
            for entry in entries.into_iter().rev() {
                let name = entry.file_name();
                let child = entry.path();
                let Ok(meta) = std::fs::symlink_metadata(&child) else {
                    continue;
                };
                if Self::metadata_is_link_or_reparse(&meta) {
                    continue;
                }
                if meta.is_dir() {
                    if !skip_dir(&name) && depth + 1 < MAX_WALK_DEPTH {
                        stack.push((child, depth + 1));
                    }
                } else if meta.is_file() {
                    // Re-verify the entry itself immediately before the
                    // handle is opened, so a link swapped in front of the
                    // open is not followed.
                    match std::fs::symlink_metadata(&child) {
                        Ok(recheck)
                            if Self::metadata_is_link_or_reparse(&recheck)
                                || !recheck.is_file() =>
                        {
                            continue;
                        }
                        Ok(_) => {}
                        Err(_) => continue,
                    }
                    let Ok(file) = File::open(&child) else {
                        continue;
                    };
                    if !file.metadata().is_ok_and(|m| m.is_file()) {
                        continue;
                    }
                    let rel = child.strip_prefix(&self.root).unwrap_or(child.as_path());
                    if visit(rel, file)?.is_break() {
                        return Ok(start);
                    }
                }
            }
        }
        Ok(start)
    }

    #[cfg(unix)]
    fn walk_directory_frames<S, V>(
        &self,
        start_dir: OwnedFd,
        start_rel: PathBuf,
        skip_dir: &mut S,
        visit: &mut V,
    ) -> HermesResult<()>
    where
        S: FnMut(&OsStr) -> bool,
        V: FnMut(&Path, File) -> HermesResult<ControlFlow<()>>,
    {
        let start_resolved = self.root.join(&start_rel);
        let mut total_entries = 0_usize;
        let mut frames = vec![WalkFrame::new(
            start_dir,
            start_rel,
            &start_resolved,
            &mut total_entries,
        )?];
        while let Some(frame) = frames.last_mut() {
            let Some((name, raw_entry_type)) = frame.entries.pop() else {
                frames.pop();
                continue;
            };
            let child_rel = frame.rel.join(&name);
            let entry_type = if raw_entry_type == RustixFileType::Unknown {
                match statat(frame.dir.as_fd(), &name, AtFlags::SYMLINK_NOFOLLOW) {
                    Ok(stat) => RustixFileType::from_raw_mode(stat.st_mode),
                    Err(error) => {
                        tracing::warn!(
                            path = %child_rel.display(),
                            %error,
                            "skipping search entry with unreadable metadata"
                        );
                        continue;
                    }
                }
            } else {
                raw_entry_type
            };
            if matches!(
                entry_type,
                RustixFileType::Symlink
                    | RustixFileType::Fifo
                    | RustixFileType::Socket
                    | RustixFileType::CharacterDevice
                    | RustixFileType::BlockDevice
            ) {
                continue;
            }
            let skip_dir_checked = entry_type == RustixFileType::Directory;
            if skip_dir_checked && skip_dir(&name) {
                continue;
            }
            let fd = match openat(
                frame.dir.as_fd(),
                &name,
                nofollow_read_flags(),
                Mode::empty(),
            ) {
                Ok(fd) => fd,
                Err(error) => {
                    tracing::warn!(
                        path = %child_rel.display(),
                        %error,
                        "skipping unreadable search entry"
                    );
                    continue;
                }
            };
            let file = File::from(fd);
            let meta = match file.metadata() {
                Ok(meta) => meta,
                Err(error) => {
                    tracing::warn!(
                        path = %child_rel.display(),
                        %error,
                        "skipping search entry with unreadable metadata"
                    );
                    continue;
                }
            };
            if meta.is_file() {
                if visit(&child_rel, file)?.is_break() {
                    break;
                }
            } else if meta.is_dir() {
                if !skip_dir_checked && skip_dir(&name) {
                    continue;
                }
                if frames.len() >= MAX_WALK_DEPTH {
                    tracing::warn!(
                        path = %child_rel.display(),
                        max_depth = MAX_WALK_DEPTH,
                        "skipping search directory past maximum depth"
                    );
                    continue;
                }
                let child_resolved = self.root.join(&child_rel);
                let next_frame = WalkFrame::new(
                    OwnedFd::from(file),
                    child_rel,
                    &child_resolved,
                    &mut total_entries,
                )?;
                frames.push(next_frame);
            }
        }
        Ok(())
    }

    /// Reject `candidate` unless it lies inside the canonical root.
    ///
    /// Both sides are compared in the plain drive form, so a candidate that
    /// `std::fs::canonicalize` returned as `\\?\C:\...` is still recognized as
    /// confined to a root stored as `C:\...` (and vice versa).
    fn ensure_inside_root(&self, candidate: &Path) -> HermesResult<PathBuf> {
        let candidate = strip_windows_verbatim_drive(candidate);
        let root = strip_windows_verbatim_drive(&self.root);
        if candidate.starts_with(&root) {
            return Ok(candidate);
        }
        tracing::warn!(
            root = %root.display(),
            target = %candidate.display(),
            "path escapes workspace root"
        );
        Err(SecurityViolation::PathEscape(format!(
            "path '{}' escapes workspace root '{}'",
            candidate.display(),
            root.display()
        ))
        .into())
    }

    /// Refuse `resolved` when any existing component below the canonical root
    /// is a symbolic link or reparse point.
    ///
    /// Components that do not exist yet are skipped: the missing tail was
    /// already validated by [`PathPolicy::check_write`], and components that
    /// come into existence later are re-checked by
    /// [`PathPolicy::verify_confined_parent`] around the write.
    #[cfg(any(not(unix), test))]
    fn reject_symlinked_components_under_root(&self, resolved: &Path) -> HermesResult<()> {
        let resolved = strip_windows_verbatim_drive(resolved);
        let root = strip_windows_verbatim_drive(&self.root);
        let tail = resolved.strip_prefix(&root).map_err(|_| {
            SecurityViolation::PathEscape(format!(
                "write target '{}' escapes workspace root '{}'",
                resolved.display(),
                root.display()
            ))
        })?;
        let mut probe = root;
        for component in tail.components() {
            let Component::Normal(name) = component else {
                continue;
            };
            probe.push(name);
            match std::fs::symlink_metadata(&probe) {
                Ok(meta) if Self::metadata_is_link_or_reparse(&meta) => {
                    return Err(SecurityViolation::PathEscape(format!(
                        "write path '{}' traverses a symlink",
                        probe.display()
                    ))
                    .into());
                }
                Ok(_) => {}
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(err.into()),
            }
        }
        Ok(())
    }

    /// Re-verify the parent directory of `resolved`: a real directory rather
    /// than a symbolic link or reparse point, whose canonical location is
    /// still confined to the canonical workspace root.
    #[cfg(any(not(unix), test))]
    fn verify_confined_parent(&self, resolved: &Path) -> HermesResult<()> {
        let resolved = strip_windows_verbatim_drive(resolved);
        let Some(parent) = resolved.parent() else {
            return Err(SecurityViolation::PathEscape(format!(
                "write target '{}' has no parent",
                resolved.display()
            ))
            .into());
        };
        let meta = std::fs::symlink_metadata(parent)?;
        if Self::metadata_is_link_or_reparse(&meta) {
            return Err(SecurityViolation::PathEscape(format!(
                "write target parent '{}' is a symbolic link or reparse point",
                parent.display()
            ))
            .into());
        }
        if !meta.is_dir() {
            return Err(SecurityViolation::PathEscape(format!(
                "write target parent '{}' is not a directory",
                parent.display()
            ))
            .into());
        }
        let canonical = std::fs::canonicalize(parent)?;
        self.ensure_inside_root(&canonical)?;
        Ok(())
    }

    /// Ensure the parent directory of `resolved` is a real directory inside
    /// the workspace root, creating missing components one at a time on
    /// platforms without descriptor-anchored directory operations.
    ///
    /// Every component below the canonical root is inspected with
    /// `symlink_metadata` and verified as a non-symlink, non-reparse-point
    /// directory whose canonical location stays inside the root before the
    /// next single directory is created with `std::fs::create_dir`. A
    /// concurrent creator winning an `AlreadyExists` race is tolerated, and
    /// whatever then exists is immediately re-verified the same way, so a
    /// component swapped for a symlink is refused instead of followed.
    /// Without `create_parents` the parent chain must already exist and is
    /// still verified as a confined directory.
    #[cfg(any(not(unix), test))]
    fn ensure_confined_parent(&self, resolved: &Path, create_parents: bool) -> HermesResult<()> {
        let resolved = strip_windows_verbatim_drive(resolved);
        let root = strip_windows_verbatim_drive(&self.root);
        if create_parents {
            let parent = resolved.parent().ok_or_else(|| {
                SecurityViolation::PathEscape(format!(
                    "write target '{}' has no parent",
                    resolved.display()
                ))
            })?;
            let tail = parent.strip_prefix(&root).map_err(|_| {
                SecurityViolation::PathEscape(format!(
                    "write target parent '{}' escapes workspace root '{}'",
                    parent.display(),
                    root.display()
                ))
            })?;
            let mut probe = root;
            for component in tail.components() {
                let Component::Normal(name) = component else {
                    continue;
                };
                probe.push(name);
                match std::fs::symlink_metadata(&probe) {
                    Ok(_) => {}
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                        match std::fs::create_dir(&probe) {
                            Ok(()) => {}
                            // A concurrent creator may have won the race;
                            // whatever now exists is still verified below.
                            Err(create_err)
                                if create_err.kind() == std::io::ErrorKind::AlreadyExists => {}
                            Err(create_err) => return Err(create_err.into()),
                        }
                    }
                    Err(err) => return Err(err.into()),
                }
                self.verify_confined_component(&probe)?;
            }
        }
        self.verify_confined_parent(&resolved)
    }

    /// Verify one existing path component below the root is a real
    /// directory rather than a symbolic link or reparse point, canonically
    /// confined to the workspace root.
    #[cfg(any(not(unix), test))]
    fn verify_confined_component(&self, probe: &Path) -> HermesResult<()> {
        let meta = std::fs::symlink_metadata(probe)?;
        if Self::metadata_is_link_or_reparse(&meta) {
            return Err(SecurityViolation::PathEscape(format!(
                "write path '{}' traverses a symlink",
                probe.display()
            ))
            .into());
        }
        if !meta.is_dir() {
            return Err(SecurityViolation::PathEscape(format!(
                "write path '{}' traverses a non-directory",
                probe.display()
            ))
            .into());
        }
        let canonical = strip_windows_verbatim_drive(&std::fs::canonicalize(probe)?);
        self.ensure_inside_root(&canonical).map(|_| ())
    }

    /// Verify a completed rename on platforms without descriptor-anchored
    /// rename: every existing component below the root is still free of
    /// symbolic links and reparse points, and the replaced entry is a
    /// regular non-symlink file canonically inside the root.
    ///
    /// This runs after the rename, so a namespace change committed inside
    /// the check-to-rename window is detected after the fact rather than
    /// prevented.
    #[cfg(any(not(unix), test))]
    fn verify_renamed_target(&self, resolved: &Path) -> HermesResult<()> {
        let resolved = strip_windows_verbatim_drive(resolved);
        self.reject_symlinked_components_under_root(&resolved)?;
        let meta = std::fs::symlink_metadata(&resolved)?;
        if Self::metadata_is_link_or_reparse(&meta) {
            return Err(SecurityViolation::PathEscape(format!(
                "write target '{}' is a symlink",
                resolved.display()
            ))
            .into());
        }
        if !meta.is_file() {
            return Err(SecurityViolation::PathEscape(format!(
                "write target '{}' is not a regular file",
                resolved.display()
            ))
            .into());
        }
        let canonical = strip_windows_verbatim_drive(&std::fs::canonicalize(&resolved)?);
        self.ensure_inside_root(&canonical).map(|_| ())
    }

    /// Replace `resolved` through an exclusive sibling temporary file on
    /// platforms without descriptor-anchored rename.
    ///
    /// Missing parent directories are created one component at a time with
    /// each component verified as a non-symlink directory inside the root
    /// before the next one is created. The parent chain is re-verified
    /// immediately before the temporary file is created and again
    /// immediately before the rename, the target's operating-system
    /// identity is re-checked immediately before the rename, and the parent
    /// chain plus the replaced entry are verified once more after the
    /// rename. `expected` carries the identity of the existing target the
    /// caller opened, which stays open until this returns. The final
    /// re-check and the rename remain separate operations: a namespace
    /// change committed between them is detected only after the fact, which
    /// is the platform boundary the Unix implementation closes with
    /// `renameat` on pinned parent descriptors.
    #[cfg(not(unix))]
    fn atomic_write_verified_fallback(
        &self,
        resolved: &Path,
        contents: &[u8],
        create_parents: bool,
        expected: Option<FileIdentity>,
    ) -> HermesResult<bool> {
        use std::fs::OpenOptions;

        let parent = resolved.parent().ok_or_else(|| {
            SecurityViolation::PathEscape(format!(
                "write target '{}' has no parent",
                resolved.display()
            ))
        })?;
        self.ensure_confined_parent(resolved, create_parents)?;
        let mut temp_path = None;
        let mut temp_file = None;
        for _ in 0..TEMP_FILE_MAX_ATTEMPTS {
            let candidate = parent.join(next_temp_file_name());
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&candidate)
            {
                Ok(file) => {
                    temp_path = Some(candidate);
                    temp_file = Some(file);
                    break;
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(err) => return Err(err.into()),
            }
        }
        let (Some(temporary), Some(mut file)) = (temp_path, temp_file) else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "failed to allocate unique temporary file",
            )
            .into());
        };
        let mut temp_guard = TempPathGuard::new(temporary.clone());
        let result = (|| -> HermesResult<bool> {
            file.write_all(contents)?;
            file.sync_all()?;
            drop(file);
            self.verify_confined_parent(resolved)?;
            let created = verify_rename_target_fallback(resolved, expected)?;
            std::fs::rename(&temporary, resolved)?;
            self.verify_renamed_target(resolved)?;
            Ok(created)
        })();
        if result.is_ok() {
            temp_guard.disarm();
        }
        result
    }

    /// Parse `path` into validated root-relative traversal steps without
    /// touching the filesystem.
    #[cfg(unix)]
    fn parse_steps(
        &self,
        path: &Path,
        allow_parent_dir: bool,
        require_file: bool,
        label: &str,
    ) -> HermesResult<Vec<WalkStep>> {
        validate_raw_path(path, require_file, label)?;
        let relative = if path.is_absolute() {
            path.strip_prefix(&self.root).map_err(|_| {
                SecurityViolation::PathEscape(format!(
                    "{label} '{}' escapes workspace root '{}'",
                    path.display(),
                    self.root.display()
                ))
            })?
        } else {
            path
        };

        let mut steps = Vec::new();
        let mut depth = 0_usize;
        for component in relative.components() {
            match component {
                Component::CurDir => {}
                Component::Normal(part) => {
                    if steps.len() >= MAX_PATH_COMPONENTS || depth >= MAX_PATH_COMPONENTS {
                        return Err(path_depth_error(label, path));
                    }
                    steps.push(WalkStep::Normal(part.to_os_string()));
                    depth += 1;
                }
                Component::ParentDir => {
                    if !allow_parent_dir {
                        return Err(SecurityViolation::PathEscape(format!(
                            "{label} '{}' must not contain '..' components",
                            path.display()
                        ))
                        .into());
                    }
                    let Some(next_depth) = depth.checked_sub(1) else {
                        return Err(SecurityViolation::PathEscape(format!(
                            "{label} '{}' escapes workspace root '{}'",
                            path.display(),
                            self.root.display()
                        ))
                        .into());
                    };
                    if steps.len() >= MAX_PATH_COMPONENTS {
                        return Err(path_depth_error(label, path));
                    }
                    depth = next_depth;
                    steps.push(WalkStep::Parent);
                }
                Component::RootDir | Component::Prefix(_) => {
                    return Err(SecurityViolation::PathEscape(format!(
                        "{label} '{}' escapes workspace root '{}'",
                        path.display(),
                        self.root.display()
                    ))
                    .into());
                }
            }
        }
        Ok(steps)
    }

    /// Walk all directory steps prior to the final `Normal` component, opening
    /// each directory via `O_DIRECTORY | O_NOFOLLOW` and resolving `..` strictly
    /// by popping the open-descriptor stack (never passing `".."` to the kernel).
    #[cfg(unix)]
    fn walk_read_parent(
        &self,
        steps: &[WalkStep],
        original: &Path,
        label: &str,
    ) -> HermesResult<(DirStack, Option<OsString>)> {
        let mut stack = DirStack::new();
        let mut iter = steps.iter().peekable();
        while let Some(step) = iter.next() {
            let is_last = iter.peek().is_none();
            match step {
                WalkStep::Normal(name) if is_last => {
                    return Ok((stack, Some(name.clone())));
                }
                WalkStep::Normal(name) => {
                    if stack.len() >= MAX_PATH_COMPONENTS {
                        return Err(path_depth_error(label, original));
                    }
                    let parent_fd = stack
                        .last()
                        .map_or_else(|| self.root_dir.as_fd(), |(_, fd)| fd.as_fd());
                    let step_path = self.path_from_stack(&stack, Some(name));
                    let dir_fd = openat(parent_fd, name, nofollow_dir_flags(), Mode::empty())
                        .map_err(|err| {
                            classify_open_error(parent_fd, name, &step_path, label, err)
                        })?;
                    stack.push((name.clone(), dir_fd));
                }
                WalkStep::Parent => {
                    if stack.pop().is_none() {
                        return Err(SecurityViolation::PathEscape(format!(
                            "{label} '{}' escapes workspace root '{}'",
                            original.display(),
                            self.root.display()
                        ))
                        .into());
                    }
                }
            }
        }
        Ok((stack, None))
    }

    /// Walk (and optionally create) every parent directory for a write target,
    /// returning the open-descriptor stack, final file name, and resolved path.
    #[cfg(unix)]
    fn open_write_parent(
        &self,
        path: &Path,
        create_parents: bool,
        label: &str,
    ) -> HermesResult<(DirStack, OsString, PathBuf)> {
        let steps = self.parse_steps(path, false, true, label)?;
        let Some((WalkStep::Normal(file_name), parents)) = steps.split_last() else {
            return Err(SecurityViolation::PathEscape(format!(
                "{label} '{}' must name a file, not a directory",
                path.display()
            ))
            .into());
        };

        let mut stack = DirStack::with_capacity(parents.len());
        for step in parents {
            let WalkStep::Normal(name) = step else {
                return Err(SecurityViolation::PathEscape(format!(
                    "{label} '{}' must not contain '..' components",
                    path.display()
                ))
                .into());
            };
            if stack.len() >= MAX_PATH_COMPONENTS {
                return Err(path_depth_error(label, path));
            }
            let parent_fd = stack
                .last()
                .map_or_else(|| self.root_dir.as_fd(), |(_, fd)| fd.as_fd());
            let step_path = self.path_from_stack(&stack, Some(name));
            let dir_fd = open_or_create_dir_at(parent_fd, name, &step_path, create_parents, label)?;
            stack.push((name.clone(), dir_fd));
        }

        let resolved = self.path_from_stack(&stack, Some(file_name));
        Ok((stack, file_name.clone(), resolved))
    }

    #[cfg(unix)]
    fn path_from_stack(&self, stack: &[(OsString, OwnedFd)], tail: Option<&OsStr>) -> PathBuf {
        let mut out = self.root.clone();
        for (name, _) in stack {
            out.push(name);
        }
        if let Some(tail) = tail {
            out.push(tail);
        }
        out
    }
}

#[cfg(unix)]
fn validate_at_file_name(name: &str, label: &str) -> std::io::Result<()> {
    let mut components = Path::new(name).components();
    let valid = !name.as_bytes().contains(&b'/')
        && !name.as_bytes().contains(&0)
        && matches!(
            (components.next(), components.next()),
            (Some(Component::Normal(_)), None)
        );
    if valid {
        Ok(())
    } else {
        Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{label} '{name}' must be one normal file name"),
        ))
    }
}

#[cfg(unix)]
fn path_depth_error(label: &str, path: &Path) -> HermesError {
    SecurityViolation::PathEscape(format!(
        "{label} '{}' exceeds the maximum path depth of {MAX_PATH_COMPONENTS} components",
        path.display()
    ))
    .into()
}

/// Rename `old_name` to `new_name` beneath `parent_fd` without replacing an
/// existing target.
///
/// Linux and macOS use `renameat2(..., RENAME_NOREPLACE)` (`renameat_with`) as
/// one atomic operation. Other Unix targets use a `linkat` followed by
/// `unlinkat`: `linkat` fails with `AlreadyExists` when `new_name` exists, so
/// the fallback provides exclusive creation for regular files without
/// overwriting an existing entry. If the process crashes between the two
/// calls, both names may remain as hard links to the same inode; crash recovery
/// must remove the leftover old name instead of assuming atomic rename
/// semantics.
#[cfg(unix)]
fn rename_noreplace_os_at(
    parent_fd: BorrowedFd<'_>,
    old_name: &OsStr,
    new_name: &OsStr,
) -> std::io::Result<()> {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        renameat_with(
            parent_fd,
            old_name,
            parent_fd,
            new_name,
            RenameFlags::NOREPLACE,
        )
        .map_err(rename_noreplace_error)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        // Exclusive hard-link publication for regular files: `linkat` reports
        // EEXIST instead of replacing `new_name`. A crash before `unlinkat`
        // leaves both names pointing at the same inode (see the doc comment).
        linkat(parent_fd, old_name, parent_fd, new_name, AtFlags::empty())
            .map_err(rename_noreplace_error)?;
        if let Err(error) = unlinkat(parent_fd, old_name, AtFlags::empty()) {
            let _ = unlinkat(parent_fd, new_name, AtFlags::empty());
            return Err(std::io::Error::from(error));
        }
        Ok(())
    }
}

#[cfg(unix)]
fn rename_noreplace_error(err: Errno) -> std::io::Error {
    match err {
        Errno::EXIST => std::io::Error::new(std::io::ErrorKind::AlreadyExists, err),
        Errno::NOTEMPTY => std::io::Error::new(std::io::ErrorKind::DirectoryNotEmpty, err),
        _ => std::io::Error::from(err),
    }
}

#[cfg(unix)]
const REMOVE_DIR_BATCH_SIZE: usize = 256;

/// Remove one directory tree on platforms without descriptor-relative
/// directory operations, enforcing the same walk-depth bound as the Unix
/// implementation. Uses an explicit heap stack so deeply nested trees cannot
/// overflow small platform thread stacks (such as Windows' default 1 MiB
/// stack). Symbolic links are removed as links and never traversed.
#[cfg(not(unix))]
fn remove_dir_bounded(path: &Path, base_depth: usize, depth: usize) -> HermesResult<()> {
    enum RemoveFrame {
        Enter { path: PathBuf, depth: usize },
        RemoveDir(PathBuf),
    }

    let mut stack = vec![RemoveFrame::Enter {
        path: path.to_path_buf(),
        depth,
    }];
    while let Some(frame) = stack.pop() {
        match frame {
            RemoveFrame::RemoveDir(dir) => {
                std::fs::remove_dir(&dir)?;
            }
            RemoveFrame::Enter {
                path: current,
                depth: current_depth,
            } => {
                if base_depth.saturating_add(current_depth) >= MAX_WALK_DEPTH {
                    return Err(SecurityViolation::PathEscape(format!(
                        "removal target '{}' exceeds the maximum directory depth",
                        current.display()
                    ))
                    .into());
                }
                let metadata = std::fs::symlink_metadata(&current)?;
                if PathPolicy::metadata_is_link_or_reparse(&metadata) || !metadata.is_dir() {
                    return Err(SecurityViolation::PathEscape(format!(
                        "removal target '{}' is not a real directory",
                        current.display()
                    ))
                    .into());
                }
                let mut subdirs = Vec::new();
                for entry in std::fs::read_dir(&current)? {
                    let child = entry?.path();
                    let child_metadata = std::fs::symlink_metadata(&child)?;
                    if PathPolicy::metadata_is_link_or_reparse(&child_metadata) {
                        if child_metadata.is_dir() {
                            std::fs::remove_dir(&child)?;
                        } else {
                            std::fs::remove_file(&child)?;
                        }
                    } else if child_metadata.is_dir() {
                        subdirs.push(child);
                    } else {
                        std::fs::remove_file(&child)?;
                    }
                }
                if subdirs.is_empty() {
                    std::fs::remove_dir(&current)?;
                } else {
                    stack.push(RemoveFrame::RemoveDir(current));
                    let next_depth = current_depth.saturating_add(1);
                    for child in subdirs {
                        stack.push(RemoveFrame::Enter {
                            path: child,
                            depth: next_depth,
                        });
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(unix)]
fn remove_open_dir_at(
    parent_fd: BorrowedFd<'_>,
    name: &OsStr,
    resolved: &Path,
    stack_len: usize,
    depth: usize,
) -> HermesResult<()> {
    if stack_len.saturating_add(depth) >= MAX_WALK_DEPTH {
        return Err(SecurityViolation::PathEscape(format!(
            "removal target '{}' exceeds the maximum directory depth",
            resolved.display()
        ))
        .into());
    }
    let directory = openat(parent_fd, name, nofollow_dir_flags(), Mode::empty())
        .map_err(|err| classify_open_error(parent_fd, name, resolved, "removal target", err))?;
    remove_dir_contents_at(directory.as_fd(), resolved, stack_len, depth)?;
    drop(directory);
    unlinkat(parent_fd, name, AtFlags::REMOVEDIR).map_err(std::io::Error::from)?;
    Ok(())
}

#[cfg(unix)]
fn remove_dir_contents_at(
    directory_fd: BorrowedFd<'_>,
    resolved: &Path,
    stack_len: usize,
    depth: usize,
) -> HermesResult<()> {
    loop {
        let scan_fd = openat(
            directory_fd,
            ".",
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(std::io::Error::from)?;
        let mut batch = Vec::new();
        {
            let mut entries = Dir::read_from(scan_fd.as_fd()).map_err(std::io::Error::from)?;
            while let Some(entry) = entries.read() {
                let entry = entry.map_err(std::io::Error::from)?;
                let name_bytes = entry.file_name().to_bytes();
                if name_bytes == b"." || name_bytes == b".." {
                    continue;
                }
                batch.push((
                    OsStr::from_bytes(name_bytes).to_os_string(),
                    entry.file_type(),
                ));
                if batch.len() >= REMOVE_DIR_BATCH_SIZE {
                    break;
                }
            }
        }
        drop(scan_fd);
        if batch.is_empty() {
            return Ok(());
        }
        for (name, raw_type) in batch {
            let child = resolved.join(&name);
            let entry_type = if raw_type == RustixFileType::Unknown {
                statat(directory_fd, &name, AtFlags::SYMLINK_NOFOLLOW)
                    .map(|stat| RustixFileType::from_raw_mode(stat.st_mode))
                    .map_err(std::io::Error::from)?
            } else {
                raw_type
            };
            if entry_type == RustixFileType::Directory {
                remove_open_dir_at(
                    directory_fd,
                    &name,
                    &child,
                    stack_len,
                    depth.saturating_add(1),
                )?;
            } else {
                // `unlinkat` without REMOVEDIR removes the link itself, never its
                // target. A concurrent non-directory/directory swap fails closed.
                unlinkat(directory_fd, &name, AtFlags::empty()).map_err(std::io::Error::from)?;
            }
        }
    }
}

fn read_update_contents(file: &File, resolved: &Path, max_bytes: u64) -> HermesResult<Vec<u8>> {
    let mut original = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut original)?;
    if (original.len() as u64) > max_bytes {
        return Err(HermesError::Validation(format!(
            "write target '{}' exceeds the {max_bytes}-byte update limit",
            resolved.display()
        )));
    }
    Ok(original)
}

/// Validate basic raw-path invariants before touching the filesystem.
fn validate_raw_path(path: &Path, require_file: bool, label: &str) -> HermesResult<()> {
    if path.as_os_str().is_empty() {
        return Err(SecurityViolation::PathEscape(format!("{label} must not be empty")).into());
    }
    #[cfg(unix)]
    {
        let bytes = path.as_os_str().as_bytes();
        if bytes.contains(&0) {
            return Err(SecurityViolation::PathEscape(format!(
                "{label} must not contain NUL bytes"
            ))
            .into());
        }
        if require_file && (bytes.ends_with(b"/") || bytes.ends_with(b"/.") || bytes == b".") {
            return Err(SecurityViolation::PathEscape(format!(
                "{label} '{}' must name a file, not a directory",
                path.display()
            ))
            .into());
        }
    }
    #[cfg(not(unix))]
    {
        let lossy = path.to_string_lossy();
        if lossy.contains('\0') {
            return Err(SecurityViolation::PathEscape(format!(
                "{label} must not contain NUL bytes"
            ))
            .into());
        }
        if require_file
            && (lossy.ends_with('/')
                || lossy.ends_with('\\')
                || lossy.ends_with("/.")
                || lossy.ends_with("\\.")
                || lossy == ".")
        {
            return Err(SecurityViolation::PathEscape(format!(
                "{label} '{}' must name a file, not a directory",
                path.display()
            ))
            .into());
        }
    }
    Ok(())
}

#[cfg(unix)]
fn relative_from_stack(stack: &[(OsString, OwnedFd)], tail: Option<&OsStr>) -> PathBuf {
    let mut out = PathBuf::new();
    for (name, _) in stack {
        out.push(name);
    }
    if let Some(tail) = tail {
        out.push(tail);
    }
    out
}

/// Reserve one walk entry against per-directory and cumulative budgets.
///
/// Returns a security error before the caller pushes or sorts the entry when
/// either budget would be exceeded.
fn reserve_walk_entry(
    directory: &Path,
    directory_entries: usize,
    total_entries: &mut usize,
    max_dir_entries: usize,
    max_total_entries: usize,
) -> HermesResult<()> {
    if directory_entries >= max_dir_entries {
        return Err(SecurityViolation::PathEscape(format!(
            "directory '{}' exceeds the maximum of {max_dir_entries} entries during walk",
            directory.display()
        ))
        .into());
    }
    if *total_entries >= max_total_entries {
        return Err(SecurityViolation::PathEscape(format!(
            "directory walk exceeds the maximum of {max_total_entries} total entries"
        ))
        .into());
    }
    *total_entries = total_entries.saturating_add(1);
    Ok(())
}

#[cfg(not(unix))]
fn collect_walk_directory_entries(
    read_dir: std::fs::ReadDir,
    directory: &Path,
    total_entries: &mut usize,
    max_dir_entries: usize,
    max_total_entries: usize,
) -> HermesResult<Vec<std::fs::DirEntry>> {
    let mut entries = Vec::new();
    for entry in read_dir {
        let Ok(entry) = entry else {
            continue;
        };
        reserve_walk_entry(
            directory,
            entries.len(),
            total_entries,
            max_dir_entries,
            max_total_entries,
        )?;
        entries.push(entry);
    }
    entries.sort_by_key(std::fs::DirEntry::file_name);
    Ok(entries)
}

#[cfg(unix)]
struct WalkFrame {
    dir: OwnedFd,
    rel: PathBuf,
    entries: Vec<(OsString, RustixFileType)>,
}

#[cfg(unix)]
impl WalkFrame {
    fn new(
        dir: OwnedFd,
        rel: PathBuf,
        resolved: &Path,
        total_entries: &mut usize,
    ) -> HermesResult<Self> {
        Self::new_with_limits(
            dir,
            rel,
            resolved,
            total_entries,
            MAX_WALK_DIR_ENTRIES,
            MAX_WALK_TOTAL_ENTRIES,
        )
    }

    fn new_with_limits(
        dir: OwnedFd,
        rel: PathBuf,
        resolved: &Path,
        total_entries: &mut usize,
        max_dir_entries: usize,
        max_total_entries: usize,
    ) -> HermesResult<Self> {
        let mut entries = Vec::new();
        match Dir::read_from(dir.as_fd()) {
            Ok(mut reader) => {
                while let Some(entry_result) = reader.read() {
                    match entry_result {
                        Ok(entry) => {
                            let bytes = entry.file_name().to_bytes();
                            if bytes == b"." || bytes == b".." {
                                continue;
                            }
                            reserve_walk_entry(
                                resolved,
                                entries.len(),
                                total_entries,
                                max_dir_entries,
                                max_total_entries,
                            )?;
                            entries
                                .push((OsStr::from_bytes(bytes).to_os_string(), entry.file_type()));
                        }
                        Err(error) => {
                            tracing::warn!(
                                path = %resolved.display(),
                                %error,
                                "skipping unreadable directory entry"
                            );
                        }
                    }
                }
            }
            Err(error) => {
                tracing::warn!(
                    path = %resolved.display(),
                    %error,
                    "skipping unreadable search directory"
                );
            }
        }
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        entries.reverse();
        Ok(Self { dir, rel, entries })
    }
}

#[cfg(unix)]
fn open_or_create_dir_at(
    parent_fd: BorrowedFd<'_>,
    name: &OsStr,
    step_path: &Path,
    create_parents: bool,
    label: &str,
) -> HermesResult<OwnedFd> {
    let dir_flags = nofollow_dir_flags();
    for _ in 0..MKDIR_RACE_MAX_ATTEMPTS {
        match openat(parent_fd, name, dir_flags, Mode::empty()) {
            Ok(fd) => return Ok(fd),
            Err(Errno::NOENT) if create_parents => {
                match mkdirat(parent_fd, name, Mode::from_raw_mode(0o755)) {
                    Ok(()) | Err(Errno::EXIST) => {}
                    Err(err) => {
                        return Err(classify_open_error(parent_fd, name, step_path, label, err));
                    }
                }
            }
            Err(err) => return Err(classify_open_error(parent_fd, name, step_path, label, err)),
        }
    }
    openat(parent_fd, name, dir_flags, Mode::empty())
        .map_err(|err| classify_open_error(parent_fd, name, step_path, label, err))
}

#[cfg(unix)]
fn open_or_create_private_parent_at(
    parent_fd: BorrowedFd<'_>,
    name: &OsStr,
    display_path: &Path,
) -> std::io::Result<OwnedFd> {
    let dir_flags = nofollow_dir_flags();
    let mut created = false;
    let fd = match openat(parent_fd, name, dir_flags, Mode::empty()) {
        Ok(fd) => fd,
        Err(Errno::NOENT) => {
            match mkdirat(parent_fd, name, Mode::from_raw_mode(0o700)) {
                Ok(()) => created = true,
                Err(Errno::EXIST) => {}
                Err(error) => {
                    return Err(private_dir_component_error(
                        parent_fd,
                        name,
                        display_path,
                        error,
                    ));
                }
            }
            match openat(parent_fd, name, dir_flags, Mode::empty()) {
                Ok(fd) => fd,
                Err(error) => {
                    return Err(private_dir_component_error(
                        parent_fd,
                        name,
                        display_path,
                        error,
                    ));
                }
            }
        }
        Err(error) => {
            return Err(private_dir_component_error(
                parent_fd,
                name,
                display_path,
                error,
            ));
        }
    };
    let stat = fstat(fd.as_fd()).map_err(std::io::Error::from)?;
    if RustixFileType::from_raw_mode(stat.st_mode) != RustixFileType::Directory {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotADirectory,
            format!(
                "private directory parent '{}' is not a directory",
                display_path.display()
            ),
        ));
    }
    if created && stat.st_mode & 0o077 != 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "private directory parent '{}' retains group or other permissions",
                display_path.display()
            ),
        ));
    }
    Ok(fd)
}

#[cfg(unix)]
fn private_dir_component_error(
    parent_fd: BorrowedFd<'_>,
    name: &OsStr,
    display_path: &Path,
    error: Errno,
) -> std::io::Error {
    let is_symlink =
        nofollow_error_is_link(error) || (error == Errno::NOTDIR && is_symlink_at(parent_fd, name));
    if is_symlink {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "private directory path '{}' traverses or names a symlink",
                display_path.display()
            ),
        )
    } else if error == Errno::NOTDIR {
        std::io::Error::new(
            std::io::ErrorKind::NotADirectory,
            format!(
                "private directory path '{}' traverses a non-directory component",
                display_path.display()
            ),
        )
    } else {
        std::io::Error::from(error)
    }
}

#[cfg(unix)]
fn private_dir_owner_matches(actual_uid: u32, expected_uid: u32) -> bool {
    actual_uid == expected_uid
}

#[cfg(unix)]
fn open_regular_file_at(
    parent_fd: BorrowedFd<'_>,
    name: &OsStr,
    resolved: &Path,
    label: &str,
) -> HermesResult<File> {
    let fd = openat(parent_fd, name, nofollow_read_flags(), Mode::empty())
        .map_err(|err| classify_open_error(parent_fd, name, resolved, label, err))?;
    let file = File::from(fd);
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(SecurityViolation::PathEscape(format!(
            "{label} '{}' is not a regular file",
            resolved.display()
        ))
        .into());
    }
    Ok(file)
}

/// Open an existing regular file beneath `parent_fd`, returning `Ok(None)`
/// when the entry is absent.
///
/// The non-blocking, close-on-exec open cannot stall on a FIFO, and the
/// opened descriptor's own metadata must report a regular file, so symbolic
/// links (refused by `O_NOFOLLOW`) and other non-regular entries never reach
/// the caller.
#[cfg(unix)]
fn open_existing_regular_file_at(
    parent_fd: BorrowedFd<'_>,
    name: &OsStr,
    resolved: &Path,
    label: &str,
) -> HermesResult<Option<File>> {
    let fd = match openat(parent_fd, name, nofollow_read_flags(), Mode::empty()) {
        Ok(fd) => fd,
        Err(Errno::NOENT) => return Ok(None),
        Err(err) => return Err(classify_open_error(parent_fd, name, resolved, label, err)),
    };
    let file = File::from(fd);
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(SecurityViolation::PathEscape(format!(
            "{label} '{}' is not a regular file",
            resolved.display()
        ))
        .into());
    }
    Ok(Some(file))
}

#[cfg(unix)]
fn inspect_write_target_at(
    parent_fd: BorrowedFd<'_>,
    name: &OsStr,
    resolved: &Path,
) -> HermesResult<Option<(StatIdentity, Mode)>> {
    match statat(parent_fd, name, AtFlags::SYMLINK_NOFOLLOW) {
        Ok(stat) => {
            let file_type = RustixFileType::from_raw_mode(stat.st_mode);
            if file_type == RustixFileType::Symlink {
                tracing::warn!(target = %resolved.display(), "write to symlink target refused");
                return Err(SecurityViolation::PathEscape(format!(
                    "write target '{}' is a symlink",
                    resolved.display()
                ))
                .into());
            }
            if file_type != RustixFileType::RegularFile {
                return Err(SecurityViolation::PathEscape(format!(
                    "write target '{}' is not a regular file",
                    resolved.display()
                ))
                .into());
            }
            let mode = Mode::from_raw_mode(stat.st_mode) & (Mode::RWXU | Mode::RWXG | Mode::RWXO);
            Ok(Some((stat_identity(&stat), mode)))
        }
        Err(Errno::NOENT) => Ok(None),
        Err(err) => Err(std::io::Error::from(err).into()),
    }
}

#[cfg(unix)]
fn io_error_from_hermes(error: HermesError) -> std::io::Error {
    match error {
        HermesError::Io(error) => error,
        HermesError::Security(message) => {
            std::io::Error::new(std::io::ErrorKind::InvalidData, message)
        }
        other => std::io::Error::other(other.to_string()),
    }
}

/// How a written temporary file may be published over its target entry.
#[cfg(unix)]
#[derive(Debug, Clone, Copy)]
enum PublishIntent {
    /// Replace the entry only while it still carries the pinned identity.
    Replace(StatIdentity),
    /// Create the entry, refusing to clobber anything that exists.
    CreateExclusive,
    /// Create or replace whatever entry currently occupies the name.
    CreateOrReplace,
}

/// Build the write conflict reported when a concurrent writer created the
/// target entry inside the race window of an exclusive creation.
#[cfg(unix)]
fn concurrent_creation_conflict(resolved: &Path) -> HermesError {
    HermesError::Conflict(format!(
        "write target '{}' was created concurrently during update",
        resolved.display()
    ))
}

/// Build the write conflict reported when a pinned write target vanished
/// before its replacing rename.
///
/// Shared by the Unix descriptor-anchored rename and the fallback
/// re-check, which must report the identical message.
fn removed_target_conflict(resolved: &Path) -> HermesError {
    HermesError::Conflict(format!(
        "write target '{}' was removed concurrently during update",
        resolved.display()
    ))
}

/// Build the fail-closed error reported when the filesystem supports
/// neither atomic no-replace publication mechanism.
#[cfg(unix)]
fn unsupported_publication(resolved: &Path) -> HermesError {
    HermesError::Io(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        format!(
            "filesystem does not support atomic exclusive publication for '{}'",
            resolved.display()
        ),
    ))
}

/// Publish a written temporary file as a brand-new target entry without
/// clobbering a concurrent creation.
///
/// Publication is atomic and complete-file: Linux and macOS rename with
/// `RENAME_NOREPLACE` in one operation, while other Unix targets (and
/// filesystems that refuse the flag) take the name with `linkat` and drop
/// the surplus temporary link with `unlinkat`. A concurrent writer that
/// took the name in the race window always surfaces as a conflict rather
/// than being replaced. A filesystem supporting neither mechanism cannot
/// publish atomically, so the write fails closed with
/// [`std::io::ErrorKind::Unsupported`] and the caller's temporary-file
/// cleanup removes the abandoned temporary.
#[cfg(unix)]
fn publish_exclusive_at(
    parent_fd: BorrowedFd<'_>,
    temp_name: &OsStr,
    file_name: &OsStr,
    resolved: &Path,
) -> HermesResult<()> {
    match noreplace_publish_at(parent_fd, temp_name, file_name) {
        NoReplaceOutcome::Published => Ok(()),
        NoReplaceOutcome::Occupied => Err(concurrent_creation_conflict(resolved)),
        NoReplaceOutcome::Unsupported => Err(unsupported_publication(resolved)),
        NoReplaceOutcome::Failed(err) => Err(std::io::Error::from(err).into()),
    }
}

/// Outcome of one attempt to publish a written temporary file under its
/// target name without replacing an existing entry.
#[cfg(unix)]
enum NoReplaceOutcome {
    /// The target name now names the published contents.
    Published,
    /// A concurrent creation already occupied the target name.
    Occupied,
    /// The filesystem refused both atomic no-replace publication mechanisms.
    Unsupported,
    /// Publication failed before the target name was taken.
    Failed(Errno),
}

/// Attempt an atomic no-replace publication of `temp_name` as `file_name`
/// beneath `parent_fd`.
///
/// Linux and macOS rename with `RENAME_NOREPLACE` as one operation; when
/// the filesystem refuses the flag, and on other Unix targets, the
/// temporary file is hard-linked under the target name instead:
/// `linkat` refuses an occupied name atomically with `EEXIST`, and the
/// surplus temporary link is removed once the name was taken.
#[cfg(unix)]
fn noreplace_publish_at(
    parent_fd: BorrowedFd<'_>,
    temp_name: &OsStr,
    file_name: &OsStr,
) -> NoReplaceOutcome {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        match renameat_with(
            parent_fd,
            temp_name,
            parent_fd,
            file_name,
            RenameFlags::NOREPLACE,
        ) {
            Ok(()) => return NoReplaceOutcome::Published,
            Err(Errno::EXIST) => return NoReplaceOutcome::Occupied,
            Err(Errno::OPNOTSUPP | Errno::XDEV | Errno::NOSYS) => {}
            Err(err) => return NoReplaceOutcome::Failed(err),
        }
    }
    match linkat(parent_fd, temp_name, parent_fd, file_name, AtFlags::empty()) {
        Ok(()) => {}
        Err(Errno::EXIST) => return NoReplaceOutcome::Occupied,
        Err(Errno::OPNOTSUPP | Errno::XDEV | Errno::NOSYS) => return NoReplaceOutcome::Unsupported,
        Err(err) => return NoReplaceOutcome::Failed(err),
    }
    match unlinkat(parent_fd, temp_name, AtFlags::empty()) {
        // The target is published and only the surplus temporary link
        // remains, so a cleanup failure must not reopen publication.
        Ok(()) => NoReplaceOutcome::Published,
        Err(err) => NoReplaceOutcome::Failed(err),
    }
}

#[cfg(unix)]
/// Descriptor-relative temporary entry that unlinks itself unless disarmed.
///
/// The guard makes cleanup independent of every return path and of unwinding,
/// so a panic during a write cannot strand a `.hermes-write-*` sibling.
struct TempEntryGuard<'a> {
    parent_fd: BorrowedFd<'a>,
    name: OsString,
    armed: bool,
}

#[cfg(unix)]
impl TempEntryGuard<'_> {
    fn new(parent_fd: BorrowedFd<'_>, name: OsString) -> TempEntryGuard<'_> {
        TempEntryGuard {
            parent_fd,
            name,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

#[cfg(unix)]
impl Drop for TempEntryGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = unlinkat(self.parent_fd, &self.name, AtFlags::empty());
        }
    }
}

#[cfg(not(unix))]
/// Path-based temporary entry that removes itself unless disarmed.
struct TempPathGuard {
    path: Option<PathBuf>,
}

#[cfg(not(unix))]
impl TempPathGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

#[cfg(not(unix))]
impl Drop for TempPathGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.as_ref() {
            let _ = std::fs::remove_file(path);
        }
    }
}

#[cfg(unix)]
fn write_temp_and_rename_at(
    parent_fd: BorrowedFd<'_>,
    file_name: &OsStr,
    resolved: &Path,
    bytes: &[u8],
    preserve_mode: Option<Mode>,
    intent: PublishIntent,
) -> HermesResult<bool> {
    let create_mode = if preserve_mode.is_some() {
        Mode::from_raw_mode(0o600)
    } else {
        Mode::from_raw_mode(0o644)
    };
    let (temp_name, mut file) = create_unique_temp_at(parent_fd, create_mode)?;
    let mut temp_guard = TempEntryGuard::new(parent_fd, temp_name.clone());

    let result = (|| -> HermesResult<bool> {
        file.write_all(bytes)?;
        if let Some(mode) = preserve_mode {
            fchmod(file.as_fd(), mode).map_err(std::io::Error::from)?;
        }
        file.sync_all()?;
        drop(file);

        let created = match intent {
            PublishIntent::Replace(expected) => {
                let current = inspect_write_target_at(parent_fd, file_name, resolved)?;
                match current {
                    Some((identity, _)) if identity == expected => {}
                    Some(_) => {
                        return Err(HermesError::Conflict(format!(
                            "write target '{}' changed concurrently during update",
                            resolved.display()
                        )));
                    }
                    None => return Err(removed_target_conflict(resolved)),
                }
                renameat(parent_fd, &temp_name, parent_fd, file_name)
                    .map_err(std::io::Error::from)?;
                false
            }
            PublishIntent::CreateOrReplace => {
                let created = inspect_write_target_at(parent_fd, file_name, resolved)?.is_none();
                renameat(parent_fd, &temp_name, parent_fd, file_name)
                    .map_err(std::io::Error::from)?;
                created
            }
            PublishIntent::CreateExclusive => {
                // The write must create the entry rather than clobber one.
                publish_exclusive_at(parent_fd, &temp_name, file_name, resolved)?;
                true
            }
        };
        fsync(parent_fd).map_err(std::io::Error::from)?;
        Ok(created)
    })();

    if result.is_ok() {
        temp_guard.disarm();
    }
    result
}

#[cfg(unix)]
fn create_unique_temp_at(
    parent_fd: BorrowedFd<'_>,
    mode: Mode,
) -> std::io::Result<(OsString, File)> {
    let flags = OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC;
    for _ in 0..TEMP_FILE_MAX_ATTEMPTS {
        let name = OsString::from(next_temp_file_name());
        match openat(parent_fd, &name, flags, mode) {
            Ok(fd) => return Ok((name, File::from(fd))),
            Err(Errno::EXIST) => {}
            Err(err) => return Err(std::io::Error::from(err)),
        }
    }
    Err(std::io::Error::from(Errno::EXIST))
}

#[cfg(unix)]
fn classify_open_error(
    parent_fd: BorrowedFd<'_>,
    name: &OsStr,
    resolved: &Path,
    label: &str,
    err: Errno,
) -> HermesError {
    if nofollow_error_is_link(err) || is_symlink_at(parent_fd, name) {
        tracing::warn!(target = %resolved.display(), "symlink traversal refused");
        return SecurityViolation::PathEscape(format!(
            "{label} '{}' traverses or names a symlink",
            resolved.display()
        ))
        .into();
    }
    HermesError::from(std::io::Error::from(err))
}

#[cfg(unix)]
fn is_symlink_at(parent_fd: BorrowedFd<'_>, name: &OsStr) -> bool {
    statat(parent_fd, name, AtFlags::SYMLINK_NOFOLLOW)
        .is_ok_and(|stat| RustixFileType::from_raw_mode(stat.st_mode) == RustixFileType::Symlink)
}

/// Extract the device and inode identity of a pinned no-follow stat result.
///
/// Platform `dev_t` and `ino_t` widths differ, so both values are widened
/// to `u64` exactly as [`stat_identity`] does for identity comparisons.
#[cfg(unix)]
#[allow(
    clippy::cast_lossless,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::unnecessary_cast
)]
fn stat_device_and_inode(stat: &rustix::fs::Stat) -> (u64, u64) {
    (stat.st_dev as u64, stat.st_ino as u64)
}

#[cfg(unix)]
#[allow(
    clippy::cast_lossless,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::unnecessary_cast
)]
fn stat_identity(stat: &rustix::fs::Stat) -> StatIdentity {
    StatIdentity {
        dev: stat.st_dev as u64,
        ino: stat.st_ino as u64,
        size: stat.st_size as i64,
        mtime: stat.st_mtime as i64,
        mtime_nsec: stat.st_mtime_nsec as i64,
        ctime: stat.st_ctime as i64,
        ctime_nsec: stat.st_ctime_nsec as i64,
    }
}

fn next_temp_file_name() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!(".hermes-write-{}-{nanos}-{seq}.tmp", std::process::id())
}

/// Re-check a replace target immediately before the replacing rename on
/// platforms without descriptor-anchored rename.
///
/// Refuses symbolic links, Windows reparse points, and non-regular entries.
///
/// Requires the operating-system identity of a freshly opened handle for the
/// target to match the pinned existing file when one was opened. Returns
/// whether the target is absent, meaning the rename creates it; a pinned
/// target that vanished in the window is refused with the same conflict the
/// Unix implementation reports for a concurrently removed target.
#[cfg(any(not(unix), test))]
fn verify_rename_target_fallback(
    resolved: &Path,
    expected: Option<FileIdentity>,
) -> HermesResult<bool> {
    match std::fs::symlink_metadata(resolved) {
        Ok(meta) => {
            if PathPolicy::metadata_is_link_or_reparse(&meta) {
                return Err(SecurityViolation::PathEscape(format!(
                    "write target '{}' is a symbolic link or reparse point",
                    resolved.display()
                ))
                .into());
            }
            if !meta.is_file() {
                return Err(SecurityViolation::PathEscape(format!(
                    "write target '{}' is not a regular file",
                    resolved.display()
                ))
                .into());
            }
            if let Some(expected) = expected {
                let file = File::open(resolved)?;
                if file_identity(&file)? != expected {
                    return Err(HermesError::Conflict(format!(
                        "write target '{}' changed concurrently during update",
                        resolved.display()
                    )));
                }
            }
            Ok(false)
        }
        // A pinned target that vanished is a conflict rather than a
        // creation: only an unpinned write may report that the rename
        // creates its target.
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            if expected.is_none() {
                return Ok(true);
            }
            Err(removed_target_conflict(resolved))
        }
        Err(err) => Err(err.into()),
    }
}

/// Atomically write `bytes` to `path` through an exclusive sibling temporary
/// file on platforms without descriptor-anchored rename.
///
/// The parent chain is walked and created one component at a time: every
/// existing or newly created ancestor is inspected with `symlink_metadata`
/// and refused when it is a symbolic link or reparse point, so neither a
/// bulk directory creation nor the temporary file write can traverse a
/// swapped link. The target itself is refused while it is a link or
/// reparse point, and the entry is re-verified immediately before the
/// replacing rename; the window between that re-check and the rename
/// itself cannot be closed without descriptor-anchored rename.
#[cfg(not(unix))]
fn atomic_write_fallback(path: &Path, contents: &[u8], create_parents: bool) -> HermesResult<()> {
    use std::fs::OpenOptions;

    let parent = path.parent().ok_or_else(|| {
        SecurityViolation::PathEscape(format!("write target '{}' has no parent", path.display()))
    })?;
    let mut ancestor = PathBuf::new();
    for component in parent.components() {
        ancestor.push(component);
        match std::fs::symlink_metadata(&ancestor) {
            Ok(meta) => {
                if PathPolicy::metadata_is_link_or_reparse(&meta) {
                    return Err(SecurityViolation::PathEscape(format!(
                        "write path '{}' traverses a symbolic link or reparse point",
                        ancestor.display()
                    ))
                    .into());
                }
                if !meta.is_dir() {
                    return Err(SecurityViolation::PathEscape(format!(
                        "write path '{}' traverses a non-directory",
                        ancestor.display()
                    ))
                    .into());
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                if !create_parents {
                    return Err(err.into());
                }
                match std::fs::create_dir(&ancestor) {
                    Ok(()) => {}
                    // A concurrent creator may have won the race; whatever
                    // now exists is re-verified immediately below.
                    Err(create_err) if create_err.kind() == std::io::ErrorKind::AlreadyExists => {}
                    Err(create_err) => return Err(create_err.into()),
                }
                let meta = std::fs::symlink_metadata(&ancestor)?;
                if PathPolicy::metadata_is_link_or_reparse(&meta) {
                    return Err(SecurityViolation::PathEscape(format!(
                        "write path '{}' traverses a symbolic link or reparse point",
                        ancestor.display()
                    ))
                    .into());
                }
                if !meta.is_dir() {
                    return Err(SecurityViolation::PathEscape(format!(
                        "write path '{}' traverses a non-directory",
                        ancestor.display()
                    ))
                    .into());
                }
            }
            Err(err) => return Err(err.into()),
        }
    }
    // Refuse a symbolic link or reparse point sitting at the target itself
    // before any temporary file is written.
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if PathPolicy::metadata_is_link_or_reparse(&meta) {
                return Err(SecurityViolation::PathEscape(format!(
                    "write target '{}' is a symbolic link or reparse point",
                    path.display()
                ))
                .into());
            }
            if !meta.is_file() {
                return Err(SecurityViolation::PathEscape(format!(
                    "write target '{}' is not a regular file",
                    path.display()
                ))
                .into());
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(err.into()),
    }
    let mut temp_path = None;
    let mut temp_file = None;
    for _ in 0..TEMP_FILE_MAX_ATTEMPTS {
        let candidate = parent.join(next_temp_file_name());
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => {
                temp_path = Some(candidate);
                temp_file = Some(file);
                break;
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(err.into()),
        }
    }
    let (Some(temporary), Some(mut file)) = (temp_path, temp_file) else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "failed to allocate unique temporary file",
        )
        .into());
    };
    let mut temp_guard = TempPathGuard::new(temporary.clone());
    let result = (|| -> HermesResult<()> {
        file.write_all(contents)?;
        file.sync_all()?;
        drop(file);
        // Re-verify the entry the rename will replace immediately before
        // the rename, refusing symbolic links and non-regular entries that
        // appeared while the temporary file was written.
        verify_rename_target_fallback(path, None)?;
        std::fs::rename(&temporary, path)?;
        Ok(())
    })();
    if result.is_ok() {
        temp_guard.disarm();
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn mkdir_private_and_rename_noreplace_at() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let parent_fd = openat(
            CWD,
            directory.path(),
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .unwrap_or_else(|error| panic!("open temporary directory: {error}"));
        for name in ["", ".", "..", "a/b", "a\0b"] {
            assert!(
                PathPolicy::mkdir_private_at(&parent_fd, name).is_err(),
                "accepted invalid directory name {name:?}"
            );
        }

        PathPolicy::mkdir_private_at(&parent_fd, "source")
            .unwrap_or_else(|error| panic!("create private directory: {error}"));
        let source = directory.path().join("source");
        let mode = std::fs::metadata(&source)
            .unwrap_or_else(|error| panic!("stat private directory: {error}"))
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o700);

        let target = directory.path().join("target");
        std::fs::create_dir(&target)
            .unwrap_or_else(|error| panic!("create rename target: {error}"));
        let error = PathPolicy::rename_noreplace_at(&parent_fd, "source", "target")
            .err()
            .unwrap_or_else(|| panic!("rename replaced an existing directory"));
        assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
        assert!(source.is_dir());

        PathPolicy::rename_noreplace_at(&parent_fd, "source", "renamed")
            .unwrap_or_else(|error| panic!("rename to absent target: {error}"));
        assert!(!source.exists());
        assert!(directory.path().join("renamed").is_dir());
    }

    #[cfg(unix)]
    #[test]
    fn open_or_create_private_dir_rejects_root_and_invalid_paths() {
        use std::os::unix::fs::PermissionsExt;

        let root_mode_before = std::fs::metadata("/")
            .unwrap_or_else(|error| panic!("stat filesystem root: {error}"))
            .permissions()
            .mode()
            & 0o777;
        for invalid in [
            Path::new("/"),
            Path::new("//"),
            Path::new(""),
            Path::new("."),
            Path::new(".."),
        ] {
            let error = PathPolicy::open_or_create_private_dir(invalid)
                .err()
                .unwrap_or_else(|| {
                    panic!(
                        "accepted invalid private directory path {}",
                        invalid.display()
                    )
                });
            assert!(
                matches!(error, HermesError::Validation(_)),
                "unexpected error for {}: {error:?}",
                invalid.display()
            );
        }
        let root_mode_after = std::fs::metadata("/")
            .unwrap_or_else(|error| panic!("stat filesystem root: {error}"))
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(
            root_mode_before, root_mode_after,
            "open_or_create_private_dir modified the filesystem root permissions"
        );
    }

    #[cfg(unix)]
    #[test]
    fn open_or_create_private_dir_creates_nested_private_directories() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let target = directory.path().join("nested/deep/private");
        let dir_fd = PathPolicy::open_or_create_private_dir(&target)
            .unwrap_or_else(|error| panic!("create nested private directory: {error}"));
        let stat = fstat(dir_fd.as_fd())
            .unwrap_or_else(|error| panic!("stat private directory descriptor: {error}"));
        assert_eq!(
            RustixFileType::from_raw_mode(stat.st_mode),
            RustixFileType::Directory
        );
        assert_eq!(stat.st_mode & 0o777, 0o700);

        for created in [
            directory.path().join("nested"),
            directory.path().join("nested/deep"),
            target.clone(),
        ] {
            let mode = std::fs::metadata(&created)
                .unwrap_or_else(|error| panic!("stat {}: {error}", created.display()))
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o700, "{}", created.display());
        }

        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o755))
            .unwrap_or_else(|error| panic!("loosen private directory: {error}"));
        let tightened = PathPolicy::open_or_create_private_dir(&target)
            .unwrap_or_else(|error| panic!("re-open private directory: {error}"));
        let stat = fstat(tightened.as_fd())
            .unwrap_or_else(|error| panic!("stat re-opened private directory: {error}"));
        assert_eq!(stat.st_mode & 0o777, 0o700);

        let outside = directory.path().join("outside");
        std::fs::create_dir(&outside)
            .unwrap_or_else(|error| panic!("create outside directory: {error}"));
        std::fs::set_permissions(&outside, std::fs::Permissions::from_mode(0o755))
            .unwrap_or_else(|error| panic!("set outside directory mode: {error}"));
        let linked_leaf = directory.path().join("linked-leaf");
        symlink(&outside, &linked_leaf)
            .unwrap_or_else(|error| panic!("create symlink leaf: {error}"));
        let error = PathPolicy::open_or_create_private_dir(&linked_leaf)
            .err()
            .unwrap_or_else(|| panic!("accepted a symlinked private directory leaf"));
        assert!(
            matches!(error, HermesError::Security(_)),
            "unexpected error for symlinked leaf: {error:?}"
        );
        let outside_mode = std::fs::metadata(&outside)
            .unwrap_or_else(|error| panic!("stat outside directory: {error}"))
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(outside_mode, 0o755, "symlink leaf target was modified");
    }

    #[cfg(unix)]
    #[test]
    fn open_or_create_private_dir_rejects_a_foreign_owned_directory() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let target = directory.path().join("foreign-owned");
        std::fs::create_dir(&target)
            .unwrap_or_else(|error| panic!("create foreign-owned directory: {error}"));
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o700))
            .unwrap_or_else(|error| panic!("set foreign-owned directory mode: {error}"));

        let current_uid = rustix::process::geteuid().as_raw();
        let foreign_uid = current_uid.wrapping_add(1);
        assert!(private_dir_owner_matches(current_uid, current_uid));
        assert!(!private_dir_owner_matches(foreign_uid, current_uid));
        if current_uid != 0 {
            // An unprivileged test process cannot create a foreign-owned
            // directory, so the owner comparison above is the portable check.
            return;
        }

        // A rootless user namespace can report euid 0 without permitting a
        // mapping for the next UID; the portable comparison above still ran.
        let Ok(()) = std::os::unix::fs::chown(&target, Some(foreign_uid), None) else {
            return;
        };
        let error = PathPolicy::open_or_create_private_dir(&target)
            .err()
            .unwrap_or_else(|| panic!("accepted a directory owned by another uid"));
        let message = match error {
            HermesError::Security(message) => message,
            other => panic!("expected a security refusal, got {other:?}"),
        };
        assert!(
            message.contains("owned by uid"),
            "security refusal must explain the owner mismatch: {message}"
        );

        // Restore ownership so temporary-directory cleanup can remove the tree
        // even when the test itself is running as root.
        std::os::unix::fs::chown(&target, Some(current_uid), None)
            .unwrap_or_else(|error| panic!("restore directory ownership: {error}"));
    }

    #[cfg(unix)]
    #[test]
    fn open_or_create_private_dir_refuses_symlinked_parent_ancestors() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let real_parent = directory.path().join("real");
        std::fs::create_dir(&real_parent)
            .unwrap_or_else(|error| panic!("create real parent: {error}"));
        let linked_parent = directory.path().join("linked");
        symlink(&real_parent, &linked_parent)
            .unwrap_or_else(|error| panic!("create symlinked parent: {error}"));

        let target = linked_parent.join("private");
        let error = PathPolicy::open_or_create_private_dir(&target)
            .err()
            .unwrap_or_else(|| panic!("accepted a symlinked parent ancestor"));
        assert!(
            matches!(error, HermesError::Security(_)),
            "unexpected error for symlinked parent: {error:?}"
        );
        assert!(
            !real_parent.join("private").exists(),
            "private directory was created through the symlinked ancestor"
        );
    }

    #[cfg(unix)]
    #[test]
    fn open_existing_dir_nofollow_pins_real_directories_and_refuses_symlinks() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let nested = directory.path().join("nested");
        std::fs::create_dir(&nested)
            .unwrap_or_else(|error| panic!("create nested directory: {error}"));

        let dir_fd = PathPolicy::open_existing_dir_nofollow(&nested)
            .unwrap_or_else(|error| panic!("open existing directory: {error}"));
        let stat =
            fstat(dir_fd.as_fd()).unwrap_or_else(|error| panic!("stat pinned directory: {error}"));
        assert_eq!(
            RustixFileType::from_raw_mode(stat.st_mode),
            RustixFileType::Directory
        );

        let outside =
            tempfile::tempdir().unwrap_or_else(|error| panic!("create outside directory: {error}"));
        let linked = directory.path().join("linked");
        symlink(&outside, &linked)
            .unwrap_or_else(|error| panic!("create directory symlink: {error}"));
        let mut trailing = linked.clone().into_os_string();
        trailing.push("/");
        let trailing = PathBuf::from(trailing);
        for candidate in [linked.as_path(), trailing.as_path()] {
            let error = PathPolicy::open_existing_dir_nofollow(candidate)
                .err()
                .unwrap_or_else(|| panic!("accepted symlinked directory {}", candidate.display()));
            assert!(
                matches!(error, HermesError::Security(_)),
                "unexpected error for {}: {error:?}",
                candidate.display()
            );
        }

        // The filesystem root survives trailing-separator stripping and pins.
        let root_fd = PathPolicy::open_existing_dir_nofollow(Path::new("/"))
            .unwrap_or_else(|error| panic!("open filesystem root: {error}"));
        let stat =
            fstat(root_fd.as_fd()).unwrap_or_else(|error| panic!("stat filesystem root: {error}"));
        assert_eq!(
            RustixFileType::from_raw_mode(stat.st_mode),
            RustixFileType::Directory
        );

        // A symlink whose leaf target is a regular file is a security refusal
        // rather than a validation error, whichever errno the kernel picks.
        let plain_file = directory.path().join("plain.txt");
        std::fs::write(&plain_file, b"plain")
            .unwrap_or_else(|error| panic!("write plain file: {error}"));
        let linked_file = directory.path().join("linked-file");
        symlink(&plain_file, &linked_file)
            .unwrap_or_else(|error| panic!("create file symlink: {error}"));
        let error = PathPolicy::open_existing_dir_nofollow(&linked_file)
            .err()
            .unwrap_or_else(|| panic!("accepted a symlink to a regular file"));
        assert!(
            matches!(error, HermesError::Security(_)),
            "unexpected error: {error:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn open_existing_dir_nofollow_classifies_missing_and_non_directory_targets() {
        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let missing = PathPolicy::open_existing_dir_nofollow(&directory.path().join("missing"))
            .err()
            .unwrap_or_else(|| panic!("accepted a missing directory"));
        assert!(
            matches!(missing, HermesError::Io(_)),
            "unexpected error: {missing:?}"
        );

        let file = directory.path().join("plain.txt");
        std::fs::write(&file, b"plain").unwrap_or_else(|error| panic!("write plain file: {error}"));
        let not_dir = PathPolicy::open_existing_dir_nofollow(&file)
            .err()
            .unwrap_or_else(|| panic!("accepted a regular file as a directory"));
        assert!(
            matches!(not_dir, HermesError::Validation(_)),
            "unexpected error: {not_dir:?}"
        );

        // A trailing separator on a regular file stays a validation refusal.
        let mut with_slash = file.clone().into_os_string();
        with_slash.push("/");
        let not_dir_slash = PathPolicy::open_existing_dir_nofollow(Path::new(&with_slash))
            .err()
            .unwrap_or_else(|| panic!("accepted a regular file with a trailing slash"));
        assert!(
            matches!(not_dir_slash, HermesError::Validation(_)),
            "unexpected error: {not_dir_slash:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn open_read_refuses_paths_deeper_than_max_components() {
        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let policy = PathPolicy::new(directory.path())
            .unwrap_or_else(|error| panic!("create path policy: {error}"));

        let mut too_deep = PathBuf::new();
        for index in 0..=MAX_PATH_COMPONENTS {
            too_deep.push(format!("d{index}"));
        }
        let error = policy.open_read(&too_deep).err().unwrap_or_else(|| {
            panic!("accepted path deeper than {MAX_PATH_COMPONENTS} components")
        });
        match error {
            HermesError::Security(message) => {
                assert!(
                    message.contains("maximum path depth"),
                    "unexpected message: {message}"
                );
            }
            other => panic!("unexpected error: {other:?}"),
        }

        let mut repeated = PathBuf::new();
        for index in 0..=(MAX_PATH_COMPONENTS / 2) {
            repeated.push(format!("d{index}"));
            repeated.push(Path::new(".."));
        }
        let error = policy
            .open_read(&repeated)
            .err()
            .unwrap_or_else(|| panic!("accepted an overlong traversal path"));
        match error {
            HermesError::Security(message) => {
                assert!(
                    message.contains("maximum path depth"),
                    "unexpected message: {message}"
                );
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[cfg(unix)]
    #[test]
    fn write_atomic_in_dir_refuses_non_regular_targets() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let dir_fd = openat(
            CWD,
            directory.path(),
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .unwrap_or_else(|error| panic!("open temporary directory: {error}"));

        let outside = directory.path().join("outside.txt");
        std::fs::write(&outside, b"preserve outside contents")
            .unwrap_or_else(|error| panic!("write outside file: {error}"));
        let link = directory.path().join("victim.txt");
        symlink(&outside, &link).unwrap_or_else(|error| panic!("create symlink target: {error}"));

        let error = PathPolicy::write_atomic_in_dir(&dir_fd, "victim.txt", b"replacement bytes")
            .err()
            .unwrap_or_else(|| panic!("atomic write accepted a symlink target"));
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
        assert_eq!(
            std::fs::read(&outside)
                .unwrap_or_else(|error| panic!("read outside file: {error}"))
                .as_slice(),
            b"preserve outside contents".as_slice()
        );
        assert!(
            std::fs::symlink_metadata(&link)
                .unwrap_or_else(|error| panic!("stat symlink target: {error}"))
                .file_type()
                .is_symlink()
        );

        std::fs::create_dir(directory.path().join("folder"))
            .unwrap_or_else(|error| panic!("create non-regular target: {error}"));
        let error = PathPolicy::write_atomic_in_dir(&dir_fd, "folder", b"replacement bytes")
            .err()
            .unwrap_or_else(|| panic!("atomic write accepted a non-regular target"));
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);

        PathPolicy::write_atomic_in_dir(&dir_fd, "regular.txt", b"fresh contents")
            .unwrap_or_else(|error| panic!("atomic write to absent target: {error}"));
        assert_eq!(
            std::fs::read(directory.path().join("regular.txt"))
                .unwrap_or_else(|error| panic!("read written file: {error}"))
                .as_slice(),
            b"fresh contents".as_slice()
        );
    }

    #[cfg(unix)]
    #[test]
    fn unlink_matching_regular_in_dir_refuses_a_replaced_entry() {
        use std::os::unix::fs::MetadataExt;

        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let dir_fd = openat(
            CWD,
            directory.path(),
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .unwrap_or_else(|error| panic!("open temporary directory: {error}"));
        let target = directory.path().join("clip.mp4");
        std::fs::write(&target, b"original")
            .unwrap_or_else(|error| panic!("write pinned file: {error}"));
        let handle =
            File::open(&target).unwrap_or_else(|error| panic!("open pinned file: {error}"));
        let pinned = handle
            .metadata()
            .unwrap_or_else(|error| panic!("stat pinned file: {error}"));

        // Replace the entry with a different regular file while the original
        // descriptor stays open, so the pinned inode cannot be recycled.
        std::fs::remove_file(&target).unwrap_or_else(|error| panic!("remove pinned file: {error}"));
        std::fs::write(&target, b"replacement")
            .unwrap_or_else(|error| panic!("write replacement file: {error}"));

        let removed = PathPolicy::unlink_matching_regular_in_dir(
            &dir_fd,
            "clip.mp4",
            pinned.dev(),
            pinned.ino(),
        )
        .unwrap_or_else(|error| panic!("unlink with the pinned identity: {error}"));
        assert!(!removed, "a replaced entry must not be unlinked");
        assert_eq!(
            std::fs::read(&target)
                .unwrap_or_else(|error| panic!("read replacement file: {error}"))
                .as_slice(),
            b"replacement".as_slice()
        );

        // The replacement itself carries a different identity and unlinks fine.
        let replacement =
            File::open(&target).unwrap_or_else(|error| panic!("open replacement file: {error}"));
        let replaced_meta = replacement
            .metadata()
            .unwrap_or_else(|error| panic!("stat replacement file: {error}"));
        drop(replacement);
        let removed = PathPolicy::unlink_matching_regular_in_dir(
            &dir_fd,
            "clip.mp4",
            replaced_meta.dev(),
            replaced_meta.ino(),
        )
        .unwrap_or_else(|error| panic!("unlink the replacement identity: {error}"));
        assert!(
            removed,
            "an entry with the pinned identity must be unlinked"
        );
        assert!(!target.exists());

        let removed = PathPolicy::unlink_matching_regular_in_dir(&dir_fd, "absent.mp4", 0, 0)
            .unwrap_or_else(|error| panic!("unlink an absent entry: {error}"));
        assert!(!removed, "an absent entry must report no removal");
        assert!(
            PathPolicy::unlink_matching_regular_in_dir(&dir_fd, "a/b", 0, 0).is_err(),
            "an invalid file name must be refused"
        );
    }

    #[cfg(unix)]
    #[test]
    fn remove_empty_dir_in_dir_distinguishes_absent_removed_and_busy_entries() {
        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let dir_fd = openat(
            CWD,
            directory.path(),
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .unwrap_or_else(|error| panic!("open temporary directory: {error}"));

        let removed = PathPolicy::remove_empty_dir_in_dir(&dir_fd, "absent")
            .unwrap_or_else(|error| panic!("remove an absent directory: {error}"));
        assert!(!removed, "an absent entry must report no removal");

        std::fs::create_dir(directory.path().join("empty"))
            .unwrap_or_else(|error| panic!("create empty directory: {error}"));
        let removed = PathPolicy::remove_empty_dir_in_dir(&dir_fd, "empty")
            .unwrap_or_else(|error| panic!("remove an empty directory: {error}"));
        assert!(removed, "an empty directory must be removed");
        assert!(!directory.path().join("empty").exists());

        std::fs::create_dir(directory.path().join("busy"))
            .unwrap_or_else(|error| panic!("create busy directory: {error}"));
        std::fs::write(directory.path().join("busy/kept.txt"), b"kept")
            .unwrap_or_else(|error| panic!("write busy directory entry: {error}"));
        let error = PathPolicy::remove_empty_dir_in_dir(&dir_fd, "busy")
            .err()
            .unwrap_or_else(|| panic!("a non-empty directory must not be removed"));
        assert_eq!(
            error.kind(),
            std::io::ErrorKind::DirectoryNotEmpty,
            "a busy directory must report its own error kind, not another: {error}"
        );
        assert_eq!(
            std::fs::read(directory.path().join("busy/kept.txt"))
                .unwrap_or_else(|error| panic!("read busy directory entry: {error}"))
                .as_slice(),
            b"kept".as_slice()
        );

        std::fs::write(directory.path().join("plain.txt"), b"plain")
            .unwrap_or_else(|error| panic!("write plain file: {error}"));
        let error = PathPolicy::remove_empty_dir_in_dir(&dir_fd, "plain.txt")
            .err()
            .unwrap_or_else(|| panic!("a non-directory entry must be refused"));
        assert_eq!(
            error.kind(),
            std::io::ErrorKind::InvalidData,
            "a non-directory entry must report its own error kind, not another: {error}"
        );
        assert!(
            PathPolicy::remove_empty_dir_in_dir(&dir_fd, "a/b").is_err(),
            "an invalid directory name must be refused"
        );
    }

    #[cfg(unix)]
    #[test]
    fn entry_missing_in_dir_reports_only_positive_absence() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let dir_fd = openat(
            CWD,
            directory.path(),
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .unwrap_or_else(|error| panic!("open temporary directory: {error}"));

        assert!(
            PathPolicy::entry_missing_in_dir(&dir_fd, "absent.txt")
                .unwrap_or_else(|error| panic!("check an absent entry: {error}")),
            "an absent entry must report absence"
        );
        std::fs::create_dir(directory.path().join("folder"))
            .unwrap_or_else(|error| panic!("create directory entry: {error}"));
        let plain = directory.path().join("plain.txt");
        std::fs::write(&plain, b"plain")
            .unwrap_or_else(|error| panic!("write plain file: {error}"));
        symlink(&plain, directory.path().join("linked"))
            .unwrap_or_else(|error| panic!("create symlink entry: {error}"));
        for name in ["folder", "plain.txt", "linked"] {
            assert!(
                !PathPolicy::entry_missing_in_dir(&dir_fd, name)
                    .unwrap_or_else(|error| panic!("check present entry {name}: {error}")),
                "a present entry must never report absence"
            );
        }
        assert!(
            PathPolicy::entry_missing_in_dir(&dir_fd, "a/b").is_err(),
            "an invalid entry name must be refused"
        );
    }

    #[cfg(unix)]
    #[test]
    fn walk_files_read_calls_skip_dir_once_per_directory() {
        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let workspace = directory.path();
        std::fs::create_dir_all(workspace.join("alpha/nested"))
            .unwrap_or_else(|error| panic!("create nested directories: {error}"));
        std::fs::create_dir_all(workspace.join("beta"))
            .unwrap_or_else(|error| panic!("create beta directory: {error}"));
        std::fs::write(workspace.join("root.txt"), b"root")
            .unwrap_or_else(|error| panic!("write root file: {error}"));
        std::fs::write(workspace.join("alpha/nested/leaf.txt"), b"leaf")
            .unwrap_or_else(|error| panic!("write nested file: {error}"));

        let policy = PathPolicy::new(workspace)
            .unwrap_or_else(|error| panic!("create path policy: {error}"));
        let mut skipped: Vec<String> = Vec::new();
        let mut visited: Vec<PathBuf> = Vec::new();
        let resolved = policy
            .walk_files_read(
                Path::new("."),
                |name| {
                    skipped.push(name.to_string_lossy().into_owned());
                    false
                },
                |path, _file| {
                    visited.push(path.to_path_buf());
                    Ok(ControlFlow::Continue(()))
                },
            )
            .unwrap_or_else(|error| panic!("walk workspace files: {error}"));
        assert_eq!(resolved, policy.root().to_path_buf());
        skipped.sort();
        let expected_skipped = ["alpha", "beta", "nested"].map(String::from);
        assert_eq!(skipped.as_slice(), expected_skipped.as_slice());
        visited.sort();
        let expected_visited = [
            PathBuf::from("alpha/nested/leaf.txt"),
            PathBuf::from("root.txt"),
        ];
        assert_eq!(visited.as_slice(), expected_visited.as_slice());
    }

    #[cfg(unix)]
    #[test]
    fn walk_entry_budgets_fail_closed_per_directory_and_cumulatively() {
        let mut total = 0_usize;
        reserve_walk_entry(Path::new("dir"), 0, &mut total, 2, 10)
            .unwrap_or_else(|error| panic!("rejected entry within directory budget: {error}"));
        reserve_walk_entry(Path::new("dir"), 1, &mut total, 2, 10)
            .unwrap_or_else(|error| panic!("rejected entry within directory budget: {error}"));
        let per_dir = reserve_walk_entry(Path::new("dir"), 2, &mut total, 2, 10)
            .err()
            .unwrap_or_else(|| panic!("accepted a directory entry over its budget"));
        assert!(
            matches!(
                &per_dir,
                HermesError::Security(message) if message.contains("maximum of 2 entries")
            ),
            "unexpected error: {per_dir:?}"
        );

        total = 0;
        for _ in 0..2 {
            reserve_walk_entry(Path::new("dir"), 0, &mut total, 10, 2)
                .unwrap_or_else(|error| panic!("rejected entry within cumulative budget: {error}"));
        }
        assert_eq!(total, 2);
        let cumulative = reserve_walk_entry(Path::new("dir"), 0, &mut total, 10, 2)
            .err()
            .unwrap_or_else(|| panic!("accepted a directory entry over the cumulative budget"));
        assert!(
            matches!(
                &cumulative,
                HermesError::Security(message)
                    if message.contains("maximum of 2 total entries")
            ),
            "unexpected error: {cumulative:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn walk_frame_refuses_directory_over_limit_before_sorting() {
        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        for name in ["a.txt", "b.txt", "c.txt"] {
            std::fs::write(directory.path().join(name), b"x")
                .unwrap_or_else(|error| panic!("write {name}: {error}"));
        }
        let dir_fd = openat(
            CWD,
            directory.path(),
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .unwrap_or_else(|error| panic!("open temporary directory: {error}"));
        let mut total = 0_usize;
        let error = WalkFrame::new_with_limits(
            dir_fd,
            PathBuf::new(),
            directory.path(),
            &mut total,
            2,
            MAX_WALK_TOTAL_ENTRIES,
        )
        .err()
        .unwrap_or_else(|| panic!("accepted a directory over its entry budget"));
        assert!(
            matches!(
                &error,
                HermesError::Security(message) if message.contains("maximum of 2 entries")
            ),
            "unexpected error: {error:?}"
        );
        assert_eq!(total, 2);
    }

    #[cfg(unix)]
    #[test]
    fn write_atomic_with_verified_target_reads_previous_from_the_pinned_descriptor() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let policy = PathPolicy::new(directory.path())
            .unwrap_or_else(|error| panic!("create path policy: {error}"));
        let target = policy.root().join("guarded.txt");
        std::fs::write(&target, b"original\n")
            .unwrap_or_else(|error| panic!("write guarded file: {error}"));
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o604))
            .unwrap_or_else(|error| panic!("set guarded mode: {error}"));

        let outcome = policy
            .write_atomic_with_verified_target(
                Path::new("guarded.txt"),
                b"replacement\n",
                false,
                Some(UPDATE_FILE_DEFAULT_MAX_BYTES),
                |resolved, previous| {
                    assert!(resolved.ends_with("guarded.txt"));
                    assert_eq!(previous, Some(&b"original\n"[..]));
                    Ok(())
                },
            )
            .unwrap_or_else(|error| panic!("verified write: {error}"));
        assert!(!outcome.created);
        assert_eq!(outcome.path, target);
        assert_eq!(
            std::fs::read(&target).unwrap_or_else(|error| panic!("read guarded file: {error}")),
            b"replacement\n".to_vec()
        );
        let mode = std::fs::metadata(&target)
            .unwrap_or_else(|error| panic!("stat guarded file: {error}"))
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o604);
    }

    #[cfg(unix)]
    #[test]
    fn write_atomic_with_verified_target_reports_new_files() {
        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let policy = PathPolicy::new(directory.path())
            .unwrap_or_else(|error| panic!("create path policy: {error}"));

        let outcome = policy
            .write_atomic_with_verified_target(
                Path::new("nested/fresh.txt"),
                b"fresh\n",
                true,
                Some(UPDATE_FILE_DEFAULT_MAX_BYTES),
                |resolved, previous| {
                    assert!(resolved.ends_with("fresh.txt"));
                    assert_eq!(previous, None);
                    Ok(())
                },
            )
            .unwrap_or_else(|error| panic!("verified write to a new file: {error}"));
        assert!(outcome.created);
        assert_eq!(
            std::fs::read(policy.root().join("nested/fresh.txt"))
                .unwrap_or_else(|error| panic!("read fresh file: {error}")),
            b"fresh\n".to_vec()
        );
    }

    #[cfg(unix)]
    #[test]
    fn write_atomic_with_verified_target_refuses_a_swapped_target() {
        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let policy = PathPolicy::new(directory.path())
            .unwrap_or_else(|error| panic!("create path policy: {error}"));
        let target = policy.root().join("guarded.txt");
        std::fs::write(&target, b"original\n")
            .unwrap_or_else(|error| panic!("write guarded file: {error}"));

        let error = policy
            .write_atomic_with_verified_target(
                Path::new("guarded.txt"),
                b"replacement\n",
                false,
                Some(UPDATE_FILE_DEFAULT_MAX_BYTES),
                |resolved, previous| {
                    assert_eq!(previous, Some(&b"original\n"[..]));
                    // Replace the target after the pinned read, like a
                    // concurrent writer swapping the entry between the read
                    // and the rename.
                    std::fs::remove_file(resolved)
                        .unwrap_or_else(|error| panic!("remove guarded file: {error}"));
                    std::fs::write(resolved, b"swapped\n")
                        .unwrap_or_else(|error| panic!("write swapped file: {error}"));
                    Ok(())
                },
            )
            .err()
            .unwrap_or_else(|| panic!("verified write accepted a swapped target"));
        assert!(
            matches!(error, HermesError::Conflict(_)),
            "unexpected error: {error:?}"
        );
        assert_eq!(
            std::fs::read(&target).unwrap_or_else(|error| panic!("read guarded file: {error}")),
            b"swapped\n".to_vec()
        );
        let leftovers = std::fs::read_dir(policy.root())
            .unwrap_or_else(|error| panic!("read workspace directory: {error}"))
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .contains(".hermes-write-")
            })
            .count();
        assert_eq!(leftovers, 0, "abandoned temporary files must be removed");
    }

    #[cfg(unix)]
    #[test]
    fn write_atomic_with_verified_target_creates_new_files_without_temp_leftovers() {
        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let policy = PathPolicy::new(directory.path())
            .unwrap_or_else(|error| panic!("create path policy: {error}"));

        let outcome = policy
            .write_atomic_with_verified_target(
                Path::new("fresh.txt"),
                b"fresh\n",
                false,
                None,
                |resolved, previous| {
                    assert!(resolved.ends_with("fresh.txt"));
                    assert_eq!(previous, None);
                    Ok(())
                },
            )
            .unwrap_or_else(|error| panic!("verified write to a new file: {error}"));
        assert!(outcome.created);
        assert_eq!(
            std::fs::read(policy.root().join("fresh.txt"))
                .unwrap_or_else(|error| panic!("read fresh file: {error}")),
            b"fresh\n".to_vec()
        );
        let leftovers = std::fs::read_dir(policy.root())
            .unwrap_or_else(|error| panic!("read workspace directory: {error}"))
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .contains(".hermes-write-")
            })
            .count();
        assert_eq!(
            leftovers, 0,
            "publishing a new file must not leave temporary files behind"
        );
    }

    #[cfg(unix)]
    #[test]
    fn write_atomic_with_verified_target_refuses_a_concurrently_created_target() {
        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let policy = PathPolicy::new(directory.path())
            .unwrap_or_else(|error| panic!("create path policy: {error}"));
        let target = policy.root().join("raced.txt");

        let error = policy
            .write_atomic_with_verified_target(
                Path::new("raced.txt"),
                b"replacement\n",
                false,
                None,
                |_resolved, previous| {
                    assert_eq!(previous, None);
                    // Create the target after the pinned check, like a
                    // concurrent writer winning the race window.
                    std::fs::write(&target, b"winner\n")
                        .unwrap_or_else(|error| panic!("write raced file: {error}"));
                    Ok(())
                },
            )
            .err()
            .unwrap_or_else(|| panic!("verified write clobbered a concurrently created target"));
        assert!(
            matches!(error, HermesError::Conflict(_)),
            "unexpected error: {error:?}"
        );
        assert_eq!(
            std::fs::read(&target).unwrap_or_else(|error| panic!("read raced file: {error}")),
            b"winner\n".to_vec()
        );
        let leftovers = std::fs::read_dir(policy.root())
            .unwrap_or_else(|error| panic!("read workspace directory: {error}"))
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .contains(".hermes-write-")
            })
            .count();
        assert_eq!(leftovers, 0, "abandoned temporary files must be removed");
    }

    #[cfg(unix)]
    #[test]
    fn publish_exclusive_at_refuses_an_occupied_name_without_clobbering_it() {
        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let parent_fd = openat(
            CWD,
            directory.path(),
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .unwrap_or_else(|error| panic!("open temporary directory: {error}"));
        let occupied = directory.path().join("occupied.txt");
        std::fs::write(&occupied, b"winner\n")
            .unwrap_or_else(|error| panic!("write occupied file: {error}"));

        let (temp_name, file) =
            create_unique_temp_at(parent_fd.as_fd(), Mode::from_raw_mode(0o644))
                .unwrap_or_else(|error| panic!("create temporary file: {error}"));
        drop(file);
        std::fs::write(directory.path().join(&temp_name), b"loser\n")
            .unwrap_or_else(|error| panic!("write temporary file: {error}"));

        let error = publish_exclusive_at(
            parent_fd.as_fd(),
            &temp_name,
            OsStr::new("occupied.txt"),
            &occupied,
        )
        .err()
        .unwrap_or_else(|| panic!("exclusive publication clobbered an occupied name"));
        assert!(
            matches!(error, HermesError::Conflict(_)),
            "unexpected error: {error:?}"
        );
        assert_eq!(
            std::fs::read(&occupied).unwrap_or_else(|error| panic!("read occupied file: {error}")),
            b"winner\n".to_vec()
        );

        let fresh = directory.path().join("fresh.txt");
        publish_exclusive_at(
            parent_fd.as_fd(),
            &temp_name,
            OsStr::new("fresh.txt"),
            &fresh,
        )
        .unwrap_or_else(|error| panic!("publish under an absent name: {error}"));
        assert_eq!(
            std::fs::read(&fresh).unwrap_or_else(|error| panic!("read published file: {error}")),
            b"loser\n".to_vec()
        );
        assert!(
            statat(parent_fd.as_fd(), &temp_name, AtFlags::SYMLINK_NOFOLLOW).is_err(),
            "the published temporary link must be removed"
        );
    }

    #[cfg(unix)]
    #[test]
    fn unsupported_publication_fails_closed_with_error_kind_unsupported() {
        let error = unsupported_publication(Path::new("target.txt"));
        let HermesError::Io(io) = &error else {
            panic!("publication must fail closed with an I/O error, got: {error:?}");
        };
        assert_eq!(io.kind(), std::io::ErrorKind::Unsupported);
        assert_eq!(
            io.to_string(),
            "filesystem does not support atomic exclusive publication for 'target.txt'"
        );
    }

    #[cfg(unix)]
    #[test]
    fn verified_write_fallback_rejects_symlinked_components_under_root() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let policy = PathPolicy::new(directory.path())
            .unwrap_or_else(|error| panic!("create path policy: {error}"));
        let root = policy.root().to_path_buf();
        std::fs::create_dir_all(root.join("real/sub"))
            .unwrap_or_else(|error| panic!("create nested directories: {error}"));
        let outside =
            tempfile::tempdir().unwrap_or_else(|error| panic!("create outside directory: {error}"));
        symlink(outside.path(), root.join("linked"))
            .unwrap_or_else(|error| panic!("create linked directory: {error}"));

        policy
            .reject_symlinked_components_under_root(&root.join("real/sub/file.txt"))
            .unwrap_or_else(|error| panic!("clean components rejected: {error}"));
        policy
            .reject_symlinked_components_under_root(&root.join("missing/file.txt"))
            .unwrap_or_else(|error| panic!("missing components rejected: {error}"));
        let error = policy
            .reject_symlinked_components_under_root(&root.join("linked/file.txt"))
            .err()
            .unwrap_or_else(|| panic!("symlinked component accepted"));
        assert!(
            matches!(error, HermesError::Security(_)),
            "unexpected error: {error:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn verified_write_fallback_rechecks_confined_parents() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let policy = PathPolicy::new(directory.path())
            .unwrap_or_else(|error| panic!("create path policy: {error}"));
        let root = policy.root().to_path_buf();
        std::fs::create_dir_all(root.join("real"))
            .unwrap_or_else(|error| panic!("create real directory: {error}"));
        symlink(root.join("real"), root.join("linked"))
            .unwrap_or_else(|error| panic!("create linked directory: {error}"));

        policy
            .verify_confined_parent(&root.join("real/file.txt"))
            .unwrap_or_else(|error| panic!("real parent rejected: {error}"));
        let error = policy
            .verify_confined_parent(&root.join("linked/file.txt"))
            .err()
            .unwrap_or_else(|| panic!("symlinked parent accepted"));
        assert!(
            matches!(error, HermesError::Security(_)),
            "unexpected error: {error:?}"
        );

        let outside =
            tempfile::tempdir().unwrap_or_else(|error| panic!("create outside directory: {error}"));
        let error = policy
            .verify_confined_parent(&outside.path().join("file.txt"))
            .err()
            .unwrap_or_else(|| panic!("parent outside the root accepted"));
        assert!(
            matches!(error, HermesError::Security(_)),
            "unexpected error: {error:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn verified_write_fallback_creates_confined_parents_one_component_at_a_time() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let policy = PathPolicy::new(directory.path())
            .unwrap_or_else(|error| panic!("create path policy: {error}"));
        let root = policy.root().to_path_buf();

        let target = root.join("made/step/by/step/file.txt");
        policy
            .ensure_confined_parent(&target, true)
            .unwrap_or_else(|error| panic!("create confined parents: {error}"));
        assert!(root.join("made/step/by/step").is_dir());

        // An existing symlinked component is refused instead of traversed,
        // and nothing is created through it.
        let outside =
            tempfile::tempdir().unwrap_or_else(|error| panic!("create outside directory: {error}"));
        symlink(outside.path(), root.join("escape"))
            .unwrap_or_else(|error| panic!("create linked directory: {error}"));
        let error = policy
            .ensure_confined_parent(&root.join("escape/deeper/file.txt"), true)
            .err()
            .unwrap_or_else(|| panic!("symlinked component traversed"));
        assert!(
            matches!(error, HermesError::Security(_)),
            "unexpected error: {error:?}"
        );
        assert!(
            !outside.path().join("deeper").exists(),
            "parent creation escaped through the symlink"
        );

        // Without creation the parent chain must already exist.
        let error = policy
            .ensure_confined_parent(&root.join("absent/chain/file.txt"), false)
            .err()
            .unwrap_or_else(|| panic!("missing parents accepted without creation"));
        assert!(
            matches!(error, HermesError::Io(_)),
            "unexpected error: {error:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn verified_write_fallback_rechecks_the_renamed_target() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let policy = PathPolicy::new(directory.path())
            .unwrap_or_else(|error| panic!("create path policy: {error}"));
        let root = policy.root().to_path_buf();
        std::fs::create_dir_all(root.join("nested"))
            .unwrap_or_else(|error| panic!("create nested directory: {error}"));

        let landed = root.join("nested/landed.txt");
        std::fs::write(&landed, b"landed\n")
            .unwrap_or_else(|error| panic!("write landed file: {error}"));
        policy
            .verify_renamed_target(&landed)
            .unwrap_or_else(|error| panic!("confined renamed target rejected: {error}"));

        let outside =
            tempfile::tempdir().unwrap_or_else(|error| panic!("create outside directory: {error}"));
        let kept = outside.path().join("kept.txt");
        std::fs::write(&kept, b"kept\n").unwrap_or_else(|error| panic!("write kept file: {error}"));
        symlink(&kept, root.join("linked.txt"))
            .unwrap_or_else(|error| panic!("create linked target: {error}"));
        let error = policy
            .verify_renamed_target(&root.join("linked.txt"))
            .err()
            .unwrap_or_else(|| panic!("symlinked renamed target accepted"));
        assert!(
            matches!(error, HermesError::Security(_)),
            "unexpected error: {error:?}"
        );

        let error = policy
            .verify_renamed_target(&kept)
            .err()
            .unwrap_or_else(|| panic!("renamed target outside the root accepted"));
        assert!(
            matches!(error, HermesError::Security(_)),
            "unexpected error: {error:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn verified_write_fallback_rechecks_target_identity_before_rename() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let target = directory.path().join("guarded.txt");
        std::fs::write(&target, b"original\n")
            .unwrap_or_else(|error| panic!("write guarded file: {error}"));
        let handle =
            File::open(&target).unwrap_or_else(|error| panic!("open guarded file: {error}"));
        let identity =
            file_identity(&handle).unwrap_or_else(|error| panic!("identify guarded file: {error}"));
        drop(handle);
        let rechecked =
            File::open(&target).unwrap_or_else(|error| panic!("reopen guarded file: {error}"));
        assert_eq!(
            file_identity(&rechecked)
                .unwrap_or_else(|error| panic!("re-identify guarded file: {error}")),
            identity,
            "an unchanged file must match its captured identity"
        );

        let created = verify_rename_target_fallback(&target, Some(identity))
            .unwrap_or_else(|error| panic!("unchanged target refused: {error}"));
        assert!(!created);
        let created = verify_rename_target_fallback(&target, None)
            .unwrap_or_else(|error| panic!("target without identity refused: {error}"));
        assert!(!created);
        let created = verify_rename_target_fallback(&directory.path().join("absent.txt"), None)
            .unwrap_or_else(|error| panic!("absent target refused: {error}"));
        assert!(created);

        // Replacing the entry with a different inode is a conflict even
        // though the name still names a regular file: the replacement
        // coexisted with the pinned file, so its inode is distinct.
        let replacement = directory.path().join("replacement.txt");
        std::fs::write(&replacement, b"replacement\n")
            .unwrap_or_else(|error| panic!("write replacement file: {error}"));
        std::fs::remove_file(&target)
            .unwrap_or_else(|error| panic!("remove guarded file: {error}"));
        std::fs::rename(&replacement, &target)
            .unwrap_or_else(|error| panic!("move replacement into place: {error}"));
        let error = verify_rename_target_fallback(&target, Some(identity))
            .err()
            .unwrap_or_else(|| panic!("changed target accepted"));
        assert!(
            matches!(error, HermesError::Conflict(_)),
            "unexpected error: {error:?}"
        );

        let linked = directory.path().join("linked.txt");
        symlink(&target, &linked).unwrap_or_else(|error| panic!("create linked target: {error}"));
        let error = verify_rename_target_fallback(&linked, None)
            .err()
            .unwrap_or_else(|| panic!("symlinked target accepted"));
        assert!(
            matches!(error, HermesError::Security(_)),
            "unexpected error: {error:?}"
        );
    }

    #[test]
    fn verify_rename_target_fallback_reports_a_missing_pinned_target_as_conflict() {
        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let pinned = directory.path().join("pinned.txt");
        std::fs::write(&pinned, b"pinned\n")
            .unwrap_or_else(|error| panic!("write pinned file: {error}"));
        let handle =
            File::open(&pinned).unwrap_or_else(|error| panic!("open pinned file: {error}"));
        let identity =
            file_identity(&handle).unwrap_or_else(|error| panic!("identify pinned file: {error}"));
        drop(handle);

        let missing = directory.path().join("missing.txt");
        let error = verify_rename_target_fallback(&missing, Some(identity))
            .err()
            .unwrap_or_else(|| panic!("a vanished pinned target must be refused"));
        assert_eq!(
            error.to_string(),
            removed_target_conflict(&missing).to_string()
        );
        let created = verify_rename_target_fallback(&missing, None)
            .unwrap_or_else(|error| panic!("missing unpinned target refused: {error}"));
        assert!(created, "an unpinned write may create its target");
    }

    #[cfg(unix)]
    #[test]
    fn metadata_is_link_or_reparse_refuses_links_and_accepts_plain_entries() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let plain = directory.path().join("plain.txt");
        std::fs::write(&plain, b"plain")
            .unwrap_or_else(|error| panic!("write plain file: {error}"));
        let folder = directory.path().join("folder");
        std::fs::create_dir(&folder)
            .unwrap_or_else(|error| panic!("create plain directory: {error}"));
        symlink(&plain, directory.path().join("linked"))
            .unwrap_or_else(|error| panic!("create symlink entry: {error}"));

        let plain_meta = std::fs::symlink_metadata(&plain)
            .unwrap_or_else(|error| panic!("stat plain file: {error}"));
        let folder_meta = std::fs::symlink_metadata(&folder)
            .unwrap_or_else(|error| panic!("stat plain directory: {error}"));
        let linked_meta = std::fs::symlink_metadata(directory.path().join("linked"))
            .unwrap_or_else(|error| panic!("stat symlink entry: {error}"));
        assert!(
            !PathPolicy::metadata_is_link_or_reparse(&plain_meta),
            "a plain regular file must be accepted"
        );
        assert!(
            !PathPolicy::metadata_is_link_or_reparse(&folder_meta),
            "a plain directory must be accepted"
        );
        assert!(
            PathPolicy::metadata_is_link_or_reparse(&linked_meta),
            "a symbolic link must be refused like a reparse point"
        );
    }

    #[test]
    fn windows_identity_rejects_a_missing_volume_serial_or_file_index() {
        assert!(!windows_identity_is_usable(0, 0));
        assert!(!windows_identity_is_usable(1, 0));
        assert!(!windows_identity_is_usable(0, 1));
        assert!(windows_identity_is_usable(1, 1));
    }

    #[test]
    fn windows_reparse_bits_detects_the_reparse_point_attribute_bit() {
        // Plain attribute combinations a normal file or directory carries.
        assert!(!windows_reparse_bits(0));
        assert!(
            !windows_reparse_bits(0x0000_0001),
            "read-only files are not reparse points"
        );
        assert!(
            !windows_reparse_bits(0x0000_0010),
            "plain directories are not reparse points"
        );
        assert!(
            !windows_reparse_bits(0x0000_0020),
            "archived files are not reparse points"
        );
        assert!(
            !windows_reparse_bits(0x0000_03FF),
            "no attribute below the reparse-point bit may match"
        );
        // The reparse-point bit itself, alone and combined with other
        // attributes (junctions keep the directory bit, symlinks add more).
        assert!(
            windows_reparse_bits(0x0400),
            "the bare reparse-point bit must match"
        );
        assert!(
            windows_reparse_bits(0x0000_0410),
            "a directory reparse point (junction) must match"
        );
        assert!(
            windows_reparse_bits(0xA000_0400),
            "a mounted-folder or symlink attribute set must match"
        );
    }

    #[cfg(unix)]
    #[test]
    fn update_file_atomic_bounded_single_link_refuses_hard_linked_targets() {
        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let policy = PathPolicy::new(directory.path())
            .unwrap_or_else(|error| panic!("create path policy: {error}"));
        let target = policy.root().join("target.txt");
        let alias = policy.root().join("alias.txt");
        std::fs::write(&target, b"original\n")
            .unwrap_or_else(|error| panic!("write target: {error}"));
        std::fs::hard_link(&target, &alias)
            .unwrap_or_else(|error| panic!("create hard link: {error}"));

        let error = policy
            .update_file_atomic_bounded_single_link(Path::new("target.txt"), 1024, |_, _| {
                Ok(b"updated\n".to_vec())
            })
            .err()
            .unwrap_or_else(|| panic!("hard-linked update target accepted"));
        assert!(
            matches!(error, HermesError::Security(_)),
            "unexpected error: {error:?}"
        );
        assert_eq!(
            std::fs::read(&target).unwrap_or_else(|error| panic!("read target: {error}")),
            b"original\n".to_vec()
        );
        assert_eq!(
            std::fs::read(&alias).unwrap_or_else(|error| panic!("read alias: {error}")),
            b"original\n".to_vec()
        );

        std::fs::remove_file(&alias).unwrap_or_else(|error| panic!("remove hard link: {error}"));
        let (_, bytes_written) = policy
            .update_file_atomic_bounded_single_link(Path::new("target.txt"), 1024, |_, _| {
                Ok(b"updated\n".to_vec())
            })
            .unwrap_or_else(|error| panic!("single-link update failed: {error}"));
        assert_eq!(bytes_written, b"updated\n".len());
        assert_eq!(
            std::fs::read(&target).unwrap_or_else(|error| panic!("read updated target: {error}")),
            b"updated\n".to_vec()
        );
    }

    #[cfg(unix)]
    #[test]
    fn public_path_interfaces_refuse_symlink_confinement_bypasses() {
        use std::os::unix::fs::symlink;

        let root = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create workspace directory: {error}"));
        let outside =
            tempfile::tempdir().unwrap_or_else(|error| panic!("create outside directory: {error}"));
        let policy = PathPolicy::new(root.path())
            .unwrap_or_else(|error| panic!("create path policy: {error}"));
        let outside_file = outside.path().join("private.txt");
        std::fs::write(&outside_file, b"outside")
            .unwrap_or_else(|error| panic!("write outside file: {error}"));
        symlink(&outside_file, root.path().join("linked-file"))
            .unwrap_or_else(|error| panic!("create file link: {error}"));
        symlink(outside.path(), root.path().join("linked-dir"))
            .unwrap_or_else(|error| panic!("create directory link: {error}"));

        assert!(policy.check_read(Path::new("linked-file")).is_err());
        assert!(policy.check_write(Path::new("linked-file")).is_err());
        assert!(policy.check_write(Path::new("linked-dir/new.txt")).is_err());
        assert!(policy.open_read(Path::new("linked-file")).is_err());
        assert!(policy.check_write(Path::new("../escape.txt")).is_err());
        assert!(!outside.path().join("new.txt").exists());

        policy
            .write_atomic(Path::new("document.txt"), b"contents", false)
            .unwrap_or_else(|error| panic!("write confined file: {error}"));
        assert_eq!(
            std::fs::read(root.path().join("document.txt"))
                .unwrap_or_else(|error| panic!("read confined file: {error}")),
            b"contents"
        );
    }

    #[cfg(unix)]
    #[test]
    fn directory_scan_tolerates_concurrent_entry_removal() {
        let directory =
            tempfile::tempdir().unwrap_or_else(|error| panic!("create scan directory: {error}"));
        for index in 0..64 {
            std::fs::write(directory.path().join(format!("entry-{index}")), b"x")
                .unwrap_or_else(|error| panic!("write scan entry {index}: {error}"));
        }
        let dir_fd = openat(CWD, directory.path(), nofollow_dir_flags(), Mode::empty())
            .unwrap_or_else(|error| panic!("open scan directory: {error}"));
        let removed_root = directory.path().to_path_buf();
        let remover = std::thread::spawn(move || {
            for index in 0..64 {
                let _ = std::fs::remove_file(removed_root.join(format!("entry-{index}")));
            }
        });

        for _ in 0..32 {
            let result = PathPolicy::read_dir_entries_in_dir(&dir_fd);
            assert!(
                result.is_ok(),
                "a concurrently removed entry aborted directory enumeration"
            );
        }
        assert!(remover.join().is_ok(), "entry remover thread failed");
    }

    fn policy_with_synthetic_root(root: &str) -> PathPolicy {
        #[cfg(unix)]
        {
            let directory = tempfile::tempdir()
                .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
            let base = PathPolicy::new(directory.path())
                .unwrap_or_else(|error| panic!("create path policy: {error}"));
            PathPolicy {
                root: PathBuf::from(root),
                root_dir: std::sync::Arc::clone(&base.root_dir),
            }
        }
        #[cfg(not(unix))]
        {
            PathPolicy {
                root: PathBuf::from(root),
            }
        }
    }

    #[test]
    fn verbatim_windows_drive_paths_stay_confined_to_the_plain_root() {
        assert_eq!(
            strip_windows_verbatim_drive(Path::new(r"\\?\C:\workspace\skills\a\SKILL.md")),
            PathBuf::from(r"C:\workspace\skills\a\SKILL.md")
        );
        for unchanged in [
            r"\\?\UNC\evil\share",
            r"\\?\PhysicalDrive0",
            r"\\.\PhysicalDrive0",
            r"\\?\GLOBALROOT\Device\Harddisk0",
        ] {
            assert_eq!(
                strip_windows_verbatim_drive(Path::new(unchanged)),
                PathBuf::from(unchanged),
                "{unchanged}"
            );
        }

        let policy = policy_with_synthetic_root(r"C:\workspace");
        assert_eq!(
            policy
                .ensure_inside_root(Path::new(r"\\?\C:\workspace/skills/a/SKILL.md"))
                .unwrap_or_else(|error| panic!("verbatim drive path refused: {error}")),
            PathBuf::from(r"C:\workspace/skills/a/SKILL.md")
        );
        policy
            .reject_symlinked_components_under_root(Path::new(
                r"\\?\C:\workspace/skills/a/SKILL.md",
            ))
            .unwrap_or_else(|error| panic!("verbatim drive components rejected: {error}"));

        for escaped in [
            r"\\?\C:\outside/secret",
            r"\\?\UNC\evil\share",
            r"\\?\PhysicalDrive0",
        ] {
            assert!(
                matches!(
                    policy.ensure_inside_root(Path::new(escaped)),
                    Err(HermesError::Security(_))
                ),
                "verbatim escape accepted: {escaped}"
            );
            assert!(
                matches!(
                    policy.reject_symlinked_components_under_root(Path::new(escaped)),
                    Err(HermesError::Security(_))
                ),
                "verbatim escape accepted by component check: {escaped}"
            );
        }
    }

    #[cfg(windows)]
    #[test]
    fn verbatim_windows_drive_reads_and_writes_stay_confined() {
        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let policy = PathPolicy::new(directory.path())
            .unwrap_or_else(|error| panic!("create path policy: {error}"));
        let canonical_root = strip_windows_verbatim_drive(
            &std::fs::canonicalize(directory.path())
                .unwrap_or_else(|error| panic!("canonicalize root: {error}")),
        );
        let verbatim_root = PathBuf::from(format!(r"\\?\{}", canonical_root.display()));
        let verbatim_dir = verbatim_root.join("skills").join("a");
        std::fs::create_dir_all(&verbatim_dir)
            .unwrap_or_else(|error| panic!("create nested directory: {error}"));
        let verbatim_file = verbatim_dir.join("SKILL.md");
        policy
            .write_atomic(&verbatim_file, b"contents", true)
            .unwrap_or_else(|error| panic!("write verbatim drive path: {error}"));
        let (_, resolved) = policy
            .open_read_resolved(&verbatim_file)
            .unwrap_or_else(|error| panic!("read verbatim drive path: {error}"));
        assert_eq!(
            resolved,
            canonical_root.join("skills").join("a").join("SKILL.md")
        );
        assert!(matches!(
            policy.check_read(Path::new(r"\\?\C:\outside\secret")),
            Err(HermesError::Security(_))
        ));
        assert!(matches!(
            policy.check_write(Path::new(r"\\?\UNC\evil\share\file.txt")),
            Err(HermesError::Security(_))
        ));
    }
}
