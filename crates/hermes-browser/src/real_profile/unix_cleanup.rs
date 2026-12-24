//! Descriptor-pinned saved-copy discovery and deletion for Unix hosts.

use std::ffi::OsStr;
use std::fs::{self, File};
use std::io;
use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use hermes_core::{HermesError, HermesResult};
use hermes_security::PathPolicy;
use rustix::fs::{AtFlags, FileType, Mode, OFlags, fstat, openat, statat, unlinkat};

use super::{
    ManagedCopy, ManagedCopyKind, PreservedProfileCopy, SNAPSHOT_PARTIAL_MARKER, copy_lock_name,
    done_marker_version, is_copy_lock_name, managed_copy_name,
};

const MAX_COPY_DEPTH: usize = 64;
const MAX_COPY_ENTRIES: usize = 262_144;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct DirectoryIdentity {
    device: u64,
    inode: u64,
}

impl DirectoryIdentity {
    #[allow(
        clippy::cast_lossless,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::unnecessary_cast
    )]
    fn from_stat(stat: &rustix::fs::Stat) -> Self {
        Self {
            device: stat.st_dev as u64,
            inode: stat.st_ino as u64,
        }
    }

    fn from_fd(directory: &OwnedFd) -> io::Result<Self> {
        let stat = fstat(directory).map_err(io::Error::from)?;
        if FileType::from_raw_mode(stat.st_mode) != FileType::Directory {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "pinned saved-copy entry is not a directory",
            ));
        }
        Ok(Self::from_stat(&stat))
    }

    fn from_path(path: &Path) -> io::Result<Self> {
        use std::os::unix::fs::MetadataExt as _;

        let metadata = fs::symlink_metadata(path)?;
        if metadata.file_type().is_symlink() || !metadata.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "saved-copy path is not a plain directory",
            ));
        }
        Ok(Self {
            device: metadata.dev(),
            inode: metadata.ino(),
        })
    }
}

fn security_error(message: &str) -> HermesError {
    HermesError::Security(message.to_owned())
}

fn open_directory(parent: &OwnedFd, name: &OsStr) -> HermesResult<OwnedFd> {
    openat(
        parent,
        name,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(std::io::Error::from)
    .map_err(HermesError::from)
}

fn open_root(root: &Path) -> HermesResult<OwnedFd> {
    match fs::symlink_metadata(root) {
        Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_dir() => {
            return Err(security_error(
                "saved profile store is not a plain directory",
            ));
        }
        Ok(_) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Err(HermesError::Io(error));
        }
        Err(error) => return Err(error.into()),
    }
    let directory = PathPolicy::open_existing_dir_nofollow(root)?;
    let stat = fstat(&directory).map_err(std::io::Error::from)?;
    if stat.st_uid != rustix::process::geteuid().as_raw() {
        return Err(security_error(
            "saved profile store is owned by another user",
        ));
    }
    let pinned = DirectoryIdentity::from_fd(&directory)?;
    if DirectoryIdentity::from_path(root)? != pinned {
        return Err(security_error(
            "saved profile store changed while it was being opened",
        ));
    }
    PathPolicy::make_dir_private(&directory)?;
    Ok(directory)
}

fn entry_identity(parent: &OwnedFd, name: &OsStr) -> HermesResult<DirectoryIdentity> {
    let stat = statat(parent, name, AtFlags::SYMLINK_NOFOLLOW).map_err(std::io::Error::from)?;
    if FileType::from_raw_mode(stat.st_mode) != FileType::Directory {
        return Err(security_error(
            "saved-copy entry changed into a non-directory",
        ));
    }
    Ok(DirectoryIdentity::from_stat(&stat))
}

fn open_verified_directory(
    parent: &OwnedFd,
    name: &OsStr,
    expected: Option<DirectoryIdentity>,
) -> HermesResult<(OwnedFd, DirectoryIdentity)> {
    let directory = open_directory(parent, name)?;
    let identity = DirectoryIdentity::from_fd(&directory)?;
    if expected.is_some_and(|expected| expected != identity)
        || entry_identity(parent, name)? != identity
    {
        return Err(security_error(
            "saved-copy directory changed while it was being opened",
        ));
    }
    Ok((directory, identity))
}

fn preserved_entry(path: PathBuf, error: impl std::fmt::Display) -> PreservedProfileCopy {
    PreservedProfileCopy {
        path,
        reason: error.to_string(),
    }
}

pub(super) fn discover(root: &Path) -> HermesResult<(Vec<ManagedCopy>, Vec<PreservedProfileCopy>)> {
    match fs::symlink_metadata(root) {
        Ok(_) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Ok((Vec::new(), Vec::new()));
        }
        Err(error) => return Err(error.into()),
    }
    let root_directory = open_root(root)?;
    let store_identity = DirectoryIdentity::from_fd(&root_directory)?;
    let (entries, truncated) =
        PathPolicy::read_dir_entries_in_dir_bounded(&root_directory, super::MAX_PROFILE_ENTRIES)?;
    let mut managed = Vec::new();
    let mut preserved = Vec::new();
    if truncated {
        preserved.push(PreservedProfileCopy {
            path: root.to_path_buf(),
            reason: "saved-copy store exceeds its inspection bound".to_owned(),
        });
    }
    for entry in entries {
        let raw_name = entry.name();
        let path = root.join(raw_name);
        let Some(name) = raw_name.to_str() else {
            preserved.push(preserved_entry(path, "non-UTF-8 saved-copy name"));
            continue;
        };
        if is_copy_lock_name(name) {
            continue;
        }
        let selection = managed_copy_name(name);
        // The pinned entry metadata cannot tell a symlink from another
        // non-regular entry, so every entry is re-stat'd without following.
        let stat = match statat(&root_directory, raw_name, AtFlags::SYMLINK_NOFOLLOW) {
            Ok(stat) => stat,
            Err(error) => {
                preserved.push(preserved_entry(path, io::Error::from(error)));
                continue;
            }
        };
        match FileType::from_raw_mode(stat.st_mode) {
            FileType::Directory => match open_verified_directory(&root_directory, raw_name, None) {
                Ok((_directory, directory_identity)) => managed.push(ManagedCopy {
                    path,
                    kind: ManagedCopyKind::Directory,
                    selection,
                    store_identity,
                    directory_identity: Some(directory_identity),
                }),
                Err(error) => preserved.push(preserved_entry(path, error)),
            },
            // A linked entry loses only its link, never what it points to.
            FileType::Symlink => managed.push(ManagedCopy {
                path,
                kind: ManagedCopyKind::Link,
                selection,
                store_identity,
                directory_identity: None,
            }),
            FileType::RegularFile => managed.push(ManagedCopy {
                path,
                kind: ManagedCopyKind::File,
                selection,
                store_identity,
                directory_identity: None,
            }),
            _ => preserved.push(preserved_entry(
                path,
                "refusing to classify a non-regular saved-copy entry",
            )),
        }
    }
    managed.sort_by(|left, right| left.path.cmp(&right.path));
    Ok((managed, preserved))
}

fn live_browser_marker_present(copy_directory: &OwnedFd) -> HermesResult<bool> {
    let entries = PathPolicy::read_dir_entries_in_dir(copy_directory)?;
    Ok(entries.iter().any(|entry| {
        matches!(
            entry.name().to_str(),
            Some("SingletonLock" | "SingletonCookie" | "SingletonSocket")
        )
    }))
}

fn acquire_copy_lock(root_directory: &OwnedFd, copy_name: &str) -> HermesResult<File> {
    let lock = PathPolicy::open_lock_file_in_dir(root_directory, &copy_lock_name(copy_name))?;
    match lock.try_lock() {
        Ok(()) => Ok(lock),
        Err(fs::TryLockError::WouldBlock) => Err(security_error(
            "saved copy is locked by another Hermes process",
        )),
        Err(fs::TryLockError::Error(error)) => Err(error.into()),
    }
}

fn remove_file_entry(directory: &OwnedFd, name: &OsStr) -> HermesResult<()> {
    unlinkat(directory, name, AtFlags::empty())
        .map_err(std::io::Error::from)
        .map_err(HermesError::from)
}

fn remove_directory_entry(directory: &OwnedFd, name: &OsStr) -> HermesResult<()> {
    unlinkat(directory, name, AtFlags::REMOVEDIR)
        .map_err(std::io::Error::from)
        .map_err(HermesError::from)
}

fn remove_contents(
    directory: &OwnedFd,
    depth: usize,
    remaining_entries: &mut usize,
) -> HermesResult<()> {
    if depth > MAX_COPY_DEPTH {
        return Err(security_error(
            "saved copy exceeds its directory-depth deletion bound",
        ));
    }
    let (entries, truncated) = PathPolicy::read_dir_entries_in_dir_bounded(
        directory,
        remaining_entries.saturating_add(1),
    )?;
    if truncated {
        return Err(security_error(
            "saved copy exceeds its total deletion bound",
        ));
    }
    for entry in entries {
        *remaining_entries = remaining_entries
            .checked_sub(1)
            .ok_or_else(|| security_error("saved copy exceeds its total deletion bound"))?;
        let name = entry.name().to_os_string();
        let stat =
            statat(directory, &name, AtFlags::SYMLINK_NOFOLLOW).map_err(std::io::Error::from)?;
        match FileType::from_raw_mode(stat.st_mode) {
            FileType::Directory => {
                let expected = DirectoryIdentity::from_stat(&stat);
                let (child, _) = open_verified_directory(directory, &name, Some(expected))?;
                remove_contents(&child, depth + 1, remaining_entries)?;
                if entry_identity(directory, &name)? != expected {
                    return Err(security_error(
                        "saved-copy subdirectory changed before removal",
                    ));
                }
                remove_directory_entry(directory, &name)?;
            }
            FileType::RegularFile | FileType::Symlink => remove_file_entry(directory, &name)?,
            _ => {
                return Err(security_error(
                    "refusing to delete a non-regular saved-copy entry",
                ));
            }
        }
    }
    Ok(())
}

/// Unmanaged name a copy is moved aside to before erasure, so it is never
/// found half deleted under its managed name.
fn deletion_aside_name() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let count = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let pid = rustix::process::getpid().as_raw_pid();
    format!(".deleting-{pid}-{count:x}-{nanos:x}")
}

/// Move a saved copy aside in one atomic step, whole.
///
/// Returns the aside name, or the error that stopped the rename.
fn move_aside(root_directory: &OwnedFd, copy_name: &str) -> io::Result<String> {
    for _attempt in 0..8 {
        let aside = deletion_aside_name();
        match PathPolicy::rename_noreplace_at(root_directory, copy_name, &aside) {
            Ok(()) => return Ok(aside),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
    }
    Err(io::Error::other("no free saved-copy aside name"))
}

/// Erase a moved-aside copy and remove its directory entry.
fn erase_aside(root_directory: &OwnedFd, aside_name: &str) -> HermesResult<()> {
    let (aside_directory, aside_identity) =
        open_verified_directory(root_directory, OsStr::new(aside_name), None)?;
    let mut remaining_entries = MAX_COPY_ENTRIES;
    remove_contents(&aside_directory, 0, &mut remaining_entries)?;
    if entry_identity(root_directory, OsStr::new(aside_name))? != aside_identity {
        return Err(security_error(
            "saved-copy aside changed before its directory was removed",
        ));
    }
    remove_directory_entry(root_directory, OsStr::new(aside_name))
}

/// Track the first best-effort deletion failure while still trying the rest.
fn record_cleanup_failure(failure: &mut Option<HermesError>, error: impl Into<HermesError>) {
    if failure.is_none() {
        *failure = Some(error.into());
    }
}

/// Best-effort content removal for a copy that could not be moved aside.
///
/// An entry that cannot be removed now is left for the next pass, so a held
/// file must not keep the logins beside it. The top-level partial marker is
/// never removed here: it goes last, or stays to cancel its completion
/// marker. The first failure is returned after every other entry was tried.
fn remove_contents_best_effort(
    directory: &OwnedFd,
    depth: usize,
    remaining_entries: &mut usize,
) -> Option<HermesError> {
    let mut failure = None;
    if depth > MAX_COPY_DEPTH {
        return Some(security_error(
            "saved copy exceeds its directory-depth deletion bound",
        ));
    }
    let (entries, truncated) = match PathPolicy::read_dir_entries_in_dir_bounded(
        directory,
        remaining_entries.saturating_add(1),
    ) {
        Ok(entries) => entries,
        Err(error) => return Some(error.into()),
    };
    if truncated {
        return Some(security_error(
            "saved copy exceeds its total deletion bound",
        ));
    }
    for entry in entries {
        if *remaining_entries == 0 {
            record_cleanup_failure(
                &mut failure,
                security_error("saved copy exceeds its total deletion bound"),
            );
            break;
        }
        *remaining_entries = remaining_entries.saturating_sub(1);
        let name = entry.name().to_os_string();
        if depth == 0 && name == OsStr::new(SNAPSHOT_PARTIAL_MARKER) {
            continue;
        }
        let stat = match statat(directory, &name, AtFlags::SYMLINK_NOFOLLOW) {
            Ok(stat) => stat,
            Err(error) => {
                record_cleanup_failure(&mut failure, io::Error::from(error));
                continue;
            }
        };
        let removed = match FileType::from_raw_mode(stat.st_mode) {
            FileType::Directory => {
                if let Ok((child, _)) = open_verified_directory(
                    directory,
                    &name,
                    Some(DirectoryIdentity::from_stat(&stat)),
                ) {
                    if let Some(error) =
                        remove_contents_best_effort(&child, depth + 1, remaining_entries)
                    {
                        record_cleanup_failure(&mut failure, error);
                    }
                } else {
                    record_cleanup_failure(
                        &mut failure,
                        security_error("saved-copy subdirectory changed before removal"),
                    );
                }
                remove_directory_entry(directory, &name)
            }
            // A link loses its link, never what it points to; a file or other
            // non-directory entry is unlinked in place.
            _ => remove_file_entry(directory, &name),
        };
        if let Err(error) = removed {
            tracing::debug!(
                ?name,
                "real-profile: held saved-copy entry left for the next cleanup"
            );
            record_cleanup_failure(&mut failure, error);
        }
    }
    failure
}

/// Delete what can be deleted of a copy that could not be moved aside.
///
/// The partial marker comes first, naming the completion marker it cancels,
/// and is removed last, only after no other entry remains. If any other entry
/// is left, or the marker removal, or the final directory removal fails, the
/// marker stays in place and the error is returned so cleanup reports the
/// copy as preserved, never as deleted. Every traversal stays descriptor
/// relative with `O_NOFOLLOW` and pinned identity checks, so a swapped link
/// cannot redirect deletion through its target.
fn delete_in_place(
    root_directory: &OwnedFd,
    copy_directory: &OwnedFd,
    copy_path: &Path,
    copy_name: &str,
) -> HermesResult<()> {
    let version = done_marker_version(copy_path)?;
    PathPolicy::write_atomic_in_dir(copy_directory, SNAPSHOT_PARTIAL_MARKER, version.as_bytes())
        .map_err(HermesError::from)?;
    let mut remaining_entries = MAX_COPY_ENTRIES;
    let cleanup_failure = remove_contents_best_effort(copy_directory, 0, &mut remaining_entries);
    let entries = PathPolicy::read_dir_entries_in_dir(copy_directory).map_err(HermesError::from)?;
    let other_remains = entries
        .iter()
        .any(|entry| entry.name() != OsStr::new(SNAPSHOT_PARTIAL_MARKER));
    if other_remains {
        let detail = cleanup_failure.map_or_else(
            || "an entry still remains".to_owned(),
            |error| error.to_string(),
        );
        return Err(HermesError::Storage(format!(
            "the saved copy still has entries after in-place deletion ({detail}); \
             its partial marker is kept"
        )));
    }
    if let Some(error) = cleanup_failure {
        return Err(error);
    }
    remove_file_entry(copy_directory, OsStr::new(SNAPSHOT_PARTIAL_MARKER))?;
    if let Err(error) = remove_directory_entry(root_directory, OsStr::new(copy_name)) {
        let _unused = PathPolicy::write_atomic_in_dir(
            copy_directory,
            SNAPSHOT_PARTIAL_MARKER,
            version.as_bytes(),
        );
        return Err(error);
    }
    Ok(())
}

/// Remove a linked saved-copy entry: only the link itself goes, never what it
/// points to.
fn delete_link_entry(root_directory: &OwnedFd, copy_name: &str) -> HermesResult<()> {
    let stat = statat(
        root_directory,
        OsStr::new(copy_name),
        AtFlags::SYMLINK_NOFOLLOW,
    )
    .map_err(io::Error::from)?;
    if FileType::from_raw_mode(stat.st_mode) != FileType::Symlink {
        return Err(security_error(
            "saved copy changed from a link before deletion",
        ));
    }
    remove_file_entry(root_directory, OsStr::new(copy_name))
}

/// Remove a plain saved-copy store file.
fn delete_file_entry(root_directory: &OwnedFd, copy_name: &str) -> HermesResult<()> {
    let stat = statat(
        root_directory,
        OsStr::new(copy_name),
        AtFlags::SYMLINK_NOFOLLOW,
    )
    .map_err(io::Error::from)?;
    if FileType::from_raw_mode(stat.st_mode) != FileType::RegularFile {
        return Err(security_error(
            "saved-copy store entry changed before deletion",
        ));
    }
    remove_file_entry(root_directory, OsStr::new(copy_name))
}

/// Delete a plain-directory saved copy: lock it, refuse live-browser
/// singletons, take it whole with one atomic move aside, then erase it.
fn delete_directory_entry(
    root_directory: &OwnedFd,
    copy: &ManagedCopy,
    copy_name: &str,
) -> HermesResult<()> {
    let Some(directory_identity) = copy.directory_identity else {
        return Err(security_error(
            "saved copy lost its pinned directory identity",
        ));
    };
    let (copy_directory, _) = open_verified_directory(
        root_directory,
        OsStr::new(copy_name),
        Some(directory_identity),
    )?;
    let _lock = acquire_copy_lock(root_directory, copy_name)?;
    if entry_identity(root_directory, OsStr::new(copy_name))? != directory_identity {
        return Err(security_error(
            "saved copy changed while its deletion lock was acquired",
        ));
    }
    if live_browser_marker_present(&copy_directory)? {
        return Err(security_error(
            "saved copy contains an active browser singleton marker",
        ));
    }
    match move_aside(root_directory, copy_name) {
        Ok(aside_name) => erase_aside(root_directory, &aside_name).map_err(|error| {
            HermesError::Storage(format!(
                "the saved copy was moved aside but could not be erased ({error}); \
                 it is retried on the next cleanup"
            ))
        }),
        // A file in it may be held open: mark it partial, then erase all that
        // can go, so the next launch rebuilds the copy in full.
        Err(_) => delete_in_place(root_directory, &copy_directory, &copy.path, copy_name),
    }
}

pub(super) fn delete(copy: &ManagedCopy) -> HermesResult<()> {
    let root = copy
        .path
        .parent()
        .ok_or_else(|| security_error("saved copy lost its store parent"))?;
    let copy_name = copy
        .path
        .file_name()
        .and_then(OsStr::to_str)
        .ok_or_else(|| security_error("saved copy name must be valid UTF-8"))?;
    let root_directory = open_root(root)?;
    if DirectoryIdentity::from_fd(&root_directory)? != copy.store_identity {
        return Err(security_error("saved-copy store changed before deletion"));
    }
    match copy.kind {
        ManagedCopyKind::Link => delete_link_entry(&root_directory, copy_name),
        ManagedCopyKind::File => delete_file_entry(&root_directory, copy_name),
        ManagedCopyKind::Directory => delete_directory_entry(&root_directory, copy, copy_name),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use std::os::unix::fs::PermissionsExt as _;

    use super::super::SNAPSHOT_COMPLETE_MARKER;
    use super::*;

    fn store_copy(root: &Path, name: &str) -> PathBuf {
        let copy = root.join(name);
        fs::create_dir_all(copy.join("Default")).expect("copy Default directory");
        fs::write(copy.join("Default/payload"), b"site-data").expect("site data");
        fs::write(copy.join("login-data"), b"logins").expect("logins");
        fs::write(copy.join(SNAPSHOT_COMPLETE_MARKER), "Default").expect("done marker");
        copy
    }

    fn set_mode(path: &Path, mode: u32) {
        fs::set_permissions(path, fs::Permissions::from_mode(mode)).expect("set mode");
    }

    fn running_as_root() -> bool {
        rustix::process::geteuid().as_raw() == 0
    }

    #[test]
    fn identity_rejects_non_directory_paths() {
        let tempdir = tempfile::tempdir().expect("temporary directory");
        let file = tempdir.path().join("file");
        fs::write(&file, b"not a directory").expect("file");
        assert!(DirectoryIdentity::from_path(&file).is_err());
    }

    #[test]
    fn lock_names_cover_only_managed_copies() {
        assert!(is_copy_lock_name(&copy_lock_name("chrome@Default")));
        assert!(!is_copy_lock_name(".unrelated.hermes-copy.lock"));
    }

    #[test]
    fn delete_in_place_removes_the_partial_marker_last_and_the_copy_directory() {
        use std::os::unix::fs::symlink;

        let tempdir = tempfile::tempdir().expect("temporary directory");
        let root = tempdir.path().join("browser-profile");
        let copy = store_copy(&root, "chrome@Default");
        // A linked entry inside the copy loses its link, never its target.
        let outside = tempdir.path().join("outside-tree");
        fs::create_dir(&outside).expect("outside directory");
        fs::write(outside.join("payload"), b"outside").expect("outside data");
        symlink(&outside, copy.join("linked-tree")).expect("linked copy entry");

        let root_directory = open_root(&root).expect("store root");
        let (copy_directory, _) =
            open_verified_directory(&root_directory, OsStr::new("chrome@Default"), None)
                .expect("copy directory");
        delete_in_place(&root_directory, &copy_directory, &copy, "chrome@Default")
            .expect("in-place deletion");

        assert!(
            !copy.exists(),
            "successful in-place deletion must remove the whole copy directory"
        );
        assert!(!copy.join(SNAPSHOT_PARTIAL_MARKER).exists());
        assert!(outside.join("payload").exists());
    }

    #[test]
    fn delete_in_place_keeps_the_partial_marker_when_an_entry_is_held() {
        use std::os::unix::fs::symlink;

        if running_as_root() {
            // Root ignores file modes, so a held directory cannot be simulated.
            return;
        }
        let tempdir = tempfile::tempdir().expect("temporary directory");
        let root = tempdir.path().join("browser-profile");
        let copy = store_copy(&root, "chrome@Default");
        // A linked entry inside the copy loses its link, never its target.
        let outside = tempdir.path().join("outside-tree");
        fs::create_dir(&outside).expect("outside directory");
        fs::write(outside.join("payload"), b"outside").expect("outside data");
        symlink(&outside, copy.join("linked-tree")).expect("linked copy entry");
        // A held directory keeps its files; the logins beside it still go.
        set_mode(&copy.join("Default"), 0o500);
        let version = done_marker_version(&copy).expect("done marker version");

        let root_directory = open_root(&root).expect("store root");
        let (copy_directory, _) =
            open_verified_directory(&root_directory, OsStr::new("chrome@Default"), None)
                .expect("copy directory");
        assert!(
            delete_in_place(&root_directory, &copy_directory, &copy, "chrome@Default").is_err(),
            "a held entry must fail in-place deletion, not report success"
        );

        assert!(!copy.join("login-data").exists());
        assert!(copy.join("Default/payload").exists());
        assert!(fs::symlink_metadata(copy.join("linked-tree")).is_err());
        assert!(outside.join("payload").exists());
        let partial = copy.join(SNAPSHOT_PARTIAL_MARKER);
        let content = fs::read_to_string(&partial).expect("partial marker");
        assert_eq!(content, version);
        // Cut short under the marker it names: the next launch rebuilds the
        // copy in full instead of refreshing a half-deleted one.
        assert!(
            super::super::ProfileCopyStore::new(&root)
                .snapshot_source(&copy)
                .expect("snapshot source")
                .is_none()
        );
        set_mode(&copy.join("Default"), 0o700);
    }

    #[test]
    fn sweep_does_not_report_a_copy_whose_in_place_delete_failed() {
        use super::super::{
            CleanupPolicy, ConsentReading, ManagedCopy, ManagedCopyKind, sweep_saved_copies,
        };

        if running_as_root() {
            // Root ignores file modes, so a held directory cannot be simulated.
            return;
        }
        let tempdir = tempfile::tempdir().expect("temporary directory");
        let root = tempdir.path().join("browser-profile");
        let copy_path = store_copy(&root, "chrome@Default");
        set_mode(&copy_path.join("Default"), 0o500);

        let root_directory = open_root(&root).expect("store root");
        let store_identity = DirectoryIdentity::from_fd(&root_directory).expect("store identity");
        let (copy_directory, directory_identity) =
            open_verified_directory(&root_directory, OsStr::new("chrome@Default"), None)
                .expect("copy directory");
        let copy = ManagedCopy {
            path: copy_path.clone(),
            kind: ManagedCopyKind::Directory,
            selection: None,
            store_identity,
            directory_identity: Some(directory_identity),
        };
        let policy = CleanupPolicy::Disabled;
        let confirm = || ConsentReading::Confirmed;
        let delete = |managed: &ManagedCopy| {
            delete_in_place(
                &root_directory,
                &copy_directory,
                &managed.path,
                "chrome@Default",
            )
        };
        let mut preserved = Vec::new();
        let mut settings_changed = false;

        let deleted = sweep_saved_copies(
            &policy,
            &confirm,
            &[copy],
            None,
            &mut preserved,
            &mut settings_changed,
            &delete,
        );

        assert!(
            deleted.is_empty(),
            "a failed in-place delete is not deleted"
        );
        assert!(!settings_changed);
        assert!(copy_path.join(SNAPSHOT_PARTIAL_MARKER).exists());
        assert!(
            preserved
                .iter()
                .any(|entry| entry.path == copy_path && !entry.reason.is_empty())
        );
        set_mode(&copy_path.join("Default"), 0o700);
    }

    #[test]
    fn sweep_reports_a_copy_whose_in_place_delete_succeeded() {
        use super::super::{
            CleanupPolicy, ConsentReading, ManagedCopy, ManagedCopyKind, sweep_saved_copies,
        };

        let tempdir = tempfile::tempdir().expect("temporary directory");
        let root = tempdir.path().join("browser-profile");
        let copy_path = store_copy(&root, "chrome@Default");

        let root_directory = open_root(&root).expect("store root");
        let store_identity = DirectoryIdentity::from_fd(&root_directory).expect("store identity");
        let (copy_directory, directory_identity) =
            open_verified_directory(&root_directory, OsStr::new("chrome@Default"), None)
                .expect("copy directory");
        let copy = ManagedCopy {
            path: copy_path.clone(),
            kind: ManagedCopyKind::Directory,
            selection: None,
            store_identity,
            directory_identity: Some(directory_identity),
        };
        let policy = CleanupPolicy::Disabled;
        let confirm = || ConsentReading::Confirmed;
        let delete = |managed: &ManagedCopy| {
            delete_in_place(
                &root_directory,
                &copy_directory,
                &managed.path,
                "chrome@Default",
            )
        };
        let mut preserved = Vec::new();
        let mut settings_changed = false;

        let deleted = sweep_saved_copies(
            &policy,
            &confirm,
            &[copy],
            None,
            &mut preserved,
            &mut settings_changed,
            &delete,
        );

        assert_eq!(deleted, vec![copy_path.clone()]);
        assert_eq!(preserved, Vec::<PreservedProfileCopy>::new());
        assert!(!settings_changed);
        assert!(!copy_path.exists());
        assert!(!copy_path.join(SNAPSHOT_PARTIAL_MARKER).exists());
    }

    #[test]
    fn a_copy_that_cannot_be_marked_partial_is_left_whole_and_the_others_go() {
        if running_as_root() {
            // Root ignores file modes, so an unwritable marker cannot be simulated.
            return;
        }
        let tempdir = tempfile::tempdir().expect("temporary directory");
        let root = tempdir.path().join("browser-profile");
        let copy = store_copy(&root, "chrome@Default");
        let other = store_copy(&root, "chrome@Profile 2");
        // The partial marker cannot be written: nothing may be deleted.
        set_mode(&copy, 0o500);

        let root_directory = open_root(&root).expect("store root");
        let (copy_directory, _) =
            open_verified_directory(&root_directory, OsStr::new("chrome@Default"), None)
                .expect("copy directory");
        assert!(
            delete_in_place(&root_directory, &copy_directory, &copy, "chrome@Default").is_err()
        );
        assert!(copy.join("login-data").exists());
        assert!(copy.join("Default/payload").exists());
        assert!(!copy.join(SNAPSHOT_PARTIAL_MARKER).exists());

        // The others still go: only the partial marker remained, so the whole
        // copy directory is removed.
        let (other_directory, _) =
            open_verified_directory(&root_directory, OsStr::new("chrome@Profile 2"), None)
                .expect("other copy directory");
        delete_in_place(
            &root_directory,
            &other_directory,
            &other,
            "chrome@Profile 2",
        )
        .expect("in-place deletion of the other copy");
        assert!(!other.exists());
        set_mode(&copy, 0o700);
    }
}
