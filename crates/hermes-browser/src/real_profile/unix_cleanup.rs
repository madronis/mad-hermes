//! Descriptor-pinned saved-copy discovery and deletion for Unix hosts.

use std::ffi::OsStr;
use std::fs::{self, File};
use std::io;
use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};

use hermes_core::{HermesError, HermesResult};
use hermes_security::PathPolicy;
use rustix::fs::{AtFlags, FileType, Mode, OFlags, fstat, openat, statat, unlinkat};

use super::{
    ManagedCopy, PreservedProfileCopy, SNAPSHOT_COMPLETE_MARKER, copy_lock_name, is_copy_lock_name,
    managed_copy_name,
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
        let name = entry.name();
        let path = root.join(name);
        let Some(name) = name.to_str() else {
            preserved.push(preserved_entry(path, "non-UTF-8 saved-copy name"));
            continue;
        };
        if is_copy_lock_name(name) {
            continue;
        }
        let Some((browser, identity)) = managed_copy_name(name) else {
            preserved.push(preserved_entry(
                path,
                "not a recognized Hermes real-profile copy",
            ));
            continue;
        };
        if !entry.is_dir() {
            preserved.push(preserved_entry(path, "saved copy is not a plain directory"));
            continue;
        }
        match open_verified_directory(&root_directory, OsStr::new(name), None) {
            Ok((_directory, directory_identity)) => managed.push(ManagedCopy {
                path,
                browser,
                identity,
                store_identity,
                directory_identity,
            }),
            Err(error) => preserved.push(preserved_entry(path, error)),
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
    let (copy_directory, _) = open_verified_directory(
        &root_directory,
        OsStr::new(copy_name),
        Some(copy.directory_identity),
    )?;
    let _lock = acquire_copy_lock(&root_directory, copy_name)?;
    if entry_identity(&root_directory, OsStr::new(copy_name))? != copy.directory_identity {
        return Err(security_error(
            "saved copy changed while its deletion lock was acquired",
        ));
    }
    if live_browser_marker_present(&copy_directory)? {
        return Err(security_error(
            "saved copy contains an active browser singleton marker",
        ));
    }
    PathPolicy::unlink_regular_in_dir(&copy_directory, SNAPSHOT_COMPLETE_MARKER)?;
    let mut remaining_entries = MAX_COPY_ENTRIES;
    remove_contents(&copy_directory, 0, &mut remaining_entries)?;
    if entry_identity(&root_directory, OsStr::new(copy_name))? != copy.directory_identity {
        return Err(security_error(
            "saved copy changed before its directory was removed",
        ));
    }
    remove_directory_entry(&root_directory, OsStr::new(copy_name))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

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
}
