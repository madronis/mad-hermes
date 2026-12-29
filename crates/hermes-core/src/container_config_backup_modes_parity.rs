//! Container-safe config backup and `.env` permission parity.
//!
//! Live configuration files may be shared with another service user in a
//! container. A backup is a new private copy, so it loses world access without
//! changing the live file or taking group access away from a shared home. Host
//! installs keep the owner-only policy, managed installs keep their deliberate
//! modes, and explicit chmod skips remain untouched. Windows compiles the same
//! API while mode changes are no-ops.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs::{self, File, Metadata, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::paths::open_regular_nofollow;
use crate::{HermesError, HermesResult};

/// Default number of backups retained per config file and reason.
pub const DEFAULT_BACKUP_KEEP: usize = 5;

/// World-access bits removed from backups and live config writes.
pub const WORLD_ACCESS_MASK: u32 = 0o007;

/// Owner-only mode for host backups and newly written `.env` files.
pub const OWNER_ONLY_MODE: u32 = 0o600;

const CONTAINER_ENV: &str = "HERMES_CONTAINER";
const SKIP_CHMOD_ENV: &str = "HERMES_SKIP_CHMOD";
const BACKUPS_DIR: &str = "backups";
const CONFIG_BACKUPS_DIR: &str = "config";
const LEGACY_BAK_PREFIX: &str = "config.yaml.bak.";
const LEGACY_CORRUPT_PREFIX: &str = "config.yaml.corrupt.";
const LEGACY_PRE_MIGRATE_PREFIX: &str = "config.yaml.bak-pre-migrate-";
const DOCKER_MIGRATE_REASON: &str = "pre-docker-migrate";

/// Markers that name an install where a package manager owns the config files.
///
/// The list is a whitelist. Homebrew keeps its deliberate modes but is not a
/// managed install, and an empty, whitespace-only, false-shaped, or unknown
/// marker is not one either, so host hardening stays on.
const MANAGED_MARKERS: &[&str] = &[
    "1", "apk", "apt", "apt-get", "deb", "dnf", "dpkg", "flatpak", "gentoo", "nix", "nixos", "on",
    "pacman", "portage", "rpm", "snap", "true", "yum", "yes", "zypper",
];

static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Filesystem policy for config writes and backups.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ConfigFileModePolicy {
    container: bool,
    managed: bool,
    skip_chmod: bool,
}

impl ConfigFileModePolicy {
    /// Policy for an unmanaged host installation.
    #[must_use]
    pub const fn host() -> Self {
        Self {
            container: false,
            managed: false,
            skip_chmod: false,
        }
    }

    /// Policy for an unmanaged container installation.
    #[must_use]
    pub const fn container() -> Self {
        Self {
            container: true,
            managed: false,
            skip_chmod: false,
        }
    }

    /// Policy for a package-manager managed installation.
    #[must_use]
    pub const fn managed() -> Self {
        Self {
            container: false,
            managed: true,
            skip_chmod: false,
        }
    }

    /// Policy with explicit chmod skipping.
    #[must_use]
    pub const fn chmod_skipped() -> Self {
        Self {
            container: false,
            managed: false,
            skip_chmod: true,
        }
    }

    /// Mark this policy as a managed installation.
    #[must_use]
    pub const fn with_managed(mut self) -> Self {
        self.managed = true;
        self
    }

    /// Mark this policy as running in a container.
    #[must_use]
    pub const fn with_container(mut self) -> Self {
        self.container = true;
        self
    }

    /// Mark this policy as skipping chmod.
    #[must_use]
    pub const fn with_chmod_skipped(mut self) -> Self {
        self.skip_chmod = true;
        self
    }

    /// Whether live files must keep their mode because of a container or skip.
    #[must_use]
    pub const fn is_container_or_chmod_skipped(self) -> bool {
        self.container || self.skip_chmod
    }

    /// Whether a package manager owns this installation's config files.
    #[must_use]
    pub const fn is_managed(self) -> bool {
        self.managed
    }

    const fn secure_file_may_chmod(self) -> bool {
        !self.managed && !self.is_container_or_chmod_skipped()
    }

    const fn write_may_narrow(self) -> bool {
        !self.managed && !self.is_container_or_chmod_skipped()
    }

    const fn backup_copy_may_narrow(self) -> bool {
        !self.managed && !self.skip_chmod
    }
}

/// Resolve a policy from container detection and a managed-install marker.
///
/// `HERMES_CONTAINER` and `HERMES_SKIP_CHMOD` are operator overrides with the
/// same non-empty semantics as the container detector. `managed_system` is the
/// `HERMES_MANAGED` marker (or a detected package manager), and only a known
/// manager or a true-shaped value selects the managed policy. Empty,
/// whitespace-only, false-shaped, Homebrew, and unknown markers are ignored, so
/// the host hardening they would otherwise disable stays on.
#[must_use]
pub fn mode_policy_from_process(
    container_detected: bool,
    managed_system: Option<&str>,
) -> ConfigFileModePolicy {
    let mut policy = if container_detected || environment_flag(CONTAINER_ENV) {
        ConfigFileModePolicy::container()
    } else {
        ConfigFileModePolicy::host()
    };
    if managed_system.is_some_and(managed_install) {
        policy = policy.with_managed();
    }
    if environment_flag(SKIP_CHMOD_ENV) {
        policy = policy.with_chmod_skipped();
    }
    policy
}

fn environment_flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|value| !value.is_empty())
}

fn managed_install(marker: &str) -> bool {
    let marker = marker.trim().to_ascii_lowercase();
    MANAGED_MARKERS.contains(&marker.as_str())
}

/// Return the bounded backup directory for a config file.
#[must_use]
pub fn backups_dir(config_path: &Path) -> PathBuf {
    config_path
        .parent()
        .unwrap_or(Path::new("."))
        .join(BACKUPS_DIR)
        .join(CONFIG_BACKUPS_DIR)
}

fn ensure_backup_root(root: &Path) -> HermesResult<()> {
    fs::create_dir_all(root)?;
    let metadata = fs::symlink_metadata(root)?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        let root_path = root.display();
        return Err(HermesError::Security(format!(
            "refusing unsafe backup directory: {root_path}"
        )));
    }
    Ok(())
}

/// List regular backups for a config file, newest first.
///
/// A reason filters names to `<config>.<reason>.*`. Symlinks and non-regular
/// entries are ignored.
///
/// # Errors
///
/// Returns an error when the backup directory cannot be read.
pub fn list_config_backups(config_path: &Path, reason: Option<&str>) -> HermesResult<Vec<PathBuf>> {
    let root = backups_dir(config_path);
    let Ok(root_metadata) = fs::symlink_metadata(&root) else {
        return Ok(Vec::new());
    };
    if root_metadata.file_type().is_symlink() || !root_metadata.is_dir() {
        return Ok(Vec::new());
    }
    let config_name = config_path
        .file_name()
        .unwrap_or(OsStr::new("config.yaml"))
        .to_string_lossy();
    let prefix = match reason {
        Some(reason) => format!("{config_name}.{reason}."),
        None => format!("{config_name}."),
    };
    let mut backups = Vec::new();
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        if entry.file_name().to_string_lossy().starts_with(&prefix) {
            backups.push(entry.path());
        }
    }
    backups.sort_by_key(|path| std::cmp::Reverse(path.file_name().map(OsStr::to_owned)));
    Ok(backups)
}

/// Strip world bits from an existing live config file.
///
/// Only the world bits are removed, so group access and setgid survive for
/// shared-group homes. Managed installs, containers, and explicit chmod skips
/// keep their mode. A symlink or non-regular file is refused.
///
/// # Errors
///
/// Returns an error when a path that must be narrowed cannot be opened safely
/// or its mode cannot be changed.
pub fn drop_other_access(path: &Path, policy: ConfigFileModePolicy) -> HermesResult<bool> {
    narrow_other_access(path, policy, false)
}

/// Strip world bits from a copy made by Hermes itself.
///
/// Unlike a live-file write, this narrows inside a container: a private copy
/// has no mount or second service user that needs world access. Managed
/// installs and explicit chmod skips still keep their mode. A symlink or
/// non-regular file is refused.
///
/// # Errors
///
/// Returns an error when a path that must be narrowed cannot be opened safely
/// or its mode cannot be changed.
pub fn narrow_backup_copy(path: &Path, policy: ConfigFileModePolicy) -> HermesResult<bool> {
    narrow_other_access(path, policy, true)
}

/// Apply the backup policy to one just-written copy.
///
/// Host installs become owner-only. Container copies lose only world access,
/// preserving group and special bits. Managed installs and explicit chmod
/// skips remain unchanged.
///
/// # Errors
///
/// Returns an error when the copy cannot be opened safely or its mode cannot
/// be changed.
pub fn secure_backup_file(path: &Path, policy: ConfigFileModePolicy) -> HermesResult<bool> {
    let mut changed = secure_file_owner_only(path, policy)?;
    changed |= narrow_backup_copy(path, policy)?;
    Ok(changed)
}

/// Normalize `.env` text without changing assignment semantics.
///
/// Blank lines and comments keep their original spacing. Every other line is
/// trimmed and terminated by one newline. `\r\n`, `\r`, and `\n` all end a line,
/// and a leading UTF-8 BOM is not part of the result.
#[must_use]
pub fn sanitize_env_text(text: &str) -> String {
    sanitize_env_text_and_count(text).0
}

/// Normalize `.env` while preserving the live mode where it must be kept.
///
/// In a container or with chmod skipped, an existing file is rewritten through
/// its own descriptor, so its mode and the metadata that goes with it (group,
/// ACLs, extended attributes, labels) survive for a second service user. An
/// unmanaged host rewrite becomes owner-only and replaces the inode atomically.
/// A symlink or non-regular file is refused. The return value is the number of
/// changed lines, counting a dropped BOM as one change.
///
/// # Errors
///
/// Returns an error when the file cannot be opened safely, is not valid UTF-8,
/// cannot be written, or cannot have its mode applied.
pub fn normalize_env_file(path: &Path, policy: ConfigFileModePolicy) -> HermesResult<usize> {
    let Some((bytes, _metadata)) = read_regular_file(path, "environment file")? else {
        return Ok(0);
    };
    let text = std::str::from_utf8(&bytes).map_err(|error| {
        HermesError::Validation(format!(
            "environment file is not valid UTF-8: {}: {error}",
            path.display()
        ))
    })?;
    let (sanitized, fixes) = sanitize_env_text_and_count(text);
    if sanitized == text {
        return Ok(0);
    }

    if policy.is_container_or_chmod_skipped() {
        // Writing through the live descriptor keeps the inode and never chmods
        // it, so a shared group keeps reading the file it already had access
        // to and an owner of another user is not replaced.
        overwrite_regular_file(path, sanitized.as_bytes(), None)?;
    } else {
        // Owner-only leaves nothing to preserve, so replace the inode
        // atomically and never leave a half-written live file.
        rewrite_regular_file(path, sanitized.as_bytes(), Some(OWNER_ONLY_MODE))?;
    }
    Ok(fixes)
}

/// Copy a non-empty config file into bounded backup storage.
///
/// The destination and every older regular backup in the same directory lose
/// world access. Identical newest content for `reason` is not copied again.
/// A missing or empty source returns `Ok(None)`. The copy starts at the mode
/// the policy will keep, so a source's world bits are never briefly readable on
/// the backup. Only the bytes and the mode are carried over: a backup keeps
/// fresh ownership, ACLs, extended attributes, and timestamps instead of
/// inheriting the source's, which also keeps an inherited ACL from widening it.
///
/// # Errors
///
/// Returns an error when the source is a symlink or non-regular file, a regular
/// source cannot be read, an older copy cannot be narrowed, or a new backup
/// cannot be written securely.
pub fn try_backup_config(
    config_path: &Path,
    reason: &str,
    stamp: &str,
    keep: usize,
    policy: ConfigFileModePolicy,
) -> HermesResult<Option<PathBuf>> {
    let Some((source_bytes, source_metadata)) = read_regular_file(config_path, "config file")?
    else {
        return Ok(None);
    };
    if source_bytes.is_empty() {
        return Ok(None);
    }

    let root = backups_dir(config_path);
    ensure_backup_root(&root)?;
    sweep_legacy_siblings(config_path, &root, policy)?;
    narrow_backup_copies(&root, policy)?;

    let existing = list_config_backups(config_path, Some(reason))?;
    if let Some(newest) = existing.first()
        && let Some((newest_bytes, _)) = read_regular_file(newest, "config backup")?
        && newest_bytes == source_bytes
    {
        return Ok(None);
    }

    let Some(config_name) = config_path.file_name() else {
        return Ok(None);
    };
    let config_name = config_name.to_string_lossy();
    let destination = root.join(format!("{config_name}.{reason}.{stamp}"));
    if fs::symlink_metadata(&destination).is_ok() {
        return Ok(None);
    }

    let creation_mode = backup_creation_mode(policy, metadata_mode_opt(&source_metadata));
    write_new_regular_file(&destination, &source_bytes, creation_mode)?;
    if let Err(error) = secure_backup_file(&destination, policy) {
        let _ = fs::remove_file(&destination);
        return Err(error);
    }

    let mut ordered = Vec::with_capacity(existing.len() + 1);
    ordered.push(destination.clone());
    ordered.extend(existing);
    prune_backups(&ordered, keep);
    Ok(Some(destination))
}

/// Best-effort wrapper around `try_backup_config`.
///
/// A failed backup never blocks the write it precedes.
#[must_use]
pub fn backup_config(
    config_path: &Path,
    reason: &str,
    stamp: &str,
    keep: usize,
    policy: ConfigFileModePolicy,
) -> Option<PathBuf> {
    try_backup_config(config_path, reason, stamp, keep, policy)
        .ok()
        .flatten()
}

/// Create sibling `*.bak-<stamp>` copies for post-update rollback.
///
/// Existing names are disambiguated with a numeric suffix. Each copy is
/// secured with the same policy as a config backup.
///
/// # Errors
///
/// Returns an error when a regular source cannot be read or a copy cannot be
/// written securely.
pub fn backup_existing_for_update(
    paths: &[PathBuf],
    stamp: &str,
    policy: ConfigFileModePolicy,
) -> HermesResult<BTreeMap<PathBuf, PathBuf>> {
    let mut backups = BTreeMap::new();
    for path in paths {
        let Some((bytes, metadata)) = read_regular_file(path, "post-update backup source")? else {
            continue;
        };
        let destination = post_update_backup_path(path, stamp)?;

        let creation_mode = backup_creation_mode(policy, metadata_mode_opt(&metadata));
        // Nothing is removed when the exclusive create fails: that path may
        // belong to another process, and only a file this call created is
        // cleaned up again.
        write_new_regular_file(&destination, &bytes, creation_mode)?;
        if let Err(error) = secure_backup_file(&destination, policy) {
            let _ = fs::remove_file(&destination);
            return Err(error);
        }
        backups.insert(path.clone(), destination);
    }
    Ok(backups)
}

/// Restore a backup's bytes into its original file.
///
/// When the original exists and the policy is container or chmod-skipped, its
/// current mode is retained. Otherwise the backup's mode is applied. A
/// symlink or non-regular file is refused.
///
/// An existing original is truncated and rewritten through the single
/// descriptor that was opened without following a link and then checked against
/// the path it was looked up as. The mode is read from that descriptor and
/// applied to it, so no later lookup can redirect the truncate, the write, or
/// the chmod at a swapped symlink or hardlink.
///
/// # Errors
///
/// Returns an error when the backup is missing or unsafe, or the original
/// cannot be opened or written.
pub fn restore_backup_file(
    backup: &Path,
    original: &Path,
    policy: ConfigFileModePolicy,
) -> HermesResult<()> {
    let Some((bytes, backup_metadata)) = read_regular_file(backup, "config backup")? else {
        let backup_path = backup.display();
        return Err(HermesError::NotFound(format!(
            "config backup is not a regular file: {backup_path}"
        )));
    };

    let backup_mode = metadata_mode_opt(&backup_metadata);
    match open_read_write_nofollow(original, "live config file")? {
        Some((mut live, live_metadata)) => {
            let mode = if policy.is_container_or_chmod_skipped() {
                metadata_mode_opt(&live_metadata)
            } else {
                backup_mode
            };
            write_through_open_file(&mut live, &bytes, mode)?;
            Ok(())
        }
        None => write_new_regular_file(original, &bytes, backup_mode),
    }
}

/// Restore every regular backup in the map.
///
/// Missing backups are skipped. The returned order follows the map.
///
/// # Errors
///
/// Returns an error when a backup or live file is unsafe or cannot be written.
pub fn restore_backups(
    backups: &BTreeMap<PathBuf, PathBuf>,
    policy: ConfigFileModePolicy,
) -> HermesResult<Vec<PathBuf>> {
    let mut restored = Vec::new();
    for (original, backup) in backups {
        if !regular_file_exists(backup)? {
            continue;
        }
        restore_backup_file(backup, original, policy)?;
        restored.push(original.clone());
    }
    Ok(restored)
}

/// Snapshot files for Docker boot migration.
///
/// A new `pre-docker-migrate` backup is created when the bytes changed;
/// otherwise the newest existing backup is reused. Backups are secured with
/// the same policy as routine config copies. A path that cannot be copied is
/// skipped: boot-time migration is best effort, and one unreadable or unsafe
/// path must not abort the snapshot of the others.
///
/// # Errors
///
/// Returns an error when the existing backups of a source cannot be listed.
pub fn backup_existing_for_docker_migrate(
    paths: &[PathBuf],
    stamp: &str,
    keep: usize,
    policy: ConfigFileModePolicy,
) -> HermesResult<BTreeMap<PathBuf, PathBuf>> {
    let mut backups = BTreeMap::new();
    for path in paths {
        if let Some(destination) = backup_config(path, DOCKER_MIGRATE_REASON, stamp, keep, policy) {
            backups.insert(path.clone(), destination);
            continue;
        }
        let Some(destination) = list_config_backups(path, Some(DOCKER_MIGRATE_REASON))?
            .into_iter()
            .next()
        else {
            continue;
        };
        backups.insert(path.clone(), destination);
    }
    Ok(backups)
}

fn read_regular_file(path: &Path, label: &str) -> HermesResult<Option<(Vec<u8>, Metadata)>> {
    let Some((mut file, metadata)) = open_regular_nofollow(path, label, false)? else {
        return Ok(None);
    };
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    Ok(Some((bytes, metadata)))
}

fn regular_file_exists(path: &Path) -> HermesResult<bool> {
    open_regular_nofollow(path, "config backup", false).map(|opened| opened.is_some())
}

fn set_exact_mode(path: &Path, mode: u32) -> HermesResult<bool> {
    let Some((file, metadata)) = open_regular_nofollow(path, "config file", false)? else {
        return Ok(false);
    };
    #[cfg(unix)]
    {
        if metadata_mode(&metadata) == mode {
            return Ok(false);
        }
        apply_file_mode(&file, mode)?;
        Ok(true)
    }
    #[cfg(not(unix))]
    {
        let _ = (&file, &metadata, mode);
        Ok(false)
    }
}

/// The mode a new backup copy is created with, before it is secured.
///
/// The copy starts at the mode the policy will leave in place, so a source's
/// world bits are never briefly visible on the backup while it is narrowed.
fn backup_creation_mode(policy: ConfigFileModePolicy, source_mode: Option<u32>) -> Option<u32> {
    #[cfg(unix)]
    {
        let mode = source_mode?;
        if policy.secure_file_may_chmod() {
            Some(OWNER_ONLY_MODE)
        } else if policy.backup_copy_may_narrow() {
            Some(mode & !WORLD_ACCESS_MASK)
        } else {
            Some(mode)
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (policy, source_mode);
        None
    }
}

fn secure_file_owner_only(path: &Path, policy: ConfigFileModePolicy) -> HermesResult<bool> {
    if !policy.secure_file_may_chmod() {
        return Ok(false);
    }
    set_exact_mode(path, OWNER_ONLY_MODE)
}

fn narrow_other_access(
    path: &Path,
    policy: ConfigFileModePolicy,
    backup_copy: bool,
) -> HermesResult<bool> {
    let allowed = if backup_copy {
        policy.backup_copy_may_narrow()
    } else {
        policy.write_may_narrow()
    };
    if !allowed {
        return Ok(false);
    }
    let Some((file, metadata)) = open_regular_nofollow(path, "config file", false)? else {
        return Ok(false);
    };
    Ok(narrow_open_file(&file, &metadata)?)
}

#[cfg(unix)]
fn metadata_mode(metadata: &Metadata) -> u32 {
    use std::os::unix::fs::PermissionsExt;

    metadata.permissions().mode() & 0o7777
}

#[cfg(unix)]
#[allow(clippy::unnecessary_wraps)]
fn metadata_mode_opt(metadata: &Metadata) -> Option<u32> {
    Some(metadata_mode(metadata))
}

#[cfg(not(unix))]
fn metadata_mode_opt(metadata: &Metadata) -> Option<u32> {
    let _ = metadata;
    None
}

#[cfg(unix)]
fn apply_file_mode(file: &File, mode: u32) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;

    file.set_permissions(fs::Permissions::from_mode(mode))
}

#[cfg(unix)]
fn narrow_open_file(file: &File, metadata: &Metadata) -> io::Result<bool> {
    let mode = metadata_mode(metadata);
    if mode & WORLD_ACCESS_MASK == 0 {
        return Ok(false);
    }
    apply_file_mode(file, mode & !WORLD_ACCESS_MASK)?;
    Ok(true)
}

#[cfg(not(unix))]
fn narrow_open_file(file: &File, metadata: &Metadata) -> io::Result<bool> {
    let _ = (file, metadata);
    Ok(false)
}

/// Refuse a final symlink, reparse point, or non-regular file at `path`.
///
/// Returns the looked-up metadata so a caller can compare it with the handle it
/// opens, and `Ok(None)` when `path` does not exist.
fn lookup_open_target(path: &Path, label: &str) -> HermesResult<Option<Metadata>> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    if metadata.file_type().is_symlink() || is_reparse_point(&metadata) {
        return Err(HermesError::Security(format!(
            "refusing symlink {label}: {}",
            path.display()
        )));
    }
    if !metadata.is_file() {
        return Err(HermesError::Security(format!(
            "refusing non-regular {label}: {}",
            path.display()
        )));
    }
    Ok(Some(metadata))
}

#[cfg(windows)]
fn is_reparse_point(metadata: &Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;

    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

    metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
        || metadata.file_type().is_symlink()
}

#[cfg(not(windows))]
const fn is_reparse_point(_metadata: &Metadata) -> bool {
    false
}

/// Open `path` for reading and writing without following a final symlink.
///
/// Returns `Ok(None)` when `path` does not exist, and refuses a link, a
/// non-regular file, or a path that changes between the lookup and the open.
/// The returned descriptor is the one the caller must write through, so a later
/// swap of the path name cannot redirect the write.
#[cfg(unix)]
fn open_read_write_nofollow(path: &Path, label: &str) -> HermesResult<Option<(File, Metadata)>> {
    use std::os::unix::fs::MetadataExt;

    use rustix::fs::{Mode, OFlags, open};

    let Some(looked_up) = lookup_open_target(path, label)? else {
        return Ok(None);
    };
    let file = match open(
        path,
        OFlags::RDWR | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    ) {
        Ok(descriptor) => File::from(descriptor),
        Err(error) => {
            let error = io::Error::from(error);
            if error.kind() == io::ErrorKind::NotFound {
                return Ok(None);
            }
            return Err(error.into());
        }
    };
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(HermesError::Security(format!(
            "refusing non-regular {label}: {}",
            path.display()
        )));
    }
    if (metadata.dev(), metadata.ino()) != (looked_up.dev(), looked_up.ino()) {
        return Err(HermesError::Security(format!(
            "{label} changed while opening: {}",
            path.display()
        )));
    }
    Ok(Some((file, metadata)))
}

#[cfg(not(unix))]
fn open_read_write_nofollow(path: &Path, label: &str) -> HermesResult<Option<(File, Metadata)>> {
    if lookup_open_target(path, label)?.is_none() {
        return Ok(None);
    }
    let mut options = OpenOptions::new();
    options.read(true).write(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;

        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

        options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    let file = match options.open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let metadata = file.metadata()?;
    if !metadata.is_file() || is_reparse_point(&metadata) {
        return Err(HermesError::Security(format!(
            "refusing non-regular {label}: {}",
            path.display()
        )));
    }
    Ok(Some((file, metadata)))
}

/// Truncate, rewrite, and re-mode an already-open file through its descriptor.
fn write_through_open_file(file: &mut File, bytes: &[u8], mode: Option<u32>) -> io::Result<()> {
    file.set_len(0)?;
    file.seek(SeekFrom::Start(0))?;
    file.write_all(bytes)?;
    file.sync_all()?;
    #[cfg(unix)]
    if let Some(mode) = mode {
        apply_file_mode(file, mode)?;
    }
    #[cfg(not(unix))]
    let _ = mode;
    Ok(())
}

fn write_file_bytes(mut file: File, bytes: &[u8], mode: Option<u32>) -> io::Result<()> {
    file.write_all(bytes)?;
    file.sync_all()?;
    #[cfg(unix)]
    if let Some(mode) = mode {
        apply_file_mode(&file, mode)?;
    }
    #[cfg(not(unix))]
    let _ = mode;
    drop(file);
    Ok(())
}

/// Create `path` exclusively and write `bytes` through the new handle.
///
/// An existing `path` is an error and is left untouched, so a caller can never
/// delete a file this call did not create. A file the call did create is
/// removed again when the write fails.
fn write_new_regular_file(path: &Path, bytes: &[u8], mode: Option<u32>) -> HermesResult<()> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;

        options.mode(OWNER_ONLY_MODE);
    }
    let file = options.open(path)?;
    let mut guard = RemoveOnDrop::new(path);

    write_file_bytes(file, bytes, mode)?;
    guard.disarm();
    Ok(())
}

/// Rewrite an existing `.env` through its own descriptor.
///
/// The inode is kept, so the group, ACLs, extended attributes, and labels that
/// decide whether a second service user can read the file survive the rewrite.
fn overwrite_regular_file(path: &Path, bytes: &[u8], mode: Option<u32>) -> HermesResult<()> {
    let Some((mut file, _)) = open_read_write_nofollow(path, "environment file")? else {
        return Err(HermesError::NotFound(format!(
            "environment file disappeared: {}",
            path.display()
        )));
    };
    write_through_open_file(&mut file, bytes, mode)?;
    Ok(())
}

fn finish_temp_file(
    file: File,
    temporary: &Path,
    destination: &Path,
    bytes: &[u8],
    mode: Option<u32>,
) -> io::Result<()> {
    write_file_bytes(file, bytes, mode)?;
    replace_file(temporary, destination)
}

fn rewrite_regular_file(path: &Path, bytes: &[u8], mode: Option<u32>) -> HermesResult<()> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let name = path
        .file_name()
        .unwrap_or(OsStr::new("config"))
        .to_string_lossy();
    let process_id = std::process::id();

    for _ in 0..100 {
        let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let temporary = parent.join(format!(".{name}.hermes-{process_id}-{sequence}.tmp"));
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;

            options.mode(OWNER_ONLY_MODE);
        }
        match options.open(&temporary) {
            Ok(file) => {
                let mut guard = RemoveOnDrop::new(&temporary);
                match finish_temp_file(file, &temporary, path, bytes, mode) {
                    Ok(()) => {
                        guard.disarm();
                        return Ok(());
                    }
                    Err(error) => return Err(error.into()),
                }
            }
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error.into()),
        }
    }

    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "could not create a temporary config file",
    )
    .into())
}

fn replace_file(temporary: &Path, destination: &Path) -> io::Result<()> {
    #[cfg(not(windows))]
    {
        fs::rename(temporary, destination)
    }
    #[cfg(windows)]
    {
        match fs::rename(temporary, destination) {
            Ok(()) => Ok(()),
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::PermissionDenied | io::ErrorKind::AlreadyExists
                ) =>
            {
                replace_file_aside(temporary, destination)
            }
            Err(error) => Err(error),
        }
    }
}

/// Replace `destination` on Windows without ever unlinking it first.
///
/// The live file is renamed aside, the replacement takes its name, and the
/// aside copy is removed only once that rename succeeded. A failed replacement
/// puts the aside copy back, so a reader always finds a live file.
#[cfg(windows)]
fn replace_file_aside(temporary: &Path, destination: &Path) -> io::Result<()> {
    let aside = replacement_aside_path(destination)?;
    match fs::rename(destination, &aside) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return fs::rename(temporary, destination);
        }
        Err(error) => return Err(error),
    }
    match fs::rename(temporary, destination) {
        Ok(()) => {
            let _ = fs::remove_file(&aside);
            Ok(())
        }
        Err(error) => {
            let _ = fs::rename(&aside, destination);
            Err(error)
        }
    }
}

/// Pick an unused sibling name for the destination a replacement moves aside.
#[cfg(windows)]
fn replacement_aside_path(destination: &Path) -> io::Result<PathBuf> {
    let parent = destination
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let name = destination
        .file_name()
        .unwrap_or(OsStr::new("config"))
        .to_string_lossy();
    let process_id = std::process::id();
    for _ in 0..100 {
        let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(
            ".{name}.hermes-replaced-{process_id}-{sequence}.tmp"
        ));
        if fs::symlink_metadata(&candidate).is_err() {
            return Ok(candidate);
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "could not pick a replacement staging name",
    ))
}

/// Move legacy `config.yaml.*` siblings into bounded backup storage.
///
/// A moved copy is a backup, so it is narrowed like any other older copy: only
/// world access goes, and a shared-group home keeps its group access. A copy
/// that cannot be moved is narrowed where it lies.
///
/// # Errors
///
/// Returns an error when a legacy copy cannot be narrowed.
fn sweep_legacy_siblings(
    config_path: &Path,
    root: &Path,
    policy: ConfigFileModePolicy,
) -> HermesResult<()> {
    let parent = config_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let Ok(entries) = fs::read_dir(parent) else {
        return Ok(());
    };
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if !file_type.is_file() {
            continue;
        }
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if !is_legacy_backup_name(name) {
            continue;
        }
        let destination = root.join(name);
        if fs::symlink_metadata(&destination).is_ok() {
            continue;
        }
        let source = entry.path();
        let target = if fs::rename(&source, &destination).is_ok() {
            destination
        } else {
            source
        };
        narrow_backup_copy(&target, policy)?;
    }
    Ok(())
}

fn is_legacy_backup_name(name: &str) -> bool {
    let numbered = name
        .strip_prefix(LEGACY_BAK_PREFIX)
        .and_then(|rest| rest.as_bytes().first().copied())
        .is_some_and(|byte| byte.is_ascii_digit());
    numbered
        || (name.starts_with(LEGACY_CORRUPT_PREFIX)
            && Path::new(name)
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("bak")))
        || name.starts_with(LEGACY_PRE_MIGRATE_PREFIX)
}

/// Narrow every regular copy already in the backup directory.
///
/// # Errors
///
/// Returns an error when a copy cannot be narrowed, so a caller never reports a
/// backup as secured while an older world-readable copy stays behind.
fn narrow_backup_copies(root: &Path, policy: ConfigFileModePolicy) -> HermesResult<()> {
    let Ok(entries) = fs::read_dir(root) else {
        return Ok(());
    };
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if !file_type.is_file() {
            continue;
        }
        narrow_backup_copy(&entry.path(), policy)?;
    }
    Ok(())
}

fn prune_backups(backups: &[PathBuf], keep: usize) {
    for path in backups.iter().skip(keep) {
        let _ = fs::remove_file(path);
    }
}

fn path_present(path: &Path) -> HermesResult<bool> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

fn post_update_backup_path(path: &Path, stamp: &str) -> HermesResult<PathBuf> {
    let name = path.file_name().unwrap_or(OsStr::new("config"));
    let name = name.to_string_lossy();
    let base = path.with_file_name(format!("{name}.bak-{stamp}"));
    if !path_present(&base)? {
        return Ok(base);
    }
    for index in 1..1000 {
        let candidate = path.with_file_name(format!("{name}.bak-{stamp}.{index}"));
        if !path_present(&candidate)? {
            return Ok(candidate);
        }
    }
    Err(HermesError::Validation(
        "could not choose a post-update backup path".to_owned(),
    ))
}

/// Normalize `.env` text and count the changed lines.
///
/// `\r\n`, `\r`, and `\n` all end a line and are written back as `\n`, so a
/// file with lone `\r` endings is split the way a line reader splits it. A
/// leading BOM counts as one change because it is dropped from the result.
fn sanitize_env_text_and_count(text: &str) -> (String, usize) {
    let without_bom = text.strip_prefix('\u{feff}');
    let body = without_bom.unwrap_or(text);
    let mut sanitized = String::with_capacity(body.len() + 1);
    let mut fixes = usize::from(without_bom.is_some());
    let mut rest = body;
    while !rest.is_empty() {
        let (line, terminator) = match rest.find(['\r', '\n']) {
            Some(index) => {
                let width = if rest[index..].starts_with("\r\n") {
                    2
                } else {
                    1
                };
                (&rest[..index], &rest[index..index + width])
            }
            None => (rest, ""),
        };
        let stripped = line.trim();
        let normalized = if stripped.is_empty() || stripped.starts_with('#') {
            line
        } else {
            stripped
        };
        if normalized != line || terminator != "\n" {
            fixes += 1;
        }
        sanitized.push_str(normalized);
        sanitized.push('\n');
        rest = &rest[line.len() + terminator.len()..];
    }
    (sanitized, fixes)
}

struct RemoveOnDrop<'a> {
    path: &'a Path,
    armed: bool,
}

impl<'a> RemoveOnDrop<'a> {
    const fn new(path: &'a Path) -> Self {
        Self { path, armed: true }
    }

    const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for RemoveOnDrop<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(self.path);
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::fs;

    use tempfile::tempdir;

    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    use super::*;

    const STAMP: &str = "20260101-000000";

    #[cfg(unix)]
    fn set_mode(path: &Path, mode: u32) {
        fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
    }

    #[cfg(unix)]
    fn mode(path: &Path) -> u32 {
        fs::symlink_metadata(path).unwrap().permissions().mode() & 0o777
    }

    #[cfg(unix)]
    fn symlink_file(target: &Path, link: &Path) {
        std::os::unix::fs::symlink(target, link).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn container_backups_lose_world_access_and_keep_group_access() {
        for (source_mode, expected_mode) in [(0o644, 0o640), (0o660, 0o660), (0o600, 0o600)] {
            let directory = tempdir().unwrap();
            let config = directory.path().join("config.yaml");
            let legacy = directory.path().join("config.yaml.bak.20260101-000000");
            let root = directory.path().join("backups").join("config");
            fs::create_dir_all(&root).unwrap();
            let older = root.join("config.yaml.pre-setup.20260101-000000");
            for path in [&config, &legacy, &older] {
                fs::write(path, "setting: one\n").unwrap();
                set_mode(path, source_mode);
            }

            let destination = backup_config(
                &config,
                "good",
                STAMP,
                DEFAULT_BACKUP_KEEP,
                ConfigFileModePolicy::container(),
            )
            .unwrap();
            let moved_legacy = root.join(legacy.file_name().unwrap());

            for copy in [&destination, &older, &moved_legacy] {
                assert_eq!(mode(copy), expected_mode, "{}", copy.display());
            }
            assert_eq!(mode(&config), source_mode);
        }
    }

    #[cfg(unix)]
    #[test]
    fn container_backup_narrows_older_copies_of_every_config_file() {
        for backed_up in ["config.yaml", ".env"] {
            let directory = tempdir().unwrap();
            let root = directory.path().join("backups").join("config");
            fs::create_dir_all(&root).unwrap();
            let live = directory.path().join(backed_up);
            let legacy = directory.path().join("config.yaml.bak.20260101-000000");
            let older = [
                root.join("config.yaml.pre-docker-migrate.20260101-000000"),
                root.join(".env.pre-docker-migrate.20260101-000000"),
            ];
            for path in [&live, &legacy, &older[0], &older[1]] {
                fs::write(path, "setting: one\n").unwrap();
                set_mode(path, 0o644);
            }

            assert!(
                backup_config(
                    &live,
                    "good",
                    STAMP,
                    DEFAULT_BACKUP_KEEP,
                    ConfigFileModePolicy::container(),
                )
                .is_some()
            );
            let moved_legacy = root.join(legacy.file_name().unwrap());

            for copy in [&older[0], &older[1], &moved_legacy] {
                assert_eq!(mode(copy), 0o640, "{}", copy.display());
            }
            assert_eq!(mode(&live), 0o644);
        }
    }

    #[cfg(unix)]
    #[test]
    fn managed_and_chmod_skipped_container_backups_keep_mode() {
        for policy in [
            ConfigFileModePolicy::container().with_managed(),
            ConfigFileModePolicy::container().with_chmod_skipped(),
            ConfigFileModePolicy::managed(),
        ] {
            let directory = tempdir().unwrap();
            let config = directory.path().join("config.yaml");
            fs::write(&config, "setting: one\n").unwrap();
            set_mode(&config, 0o644);

            let destination =
                backup_config(&config, "good", STAMP, DEFAULT_BACKUP_KEEP, policy).unwrap();

            assert_eq!(mode(&destination), 0o644);
        }
    }

    #[cfg(unix)]
    #[test]
    fn backup_pass_never_chmods_through_a_planted_link_or_non_regular_entry() {
        let directory = tempdir().unwrap();
        let config = directory.path().join("config.yaml");
        fs::write(&config, "setting: one\n").unwrap();
        set_mode(&config, 0o644);
        let outside = directory.path().join("outside.txt");
        fs::write(&outside, "x\n").unwrap();
        set_mode(&outside, 0o644);
        let root = directory.path().join("backups").join("config");
        fs::create_dir_all(&root).unwrap();
        let planted = root.join("config.yaml.pre-setup.20260101-000000");
        symlink_file(&outside, &planted);
        let non_regular = root.join("config.yaml.old");
        fs::create_dir(&non_regular).unwrap();
        set_mode(&non_regular, 0o755);

        assert!(
            backup_config(
                &config,
                "good",
                STAMP,
                DEFAULT_BACKUP_KEEP,
                ConfigFileModePolicy::host(),
            )
            .is_some()
        );
        assert_eq!(mode(&outside), 0o644);
        assert_eq!(mode(&non_regular), 0o755);
        assert!(narrow_backup_copy(&planted, ConfigFileModePolicy::host()).is_err());
        assert_eq!(mode(&outside), 0o644);
    }

    #[cfg(unix)]
    #[test]
    fn backup_never_writes_through_a_planted_destination_link() {
        let directory = tempdir().unwrap();
        let config = directory.path().join("config.yaml");
        fs::write(&config, "setting: one\n").unwrap();
        set_mode(&config, 0o644);
        let outside = directory.path().join("outside.txt");
        fs::write(&outside, "outside\n").unwrap();
        set_mode(&outside, 0o644);
        let root = directory.path().join("backups").join("config");
        fs::create_dir_all(&root).unwrap();
        let destination = root.join(format!("config.yaml.good.{STAMP}"));
        symlink_file(&outside, &destination);

        assert!(
            backup_config(
                &config,
                "good",
                STAMP,
                DEFAULT_BACKUP_KEEP,
                ConfigFileModePolicy::host(),
            )
            .is_none()
        );
        assert_eq!(fs::read_to_string(&outside).unwrap(), "outside\n");
        assert_eq!(mode(&outside), 0o644);
    }

    #[test]
    fn backup_pass_ignores_non_regular_entries() {
        let directory = tempdir().unwrap();
        let config = directory.path().join("config.yaml");
        fs::write(&config, "setting: one\n").unwrap();
        let root = directory.path().join("backups").join("config");
        fs::create_dir_all(&root).unwrap();
        let non_regular = root.join("config.yaml.pre-setup.20260101-000000");
        fs::create_dir(&non_regular).unwrap();

        assert!(
            backup_config(
                &config,
                "good",
                STAMP,
                DEFAULT_BACKUP_KEEP,
                ConfigFileModePolicy::host(),
            )
            .is_some()
        );
        assert!(non_regular.is_dir());
    }

    #[test]
    fn a_failed_exclusive_create_leaves_an_existing_file_alone() {
        let directory = tempdir().unwrap();
        let destination = directory.path().join("config.yaml.bak-20260101-000000");
        fs::write(&destination, "existing\n").unwrap();

        assert!(write_new_regular_file(&destination, b"replacement\n", None).is_err());
        assert_eq!(fs::read_to_string(&destination).unwrap(), "existing\n");
    }

    #[cfg(unix)]
    #[test]
    fn securing_reports_no_change_when_the_mode_is_already_narrow() {
        let directory = tempdir().unwrap();
        let copy = directory.path().join("config.yaml.good.20260101-000000");
        fs::write(&copy, "setting: one\n").unwrap();
        set_mode(&copy, 0o600);
        assert!(!secure_backup_file(&copy, ConfigFileModePolicy::host()).unwrap());

        let live = directory.path().join("config.yaml");
        fs::write(&live, "setting: one\n").unwrap();
        set_mode(&live, 0o640);
        assert!(!drop_other_access(&live, ConfigFileModePolicy::host()).unwrap());
        assert!(!narrow_backup_copy(&live, ConfigFileModePolicy::host()).unwrap());
        assert_eq!(mode(&live), 0o640);
    }

    #[cfg(unix)]
    #[test]
    fn host_backup_pass_narrows_older_copies() {
        let directory = tempdir().unwrap();
        let config = directory.path().join("config.yaml");
        fs::write(&config, "setting: one\n").unwrap();
        let root = directory.path().join("backups").join("config");
        fs::create_dir_all(&root).unwrap();
        let world = root.join("config.yaml.pre-setup.20260101-000000");
        fs::write(&world, "setting: old\n").unwrap();
        set_mode(&world, 0o644);
        let shared = root.join("config.yaml.corrupt.20260101-000000");
        fs::write(&shared, "setting: old\n").unwrap();
        set_mode(&shared, 0o640);
        let legacy = directory.path().join("config.yaml.bak.20260101-000000");
        fs::write(&legacy, "setting: old\n").unwrap();
        set_mode(&legacy, 0o644);

        let destination = backup_config(
            &config,
            "good",
            STAMP,
            DEFAULT_BACKUP_KEEP,
            ConfigFileModePolicy::host(),
        )
        .unwrap();
        let moved_legacy = root.join(legacy.file_name().unwrap());

        assert_eq!(mode(&destination), 0o600);
        // A moved legacy copy is narrowed like every other older copy: only
        // world access goes, so a shared group keeps reading it.
        assert_eq!(mode(&moved_legacy), 0o640);
        assert_eq!(mode(&world), 0o640);
        assert_eq!(mode(&shared), 0o640);
    }

    #[cfg(unix)]
    #[test]
    fn live_drop_other_access_only_narrows_on_a_host() {
        let directory = tempdir().unwrap();
        let live = directory.path().join("config.yaml");
        fs::write(&live, "setting: one\n").unwrap();
        set_mode(&live, 0o644);

        assert!(!drop_other_access(&live, ConfigFileModePolicy::container()).unwrap());
        assert_eq!(mode(&live), 0o644);
        assert!(drop_other_access(&live, ConfigFileModePolicy::host()).unwrap());
        assert_eq!(mode(&live), 0o640);
    }

    #[cfg(unix)]
    #[test]
    fn migration_backup_and_restore_mode_matrix() {
        for (policy, backup_mode, restored_mode) in [
            (ConfigFileModePolicy::container(), 0o640, 0o664),
            (ConfigFileModePolicy::host(), 0o600, 0o600),
            (ConfigFileModePolicy::managed(), 0o644, 0o644),
        ] {
            let directory = tempdir().unwrap();
            let live = directory.path().join(".env");
            fs::write(&live, "A=before\n").unwrap();
            set_mode(&live, 0o644);

            let backups =
                backup_existing_for_update(std::slice::from_ref(&live), STAMP, policy).unwrap();
            let backup = backups.get(&live).unwrap();
            assert_eq!(mode(backup), backup_mode);

            fs::write(&live, "A=half-migrated\n").unwrap();
            set_mode(&live, 0o664);
            assert_eq!(
                restore_backups(&backups, policy).unwrap(),
                vec![live.clone()]
            );
            assert_eq!(fs::read_to_string(&live).unwrap(), "A=before\n");
            assert_eq!(mode(&live), restored_mode);

            fs::remove_file(&live).unwrap();
            restore_backups(&backups, policy).unwrap();
            assert_eq!(mode(&live), backup_mode);
        }
    }

    #[cfg(unix)]
    #[test]
    fn restore_refuses_a_symlink_live_path_and_preserves_its_target() {
        let directory = tempdir().unwrap();
        let backup = directory.path().join("config.yaml.bak-20260101-000000");
        fs::write(&backup, "setting: new\n").unwrap();
        let outside = directory.path().join("outside.yaml");
        fs::write(&outside, "setting: outside\n").unwrap();
        set_mode(&outside, 0o644);
        let live = directory.path().join("config.yaml");
        symlink_file(&outside, &live);

        assert!(restore_backup_file(&backup, &live, ConfigFileModePolicy::host()).is_err());
        assert_eq!(fs::read_to_string(&outside).unwrap(), "setting: outside\n");
        assert_eq!(mode(&outside), 0o644);
    }

    #[cfg(unix)]
    #[test]
    fn restore_writes_through_the_live_descriptor() {
        use std::os::unix::fs::MetadataExt;

        let directory = tempdir().unwrap();
        let live = directory.path().join(".env");
        fs::write(&live, "A=half-migrated\n").unwrap();
        set_mode(&live, 0o664);
        let backup = directory.path().join(".env.bak-20260101-000000");
        fs::write(&backup, "A=before\n").unwrap();
        let inode = fs::metadata(&live).unwrap().ino();

        restore_backup_file(&backup, &live, ConfigFileModePolicy::container()).unwrap();

        assert_eq!(fs::read_to_string(&live).unwrap(), "A=before\n");
        assert_eq!(mode(&live), 0o664);
        assert_eq!(fs::metadata(&live).unwrap().ino(), inode);
    }

    #[cfg(unix)]
    #[test]
    fn post_update_backups_are_owner_only_from_world_readable_sources() {
        for name in ["config.yaml", ".env"] {
            let directory = tempdir().unwrap();
            let source = directory.path().join(name);
            fs::write(&source, "k: v\n").unwrap();
            set_mode(&source, 0o644);

            let backups = backup_existing_for_update(
                std::slice::from_ref(&source),
                STAMP,
                ConfigFileModePolicy::host(),
            )
            .unwrap();
            let backup = backups.get(&source).unwrap();
            assert_eq!(mode(backup), 0o600);
            assert_eq!(mode(&source), 0o644);
        }
    }

    #[cfg(unix)]
    #[test]
    fn docker_backup_narrows_copy_but_restore_keeps_live_mode() {
        let directory = tempdir().unwrap();
        let live = directory.path().join(".env");
        fs::write(&live, "A=before\n").unwrap();
        set_mode(&live, 0o644);

        let backups = backup_existing_for_docker_migrate(
            std::slice::from_ref(&live),
            STAMP,
            DEFAULT_BACKUP_KEEP,
            ConfigFileModePolicy::container(),
        )
        .unwrap();
        let backup = backups.get(&live).unwrap();
        assert_eq!(mode(backup), 0o640);

        fs::write(&live, "A=half-migrated\n").unwrap();
        set_mode(&live, 0o644);
        restore_backups(&backups, ConfigFileModePolicy::container()).unwrap();
        assert_eq!(fs::read_to_string(&live).unwrap(), "A=before\n");
        assert_eq!(mode(&live), 0o644);
    }

    #[cfg(unix)]
    #[test]
    fn docker_migration_rollback_keeps_the_mode_of_a_normalized_env() {
        let directory = tempdir().unwrap();
        let env = directory.path().join(".env");
        // No final newline: the migration normalizes `.env` before a later step
        // can fail, and the rollback must put the bytes and the mode back.
        fs::write(&env, "A=before").unwrap();
        set_mode(&env, 0o644);

        let backups = backup_existing_for_docker_migrate(
            std::slice::from_ref(&env),
            STAMP,
            DEFAULT_BACKUP_KEEP,
            ConfigFileModePolicy::container(),
        )
        .unwrap();
        assert_eq!(mode(backups.get(&env).unwrap()), 0o640);

        assert_eq!(
            normalize_env_file(&env, ConfigFileModePolicy::container()).unwrap(),
            1
        );
        assert_eq!(fs::read_to_string(&env).unwrap(), "A=before\n");
        assert_eq!(mode(&env), 0o644);

        assert_eq!(
            restore_backups(&backups, ConfigFileModePolicy::container()).unwrap(),
            vec![env.clone()]
        );
        assert_eq!(fs::read_to_string(&env).unwrap(), "A=before");
        assert_eq!(mode(&env), 0o644);
    }

    #[cfg(unix)]
    #[test]
    fn docker_snapshot_skips_a_path_it_cannot_back_up() {
        let directory = tempdir().unwrap();
        let config = directory.path().join("config.yaml");
        fs::write(&config, "setting: one\n").unwrap();
        let outside = directory.path().join("outside.env");
        fs::write(&outside, "A=outside\n").unwrap();
        let link = directory.path().join(".env");
        symlink_file(&outside, &link);

        let backups = backup_existing_for_docker_migrate(
            &[link.clone(), config.clone()],
            STAMP,
            DEFAULT_BACKUP_KEEP,
            ConfigFileModePolicy::container(),
        )
        .unwrap();

        assert!(!backups.contains_key(&link));
        assert!(backups.contains_key(&config));
        assert_eq!(fs::read_to_string(&outside).unwrap(), "A=outside\n");
    }

    #[cfg(unix)]
    #[test]
    fn env_normalization_preserves_container_mode_and_secures_host_mode() {
        for (policy, expected_mode) in [
            (ConfigFileModePolicy::container(), 0o660),
            (ConfigFileModePolicy::host(), 0o600),
        ] {
            let directory = tempdir().unwrap();
            let env = directory.path().join(".env");
            fs::write(&env, "A=before").unwrap();
            set_mode(&env, 0o660);

            assert_eq!(normalize_env_file(&env, policy).unwrap(), 1);
            assert_eq!(fs::read_to_string(&env).unwrap(), "A=before\n");
            assert_eq!(mode(&env), expected_mode);
        }
    }

    #[test]
    fn env_normalization_rewrites_final_newline_on_all_platforms() {
        let directory = tempdir().unwrap();
        let env = directory.path().join(".env");
        fs::write(&env, "A=before").unwrap();

        assert_eq!(
            normalize_env_file(&env, ConfigFileModePolicy::host()).unwrap(),
            1
        );
        assert_eq!(fs::read_to_string(&env).unwrap(), "A=before\n");
    }

    #[cfg(unix)]
    #[test]
    fn failed_migration_restores_bytes_and_original_env_mode() {
        for (policy, normalized_mode) in [
            (ConfigFileModePolicy::container(), 0o660),
            (ConfigFileModePolicy::host(), 0o600),
        ] {
            let directory = tempdir().unwrap();
            let env = directory.path().join(".env");
            fs::write(&env, "A=before").unwrap();
            set_mode(&env, 0o660);

            let backups =
                backup_existing_for_update(std::slice::from_ref(&env), STAMP, policy).unwrap();
            normalize_env_file(&env, policy).unwrap();
            assert_eq!(mode(&env), normalized_mode);

            assert_eq!(
                restore_backups(&backups, policy).unwrap(),
                vec![env.clone()]
            );
            assert_eq!(fs::read_to_string(&env).unwrap(), "A=before");
            assert_eq!(mode(&env), normalized_mode);
        }
    }

    #[cfg(unix)]
    #[test]
    fn env_normalization_refuses_symlinks_and_preserves_the_target() {
        let directory = tempdir().unwrap();
        let outside = directory.path().join("outside.env");
        fs::write(&outside, "A=before").unwrap();
        set_mode(&outside, 0o644);
        let env = directory.path().join(".env");
        symlink_file(&outside, &env);

        assert!(normalize_env_file(&env, ConfigFileModePolicy::container()).is_err());
        assert_eq!(fs::read_to_string(&outside).unwrap(), "A=before");
        assert_eq!(mode(&outside), 0o644);
    }

    #[test]
    fn env_normalization_refuses_non_regular_files() {
        let directory = tempdir().unwrap();
        let env = directory.path().join(".env");
        fs::create_dir(&env).unwrap();

        assert!(normalize_env_file(&env, ConfigFileModePolicy::host()).is_err());
        assert!(env.is_dir());
    }

    #[test]
    fn env_normalization_refuses_invalid_utf8_bytes() {
        let directory = tempdir().unwrap();
        let env = directory.path().join(".env");
        let bytes = [b'A', b'=', 0xff, b'\n'];
        fs::write(&env, bytes).unwrap();

        assert!(normalize_env_file(&env, ConfigFileModePolicy::host()).is_err());
        assert_eq!(fs::read(&env).unwrap().as_slice(), bytes.as_slice());
    }

    #[test]
    fn env_normalization_removes_a_leading_bom() {
        let directory = tempdir().unwrap();
        let bom_only = directory.path().join("bom-only.env");
        fs::write(&bom_only, "\u{feff}").unwrap();
        assert_eq!(
            normalize_env_file(&bom_only, ConfigFileModePolicy::host()).unwrap(),
            1
        );
        assert_eq!(fs::read_to_string(&bom_only).unwrap(), "");

        let prefixed = directory.path().join("prefixed.env");
        fs::write(&prefixed, "\u{feff}A=1\n").unwrap();
        assert_eq!(
            normalize_env_file(&prefixed, ConfigFileModePolicy::host()).unwrap(),
            1
        );
        assert_eq!(fs::read_to_string(&prefixed).unwrap(), "A=1\n");
    }

    #[cfg(unix)]
    #[test]
    fn env_normalization_in_a_container_keeps_the_inode_and_group() {
        use std::os::unix::fs::MetadataExt;

        let directory = tempdir().unwrap();
        let env = directory.path().join(".env");
        fs::write(&env, "A=before").unwrap();
        set_mode(&env, 0o660);
        let before = fs::metadata(&env).unwrap();

        assert_eq!(
            normalize_env_file(&env, ConfigFileModePolicy::container()).unwrap(),
            1
        );
        let after = fs::metadata(&env).unwrap();
        assert_eq!(fs::read_to_string(&env).unwrap(), "A=before\n");
        assert_eq!(after.ino(), before.ino());
        assert_eq!(after.uid(), before.uid());
        assert_eq!(after.gid(), before.gid());
        assert_eq!(after.mode() & 0o777, 0o660);
    }

    #[test]
    fn managed_markers_select_only_known_package_managers() {
        for marker in ["nixos", "true", "1", "apt", "APK", "  pacman  "] {
            assert!(managed_install(marker), "{marker:?}");
        }
        for marker in [
            "",
            "   ",
            "\t",
            "false",
            "0",
            "no",
            "off",
            "none",
            "disabled",
            "brew",
            "homebrew",
            " FALSE ",
            "unknown-manager",
        ] {
            assert!(!managed_install(marker), "{marker:?}");
        }
    }

    #[test]
    fn process_policy_ignores_empty_and_false_shaped_managed_markers() {
        // `HERMES_MANAGED` reaches the resolver as `Some(value)`, so an empty
        // or unknown assignment must leave the policy exactly as it would be
        // without a marker instead of switching hardening off.
        let bare = mode_policy_from_process(false, None);
        assert!(!bare.is_managed());
        for marker in [
            "", "   ", "none", "disabled", "false", "0", "off", "no", "homebrew",
        ] {
            let policy = mode_policy_from_process(false, Some(marker));
            assert_eq!(policy, bare, "{marker:?}");
            assert!(!policy.is_managed(), "{marker:?}");
        }
        assert!(mode_policy_from_process(false, Some("nixos")).is_managed());
        assert_eq!(
            mode_policy_from_process(false, Some("  NixOS ")),
            bare.with_managed()
        );
    }

    #[test]
    fn env_sanitization_matches_blank_comment_and_assignment_rules() {
        let input = "\u{feff}  # keep me  \r\n\r\n  A=1  \nB=2";
        assert_eq!(sanitize_env_text(input), "  # keep me  \n\nA=1\nB=2\n");
    }

    #[test]
    fn env_sanitization_splits_lone_carriage_return_lines() {
        assert_eq!(sanitize_env_text("A=1\rB=2\r"), "A=1\nB=2\n");
        assert_eq!(sanitize_env_text("A=1\r\nB=2\n"), "A=1\nB=2\n");
        assert_eq!(sanitize_env_text("A=1\n"), "A=1\n");
    }

    #[test]
    fn identical_newest_backup_is_not_copied_again() {
        let directory = tempdir().unwrap();
        let config = directory.path().join("config.yaml");
        fs::write(&config, "setting: a\n").unwrap();

        let first = backup_config(
            &config,
            "pre-setup",
            "20260101-000000",
            DEFAULT_BACKUP_KEEP,
            ConfigFileModePolicy::host(),
        )
        .unwrap();
        assert!(first.is_file());
        assert!(
            backup_config(
                &config,
                "pre-setup",
                "20260101-000001",
                DEFAULT_BACKUP_KEEP,
                ConfigFileModePolicy::host(),
            )
            .is_none()
        );

        fs::write(&config, "setting: b\n").unwrap();
        let second = backup_config(
            &config,
            "pre-setup",
            "20260101-000002",
            DEFAULT_BACKUP_KEEP,
            ConfigFileModePolicy::host(),
        )
        .unwrap();
        assert_eq!(fs::read_to_string(second).unwrap(), "setting: b\n");
    }

    #[test]
    fn legacy_backup_sweep_moves_only_legacy_names() {
        let directory = tempdir().unwrap();
        let config = directory.path().join("config.yaml");
        fs::write(&config, "setting: a\n").unwrap();
        let legacy_names = [
            "config.yaml.bak.1778718391",
            "config.yaml.corrupt.20260729-093706.bak",
            "config.yaml.bak-pre-migrate-legacy-20260515-120000",
        ];
        for name in legacy_names {
            fs::write(directory.path().join(name), "old\n").unwrap();
        }
        let user_copy = directory.path().join("config.yaml.bak-my-note");
        fs::write(&user_copy, "mine\n").unwrap();

        assert!(
            backup_config(
                &config,
                "corrupt",
                STAMP,
                DEFAULT_BACKUP_KEEP,
                ConfigFileModePolicy::host(),
            )
            .is_some()
        );

        let root = directory.path().join("backups").join("config");
        for name in legacy_names {
            assert!(root.join(name).is_file(), "{name}");
        }
        assert_eq!(fs::read_to_string(&user_copy).unwrap(), "mine\n");
    }
}
