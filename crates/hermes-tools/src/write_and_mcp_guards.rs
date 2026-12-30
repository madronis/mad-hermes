//! File-write target guards, MCP stdio working-directory expansion, skill
//! bundle tree validation, and rootless Podman host ownership arguments.
//!
//! - Both the in-process and shell write lanes reject a directory target
//!   before creating a temporary file, naming the resolved directory instead of
//!   letting `mv tmp dir` report a success-shaped no-write.
//! - A stdio MCP server's configured `cwd: ~/dir` expands its leading tilde
//!   with the home directory, while an absolute path passes through unchanged.
//! - A skill bundle tree skips directory entries, so a `SKILL.md` link to a
//!   directory is satisfied by the files below it; symlink rejections and
//!   unsafe path validation stay fail-closed.
//! - Rootless local Podman receives `--userns keep-id` beside `--user uid:gid`
//!   so bind-mount writes keep the host file owner. Docker, rootful Podman, and
//!   user-supplied `--userns` arguments are unchanged.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use thiserror::Error;

/// Shared suffix returned by both write lanes for a directory target.
pub const DIRECTORY_TARGET_ERROR: &str =
    "is a directory, not a file. Pass the path of a file inside it.";

/// Why a write to a file its owner marked read-only was refused.
pub const READ_ONLY_TARGET_ERROR: &str = "is marked read-only and was not changed. If the user \
     wants it edited, make it writable with `chmod u+w` and try again.";

/// Which write_file implementation is checking its target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteLane {
    /// In-process atomic write lane.
    Native,
    /// Shell-script write lane used by remote, container, and Windows backends.
    Shell,
}

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(1);

fn resolve_symlink_if_needed(path: &Path) -> Result<PathBuf, String> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(path.to_path_buf());
        }
        Err(error) => {
            return Err(format!(
                "cannot inspect write target {}: {error}",
                path.display()
            ));
        }
    };
    if metadata.file_type().is_symlink() {
        return fs::canonicalize(path)
            .map_err(|error| format!("cannot resolve write target {}: {error}", path.display()));
    }
    Ok(path.to_path_buf())
}

/// Whether `path` is an existing file the user made read-only.
///
/// A rename needs only the directory's permission, so a file the user made
/// read-only is refused first, as a plain `open(path, "w")` would. A file
/// someone else owns is not held to the owner's read-only mark.
#[must_use]
pub fn is_read_only_target(path: &Path) -> bool {
    fs::metadata(path).is_ok() && write_refusal(path, &[]).is_some()
}

/// Resolve a symlink target and reject a directory before any temporary file is made.
///
/// The returned path is the resolved write target. A directory or symlink to a
/// directory yields an error naming the resolved directory and
/// [`DIRECTORY_TARGET_ERROR`]. An existing target its owner marked read-only,
/// or one in a locked or read-only folder, is refused before any temporary file
/// is created.
pub fn prepare_write_target(path: &Path) -> Result<PathBuf, String> {
    let target = resolve_symlink_if_needed(path)?;
    match fs::metadata(&target) {
        Ok(metadata) if metadata.is_dir() => {
            Err(format!("{} {DIRECTORY_TARGET_ERROR}", target.display()))
        }
        Ok(_metadata) => {
            if let Some(refusal) = write_refusal(&target, &[]) {
                return Err(refusal);
            }
            Ok(target)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(target),
        Err(error) => Err(format!(
            "cannot inspect write target {}: {error}",
            target.display()
        )),
    }
}

/// Guard for the in-process write lane.
pub fn prepare_native_write_target(path: &Path) -> Result<PathBuf, String> {
    prepare_write_target(path)
}

/// Guard for the shell write lane.
pub fn prepare_shell_write_target(path: &Path) -> Result<PathBuf, String> {
    prepare_write_target(path)
}

/// One operation of a multi-file patch, in the order it runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchOperationKind {
    /// Edit an existing file in place.
    Update,
    /// Create a new file.
    Add,
    /// Remove an existing entry.
    Delete,
    /// Move an existing entry to a new path.
    Move,
}

/// One validated step of a multi-file patch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatchOperation {
    /// What the step does.
    pub kind: PatchOperationKind,
    /// Existing path the step names.
    pub path: PathBuf,
    /// Destination of a move.
    pub new_path: Option<PathBuf>,
}

impl PatchOperation {
    /// An in-place edit.
    #[must_use]
    pub fn update(path: impl Into<PathBuf>) -> Self {
        Self {
            kind: PatchOperationKind::Update,
            path: path.into(),
            new_path: None,
        }
    }

    /// A new file.
    #[must_use]
    pub fn add(path: impl Into<PathBuf>) -> Self {
        Self {
            kind: PatchOperationKind::Add,
            path: path.into(),
            new_path: None,
        }
    }

    /// A removal.
    #[must_use]
    pub fn delete(path: impl Into<PathBuf>) -> Self {
        Self {
            kind: PatchOperationKind::Delete,
            path: path.into(),
            new_path: None,
        }
    }

    /// A move to `new_path`.
    #[must_use]
    pub fn move_to(path: impl Into<PathBuf>, new_path: impl Into<PathBuf>) -> Self {
        Self {
            kind: PatchOperationKind::Move,
            path: path.into(),
            new_path: Some(new_path.into()),
        }
    }
}

/// The directory entry `path` names: links in its folder are followed, a
/// link at `path` itself is not.
#[must_use]
pub fn entry_path(path: &Path) -> PathBuf {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let resolved = fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
    path.file_name()
        .map_or(resolved.clone(), |name| resolved.join(name))
}

/// Why `atomic_write` will not replace the file at `path`, or `None`.
///
/// `moved` names the paths a patch moves the file from first, oldest first.
/// Only the owner's own read-only mark counts: a file someone else owns (a
/// container's leftover in the user's project) is replaced wherever the folder
/// lets this user replace it.
#[must_use]
pub fn write_refusal(path: &Path, moved: &[PathBuf]) -> Option<String> {
    let source = moved.first().map_or(path, PathBuf::as_path);
    let metadata = fs::symlink_metadata(source).ok()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let me = current_uid();
        let owner_writable = metadata.mode() & 0o200 != 0;
        if metadata.uid() == me && !owner_writable {
            return Some(format!(
                "Permission denied: {} {READ_ONLY_TARGET_ERROR}",
                path.display()
            ));
        }
        // A writable regular file still needs its folder, mount, and sticky
        // checks below; a rename is not an open-for-write.
        let target_entry = entry_path(path);
        let folder = nearest_existing_dir(&target_entry)?;
        let folder_metadata = fs::metadata(&folder).ok()?;
        let copied = me != 0
            && moved.iter().any(|moved_path| {
                fs::metadata(moved_path)
                    .is_ok_and(|moved_metadata| moved_metadata.dev() != folder_metadata.dev())
            });
        if copied && !owner_writable {
            return Some(format!(
                "Permission denied: {} stays read-only after this move. Move it first, then \
                 `chmod u+w` it.",
                path.display()
            ));
        }
        let immediate = target_entry.parent().map(Path::to_path_buf);
        let created = immediate.as_deref() != Some(folder.as_path());
        let sticky = folder_metadata.mode() & 0o1000 != 0
            && !created
            && !copied
            && me != 0
            && me != metadata.uid()
            && me != folder_metadata.uid();
        let read_only_mount = is_read_only_mount(source);
        if sticky
            || read_only_mount
            || !folder_writable(&folder_metadata, me)
            || (moved.is_empty() && is_mount_point(&target_entry))
        {
            return Some(format!("Permission denied: {}", path.display()));
        }
        None
    }
    #[cfg(not(unix))]
    {
        metadata.permissions().readonly().then(|| {
            format!(
                "Permission denied: {} {READ_ONLY_TARGET_ERROR}",
                path.display()
            )
        })
    }
}

/// Moving an existing entry needs permission to remove it, independent of the
/// later edit.
#[must_use]
pub fn move_source_refusal(path: &Path) -> Option<String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let entry = entry_path(path);
        let folder = entry.parent()?;
        let source = fs::symlink_metadata(&entry).ok()?;
        let parent = fs::metadata(folder).ok()?;
        let me = current_uid();
        let sticky =
            parent.mode() & 0o1000 != 0 && me != 0 && me != source.uid() && me != parent.uid();
        if sticky || !folder_writable(&parent, me) || is_mount_point(&entry) {
            return Some(format!("Permission denied: {}", path.display()));
        }
        None
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        None
    }
}

/// Whether `path` is, lies below, or reaches its file through one of `links`.
///
/// A `true` value marks a link this patch placed; `false` marks one it removed,
/// whose path now names whatever the patch puts there next.
#[must_use]
pub fn uses_changed_link(path: &Path, links: &BTreeMap<PathBuf, bool>) -> bool {
    let mut entry = entry_path(path);
    for _ in 0..40 {
        if let Some(placed) = links.get(&entry) {
            return *placed;
        }
        if links
            .iter()
            .any(|(link, placed)| *placed && entry.starts_with(link))
        {
            return true;
        }
        if !entry.is_symlink() {
            break;
        }
        let Ok(target) = fs::read_link(&entry) else {
            break;
        };
        let next = if target.is_absolute() {
            target
        } else {
            entry
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join(target)
        };
        entry = entry_path(&next);
    }
    false
}

/// Whether something is mounted at `path` itself, with its links resolved.
///
/// A single bind-mounted file counts even when both sides share a device: the
/// kernel neither renames nor replaces it. Hosts without a readable mount table
/// answer `false`.
#[must_use]
pub fn is_mount_point(path: &Path) -> bool {
    #[cfg(target_os = "linux")]
    {
        let resolved = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let Ok(table) = fs::read_to_string("/proc/self/mountinfo") else {
            return false;
        };
        let name = mountinfo_escape(&resolved);
        table
            .lines()
            .filter_map(|line| line.split_whitespace().nth(4))
            .any(|field| field == name.as_str())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        false
    }
}

/// Validate a multi-file patch whole before its first change.
///
/// Refuses the entire patch when a step goes through a link the same patch
/// moves or deletes, when moving a relative link would break it, when a file is
/// mounted read-only or mounted on its own, or when moving out of a locked
/// folder. The error names the step; no file has been modified.
pub fn validate_patch_operations(operations: &[PatchOperation]) -> Result<(), String> {
    let mut links: BTreeMap<PathBuf, bool> = BTreeMap::new();
    let mut moved_from: BTreeMap<PathBuf, Vec<PathBuf>> = BTreeMap::new();
    for operation in operations {
        if let Some(changed) = [Some(&operation.path), operation.new_path.as_ref()]
            .into_iter()
            .flatten()
            .find(|path| !links.is_empty() && uses_changed_link(path.as_path(), &links))
        {
            return Err(format!(
                "{}: this patch moves or deletes a link that this path goes through. Send the \
                 move or delete first, then the rest as a second patch. No files were modified.",
                changed.display()
            ));
        }
        validate_one_patch_operation(operation, &mut links, &mut moved_from)?;
    }
    Ok(())
}

fn validate_one_patch_operation(
    operation: &PatchOperation,
    links: &mut BTreeMap<PathBuf, bool>,
    moved_from: &mut BTreeMap<PathBuf, Vec<PathBuf>>,
) -> Result<(), String> {
    match operation.kind {
        PatchOperationKind::Update => {
            let moved = moved_from.get(&operation.path).cloned().unwrap_or_default();
            if let Some(refusal) = write_refusal(&operation.path, &moved) {
                return Err(format!(
                    "{}: {refusal} No files were modified.",
                    operation.path.display()
                ));
            }
        }
        PatchOperationKind::Add => {
            let Some(folder) = nearest_existing_dir(&operation.path) else {
                return Ok(());
            };
            let metadata = fs::metadata(&folder).map_err(|error| {
                format!(
                    "{}: cannot inspect the folder {}: {error}. No files were modified.",
                    operation.path.display(),
                    folder.display()
                )
            })?;
            if !folder_writable(&metadata, current_uid()) {
                return Err(format!(
                    "Permission denied: {}. No files were modified.",
                    operation.path.display()
                ));
            }
        }
        PatchOperationKind::Delete => {
            if let Some(refusal) = move_source_refusal(&operation.path) {
                return Err(format!("{refusal}. No files were modified."));
            }
            note_removed_entry(&operation.path, links);
        }
        PatchOperationKind::Move => {
            let Some(new_path) = operation.new_path.as_ref() else {
                return Err(format!(
                    "{}: a move needs a destination. No files were modified.",
                    operation.path.display()
                ));
            };
            if let Some(refusal) = move_source_refusal(&operation.path) {
                return Err(format!("{refusal}. No files were modified."));
            }
            if relative_link_breaks(&operation.path, new_path) {
                return Err(format!(
                    "{}: moving this relative link would break it. No files were modified.",
                    operation.path.display()
                ));
            }
            let source_is_link = entry_path(&operation.path).is_symlink();
            note_removed_entry(&operation.path, links);
            let destination_entry = entry_path(new_path);
            if source_is_link || destination_entry.is_symlink() {
                links.insert(destination_entry, true);
            }
            moved_from
                .entry(new_path.clone())
                .or_default()
                .push(operation.path.clone());
        }
    }
    Ok(())
}

fn note_removed_entry(path: &Path, links: &mut BTreeMap<PathBuf, bool>) {
    let entry = entry_path(path);
    if fs::symlink_metadata(&entry).is_ok_and(|metadata| metadata.file_type().is_symlink())
        && !links.contains_key(&entry)
    {
        links.insert(entry, false);
    }
}

fn relative_link_breaks(source: &Path, target: &Path) -> bool {
    let entry = entry_path(source);
    let Ok(link) = fs::read_link(&entry) else {
        return false;
    };
    if link.is_absolute() {
        return false;
    }
    let Some(source_parent) = entry.parent().map(Path::to_path_buf) else {
        return false;
    };
    let Some(target_parent) = entry_path(target).parent().map(Path::to_path_buf) else {
        return false;
    };
    source_parent.join(&link).exists() && !target_parent.join(&link).exists()
}

/// Create one directory of a patch without inheriting the sticky bit of the
/// folder above it.
pub fn create_patch_directory(path: &Path) -> io::Result<()> {
    fs::create_dir(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let metadata = fs::metadata(path)?;
        let mode = metadata.permissions().mode() & !0o1000;
        fs::set_permissions(path, fs::Permissions::from_mode(mode))?;
    }
    Ok(())
}

fn nearest_existing_dir(path: &Path) -> Option<PathBuf> {
    let mut current = path.parent();
    while let Some(directory) = current {
        if directory.is_dir() {
            return Some(directory.to_path_buf());
        }
        current = directory.parent();
    }
    None
}

#[cfg(unix)]
fn current_uid() -> u32 {
    static UID: OnceLock<u32> = OnceLock::new();
    *UID.get_or_init(|| {
        use std::os::unix::fs::MetadataExt;
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let probe = std::env::temp_dir().join(format!(".hermes-uid-{}-{id}", std::process::id()));
        let opened = OpenOptions::new().write(true).create_new(true).open(&probe);
        let uid = opened
            .ok()
            .and_then(|_| fs::metadata(&probe).ok())
            .map_or(u32::MAX, |metadata| metadata.uid());
        let _ = fs::remove_file(&probe);
        uid
    })
}

#[cfg(not(unix))]
fn current_uid() -> u32 {
    0
}

#[cfg(unix)]
fn replacement_permissions(metadata: &fs::Metadata) -> fs::Permissions {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let mut permissions = metadata.permissions();
    if metadata.uid() != current_uid() {
        permissions.set_mode(metadata.mode() | 0o200);
    }
    permissions
}

#[cfg(not(unix))]
fn replacement_permissions(metadata: &fs::Metadata) -> fs::Permissions {
    metadata.permissions()
}

#[cfg(unix)]
fn folder_writable(metadata: &fs::Metadata, me: u32) -> bool {
    use std::os::unix::fs::MetadataExt;
    let mode = metadata.mode();
    if me == 0 {
        return true;
    }
    if metadata.uid() == me {
        return mode & 0o300 == 0o300;
    }
    mode & 0o003 == 0o003
}

#[cfg(not(unix))]
fn folder_writable(metadata: &fs::Metadata, _me: u32) -> bool {
    !metadata.permissions().readonly()
}

#[cfg(target_os = "linux")]
fn mountinfo_escape(path: &Path) -> String {
    use std::fmt::Write as _;
    use std::os::unix::ffi::OsStrExt;
    let mut escaped = String::new();
    for byte in path.as_os_str().as_bytes() {
        match byte {
            b'\\' | b' ' | b'\t' | b'\n' => {
                let _ = write!(escaped, "\\{:03o}", *byte);
            }
            _ => escaped.push(char::from(*byte)),
        }
    }
    escaped
}

#[cfg(all(unix, target_os = "linux"))]
fn is_read_only_mount(path: &Path) -> bool {
    let resolved = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let Ok(table) = fs::read_to_string("/proc/self/mountinfo") else {
        return false;
    };
    let mut best: Option<(usize, bool)> = None;
    for line in table.lines() {
        let Some((before, _)) = line.split_once(" - ") else {
            continue;
        };
        let fields: Vec<&str> = before.split_whitespace().collect();
        if fields.len() < 6 {
            continue;
        }
        let mount = unescape_mountinfo(fields[4]);
        if !resolved.starts_with(&mount) {
            continue;
        }
        let read_only = fields[5].split(',').any(|option| option == "ro");
        let score = mount.as_os_str().len();
        if best.is_none_or(|(best_score, _)| score >= best_score) {
            best = Some((score, read_only));
        }
    }
    best.is_some_and(|(_, read_only)| read_only)
}

#[cfg(all(unix, target_os = "linux"))]
fn unescape_mountinfo(field: &str) -> PathBuf {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;
    let bytes = field.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0_usize;
    while index < bytes.len() {
        if bytes.get(index) == Some(&b'\\')
            && index + 3 < bytes.len()
            && bytes[index + 1..index + 4].iter().all(u8::is_ascii_digit)
        {
            let value = (bytes[index + 1] - b'0') * 64
                + (bytes[index + 2] - b'0') * 8
                + (bytes[index + 3] - b'0');
            decoded.push(value);
            index += 4;
        } else {
            decoded.push(bytes[index]);
            index += 1;
        }
    }
    PathBuf::from(OsString::from_vec(decoded))
}

#[cfg(all(unix, not(target_os = "linux")))]
fn is_read_only_mount(_path: &Path) -> bool {
    false
}

fn temp_sibling(parent: &Path) -> PathBuf {
    let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
    parent.join(format!(".hermes-tmp.{}.{id}", std::process::id()))
}

fn backup_sibling(parent: &Path) -> PathBuf {
    loop {
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".hermes-bak.{}.{id}", std::process::id()));
        if fs::symlink_metadata(&candidate).is_err() {
            return candidate;
        }
    }
}

fn replace_target_with_temp<F>(
    temp: &Path,
    target: &Path,
    backup: &Path,
    mut rename: F,
) -> Result<(), String>
where
    F: FnMut(&Path, &Path) -> io::Result<()>,
{
    match rename(temp, target) {
        Ok(()) => Ok(()),
        Err(first_error) => {
            if let Err(backup_error) = rename(target, backup) {
                let _ = fs::remove_file(temp);
                return Err(format!(
                    "cannot replace {}: {first_error}; cannot move existing file to backup {}: {backup_error}",
                    target.display(),
                    backup.display()
                ));
            }
            match rename(temp, target) {
                Ok(()) => {
                    let _ = fs::remove_file(backup);
                    Ok(())
                }
                Err(replace_error) => {
                    let restore = rename(backup, target);
                    let _ = fs::remove_file(temp);
                    match restore {
                        Ok(()) => Err(format!(
                            "cannot replace {}: {replace_error}",
                            target.display()
                        )),
                        Err(restore_error) => Err(format!(
                            "cannot replace {}: {replace_error}; cannot restore backup {}: {restore_error}",
                            target.display(),
                            backup.display()
                        )),
                    }
                }
            }
        }
    }
}

/// Write `content` only after the target guard succeeds for `lane`.
///
/// Existing regular files are replaced through a temporary sibling in the same
/// directory and a rename; the temporary file is created private (`0600` on
/// Unix), inherits the existing target's permissions before the rename, and is
/// removed on every failure. The existing target is moved to a sibling backup
/// before a replacement retry so a failed retry never deletes it.
pub fn write_file_checked(path: &Path, content: &[u8], lane: WriteLane) -> Result<PathBuf, String> {
    let target = match lane {
        WriteLane::Native => prepare_native_write_target(path)?,
        WriteLane::Shell => prepare_shell_write_target(path)?,
    };
    let parent = target
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|error| {
        format!(
            "cannot create parent directory {}: {error}",
            parent.display()
        )
    })?;
    let existing_permissions = match fs::metadata(&target) {
        Ok(metadata) => Some(replacement_permissions(&metadata)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => None,
        Err(error) => {
            return Err(format!(
                "cannot inspect write target {}: {error}",
                target.display()
            ));
        }
    };
    let temp = temp_sibling(parent);
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options
        .open(&temp)
        .map_err(|error| format!("cannot create temporary file {}: {error}", temp.display()))?;
    if let Err(error) = file.write_all(content) {
        drop(file);
        let _ = fs::remove_file(&temp);
        return Err(format!(
            "cannot write temporary file {}: {error}",
            temp.display()
        ));
    }
    drop(file);
    if let Some(permissions) = existing_permissions
        && let Err(error) = fs::set_permissions(&temp, permissions)
    {
        let _ = fs::remove_file(&temp);
        return Err(format!(
            "cannot preserve permissions on temporary file {}: {error}",
            temp.display()
        ));
    }
    let backup = backup_sibling(parent);
    replace_target_with_temp(&temp, &target, &backup, |from, to| fs::rename(from, to))?;
    Ok(target)
}

/// Expand a leading tilde using an explicit home directory and separator mode.
///
/// `~` and `~/...` (and `~\...` when `windows` is true) expand through `home`.
/// `~user` forms and missing `home` are left literal, matching `expanduser`
/// fail-closed behavior because no shell runs before the MCP spawn.
#[must_use]
pub fn expand_tilde_with_home(raw: &str, home: Option<&Path>, windows: bool) -> PathBuf {
    let Some(home) = home else {
        return PathBuf::from(raw);
    };
    let Some(after_tilde) = raw.strip_prefix('~') else {
        return PathBuf::from(raw);
    };
    if after_tilde.is_empty() {
        return home.to_path_buf();
    }
    let separator = |character: char| character == '/' || (windows && character == '\\');
    let Some(first) = after_tilde.chars().next() else {
        return home.to_path_buf();
    };
    if !separator(first) {
        return PathBuf::from(raw);
    }
    let rest = &after_tilde[first.len_utf8()..];
    let mut expanded = home.to_path_buf();
    for segment in rest.split(separator).filter(|segment| !segment.is_empty()) {
        expanded.push(segment);
    }
    expanded
}

fn home_directory_from_env() -> Option<PathBuf> {
    if cfg!(windows) {
        if let Some(profile) = std::env::var_os("USERPROFILE").filter(|value| !value.is_empty()) {
            return Some(PathBuf::from(profile));
        }
        let drive = std::env::var_os("HOMEDRIVE")?;
        let path = std::env::var_os("HOMEPATH")?;
        if drive.is_empty() || path.is_empty() {
            return None;
        }
        let mut home = PathBuf::from(drive);
        home.push(path);
        return Some(home);
    }
    std::env::var_os("HOME")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

/// Expand a leading tilde with the current process home directory.
#[must_use]
pub fn expand_tilde_path(raw: &str) -> PathBuf {
    let home = home_directory_from_env();
    expand_tilde_with_home(raw, home.as_deref(), cfg!(windows))
}

/// Resolve a stdio MCP server's configured working directory.
///
/// A missing configured `cwd` keeps the runtime context directory. A configured
/// string expands a leading tilde exactly like the configured `command`.
#[must_use]
pub fn stdio_launch_cwd_with_home(
    configured: Option<&str>,
    fallback_cwd: Option<&Path>,
    home: Option<&Path>,
    windows: bool,
) -> Option<PathBuf> {
    match configured {
        Some(cwd) => Some(expand_tilde_with_home(cwd, home, windows)),
        None => fallback_cwd.map(Path::to_path_buf),
    }
}

/// Resolve a stdio MCP server's configured working directory from the environment.
#[must_use]
pub fn stdio_launch_cwd(configured: Option<&str>, fallback_cwd: Option<&Path>) -> Option<PathBuf> {
    let home = home_directory_from_env();
    stdio_launch_cwd_with_home(configured, fallback_cwd, home.as_deref(), cfg!(windows))
}

/// Git tree entry type used by the skills-hub tree API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GitTreeEntryType {
    /// Regular file blob.
    Blob,
    /// Directory entry carrying no content of its own.
    Tree,
    /// Any other git tree entry kind.
    Other,
}

/// One git-tree entry from a repository path listing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitTreeEntry {
    /// Repository-relative path.
    pub path: String,
    /// Git object type.
    pub entry_type: GitTreeEntryType,
    /// File mode such as `100644`, `120000`, or `040000`.
    pub mode: Option<String>,
}

impl GitTreeEntry {
    /// Construct a regular blob entry.
    #[must_use]
    pub fn blob(path: impl Into<String>, mode: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            entry_type: GitTreeEntryType::Blob,
            mode: Some(mode.into()),
        }
    }

    /// Construct a directory tree entry.
    #[must_use]
    pub fn tree(path: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            entry_type: GitTreeEntryType::Tree,
            mode: Some("040000".to_owned()),
        }
    }
}

/// A tree member below a skill directory prefix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeMember {
    /// Path relative to the skill directory prefix.
    pub rel_path: String,
    /// Full repository path of the entry.
    pub item_path: String,
    /// Whether the entry is a regular file blob rather than a symlink or non-blob.
    pub is_regular_blob: bool,
}

/// Collect tree entries below `prefix`, skipping directory entries.
///
/// Symlinks (`mode 120000`) and non-blob entries remain visible with
/// `is_regular_blob == false`, so a `SKILL.md` link to one is still rejected.
#[must_use]
pub fn tree_members(entries: &[GitTreeEntry], prefix: &str) -> Vec<TreeMember> {
    entries
        .iter()
        .filter(|entry| {
            entry.entry_type != GitTreeEntryType::Tree && entry.path.starts_with(prefix)
        })
        .map(|entry| TreeMember {
            rel_path: entry.path[prefix.len()..].to_owned(),
            item_path: entry.path.clone(),
            is_regular_blob: entry.entry_type == GitTreeEntryType::Blob
                && entry.mode.as_deref() != Some("120000"),
        })
        .collect()
}

/// Whether a bundle path is a dotfile, bytecode, or `__pycache__` entry to skip.
#[must_use]
pub fn skip_bundle_file(rel_path: &str) -> bool {
    let base = rel_path.rsplit('/').next().unwrap_or(rel_path);
    base.starts_with('.')
        || std::path::Path::new(base)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("pyc"))
        || rel_path.split('/').any(|part| part == "__pycache__")
}

/// Normalize and validate a bundle-relative path before touching disk.
///
/// Rejects empty paths, absolute paths, traversal components, backslash
/// separators smuggled past normalization, and colons (Windows drives or NTFS
/// alternate data streams).
pub fn validate_bundle_rel_path(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("unsafe bundle file path: empty path".to_owned());
    }
    let normalized = trimmed.replace('\\', "/");
    let parts: Vec<&str> = normalized
        .split('/')
        .filter(|part| !part.is_empty() && *part != ".")
        .collect();
    if normalized.starts_with('/')
        || parts.is_empty()
        || parts.iter().any(|part| *part == ".." || part.contains(':'))
    {
        return Err(format!("unsafe bundle file path: {raw}"));
    }
    Ok(parts.join("/"))
}

/// A skill bundle failure that must reject the whole download.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SkillBundleError {
    /// A tree path failed relative-path validation.
    #[error("unsafe bundle file path: {0}")]
    UnsafePath(String),
    /// A path referenced by `SKILL.md` is a symlink or other non-regular entry.
    #[error("non-regular referenced file in skill bundle: {0}")]
    SymlinkedReference(String),
}

/// Files fetched for one skill bundle plus non-fatal warnings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillBundleCollection {
    /// Fetched bundle files keyed by normalized relative path.
    pub files: BTreeMap<String, Vec<u8>>,
    /// Warnings for missing or failed support-file fetches.
    pub warnings: Vec<String>,
    /// Whether every regular blob fetch succeeded.
    pub complete: bool,
}

/// Collect a full skill directory from a pinned tree.
///
/// Directory entries are skipped (their files are separate blobs), a
/// `SKILL.md` link to a directory is satisfied when any fetched file sits below
/// it, a referenced symlink rejects the bundle, and a missing referenced path
/// only warns.
pub fn collect_skill_bundle_files<F>(
    entries: &[GitTreeEntry],
    prefix: &str,
    referenced: &[String],
    initial_files: BTreeMap<String, Vec<u8>>,
    mut fetch: F,
) -> Result<SkillBundleCollection, SkillBundleError>
where
    F: FnMut(&str) -> Option<Vec<u8>>,
{
    let mut files = initial_files;
    let mut symlinked = BTreeSet::new();
    let mut warnings = Vec::new();
    let mut complete = true;
    for member in tree_members(entries, prefix) {
        let rel_path = validate_bundle_rel_path(&member.rel_path)
            .map_err(|_| SkillBundleError::UnsafePath(member.item_path.clone()))?;
        if !member.is_regular_blob {
            symlinked.insert(rel_path);
            continue;
        }
        if rel_path == "SKILL.md" || skip_bundle_file(&rel_path) {
            continue;
        }
        if let Some(content) = fetch(&member.item_path) {
            files.insert(rel_path, content);
        } else {
            complete = false;
            warnings.push(format!(
                "Failed to fetch referenced skill support file; continuing without it: {}",
                member.item_path
            ));
        }
    }
    let mut normalized_references = BTreeSet::new();
    for reference in referenced {
        normalized_references.insert(
            validate_bundle_rel_path(reference)
                .map_err(|_| SkillBundleError::UnsafePath(reference.clone()))?,
        );
    }
    for rel_path in normalized_references {
        if symlinked.contains(&rel_path) {
            return Err(SkillBundleError::SymlinkedReference(format!(
                "{prefix}{rel_path}"
            )));
        }
        let directory_prefix = format!("{rel_path}/");
        if !files.contains_key(&rel_path)
            && !files
                .keys()
                .any(|fetched| fetched.starts_with(&directory_prefix))
        {
            warnings.push(format!(
                "Referenced skill support file is missing; continuing without it: {prefix}{rel_path}"
            ));
        }
    }
    Ok(SkillBundleCollection {
        files,
        warnings,
        complete,
    })
}

/// Final path component of a command, splitting both POSIX and Windows separators.
#[must_use]
pub fn command_basename(executable: &str) -> &str {
    executable.rsplit(['/', '\\']).next().unwrap_or(executable)
}

/// Whether the executable or its resolved real path names Podman.
#[must_use]
pub fn is_podman_executable(executable: &str, resolved_executable: Option<&str>) -> bool {
    let is_podman = |path: &str| {
        matches!(
            command_basename(path).to_ascii_lowercase().as_str(),
            "podman" | "podman.exe"
        )
    };
    is_podman(executable) || resolved_executable.is_some_and(is_podman)
}

/// Whether a local rootless Podman launch needs `--userns keep-id`.
///
/// Rootful Podman rejects `keep-id` and Docker already maps `--user` to the host
/// uid. A `docker -> podman` shim is recognized through `resolved_executable`,
/// a user-supplied `--userns` argument wins, and platforms without an effective
/// uid keep the Docker behavior.
#[must_use]
pub fn needs_podman_keep_id(
    executable: &str,
    resolved_executable: Option<&str>,
    extra_args: &[String],
    effective_uid: Option<u32>,
) -> bool {
    if !is_podman_executable(executable, resolved_executable) {
        return false;
    }
    if extra_args.iter().any(|arg| arg.starts_with("--userns")) {
        return false;
    }
    effective_uid.is_some_and(|uid| uid != 0)
}

/// Build the host-user container arguments for a Docker or Podman launch.
#[must_use]
pub fn host_user_args(
    run_as_host_user: bool,
    user_spec: Option<&str>,
    executable: &str,
    resolved_executable: Option<&str>,
    extra_args: &[String],
    effective_uid: Option<u32>,
) -> Vec<String> {
    if !run_as_host_user {
        return Vec::new();
    }
    let Some(user_spec) = user_spec else {
        return Vec::new();
    };
    if needs_podman_keep_id(executable, resolved_executable, extra_args, effective_uid) {
        return vec![
            "--userns".to_owned(),
            "keep-id".to_owned(),
            "--user".to_owned(),
            user_spec.to_owned(),
        ];
    }
    vec!["--user".to_owned(), user_spec.to_owned()]
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn write_file_on_directory_names_it_in_both_lanes_and_leaves_it_untouched() {
        let temp = tempdir().unwrap();
        let directory = temp.path().join("adir");
        fs::create_dir(&directory).unwrap();
        for lane in [WriteLane::Native, WriteLane::Shell] {
            let error = write_file_checked(&directory, b"x\n", lane).unwrap_err();
            assert!(
                error.contains(&format!("{} {DIRECTORY_TARGET_ERROR}", directory.display())),
                "{error}"
            );
            assert!(fs::read_dir(&directory).unwrap().next().is_none());
            let guard_error = match lane {
                WriteLane::Native => prepare_native_write_target(&directory).unwrap_err(),
                WriteLane::Shell => prepare_shell_write_target(&directory).unwrap_err(),
            };
            assert!(guard_error.contains(DIRECTORY_TARGET_ERROR));
        }
        let target = temp.path().join("file.txt");
        write_file_checked(&target, b"hello\n", WriteLane::Native).unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"hello\n");
        write_file_checked(&target, b"updated\n", WriteLane::Shell).unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"updated\n");
    }

    #[test]
    fn write_file_refuses_an_existing_read_only_target_in_both_lanes() {
        let temp = tempdir().unwrap();
        let target = temp.path().join("locked.txt");
        fs::write(&target, b"original\n").unwrap();
        let mut permissions = fs::metadata(&target).unwrap().permissions();
        permissions.set_readonly(true);
        fs::set_permissions(&target, permissions).unwrap();
        assert!(is_read_only_target(&target));
        for lane in [WriteLane::Native, WriteLane::Shell] {
            let error = write_file_checked(&target, b"changed\n", lane).unwrap_err();
            assert!(error.contains("Permission denied"), "{error}");
            assert_eq!(fs::read(&target).unwrap(), b"original\n");
            let guard_error = match lane {
                WriteLane::Native => prepare_native_write_target(&target).unwrap_err(),
                WriteLane::Shell => prepare_shell_write_target(&target).unwrap_err(),
            };
            assert!(guard_error.contains("Permission denied"), "{guard_error}");
        }
        // A missing target is not read-only: creating it is allowed.
        let fresh = temp.path().join("fresh.txt");
        assert!(!is_read_only_target(&fresh));
        write_file_checked(&fresh, b"fresh\n", WriteLane::Native).unwrap();
        assert_eq!(fs::read(&fresh).unwrap(), b"fresh\n");
    }

    #[cfg(unix)]
    #[test]
    fn write_file_checked_preserves_private_target_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let temp = tempdir().unwrap();
        let target = temp.path().join("secret.env");
        fs::write(&target, b"old\n").unwrap();
        fs::set_permissions(&target, fs::Permissions::from_mode(0o600)).unwrap();
        for lane in [WriteLane::Native, WriteLane::Shell] {
            write_file_checked(&target, b"new\n", lane).unwrap();
            assert_eq!(fs::read(&target).unwrap(), b"new\n");
            assert_eq!(
                fs::metadata(&target).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        let fresh = temp.path().join("fresh.env");
        write_file_checked(&fresh, b"fresh\n", WriteLane::Native).unwrap();
        assert_eq!(
            fs::metadata(&fresh).unwrap().permissions().mode() & 0o077,
            0
        );
    }

    #[test]
    fn replacement_failure_restores_original_target_and_removes_temp() {
        let temp = tempdir().unwrap();
        let target = temp.path().join("target.txt");
        fs::write(&target, b"original\n").unwrap();
        let staging = temp.path().join("new-temp");
        fs::write(&staging, b"updated\n").unwrap();
        let backup = temp.path().join("backup");
        let result = replace_target_with_temp(&staging, &target, &backup, |from, to| {
            if from == staging.as_path() {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "simulated replacement failure",
                ));
            }
            fs::rename(from, to)
        });
        assert!(result.is_err());
        assert_eq!(fs::read(&target).unwrap(), b"original\n");
        assert!(!staging.exists());
        assert!(!backup.exists());
    }

    #[cfg(unix)]
    #[test]
    fn write_file_symlink_to_directory_names_resolved_directory() {
        use std::os::unix::fs::symlink;

        let temp = tempdir().unwrap();
        let directory = temp.path().join("adir");
        fs::create_dir(&directory).unwrap();
        let link = temp.path().join("link");
        symlink(&directory, &link).unwrap();
        for lane in [WriteLane::Native, WriteLane::Shell] {
            let error = prepare_write_target(&link).unwrap_err();
            assert!(error.ends_with(DIRECTORY_TARGET_ERROR), "{error}");
            assert!(!error.contains("link is a directory"), "{error}");
            assert!(error.contains("adir"), "{error}");
            assert!(write_file_checked(&link, b"x", lane).is_err());
        }
        assert!(fs::read_dir(&directory).unwrap().next().is_none());
    }

    #[test]
    fn stdio_cwd_expands_leading_tilde_and_keeps_absolute_and_user_paths() {
        let home = Path::new("/home/fixture");
        let home_work = home.join("work");
        let home_nested = home.join("nested").join("dir");
        assert_eq!(
            expand_tilde_with_home("~/work", Some(home), false),
            home_work
        );
        assert_eq!(
            expand_tilde_with_home("~", Some(home), false),
            home.to_path_buf()
        );
        assert_eq!(
            expand_tilde_with_home("~/nested/dir", Some(home), false),
            home_nested
        );
        assert_eq!(
            expand_tilde_with_home("/elsewhere/work", Some(home), false),
            PathBuf::from("/elsewhere/work")
        );
        assert_eq!(
            expand_tilde_with_home("~other/work", Some(home), false),
            PathBuf::from("~other/work")
        );
        assert_eq!(
            expand_tilde_with_home("~/work", None, false),
            PathBuf::from("~/work")
        );
        assert_eq!(
            expand_tilde_with_home("~\\work", Some(home), true),
            home.join("work")
        );
        assert_eq!(
            expand_tilde_with_home("~\\work", Some(home), false),
            PathBuf::from("~\\work")
        );
        assert_eq!(
            stdio_launch_cwd_with_home(None, Some(Path::new("/runtime/cwd")), Some(home), false),
            Some(PathBuf::from("/runtime/cwd"))
        );
        assert_eq!(
            stdio_launch_cwd_with_home(
                Some("~/work"),
                Some(Path::new("/runtime/cwd")),
                Some(home),
                false
            ),
            Some(home.join("work"))
        );
        assert_eq!(
            stdio_launch_cwd_with_home(None, None, Some(home), false),
            None
        );
        assert_eq!(command_basename(r"C:\tools\docker.exe"), "docker.exe");
        let absolute = std::env::temp_dir().join("hermes-absolute-cwd");
        let absolute_text = absolute.to_string_lossy().into_owned();
        assert_eq!(stdio_launch_cwd(Some(&absolute_text), None), Some(absolute));
    }

    fn skill_entries() -> Vec<GitTreeEntry> {
        vec![
            GitTreeEntry::blob("skill/SKILL.md", "100644"),
            GitTreeEntry::tree("skill/references"),
            GitTreeEntry::tree("skill/references/engines"),
            GitTreeEntry::blob("skill/references/engines/unity.md", "100644"),
            GitTreeEntry::blob("skill/.hidden", "100644"),
        ]
    }

    #[test]
    fn tree_members_skip_directories_and_form_directory_link_is_satisfied() {
        let entries = skill_entries();
        let members = tree_members(&entries, "skill/");
        assert!(members.iter().all(|member| member.rel_path != "references"));
        assert!(members.iter().any(
            |member| member.rel_path == "references/engines/unity.md" && member.is_regular_blob
        ));
        let mut initial = BTreeMap::new();
        initial.insert("SKILL.md".to_owned(), b"skill".to_vec());
        let collection = collect_skill_bundle_files(
            &entries,
            "skill/",
            &["references/engines/".to_owned()],
            initial,
            |path| Some(format!("content-of-{path}").into_bytes()),
        )
        .unwrap();
        assert_eq!(
            collection.files.keys().cloned().collect::<Vec<_>>(),
            vec![
                "SKILL.md".to_owned(),
                "references/engines/unity.md".to_owned()
            ]
        );
        assert!(collection.warnings.is_empty());
        assert!(collection.complete);
    }

    #[test]
    fn referenced_symlink_still_rejects_and_missing_reference_only_warns() {
        let entries = vec![
            GitTreeEntry::blob("skill/SKILL.md", "100644"),
            GitTreeEntry::blob("skill/references/escape", "120000"),
            GitTreeEntry::blob("skill/references/ok.md", "100644"),
        ];
        let error = collect_skill_bundle_files(
            &entries,
            "skill/",
            &["references/escape".to_owned()],
            BTreeMap::new(),
            |_| Some(b"x".to_vec()),
        )
        .unwrap_err();
        assert!(matches!(&error, SkillBundleError::SymlinkedReference(_)));
        assert!(error.to_string().contains("references/escape"));

        let collection = collect_skill_bundle_files(
            &entries,
            "skill/",
            &["references/missing.md".to_owned()],
            BTreeMap::new(),
            |_| Some(b"x".to_vec()),
        )
        .unwrap();
        assert_eq!(collection.warnings.len(), 1);
        assert!(collection.warnings[0].contains("references/missing.md"));
        assert!(collection.files.contains_key("references/ok.md"));
    }

    #[test]
    fn referenced_symlink_is_rejected_after_path_normalization() {
        let entries = vec![
            GitTreeEntry::blob("skill/SKILL.md", "100644"),
            GitTreeEntry::blob("skill/./link", "120000"),
            GitTreeEntry::blob("skill/dir\\link", "120000"),
        ];
        for reference in ["./link", "link", "dir\\link", "dir/link"] {
            let error = collect_skill_bundle_files(
                &entries,
                "skill/",
                &[reference.to_owned()],
                BTreeMap::new(),
                |_| Some(b"x".to_vec()),
            )
            .unwrap_err();
            assert!(
                matches!(&error, SkillBundleError::SymlinkedReference(_)),
                "{reference} -> {error}"
            );
        }
    }

    #[test]
    fn unsafe_bundle_paths_reject_whole_bundle_and_dotfiles_are_skipped() {
        let entries = vec![
            GitTreeEntry::blob("skill/SKILL.md", "100644"),
            GitTreeEntry::blob("skill/../escape.md", "100644"),
        ];
        let error = collect_skill_bundle_files(&entries, "skill/", &[], BTreeMap::new(), |_| {
            Some(b"x".to_vec())
        })
        .unwrap_err();
        assert!(matches!(&error, SkillBundleError::UnsafePath(_)));
        assert!(validate_bundle_rel_path("references/ok.md").is_ok());
        assert_eq!(
            validate_bundle_rel_path("references/ok.md").unwrap(),
            "references/ok.md"
        );
        assert_eq!(
            validate_bundle_rel_path("references\\ok.md").unwrap(),
            "references/ok.md"
        );
        assert!(validate_bundle_rel_path("").is_err());
        assert!(validate_bundle_rel_path("/abs").is_err());
        assert!(validate_bundle_rel_path("a/../b").is_err());
        assert!(validate_bundle_rel_path("a/b:c").is_err());
        assert!(validate_bundle_rel_path("C:/drive").is_err());
        assert!(skip_bundle_file(".env"));
        assert!(skip_bundle_file("__pycache__/x.py"));
        assert!(skip_bundle_file("x.pyc"));
        assert!(!skip_bundle_file("scripts/run.sh"));
    }

    #[test]
    fn rootless_podman_keeps_host_uid_and_other_runtimes_stay_unchanged() {
        let cases = [
            (
                "/usr/bin/podman",
                None,
                Vec::<String>::new(),
                Some(1000),
                true,
            ),
            ("/usr/bin/podman", None, Vec::new(), Some(0), false),
            ("/usr/bin/docker", None, Vec::new(), Some(1000), false),
            (
                "/usr/bin/podman",
                None,
                vec!["--userns=auto".to_owned()],
                Some(1000),
                false,
            ),
            (
                "/usr/bin/podman",
                None,
                vec!["--userns".to_owned(), "host".to_owned()],
                Some(1000),
                false,
            ),
            (
                "/usr/local/bin/docker",
                Some("/usr/bin/podman"),
                Vec::new(),
                Some(1000),
                true,
            ),
            (r"C:\tools\PODMAN.EXE", None, Vec::new(), Some(1000), true),
            ("/usr/bin/podman", None, Vec::new(), None, false),
        ];
        for (executable, resolved, extra, uid, expected) in cases {
            assert_eq!(
                needs_podman_keep_id(executable, resolved, &extra, uid),
                expected,
                "{executable} {extra:?} {uid:?}"
            );
        }
        assert_eq!(
            host_user_args(
                true,
                Some("1234:5678"),
                "/usr/bin/podman",
                None,
                &[],
                Some(1000)
            ),
            vec![
                "--userns".to_owned(),
                "keep-id".to_owned(),
                "--user".to_owned(),
                "1234:5678".to_owned()
            ]
        );
        assert_eq!(
            host_user_args(
                true,
                Some("1234:5678"),
                "/usr/bin/docker",
                None,
                &[],
                Some(1000)
            ),
            vec!["--user".to_owned(), "1234:5678".to_owned()]
        );
        assert!(
            host_user_args(
                false,
                Some("1234:5678"),
                "/usr/bin/podman",
                None,
                &[],
                Some(1000)
            )
            .is_empty()
        );
        assert!(host_user_args(true, None, "/usr/bin/podman", None, &[], Some(1000)).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn a_read_only_refusal_names_the_file_and_the_way_out() {
        use std::os::unix::fs::PermissionsExt;
        let temp = tempdir().unwrap();
        let locked = temp.path().join("locked.txt");
        fs::write(&locked, "old\n").unwrap();
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o444)).unwrap();
        let refusal = write_refusal(&locked, &[]).unwrap();
        let locked_text = locked.display().to_string();
        assert!(refusal.contains(&locked_text), "{refusal}");
        assert!(refusal.contains(READ_ONLY_TARGET_ERROR), "{refusal}");
        assert!(refusal.contains("chmod u+w"), "{refusal}");
        assert!(is_read_only_target(&locked));
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o644)).unwrap();
        assert_eq!(write_refusal(&locked, &[]), None);
        assert!(!is_read_only_target(&locked));
    }

    #[cfg(unix)]
    #[test]
    fn a_patch_cannot_continue_through_a_link_it_moves() {
        use std::os::unix::fs::symlink;
        let temp = tempdir().unwrap();
        fs::create_dir(temp.path().join("a")).unwrap();
        fs::create_dir(temp.path().join("b")).unwrap();
        fs::write(temp.path().join("a/target"), "old\n").unwrap();
        fs::write(temp.path().join("b/target"), "old\n").unwrap();
        symlink("target", temp.path().join("a/link")).unwrap();
        let source = temp.path().join("a/link");
        let destination = temp.path().join("b/link");
        let operations = [
            PatchOperation::move_to(source.as_path(), destination.as_path()),
            PatchOperation::update(destination.as_path()),
        ];
        let error = validate_patch_operations(&operations).unwrap_err();
        assert!(error.contains("moves or deletes a link"), "{error}");
        assert!(error.contains("No files were modified"), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn moving_a_relative_link_that_would_break_is_refused() {
        use std::os::unix::fs::symlink;
        let temp = tempdir().unwrap();
        fs::create_dir(temp.path().join("a")).unwrap();
        fs::create_dir(temp.path().join("b")).unwrap();
        fs::write(temp.path().join("a/target"), "old\n").unwrap();
        symlink("target", temp.path().join("a/link")).unwrap();
        let source = temp.path().join("a/link");
        let destination = temp.path().join("b/link");
        let error = validate_patch_operations(&[PatchOperation::move_to(
            source.as_path(),
            destination.as_path(),
        )])
        .unwrap_err();
        assert!(error.contains("relative link would break"), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn a_patch_folder_does_not_take_the_sticky_bit_above_it() {
        use std::os::unix::fs::PermissionsExt;
        let temp = tempdir().unwrap();
        let shared = temp.path().join("shared");
        fs::create_dir(&shared).unwrap();
        fs::set_permissions(&shared, fs::Permissions::from_mode(0o1777)).unwrap();
        let created = shared.join("new");
        create_patch_directory(&created).unwrap();
        let mode = fs::metadata(&created).unwrap().permissions().mode();
        assert_eq!(mode & 0o1000, 0);
        assert_eq!(mode & 0o300, 0o300);
    }

    #[cfg(unix)]
    #[test]
    fn a_link_the_patch_placed_is_followed_to_the_changed_entry() {
        let mut links = BTreeMap::new();
        links.insert(PathBuf::from("/tmp/link"), true);
        assert!(uses_changed_link(Path::new("/tmp/link/deep/file"), &links));
        assert!(!uses_changed_link(Path::new("/tmp/other"), &links));
        links.insert(PathBuf::from("/tmp/gone"), false);
        assert!(!uses_changed_link(Path::new("/tmp/gone"), &links));
    }

    #[test]
    fn a_temp_path_is_not_a_mount_point() {
        let temp = tempdir().unwrap();
        assert!(!is_mount_point(temp.path()));
    }
}
