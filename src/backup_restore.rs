//! Restore rules for saved tool results in a Hermes home.
//!
//! A tool result that overflowed its inline budget is stored under a home's
//! `cache/spillover/` or `cache/pruned/` directory, and the conversation row
//! that produced it names the file by path. Those two directories are user
//! data even though they live under `cache/`: a backup keeps them and a
//! restore must publish them, while every other cache entry is regenerable.
//!
//! The files belong to the home whose `state.db` names them. A database that
//! already exists on the target and was not replaced by this restore must
//! never receive another home's outputs, so saved results are deferred until
//! every ordinary archive member, including `state.db`, has been published.
//! A busy home can hold more than a hundred thousand saved results; flushing
//! each one individually makes a restore take most of an hour, so the file
//! flush is skipped for them while the archive still carries every byte.
//!
//! The CLI `backup create` handler collects saved results with
//! [`collect_saved_results`], and `backup restore` publishes bundle members
//! through [`restore_members`].

use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind, Write};
use std::path::{Component, Path, PathBuf};

use hermes_core::{HermesError, HermesResult, SessionId};

use crate::backup_results::SAVED_TOOL_RESULTS;

/// Root-level cache directory holding saved tool results and regenerable state.
const CACHE_DIR: &str = "cache";
/// Directory holding named profile homes below the Hermes root.
const PROFILES_DIR: &str = "profiles";
/// Conversation database at the root of each home.
const STATE_DB: &str = "state.db";
/// Shared conversation database at the root of the Hermes home.
const SHARED_STATE_DB: &str = "shared-state.db";
/// Upper bound for one saved result accepted by the restore helper (64 MiB).
pub(crate) const MAX_SAVED_RESULT_BYTES: usize = 64 * 1024 * 1024;
/// Generous upper bound for one ordinary archive member such as `state.db` (1 GiB).
const MAX_ORDINARY_MEMBER_BYTES: usize = 1024 * 1024 * 1024;
/// Maximum number of members one restore accepts.
pub(crate) const MAX_RESTORE_MEMBERS: usize = 250_000;
/// Maximum aggregate bytes one restore accepts.
pub(crate) const MAX_TOTAL_RESTORE_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Aggregate limits for one restore operation.
#[derive(Debug, Clone, Copy)]
struct RestoreLimits {
    members: usize,
    total_bytes: usize,
    saved_result_bytes: usize,
    ordinary_member_bytes: usize,
}

impl Default for RestoreLimits {
    fn default() -> Self {
        Self {
            members: MAX_RESTORE_MEMBERS,
            total_bytes: MAX_TOTAL_RESTORE_BYTES,
            saved_result_bytes: MAX_SAVED_RESULT_BYTES,
            ordinary_member_bytes: MAX_ORDINARY_MEMBER_BYTES,
        }
    }
}

/// One archive member to publish into a home.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RestoreMember {
    /// Archive-relative path, always written with `/` separators.
    pub(crate) rel: String,
    /// Raw member bytes.
    pub(crate) content: Vec<u8>,
}

/// The outcome of one restore, in publication order.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct RestoreReport {
    /// Members written to the target home.
    pub(crate) published: Vec<String>,
    /// Members left out because a retained database already owns that home's results.
    pub(crate) skipped: Vec<String>,
}

/// One saved tool result located in a home for an archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SavedResultFile {
    /// Archive-relative path, always written with `/` separators.
    pub(crate) rel: String,
    /// Host path of the validated regular file.
    pub(crate) path: PathBuf,
    /// File length in bytes.
    pub(crate) len: u64,
}

/// A home's restored database paths, used to keep saved results with their owner.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct ResultRestore {
    root: PathBuf,
    restored: BTreeSet<PathBuf>,
}

impl ResultRestore {
    /// Track publications into `root`.
    pub(crate) fn new(root: &Path) -> Self {
        Self {
            root: root.to_path_buf(),
            restored: BTreeSet::new(),
        }
    }

    /// Record that `target` was published by this restore.
    pub(crate) fn mark_restored(&mut self, target: &Path) {
        self.restored.insert(canonical_or_owned(target));
    }

    /// Whether a saved result at `parts` must be left alone.
    ///
    /// The owning home's `state.db` already exists and this restore did not
    /// replace it, so those result files belong to the database that is still
    /// there. A missing database cannot own anything, so its results import.
    pub(crate) fn keep_existing(&self, parts: &[String]) -> bool {
        let Some(home) = result_home(parts) else {
            return false;
        };
        let database = home_database(&self.root, home);
        let Some(key) = canonical_existing(&database) else {
            return false;
        };
        !self.restored.contains(&key)
    }
}

/// Split an archive member into safe path components.
///
/// Absolute spellings, Windows drive prefixes, `..`, control characters, and
/// empty names are refused. Both separator styles are folded to `/` first so a
/// Windows-authored archive cannot smuggle a component past the parse.
pub(crate) fn normalize_archive_parts(member: &str) -> HermesResult<Vec<String>> {
    let normalized = member.replace('\\', "/");
    if normalized.is_empty() || normalized.starts_with('/') || has_windows_drive_prefix(member) {
        return Err(unsafe_archive_member(member));
    }
    let mut parts = Vec::new();
    for part in normalized.split('/') {
        if part.is_empty() || part == "." {
            continue;
        }
        if part == ".." || part.chars().any(char::is_control) || has_windows_drive_prefix(part) {
            return Err(unsafe_archive_member(member));
        }
        parts.push(part.to_owned());
    }
    if parts.is_empty() {
        return Err(unsafe_archive_member(member));
    }
    Ok(parts)
}

/// The home (as archive parts, `()` for the root) a saved tool result belongs to.
///
/// Returns `None` for every other member, which is what keeps ordinary import
/// publication order untouched.
pub(crate) fn result_home(parts: &[String]) -> Option<&[String]> {
    let start = if parts
        .first()
        .is_some_and(|part| part.as_str() == PROFILES_DIR)
    {
        2
    } else {
        0
    };
    let home = parts.get(start..)?;
    if home.len() >= 3
        && home[0].as_str() == CACHE_DIR
        && SAVED_TOOL_RESULTS.contains(&home[1].as_str())
    {
        parts.get(..start)
    } else {
        None
    }
}

/// Whether a backup skips this member because it is regenerable cache state.
///
/// Delivered media, citation evidence, and the two saved-result directories
/// are kept; every other cache subdirectory is rebuildable.
#[cfg(test)]
pub(crate) fn backup_skips_cache_member(parts: &[String]) -> bool {
    let home = home_relative(parts);
    home.len() >= 2 && home[0].as_str() == CACHE_DIR && !kept_cache_subdir(home[1].as_str())
}

/// Whether an import skips this member as host runtime state.
///
/// Only the saved-result directories survive; every other `cache/` member is
/// left out, including one an older archive shipped before these rules.
pub(crate) fn import_skips_cache_member(parts: &[String]) -> bool {
    home_relative(parts)
        .first()
        .is_some_and(|part| part.as_str() == CACHE_DIR)
        && result_home(parts).is_none()
}

/// Whether a keep-host transfer leaves this member in place.
///
/// The whole cache is retained because stored tool results can belong to
/// databases the transfer keeps; the pairing rules decide what may overwrite.
#[cfg(test)]
pub(crate) fn keep_host_retains_cache_member(parts: &[String]) -> bool {
    home_relative(parts)
        .first()
        .is_some_and(|part| part.as_str() == CACHE_DIR)
}

/// Whether restoring `target` should flush the file before publishing it.
///
/// Saved tool results are not flushed one by one: a home holds them by the
/// hundred thousand, a flush each turns their restore into most of an hour,
/// and the archive still has them.
pub(crate) fn restore_requires_flush(target: &Path) -> bool {
    !is_saved_result_target(target)
}

/// Publish archive members into `root`, pairing saved results with their database.
///
/// Ordinary members keep the archive's original order; saved results move
/// behind all of them so `state.db` is published first. A retained database
/// keeps its own result files, and symlinked destinations or path escapes are
/// refused.
pub(crate) fn restore_members(
    root: &Path,
    members: &[RestoreMember],
) -> HermesResult<RestoreReport> {
    let mut flush = |file: &mut File| file.sync_all();
    restore_members_with(root, members, &mut flush)
}

/// [`restore_members`] with an injectable flush step.
///
/// The callback runs only for members [`restore_requires_flush`] selects, so
/// callers and tests can observe the per-member flush policy without forcing a
/// disk sync for every saved result.
pub(crate) fn restore_members_with<F>(
    root: &Path,
    members: &[RestoreMember],
    flush: &mut F,
) -> HermesResult<RestoreReport>
where
    F: FnMut(&mut File) -> io::Result<()>,
{
    restore_members_with_limits(root, members, RestoreLimits::default(), flush)
}

/// [`restore_members_with`] with explicit aggregate limits, for focused tests.
fn restore_members_with_limits<F>(
    root: &Path,
    members: &[RestoreMember],
    limits: RestoreLimits,
    flush: &mut F,
) -> HermesResult<RestoreReport>
where
    F: FnMut(&mut File) -> io::Result<()>,
{
    if members.len() > limits.members {
        return Err(HermesError::Validation(format!(
            "restore exceeds the {}-member cap",
            limits.members
        )));
    }
    let root = canonical_home_root(root)?;
    let mut total_bytes = 0_usize;
    let mut prepared: Vec<(Vec<String>, &RestoreMember)> = Vec::with_capacity(members.len());
    for member in members {
        let parts = normalize_archive_parts(&member.rel)?;
        let is_saved_result = result_home(&parts).is_some();
        let (limit, label) = if is_saved_result {
            (limits.saved_result_bytes, "saved-result")
        } else {
            (limits.ordinary_member_bytes, "ordinary member")
        };
        if member.content.len() > limit {
            return Err(HermesError::Validation(format!(
                "restore {label} '{}' exceeds the {limit}-byte cap",
                member.rel
            )));
        }
        total_bytes = total_bytes
            .checked_add(member.content.len())
            .ok_or_else(|| HermesError::Validation("restore size overflow".to_owned()))?;
        if total_bytes > limits.total_bytes {
            return Err(HermesError::Validation(format!(
                "restore exceeds the {}-byte aggregate cap",
                limits.total_bytes
            )));
        }
        prepared.push((parts, member));
    }
    // Saved results only are deferred; every other member keeps its archive
    // order, and `sort_by_key` is stable.
    prepared.sort_by_key(|(parts, _)| restore_rank(parts));

    let mut results = ResultRestore::new(&root);
    let mut report = RestoreReport::default();
    for (parts, member) in prepared {
        if import_skips_cache_member(&parts) || results.keep_existing(&parts) {
            report.skipped.push(member.rel.clone());
            continue;
        }
        let target = safe_restore_target(&root, &parts)?;
        let published = write_restore_member(&root, &target, &member.content, &mut *flush)?;
        if is_home_database(&parts) {
            results.mark_restored(&published);
        }
        report.published.push(member.rel.clone());
    }
    Ok(report)
}

/// Locate every saved tool result in the root home and each named profile home.
///
/// The returned entries carry archive-relative paths and validated host paths,
/// sorted for deterministic archives; callers open each file only when they
/// need its bytes. One session directory is accepted below `pruned`. Linked
/// result files and profiles are skipped; a linked result directory fails
/// closed. A per-file cap keeps one oversized result from exhausting memory.
pub(crate) fn collect_saved_results(root: &Path) -> HermesResult<Vec<SavedResultFile>> {
    let root = canonical_home_root(root)?;
    let mut collected = Vec::new();
    for (prefix, home) in home_roots(&root)? {
        let cache = home.join(CACHE_DIR);
        let cache_metadata = match fs::symlink_metadata(&cache) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        if cache_metadata.file_type().is_symlink() {
            return Err(HermesError::Security(format!(
                "refusing symlink cache directory: {}",
                cache.display()
            )));
        }
        if !cache_metadata.is_dir() {
            continue;
        }
        for subdir in SAVED_TOOL_RESULTS {
            let directory = cache.join(subdir);
            let metadata = match fs::symlink_metadata(&directory) {
                Ok(metadata) => metadata,
                Err(error) if error.kind() == ErrorKind::NotFound => continue,
                Err(error) => return Err(error.into()),
            };
            if metadata.file_type().is_symlink() {
                return Err(HermesError::Security(format!(
                    "refusing symlink saved-result directory: {}",
                    directory.display()
                )));
            }
            if !metadata.is_dir() {
                continue;
            }
            let archive_prefix = if prefix.is_empty() {
                format!("{CACHE_DIR}/{subdir}")
            } else {
                format!("{prefix}/{CACHE_DIR}/{subdir}")
            };
            collect_saved_result_entries(
                &directory,
                &archive_prefix,
                subdir == "pruned",
                &mut collected,
            )?;
        }
    }
    collected.sort_by_key(|file| file.rel.clone());
    Ok(collected)
}

/// Collect regular files below one saved-result directory, with at most one
/// session level below `pruned`. Directory entries are never followed as links.
fn collect_saved_result_entries(
    directory: &Path,
    archive_prefix: &str,
    allow_session: bool,
    collected: &mut Vec<SavedResultFile>,
) -> HermesResult<()> {
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let raw_name = entry.file_name();
        let Some(name) = raw_name.to_str() else {
            continue;
        };
        if !is_safe_component(name) {
            continue;
        }
        let file_type = entry.file_type()?;
        if file_type.is_symlink() {
            continue;
        }
        let path = entry.path();
        if file_type.is_dir() {
            if allow_session {
                let nested_relative = format!("{archive_prefix}/{name}");
                collect_saved_result_entries(&path, &nested_relative, false, collected)?;
            }
            continue;
        }
        if !file_type.is_file() {
            continue;
        }
        let Some((_file, opened)) =
            hermes_core::paths::open_regular_nofollow(&path, "saved tool result", false)?
        else {
            continue;
        };
        if opened.len() > u64::try_from(MAX_SAVED_RESULT_BYTES).unwrap_or(u64::MAX) {
            return Err(HermesError::Validation(format!(
                "saved tool result '{}' exceeds the {MAX_SAVED_RESULT_BYTES}-byte cap",
                path.display()
            )));
        }
        collected.push(SavedResultFile {
            rel: format!("{archive_prefix}/{name}"),
            path,
            len: opened.len(),
        });
    }
    Ok(())
}

/// Whether a path is inside one of the kept cache subdirectories.
#[cfg(test)]
fn kept_cache_subdir(name: &str) -> bool {
    matches!(
        name,
        "images" | "audio" | "videos" | "documents" | "screenshots" | "citations" | "generated"
    ) || SAVED_TOOL_RESULTS.contains(&name)
}

/// A home-relative view of archive parts, with the `profiles/<name>` prefix removed.
fn home_relative(parts: &[String]) -> &[String] {
    if parts.len() >= 3 && parts[0].as_str() == PROFILES_DIR {
        &parts[2..]
    } else {
        parts
    }
}

/// The owning home's database path.
fn home_database(root: &Path, home: &[String]) -> PathBuf {
    let mut database = root.to_path_buf();
    for part in home {
        database.push(part.as_str());
    }
    database.push(STATE_DB);
    database
}

/// Whether this archive member is a home's conversation database.
fn is_home_database(parts: &[String]) -> bool {
    let Some(name) = parts.last() else {
        return false;
    };
    if name.as_str() != STATE_DB && name.as_str() != SHARED_STATE_DB {
        return false;
    }
    parts.len() == 1 || (parts.len() == 3 && parts[0].as_str() == PROFILES_DIR)
}

/// Stable sort rank: ordinary members first, saved results last.
fn restore_rank(parts: &[String]) -> u8 {
    u8::from(result_home(parts).is_some())
}

/// Whether `target` names a saved tool result below a home's cache.
fn is_saved_result_target(target: &Path) -> bool {
    let Some(parent) = target.parent() else {
        return false;
    };
    let Some(grandparent) = parent.parent() else {
        return false;
    };
    let parent_name = parent.file_name().and_then(|name| name.to_str());
    let grandparent_name = grandparent.file_name().and_then(|name| name.to_str());
    if parent_name.is_some_and(|name| SAVED_TOOL_RESULTS.contains(&name))
        && grandparent_name == Some(CACHE_DIR)
    {
        return true;
    }
    grandparent_name == Some("pruned")
        && grandparent
            .parent()
            .and_then(Path::file_name)
            .and_then(|name| name.to_str())
            == Some(CACHE_DIR)
}

/// Resolve and validate the home root shared by restore and collection.
fn canonical_home_root(root: &Path) -> HermesResult<PathBuf> {
    let metadata = fs::symlink_metadata(root)?;
    if metadata.file_type().is_symlink() {
        return Err(HermesError::Security(
            "refusing symlink Hermes home root".to_owned(),
        ));
    }
    if !metadata.is_dir() {
        return Err(HermesError::Validation(
            "Hermes home root is not a directory".to_owned(),
        ));
    }
    fs::canonicalize(root).map_err(HermesError::Io)
}

/// The root home and every named profile home, with their archive prefixes.
fn home_roots(root: &Path) -> HermesResult<Vec<(String, PathBuf)>> {
    let mut homes = vec![(String::new(), root.to_path_buf())];
    let profiles = root.join(PROFILES_DIR);
    let metadata = match fs::symlink_metadata(&profiles) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(homes),
        Err(error) => return Err(error.into()),
    };
    if metadata.file_type().is_symlink() {
        return Err(HermesError::Security(format!(
            "refusing symlink profiles directory: {}",
            profiles.display()
        )));
    }
    if !metadata.is_dir() {
        return Ok(homes);
    }
    let mut names = Vec::new();
    for entry in fs::read_dir(&profiles)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        if file_type.is_symlink() || !file_type.is_dir() {
            continue;
        }
        let raw_name = entry.file_name();
        let Some(name) = raw_name.to_str() else {
            continue;
        };
        if !is_safe_component(name) {
            continue;
        }
        names.push(name.to_owned());
    }
    names.sort();
    for name in names {
        let home = root.join(PROFILES_DIR).join(name.as_str());
        homes.push((format!("{PROFILES_DIR}/{name}"), home));
    }
    Ok(homes)
}

/// Build the lexical target for one member under the canonical home root.
fn safe_restore_target(root: &Path, parts: &[String]) -> HermesResult<PathBuf> {
    let mut target = root.to_path_buf();
    for part in parts {
        if !is_safe_component(part) {
            return Err(HermesError::Security(format!(
                "unsafe restore member component: {part}"
            )));
        }
        target.push(part.as_str());
    }
    if target.as_path() == root || !target.starts_with(root) {
        return Err(HermesError::Security(
            "restore member escapes the Hermes home".to_owned(),
        ));
    }
    Ok(target)
}

/// Create every missing directory between `root` and `parent` without following links.
fn ensure_restore_parent(root: &Path, parent: &Path) -> HermesResult<()> {
    let relative = parent
        .strip_prefix(root)
        .map_err(|_| HermesError::Security("restore parent escapes the Hermes home".to_owned()))?;
    let mut cursor = root.to_path_buf();
    for component in relative.components() {
        let Component::Normal(part) = component else {
            return Err(HermesError::Security(
                "restore parent has a non-normal component".to_owned(),
            ));
        };
        cursor.push(part);
        match fs::symlink_metadata(&cursor) {
            Ok(metadata) if metadata.file_type().is_symlink() => {
                return Err(HermesError::Security(format!(
                    "refusing symlink restore directory: {}",
                    cursor.display()
                )));
            }
            Ok(metadata) if metadata.is_dir() => {}
            Ok(_) => {
                return Err(HermesError::Validation(format!(
                    "restore parent is not a directory: {}",
                    cursor.display()
                )));
            }
            Err(error) if error.kind() == ErrorKind::NotFound => {
                create_private_restore_dir(&cursor)?;
            }
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

/// Create one restore directory with owner-only permissions where the platform supports them.
pub(crate) fn create_private_restore_dir(path: &Path) -> HermesResult<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;

        let mut builder = fs::DirBuilder::new();
        builder.mode(0o700);
        builder.create(path)?;
    }
    #[cfg(not(unix))]
    {
        fs::create_dir(path)?;
    }
    Ok(())
}

/// Publish one member atomically and return the path actually written.
fn write_restore_member<F>(
    root: &Path,
    target: &Path,
    content: &[u8],
    flush: &mut F,
) -> HermesResult<PathBuf>
where
    F: FnMut(&mut File) -> io::Result<()>,
{
    let parent = target.parent().ok_or_else(|| {
        HermesError::Validation("restore target has no parent directory".to_owned())
    })?;
    ensure_restore_parent(root, parent)?;
    let parent = fs::canonicalize(parent)?;
    if !parent.starts_with(root) {
        return Err(HermesError::Security(
            "restore target escapes the Hermes home".to_owned(),
        ));
    }
    let file_name = target
        .file_name()
        .ok_or_else(|| HermesError::Validation("restore target names no file".to_owned()))?;
    let published = parent.join(Path::new(file_name));
    reject_unsafe_restore_target(&published)?;

    let temp_path = parent.join(format!(".hermes-restore-{}.tmp", SessionId::generate()));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;

        options.mode(0o600);
    }
    let mut file = options.open(&temp_path)?;
    let mut guard = RestoreTempGuard::new(temp_path.clone());
    if let Err(error) = file.write_all(content) {
        drop(file);
        return Err(error.into());
    }
    if let Err(error) = file.flush() {
        drop(file);
        return Err(error.into());
    }
    if restore_requires_flush(&published)
        && let Err(error) = (*flush)(&mut file)
    {
        drop(file);
        return Err(HermesError::Io(io::Error::new(
            error.kind(),
            format!("flush restored file: {}", error.kind()),
        )));
    }
    drop(file);
    reject_unsafe_restore_target(&published)?;
    fs::rename(&temp_path, &published)?;
    guard.disarm();
    Ok(published)
}

/// Refuse a symlink, directory, or other non-regular restore destination.
fn reject_unsafe_restore_target(target: &Path) -> HermesResult<()> {
    match fs::symlink_metadata(target) {
        Ok(metadata) if metadata.file_type().is_symlink() => Err(HermesError::Security(format!(
            "refusing symlink restore target: {}",
            target.display()
        ))),
        Ok(metadata) if metadata.is_dir() => Err(HermesError::Validation(format!(
            "restore target is a directory: {}",
            target.display()
        ))),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

/// Whether a path component is a single safe archive/restore name.
fn is_safe_component(part: &str) -> bool {
    !part.is_empty()
        && part != "."
        && part != ".."
        && !part.chars().any(char::is_control)
        && !has_windows_drive_prefix(part)
}

/// Whether `value` starts with a Windows drive prefix such as `C:`.
fn has_windows_drive_prefix(value: &str) -> bool {
    let bytes = value.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

/// The error returned for a member path the restore must never follow.
fn unsafe_archive_member(member: &str) -> HermesError {
    HermesError::Security(format!("unsafe archive member path: {member}"))
}

/// Canonicalize a path that must already exist.
fn canonical_existing(path: &Path) -> Option<PathBuf> {
    fs::canonicalize(path).ok()
}

/// Canonicalize an existing path, or keep the spelling when it is already gone.
fn canonical_or_owned(path: &Path) -> PathBuf {
    canonical_existing(path).unwrap_or_else(|| path.to_path_buf())
}

/// Removes a staging file when a restore member fails before publication.
struct RestoreTempGuard {
    path: PathBuf,
    armed: bool,
}

impl RestoreTempGuard {
    /// Guard `path` until [`RestoreTempGuard::disarm`] runs.
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    /// Keep the staging file after a successful rename.
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for RestoreTempGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::BTreeMap;
    use std::io;

    use super::{
        MAX_RESTORE_MEMBERS, MAX_SAVED_RESULT_BYTES, RestoreLimits, RestoreMember,
        backup_skips_cache_member, collect_saved_results, import_skips_cache_member,
        keep_host_retains_cache_member, normalize_archive_parts, restore_members,
        restore_members_with, restore_members_with_limits, restore_requires_flush, result_home,
    };
    use hermes_core::HermesError;

    fn parts(rel: &str) -> Vec<String> {
        normalize_archive_parts(rel).unwrap()
    }

    fn member(rel: &str, content: &[u8]) -> RestoreMember {
        RestoreMember {
            rel: rel.to_owned(),
            content: content.to_vec(),
        }
    }

    #[allow(clippy::collapsible_if)]
    fn written_files(root: &std::path::Path) -> Vec<String> {
        let mut found = Vec::new();
        let mut pending = vec![root.to_path_buf()];
        while let Some(directory) = pending.pop() {
            for entry in std::fs::read_dir(&directory).unwrap() {
                let entry = entry.unwrap();
                let file_type = entry.file_type().unwrap();
                if file_type.is_dir() {
                    pending.push(entry.path());
                } else if file_type.is_file() {
                    if let Ok(relative) = entry.path().strip_prefix(root) {
                        found.push(relative.to_string_lossy().replace('\\', "/"));
                    }
                }
            }
        }
        found.sort();
        found
    }

    #[test]
    fn saved_results_are_kept_while_other_cache_state_is_rebuildable() {
        let spill = parts("cache/spillover/call_1_0123456789abcdef.txt");
        let pruned = parts("profiles/sage/cache/pruned/s1_0123456789abcdef.json");
        let catalog = parts("cache/model_catalog.json");
        let video = parts("cache/videos/clip.bin");
        let generated = parts("cache/generated/index.json");

        assert!(result_home(&spill).is_some_and(<[String]>::is_empty));
        assert_eq!(
            result_home(&pruned).map(|home| home.join("/")),
            Some("profiles/sage".to_owned())
        );
        assert!(result_home(&catalog).is_none());
        assert!(result_home(&parts("cache/pruned")).is_none());
        assert!(result_home(&parts("profiles/sage/cache/pruned")).is_none());
        let empty: Vec<String> = Vec::new();
        assert!(result_home(&empty).is_none());

        assert!(!backup_skips_cache_member(&spill));
        assert!(!backup_skips_cache_member(&pruned));
        assert!(!backup_skips_cache_member(&video));
        assert!(!backup_skips_cache_member(&generated));
        assert!(backup_skips_cache_member(&catalog));

        assert!(!import_skips_cache_member(&spill));
        assert!(!import_skips_cache_member(&pruned));
        assert!(import_skips_cache_member(&catalog));
        assert!(import_skips_cache_member(&generated));
        assert!(keep_host_retains_cache_member(&catalog));
        assert!(keep_host_retains_cache_member(&spill));
        assert!(keep_host_retains_cache_member(&parts(
            "profiles/sage/cache/pruned/s1_0123456789abcdef.json"
        )));
    }

    #[test]
    fn unsafe_archive_members_are_refused() {
        for unsafe_member in [
            "",
            ".",
            "../escape.txt",
            "/absolute.txt",
            "C:escape.txt",
            "profiles/../escape.txt",
            "cache\\..\\escape.txt",
            "cache/\u{0}/escape.txt",
            "cache/\n/escape.txt",
        ] {
            let error = normalize_archive_parts(unsafe_member).unwrap_err();
            assert!(
                matches!(error, HermesError::Security(_)),
                "{unsafe_member:?}: {error}"
            );
        }
        let split = normalize_archive_parts("./cache//pruned/./file.txt").unwrap();
        assert_eq!(
            split,
            vec![
                "cache".to_owned(),
                "pruned".to_owned(),
                "file.txt".to_owned()
            ]
        );
    }

    #[test]
    fn saved_results_are_collected_from_root_and_named_profiles() {
        let home = tempfile::tempdir().unwrap();
        let root = home.path();
        for (rel, content) in [
            ("cache/spillover/call_1_0123456789abcdef.txt", "root spill"),
            ("cache/pruned/s1_0123456789abcdef.json", "root pruned"),
            (
                "cache/pruned/session-a/s3_0123456789abcdef.txt",
                "session pruned",
            ),
            (
                "profiles/sage/cache/pruned/s2_0123456789abcdef.txt",
                "profile pruned",
            ),
            ("cache/model_catalog.json", "regenerable"),
            ("cache/videos/clip.bin", "regenerable"),
        ] {
            let path = root.join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, content).unwrap();
        }

        let collected = collect_saved_results(root).unwrap();
        let by_rel: BTreeMap<&str, Vec<u8>> = collected
            .iter()
            .map(|file| {
                let content = std::fs::read(&file.path).unwrap();
                (file.rel.as_str(), content)
            })
            .collect();
        assert_eq!(by_rel.len(), 4);
        assert_eq!(
            by_rel
                .get("cache/spillover/call_1_0123456789abcdef.txt")
                .map(Vec::as_slice),
            Some(&b"root spill"[..])
        );
        assert_eq!(
            by_rel
                .get("cache/pruned/s1_0123456789abcdef.json")
                .map(Vec::as_slice),
            Some(&b"root pruned"[..])
        );
        assert_eq!(
            by_rel
                .get("cache/pruned/session-a/s3_0123456789abcdef.txt")
                .map(Vec::as_slice),
            Some(&b"session pruned"[..])
        );
        assert_eq!(
            by_rel
                .get("profiles/sage/cache/pruned/s2_0123456789abcdef.txt")
                .map(Vec::as_slice),
            Some(&b"profile pruned"[..])
        );
    }

    #[test]
    fn collected_saved_results_round_trip_through_restore() {
        let source = tempfile::tempdir().unwrap();
        let kept = [
            ("cache/spillover/call_1_0123456789abcdef.txt", "root output"),
            (
                "profiles/sage/cache/pruned/s1_0123456789abcdef.json",
                "profile output",
            ),
        ];
        for (rel, content) in kept {
            let path = source.path().join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, content).unwrap();
        }
        let regenerable = source.path().join("cache/model_catalog.json");
        std::fs::write(&regenerable, "not carried").unwrap();

        let collected = collect_saved_results(source.path()).unwrap();
        let members: Vec<RestoreMember> = collected
            .into_iter()
            .map(|file| RestoreMember {
                content: std::fs::read(&file.path).unwrap(),
                rel: file.rel,
            })
            .collect();
        let target = tempfile::tempdir().unwrap();
        let report = restore_members(target.path(), &members).unwrap();
        assert_eq!(report.skipped, Vec::<String>::new());

        for (rel, content) in kept {
            assert_eq!(
                std::fs::read_to_string(target.path().join(rel)).unwrap(),
                content
            );
        }
        assert!(!target.path().join("cache/model_catalog.json").exists());
    }

    #[test]
    fn a_retained_database_keeps_its_own_saved_results() {
        let home = tempfile::tempdir().unwrap();
        let root = home.path();
        let rel = "cache/spillover/call_1_0123456789abcdef.txt";
        let existing = root.join(rel);
        std::fs::create_dir_all(existing.parent().unwrap()).unwrap();
        std::fs::write(&existing, "kept by the live database").unwrap();
        std::fs::write(root.join("state.db"), "retained").unwrap();

        let report = restore_members(root, &[member(rel, b"another home's output")]).unwrap();
        assert_eq!(report.published, Vec::<String>::new());
        assert_eq!(report.skipped, vec![rel.to_owned()]);
        assert_eq!(
            std::fs::read_to_string(&existing).unwrap(),
            "kept by the live database"
        );
    }

    #[test]
    fn a_named_profile_database_keeps_its_own_saved_results() {
        let home = tempfile::tempdir().unwrap();
        let root = home.path();
        let rel = "profiles/sage/cache/pruned/s1_0123456789abcdef.json";
        let existing = root.join(rel);
        std::fs::create_dir_all(existing.parent().unwrap()).unwrap();
        std::fs::write(&existing, "kept by the profile database").unwrap();
        std::fs::write(root.join("profiles/sage/state.db"), "retained").unwrap();

        let report = restore_members(root, &[member(rel, b"another profile's output")]).unwrap();
        assert_eq!(report.published, Vec::<String>::new());
        assert_eq!(report.skipped, vec![rel.to_owned()]);
        assert_eq!(
            std::fs::read_to_string(&existing).unwrap(),
            "kept by the profile database"
        );
    }

    #[test]
    fn a_restored_database_receives_its_saved_results() {
        let home = tempfile::tempdir().unwrap();
        let root = home.path();
        let rel = "cache/pruned/s1_0123456789abcdef.json";
        let existing = root.join(rel);
        std::fs::create_dir_all(existing.parent().unwrap()).unwrap();
        std::fs::write(&existing, "stale output").unwrap();
        std::fs::write(root.join("state.db"), "stale database").unwrap();

        let report = restore_members(
            root,
            &[
                member("state.db", b"restored database"),
                member(rel, b"restored output"),
            ],
        )
        .unwrap();
        assert_eq!(report.skipped, Vec::<String>::new());
        assert_eq!(report.published.len(), 2);
        assert_eq!(
            std::fs::read_to_string(root.join("state.db")).unwrap(),
            "restored database"
        );
        assert_eq!(
            std::fs::read_to_string(&existing).unwrap(),
            "restored output"
        );
    }

    #[test]
    fn a_fresh_transfer_never_replaces_results_of_retained_databases() {
        let home = tempfile::tempdir().unwrap();
        let root = home.path();
        let kept = [
            (
                "cache/spillover/call_1_0123456789abcdef.txt",
                "retained root spill",
            ),
            (
                "cache/pruned/s1_0123456789abcdef.json",
                "retained root pruned",
            ),
            (
                "profiles/sage/cache/pruned/s2_0123456789abcdef.txt",
                "retained profile pruned",
            ),
        ];
        for (rel, content) in kept {
            let path = root.join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, content).unwrap();
        }
        for database in ["state.db", "profiles/sage/state.db"] {
            std::fs::write(root.join(database), "retained database").unwrap();
        }
        let mut fresh: Vec<RestoreMember> = kept
            .iter()
            .map(|(rel, _)| member(rel, b"fresh backup output"))
            .collect();
        fresh.push(member("config.yaml", b"model: placeholder\n"));

        let report = restore_members(root, &fresh).unwrap();
        assert_eq!(report.published, vec!["config.yaml".to_owned()]);
        let skipped: Vec<String> = kept.iter().map(|(rel, _)| (*rel).to_owned()).collect();
        assert_eq!(report.skipped, skipped);
        for (rel, content) in kept {
            assert_eq!(std::fs::read_to_string(root.join(rel)).unwrap(), content);
        }
    }

    #[test]
    fn a_keep_host_transfer_leaves_colliding_saved_results_in_place() {
        let home = tempfile::tempdir().unwrap();
        let root = home.path();
        let rel = "cache/pruned/s1_0123456789abcdef.json";
        let existing = root.join(rel);
        std::fs::create_dir_all(existing.parent().unwrap()).unwrap();
        std::fs::write(&existing, "kept by the target home").unwrap();
        let fresh = [
            member("config.yaml", b"model: placeholder\n"),
            member(rel, b"fresh backup output"),
        ];
        let carried: Vec<RestoreMember> = fresh
            .into_iter()
            .filter(|item| !keep_host_retains_cache_member(&parts(&item.rel)))
            .collect();

        let report = restore_members(root, &carried).unwrap();
        assert_eq!(report.published, vec!["config.yaml".to_owned()]);
        assert_eq!(
            std::fs::read_to_string(existing).unwrap(),
            "kept by the target home"
        );
    }

    #[test]
    fn restored_publication_order_defers_only_saved_results() {
        let home = tempfile::tempdir().unwrap();
        let root = home.path();
        let result_b = "cache/pruned/b_0123456789abcdef.txt";
        let result_a = "cache/spillover/a_0123456789abcdef.txt";
        let members = vec![
            member(result_b, b"second result"),
            member("state.db", b"restored database"),
            member("config.yaml", b"model: placeholder\n"),
            member(result_a, b"first result"),
            member("profiles/sage/config.yaml", b"model: placeholder\n"),
        ];

        let report = restore_members(root, &members).unwrap();
        assert_eq!(
            report.published,
            vec![
                "state.db".to_owned(),
                "config.yaml".to_owned(),
                "profiles/sage/config.yaml".to_owned(),
                result_b.to_owned(),
                result_a.to_owned(),
            ]
        );
        assert_eq!(report.skipped, Vec::<String>::new());
        for rel in ["state.db", "config.yaml", result_b, result_a] {
            assert!(root.join(rel).is_file(), "{rel}");
        }
    }

    #[test]
    fn only_saved_results_are_deferred_and_the_rest_keep_their_order() {
        let mut ranked: Vec<(Vec<String>, &str)> = vec![
            (parts("zeta.txt"), "zeta"),
            (parts("cache/pruned/a_0123456789abcdef.txt"), "first result"),
            (parts("alpha.txt"), "alpha"),
            (
                parts("cache/spillover/b_0123456789abcdef.txt"),
                "second result",
            ),
        ];
        ranked.sort_by_key(|(member_parts, _)| super::restore_rank(member_parts));
        let order: Vec<&str> = ranked.iter().map(|(_, label)| *label).collect();
        assert_eq!(
            order,
            vec!["zeta", "alpha", "first result", "second result"]
        );
    }

    #[test]
    fn many_saved_results_skip_the_per_file_flush() {
        let home = tempfile::tempdir().unwrap();
        let root = home.path();
        let mut members = vec![member("config.yaml", b"model: placeholder\n")];
        for index in 0..60 {
            let body = format!("full output {index}\n");
            members.push(member(
                &format!("cache/pruned/s{index}_0123456789abcdef.txt"),
                body.as_bytes(),
            ));
        }

        let mut flushes = 0_usize;
        let mut flush = |_: &mut std::fs::File| -> io::Result<()> {
            flushes += 1;
            Ok(())
        };
        let report = restore_members_with(root, &members, &mut flush).unwrap();
        assert_eq!(report.published.len(), 61);
        assert_eq!(flushes, 1, "only the non-result member is flushed");
        for index in 0..60 {
            assert!(
                root.join(format!("cache/pruned/s{index}_0123456789abcdef.txt"))
                    .is_file()
            );
        }
    }

    #[test]
    fn the_flush_policy_matches_the_saved_result_layout() {
        assert!(!restore_requires_flush(std::path::Path::new(
            "cache/pruned/s1_0123456789abcdef.txt"
        )));
        assert!(!restore_requires_flush(std::path::Path::new(
            "profiles/sage/cache/spillover/call_1_0123456789abcdef.txt"
        )));
        assert!(!restore_requires_flush(std::path::Path::new(
            "cache/pruned/session-a/s1_0123456789abcdef.txt"
        )));
        assert!(restore_requires_flush(std::path::Path::new("config.yaml")));
        assert!(restore_requires_flush(std::path::Path::new(
            "cache/model_catalog.json"
        )));
    }

    #[test]
    fn restore_refuses_traversal_absolute_and_drive_members() {
        let home = tempfile::tempdir().unwrap();
        for rel in [
            "../escape.txt",
            "/absolute.txt",
            "C:escape.txt",
            "profiles/../escape.txt",
        ] {
            let error = restore_members(home.path(), &[member(rel, b"x")]).unwrap_err();
            assert!(matches!(error, HermesError::Security(_)), "{rel}: {error}");
        }
        assert!(!home.path().join("escape.txt").exists());
    }

    #[cfg(unix)]
    #[test]
    fn restore_refuses_a_symlinked_result_directory_or_file() {
        use std::os::unix::fs::symlink;

        let home = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(home.path().join("cache")).unwrap();
        symlink(outside.path(), home.path().join("cache/pruned")).unwrap();
        let error =
            restore_members(home.path(), &[member("cache/pruned/a.txt", b"x")]).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");

        let home = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(home.path().join("cache/pruned")).unwrap();
        let outside_file = outside.path().join("kept.txt");
        std::fs::write(&outside_file, "outside").unwrap();
        symlink(&outside_file, home.path().join("cache/pruned/a.txt")).unwrap();
        let error =
            restore_members(home.path(), &[member("cache/pruned/a.txt", b"x")]).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        assert_eq!(std::fs::read_to_string(outside_file).unwrap(), "outside");
    }

    #[cfg(unix)]
    #[test]
    fn collection_refuses_a_symlinked_result_directory() {
        use std::os::unix::fs::symlink;

        let home = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        symlink(outside.path(), home.path().join("cache")).unwrap();
        let error = collect_saved_results(home.path()).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn restored_results_are_owner_only() {
        use std::os::unix::fs::PermissionsExt;

        let home = tempfile::tempdir().unwrap();
        let rel = "cache/pruned/s1_0123456789abcdef.json";
        restore_members(home.path(), &[member(rel, b"restored output")]).unwrap();
        let file_mode = std::fs::symlink_metadata(home.path().join(rel))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        let directory_mode = std::fs::symlink_metadata(home.path().join("cache/pruned"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(file_mode, 0o600);
        assert_eq!(directory_mode, 0o700);
    }

    #[test]
    fn restore_skips_cache_state_an_older_archive_shipped() {
        let home = tempfile::tempdir().unwrap();
        let report = restore_members(
            home.path(),
            &[
                member("state.db", b"database"),
                member("cache/model_catalog.json", b"regenerable"),
                member("cache/spillover/call_1_0123456789abcdef.txt", b"kept"),
            ],
        )
        .unwrap();
        assert_eq!(report.skipped, vec!["cache/model_catalog.json".to_owned()]);
        assert!(
            home.path()
                .join("cache/spillover/call_1_0123456789abcdef.txt")
                .is_file()
        );
        assert!(!home.path().join("cache/model_catalog.json").exists());
        assert_eq!(
            written_files(home.path()),
            vec![
                "cache/spillover/call_1_0123456789abcdef.txt".to_owned(),
                "state.db".to_owned()
            ]
        );
    }

    #[test]
    fn restore_member_count_limit_is_enforced() {
        let home = tempfile::tempdir().unwrap();
        let members = vec![member("", b""); MAX_RESTORE_MEMBERS + 1];
        let error = restore_members(home.path(), &members).unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
    }

    #[test]
    fn restore_aggregate_bytes_limit_is_enforced() {
        let home = tempfile::tempdir().unwrap();
        let limits = RestoreLimits {
            members: 8,
            total_bytes: 5,
            saved_result_bytes: MAX_SAVED_RESULT_BYTES,
            ordinary_member_bytes: MAX_SAVED_RESULT_BYTES,
        };
        let mut flush = |_: &mut std::fs::File| -> io::Result<()> { Ok(()) };
        let error = restore_members_with_limits(
            home.path(),
            &[member("a.txt", b"123"), member("b.txt", b"456")],
            limits,
            &mut flush,
        )
        .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
    }

    #[test]
    fn ordinary_member_larger_than_saved_result_cap_is_accepted() {
        let home = tempfile::tempdir().unwrap();
        let member = RestoreMember {
            rel: "state.db".to_owned(),
            content: vec![0_u8; MAX_SAVED_RESULT_BYTES + 1],
        };
        let report = restore_members(home.path(), &[member]).unwrap();
        assert_eq!(report.published, vec!["state.db".to_owned()]);
        assert_eq!(
            std::fs::metadata(home.path().join("state.db"))
                .unwrap()
                .len(),
            u64::try_from(MAX_SAVED_RESULT_BYTES + 1).unwrap()
        );
    }

    #[test]
    fn saved_result_larger_than_its_cap_is_refused() {
        let home = tempfile::tempdir().unwrap();
        let limits = RestoreLimits {
            members: 8,
            total_bytes: MAX_SAVED_RESULT_BYTES,
            saved_result_bytes: 4,
            ordinary_member_bytes: 8,
        };
        let mut flush = |_: &mut std::fs::File| -> io::Result<()> { Ok(()) };
        let error = restore_members_with_limits(
            home.path(),
            &[member("cache/pruned/a.txt", b"12345")],
            limits,
            &mut flush,
        )
        .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
    }

    #[test]
    fn restore_reports_io_errors_without_leaving_a_staging_file() {
        let home = tempfile::tempdir().unwrap();
        let mut flush =
            |_: &mut std::fs::File| -> io::Result<()> { Err(io::Error::other("flush refused")) };
        let error = restore_members_with(
            home.path(),
            &[member("config.yaml", b"model: placeholder\n")],
            &mut flush,
        )
        .unwrap_err();
        assert!(matches!(error, HermesError::Io(_)), "{error}");
        assert_eq!(written_files(home.path()), Vec::<String>::new());
    }
}
