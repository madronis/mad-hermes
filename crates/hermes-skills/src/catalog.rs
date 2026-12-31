//! Skill catalog ownership markers, provider claims, and disabled-name helpers.
//!
//! A catalog provider publishes a skill together with a `.hermes-catalog.json`
//! marker. Local writes must respect that ownership even when the skill is
//! reached through a symlink, so the ownership scan walks the same cycle-safe
//! skill index as lookup instead of a plain `rglob`. Rollback also needs to
//! notice when a provider replaced the directory or its marker mid-batch; the
//! [`CatalogClaim`] captured before the first edit carries the marker
//! verification state and directory identity used for that comparison.

use std::collections::BTreeSet;
use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use hermes_security::strip_windows_verbatim_drive;
use serde::Deserialize;

use crate::error::SkillError;

/// Marker file a catalog provider publishes beside a managed skill's `SKILL.md`.
pub const MARKER_FILE: &str = ".hermes-catalog.json";

/// Hidden swap directory used by rollback staging so temporary copies never
/// appear in the skill index.
pub const DIST_SWAP_DIR: &str = ".hermes-dist";

/// Directory/file name of the canonical skill document.
const SKILL_FILE: &str = "SKILL.md";

/// Bound on the number of indexed skill documents inspected for ownership.
const MAX_INDEX_FILES: usize = 8_192;

/// Bound on the total directory entries and directories visited by one walk.
const MAX_WALK_ENTRIES: usize = 16_384;

/// Bound on the entries accepted from a single directory during one walk.
const MAX_WALK_DIR_ENTRIES: usize = 4_096;

/// Maximum directory nesting accepted by the ownership walk.
const MAX_WALK_DEPTH: usize = 16;

/// Bound on the maximum marker size accepted from disk.
const MAX_MARKER_BYTES: u64 = 64 * 1024;

/// Directory names never scanned as skill packages.
const EXCLUDED_DIRS: &[&str] = &[
    ".git",
    ".github",
    ".hub",
    ".archive",
    ".curator_backups",
    ".locks",
    DIST_SWAP_DIR,
    ".venv",
    "venv",
    "node_modules",
    "site-packages",
    "__pycache__",
    ".tox",
    ".nox",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
];

/// Progressive-disclosure directories inside a skill package.
pub(crate) const SKILL_SUPPORT_DIRS: &[&str] = &["references", "templates", "assets", "scripts"];

/// Whether a directory name is never scanned as a skill package.
pub(crate) fn is_excluded_dir_name(name: &str) -> bool {
    excluded_dir(name)
}

/// Local-edit policy declared by a catalog marker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalEditPolicy {
    /// The provider permits local edits to the managed skill.
    Allow,
    /// The provider refuses local edits to the managed skill.
    Refuse,
}

/// Validated catalog ownership marker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogMarker {
    /// Installed plugin that owns the skill.
    pub plugin_id: String,
    /// Catalog identifier (`source:name`) of the published skill.
    pub identifier: String,
    /// Identifier source previous to the first `:`.
    pub source: String,
    /// Whether local writes are allowed or refused.
    pub local_edits: LocalEditPolicy,
}

/// Result of reading a skill's marker: either validated ownership or the
/// unreadable-marker warning that still guards the marker's own directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CatalogMarkerState {
    /// A valid marker naming its owning plugin.
    Managed(CatalogMarker),
    /// A marker file exists but cannot be trusted; writes to its own directory
    /// must still be refused.
    Unreadable(String),
}

#[derive(Debug, Deserialize)]
struct CatalogMarkerWire {
    schema_version: u32,
    plugin_id: String,
    identifier: String,
    source: String,
    #[serde(default)]
    local_edits: Option<String>,
}

/// Verification state of a catalog marker.
///
/// `Absent` and `Unverifiable` are intentionally distinct: a marker that exists
/// but cannot be read is a fail-closed state, not permission to treat the skill
/// as unmanaged.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ClaimMarker {
    /// No marker entry exists at the skill root.
    Absent,
    /// The marker was opened as a bounded regular file and read successfully.
    Verified(Vec<u8>),
    /// A marker entry exists but cannot be verified as a bounded regular file.
    Unverifiable,
}

/// Marker state plus directory identity captured before a batch edits a skill.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogClaim {
    marker: ClaimMarker,
    identity: Option<DirectoryIdentity>,
}

#[cfg(unix)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DirectoryIdentity {
    device: u64,
    inode: u64,
}

#[cfg(not(unix))]
#[derive(Debug, Clone, PartialEq, Eq)]
struct DirectoryIdentity {
    canonical: PathBuf,
}

/// Capture the marker bytes and directory identity that a provider changes when
/// it installs, updates, or uninstalls a managed skill.
#[must_use]
pub fn claim(directory: &Path) -> CatalogClaim {
    let marker = read_claim_marker(&directory.join(MARKER_FILE));
    let identity = directory_identity(directory);
    CatalogClaim { marker, identity }
}

fn read_claim_marker(path: &Path) -> ClaimMarker {
    let Ok(Some((file, metadata))) =
        hermes_core::open_regular_nofollow(path, "catalog marker", false)
    else {
        return match std::fs::symlink_metadata(path) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => ClaimMarker::Absent,
            _ => ClaimMarker::Unverifiable,
        };
    };
    if metadata.len() > MAX_MARKER_BYTES {
        return ClaimMarker::Unverifiable;
    }
    let mut bytes = Vec::new();
    if file
        .take(MAX_MARKER_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .is_err()
        || u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_MARKER_BYTES
    {
        return ClaimMarker::Unverifiable;
    }
    ClaimMarker::Verified(bytes)
}

fn markers_match(before: &ClaimMarker, current: &ClaimMarker) -> bool {
    match (before, current) {
        (ClaimMarker::Absent, ClaimMarker::Absent) => true,
        (ClaimMarker::Verified(before), ClaimMarker::Verified(current)) => before == current,
        _ => false,
    }
}

/// Whether a provider changed the directory since `before` was captured.
///
/// A changed or unverifiable marker always counts as a provider change. A
/// changed directory identity only counts when the original claim had one; a
/// target the batch itself is about to create has no identity to compare.
#[must_use]
pub fn changed(before: &CatalogClaim, directory: &Path) -> bool {
    let current = claim(directory);
    if !markers_match(&before.marker, &current.marker) {
        return true;
    }
    before.identity.is_some() && current.identity != before.identity
}

/// Whether a directory moved aside during rollback was replaced by a provider.
///
/// This is the post-rename counterpart to [`changed`]. On Unix a directory's
/// `(device, inode)` identity survives a rename, so both the identity and the
/// marker inside `moved_dir` are verified. On non-Unix platforms the canonical
/// path necessarily changes across a rename, so only the marker bytes read from
/// inside `moved_dir` are compared, never the path itself.
#[must_use]
pub fn changed_after_move(skills_root: &Path, moved_dir: &Path, claim: &CatalogClaim) -> bool {
    #[cfg(unix)]
    {
        let _ = skills_root;
        changed(claim, moved_dir)
    }
    #[cfg(not(unix))]
    {
        let _ = skills_root;
        marker_changed_after_move(claim, moved_dir)
    }
}

/// Compare only the marker verification state inside a moved directory against
/// the claim, ignoring the directory path that a non-Unix rename necessarily
/// changes. An unverifiable marker always counts as changed.
#[cfg(any(test, not(unix)))]
fn marker_changed_after_move(claim: &CatalogClaim, moved_dir: &Path) -> bool {
    !markers_match(
        &read_claim_marker(&moved_dir.join(MARKER_FILE)),
        &claim.marker,
    )
}

fn directory_identity(directory: &Path) -> Option<DirectoryIdentity> {
    let metadata = fs::metadata(directory).ok()?;
    if !metadata.is_dir() {
        return None;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Some(DirectoryIdentity {
            device: metadata.dev(),
            inode: metadata.ino(),
        })
    }
    #[cfg(not(unix))]
    {
        Some(DirectoryIdentity {
            canonical: canonical_lenient(directory),
        })
    }
}

/// Canonicalize `path`, falling back to canonicalizing its parent when the leaf
/// does not exist yet (for example a batch `create` target).
///
/// Any exact Windows local-drive verbatim prefix (`\\?\C:\...`) added by
/// `std::fs::canonicalize` is stripped so the result agrees with
/// `effective_root` and `PathPolicy`.
#[must_use]
pub fn canonical_lenient(path: &Path) -> PathBuf {
    if let Ok(canonical) = fs::canonicalize(path) {
        return strip_windows_verbatim_drive(&canonical);
    }
    let stripped = strip_windows_verbatim_drive(path);
    if stripped.as_path() != path
        && let Ok(canonical) = fs::canonicalize(&stripped)
    {
        return strip_windows_verbatim_drive(&canonical);
    }
    match (stripped.parent(), stripped.file_name()) {
        (Some(parent), Some(name)) if !parent.as_os_str().is_empty() => {
            canonical_lenient(parent).join(name)
        }
        _ => stripped,
    }
}

/// Bounds applied to one ownership walk.
#[derive(Debug, Clone, Copy)]
#[allow(clippy::struct_field_names)]
struct WalkLimits {
    max_files: usize,
    max_entries: usize,
    max_dir_entries: usize,
}

const WALK_LIMITS: WalkLimits = WalkLimits {
    max_files: MAX_INDEX_FILES,
    max_entries: MAX_WALK_ENTRIES,
    max_dir_entries: MAX_WALK_DIR_ENTRIES,
};

/// Mutable state accumulated while walking a skill index.
#[derive(Debug)]
struct WalkState {
    visited: BTreeSet<PathBuf>,
    entries: usize,
    matches: Vec<PathBuf>,
}

/// Walk the skill index and return sorted `SKILL.md` paths.
///
/// Linked skill directories are followed with cycle detection, while hidden,
/// VCS, dependency, cache, support, and staging directories are pruned. The
/// walk fails closed with [`SkillError::Conflict`] when it exceeds the file or
/// entry budget instead of silently truncating and letting a write through.
///
/// # Errors
///
/// Returns [`SkillError::Conflict`] when the walk exceeds its bounds.
pub fn iter_skill_index_files(root: &Path) -> Result<Vec<PathBuf>, SkillError> {
    let mut state = WalkState {
        visited: BTreeSet::new(),
        entries: 0,
        matches: Vec::new(),
    };
    walk_index(root, 0, &mut state, WALK_LIMITS)?;
    state.matches.sort();
    Ok(state.matches)
}

fn walk_index(
    directory: &Path,
    depth: usize,
    state: &mut WalkState,
    limits: WalkLimits,
) -> Result<(), SkillError> {
    if depth > MAX_WALK_DEPTH {
        return Err(walk_limit_error());
    }
    if state.entries >= limits.max_entries {
        return Err(walk_limit_error());
    }
    let canonical = canonical_lenient(directory);
    if !state.visited.insert(canonical) {
        return Ok(());
    }
    state.entries = state.entries.saturating_add(1);
    let Ok(read_dir) = fs::read_dir(directory) else {
        return Ok(());
    };
    let has_skill_md =
        fs::metadata(directory.join(SKILL_FILE)).is_ok_and(|metadata| metadata.is_file());
    let mut directory_entries = 0_usize;
    let mut entries = Vec::new();
    // Enforce the per-directory bound while draining `read_dir` so memory stays
    // bounded, then sort before iterating to make traversal deterministic.
    for entry in read_dir.flatten() {
        directory_entries = directory_entries.saturating_add(1);
        if directory_entries > limits.max_dir_entries {
            return Err(walk_limit_error());
        }
        entries.push(entry);
    }
    entries.sort_by_key(fs::DirEntry::file_name);
    for entry in entries {
        state.entries = state.entries.saturating_add(1);
        if state.entries > limits.max_entries {
            return Err(walk_limit_error());
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        // Hidden entries are skipped before their canonical directory is
        // recorded, so a hidden symlink alias can never mark a real managed
        // directory as already visited and suppress its ownership marker.
        if name.starts_with('.') {
            continue;
        }
        let path = entry.path();
        // A link this process cannot traverse (e.g. WinError 448 untrusted mount
        // point) must skip just that subtree, never abort the walk.
        if fs::symlink_metadata(&path).is_ok_and(|metadata| metadata.file_type().is_symlink())
            && fs::canonicalize(&path).is_err()
        {
            tracing::debug!(path = %path.display(), "skipping unreadable skill link");
            continue;
        }
        let is_dir = fs::metadata(&path).is_ok_and(|metadata| metadata.is_dir());
        if is_dir {
            if excluded_dir(&name) || (has_skill_md && SKILL_SUPPORT_DIRS.contains(&name.as_ref()))
            {
                continue;
            }
            walk_index(&path, depth + 1, state, limits)?;
        } else if name.as_ref() == SKILL_FILE
            && fs::metadata(&path).is_ok_and(|metadata| metadata.is_file())
        {
            if state.matches.len() >= limits.max_files {
                return Err(walk_limit_error());
            }
            state.matches.push(path);
        }
    }
    Ok(())
}

fn walk_limit_error() -> SkillError {
    SkillError::Conflict(
        "skill catalog ownership scan exceeded its safety bounds; refusing local writes".to_owned(),
    )
}

fn excluded_dir(name: &str) -> bool {
    EXCLUDED_DIRS.contains(&name) || name.starts_with(".install-staging-")
}

/// Whether `path` is a marker entry a provider could have published.
///
/// A marker may be a regular file or a symlink; a directory, socket, or
/// missing entry claims nothing.
fn marker_entry_exists(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .is_ok_and(|metadata| metadata.is_file() || metadata.file_type().is_symlink())
}

/// The marker path when `directory` is a catalog-managed skill root.
///
/// The marker is asked for first: almost no local skill carries one, while
/// every write asks about every installed skill, so an unmarked skill costs a
/// single marker lookup instead of also statting its `SKILL.md`. A marker only
/// counts at a skill root with a regular `SKILL.md` beside it, and the
/// directory must not be the skills root itself. Markers nested in a skill's
/// own `templates/` tree therefore claim nothing.
#[must_use]
pub fn marker_file(skills_root: &Path, directory: &Path) -> Option<PathBuf> {
    // Asked first: almost no skill has one, and refusal asks for every
    // installed skill on each write.
    let marker = directory.join(MARKER_FILE);
    if !marker_entry_exists(&marker) {
        return None;
    }
    if !fs::metadata(directory.join(SKILL_FILE)).is_ok_and(|metadata| metadata.is_file()) {
        return None;
    }
    let root = canonical_lenient(skills_root);
    let directory_key = canonical_lenient(directory);
    if directory_key == root {
        return None;
    }
    Some(marker)
}

/// Read and validate the marker at a skill root, if one is present.
#[must_use]
pub fn managed(skills_root: &Path, directory: &Path) -> Option<CatalogMarkerState> {
    let marker = marker_file(skills_root, directory)?;
    Some(match read_marker(&marker) {
        Ok(parsed) => CatalogMarkerState::Managed(parsed),
        Err(message) => CatalogMarkerState::Unreadable(message),
    })
}

fn read_marker(path: &Path) -> Result<CatalogMarker, String> {
    let Ok(Some((file, metadata))) =
        hermes_core::open_regular_nofollow(path, "catalog marker", false)
    else {
        return Err("Unreadable catalog marker. Repair this skill before editing.".to_owned());
    };
    if metadata.len() > MAX_MARKER_BYTES {
        return Err("Unreadable catalog marker. Repair this skill before editing.".to_owned());
    }
    let mut raw = Vec::new();
    file.take(MAX_MARKER_BYTES.saturating_add(1))
        .read_to_end(&mut raw)
        .map_err(|_| "Unreadable catalog marker. Repair this skill before editing.".to_owned())?;
    if u64::try_from(raw.len()).unwrap_or(u64::MAX) > MAX_MARKER_BYTES {
        return Err("Unreadable catalog marker. Repair this skill before editing.".to_owned());
    }
    let bytes = raw
        .strip_prefix(&b"\xEF\xBB\xBF"[..])
        .unwrap_or(raw.as_slice());
    let text = std::str::from_utf8(bytes)
        .map_err(|_| "Unreadable catalog marker. Repair this skill before editing.".to_owned())?;
    let wire: CatalogMarkerWire = serde_json::from_str(text)
        .map_err(|_| "Unreadable catalog marker. Repair this skill before editing.".to_owned())?;
    if wire.schema_version != 1 || invalid_marker_field(&wire.plugin_id) {
        return Err("Unreadable catalog marker. Repair this skill before editing.".to_owned());
    }
    let Some((source, skill_name)) = wire.identifier.split_once(':') else {
        return Err("Unreadable catalog marker. Repair this skill before editing.".to_owned());
    };
    if source.is_empty()
        || skill_name.is_empty()
        || wire.source != source
        || invalid_marker_field(&wire.source)
    {
        return Err("Unreadable catalog marker. Repair this skill before editing.".to_owned());
    }
    let local_edits = match wire.local_edits.as_deref() {
        None | Some("allow") => LocalEditPolicy::Allow,
        Some("refuse") => LocalEditPolicy::Refuse,
        Some(_) => {
            return Err("Unreadable catalog marker. Repair this skill before editing.".to_owned());
        }
    };
    Ok(CatalogMarker {
        plugin_id: wire.plugin_id,
        identifier: wire.identifier,
        source: wire.source,
        local_edits,
    })
}

fn invalid_marker_field(value: &str) -> bool {
    value.is_empty()
        || value
            .chars()
            .any(|character| character.is_control() || character.is_whitespace())
}

/// Refuse a local write that overlaps or collides with a provider-managed skill.
///
/// The scan follows linked skill directories, so a marker reached only through
/// a symlinked skill root still protects its target. An unreadable marker only
/// guards its own directory; a readable `refuse` marker or any name collision
/// always refuses.
///
/// # Errors
///
/// Returns [`SkillError::Conflict`] when catalog ownership blocks the write.
pub fn refuse(
    skills_root: &Path,
    targets: &[PathBuf],
    name: Option<&str>,
) -> Result<(), SkillError> {
    if !skills_root.is_dir() {
        return Ok(());
    }
    let targets = targets
        .iter()
        .map(|target| canonical_lenient(target))
        .collect::<Vec<_>>();
    let target_name = name.and_then(|value| Path::new(value).file_name());
    for skill_md in iter_skill_index_files(skills_root)? {
        let Some(directory) = skill_md.parent() else {
            continue;
        };
        if marker_file(skills_root, directory).is_none() {
            continue;
        }
        let Ok(relative) = directory.strip_prefix(skills_root) else {
            continue;
        };
        if relative
            .components()
            .any(|part| part.as_os_str().to_string_lossy().starts_with('.'))
        {
            continue;
        }
        let resolved = canonical_lenient(directory);
        let overlaps = targets.iter().any(|target| {
            resolved == *target
                || resolved.starts_with(target.as_path())
                || target.starts_with(&resolved)
        });
        let clash = !overlaps
            && target_name.is_some_and(|candidate| {
                directory.file_name().is_some_and(|managed| {
                    candidate
                        .to_string_lossy()
                        .eq_ignore_ascii_case(managed.to_string_lossy().as_ref())
                })
            });
        if !overlaps && !clash {
            continue;
        }
        match managed(skills_root, directory) {
            Some(CatalogMarkerState::Unreadable(message)) if overlaps => {
                return Err(SkillError::Conflict(message));
            }
            Some(CatalogMarkerState::Managed(marker))
                if clash || marker.local_edits == LocalEditPolicy::Refuse =>
            {
                return Err(SkillError::Conflict(
                    "This skill refuses local writes under its provider policy. Use its catalog action."
                        .to_owned(),
                ));
            }
            _ => {}
        }
    }
    Ok(())
}

/// Normalize a possibly-`null` disabled list to an empty slice.
#[must_use]
pub fn disabled_list(disabled: Option<&[String]>) -> &[String] {
    disabled.unwrap_or(&[])
}

/// Whether `name` (optionally qualified by `category`) is in a disabled list.
///
/// A `None` list is treated exactly like an empty list.
#[must_use]
pub fn name_is_disabled(disabled: Option<&[String]>, name: &str, category: Option<&str>) -> bool {
    let qualified = category.map(|category| format!("{category}/{name}"));
    disabled_list(disabled).iter().any(|entry| {
        entry.eq_ignore_ascii_case(name)
            || qualified
                .as_deref()
                .is_some_and(|qualified| entry.eq_ignore_ascii_case(qualified))
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use std::os::unix::fs::symlink;
    use tempfile::tempdir;

    fn write_skill(directory: &Path, name: &str, body: &str) {
        fs::create_dir_all(directory).unwrap();
        fs::write(
            directory.join(SKILL_FILE),
            format!("---\nname: {name}\ndescription: fixture\n---\n{body}\n"),
        )
        .unwrap();
    }

    fn marker(policy: &str) -> String {
        format!(
            "{{\"schema_version\":1,\"plugin_id\":\"fixture\",\"identifier\":\"fixture:managed\",\"source\":\"fixture\",\"local_edits\":\"{policy}\"}}"
        )
    }

    #[cfg(unix)]
    #[test]
    fn ownership_is_honored_through_a_linked_skill_root() {
        let home = tempdir().unwrap();
        let external = tempdir().unwrap();
        let skills_root = home.path().join("skills");
        let target = external.path().join("managed");
        write_skill(&target, "managed", "Original");
        fs::create_dir_all(&skills_root).unwrap();
        symlink(&target, skills_root.join("managed")).unwrap();

        fs::write(target.join(MARKER_FILE), marker("refuse")).unwrap();
        let error = refuse(&skills_root, &[target.join(SKILL_FILE)], Some("managed")).unwrap_err();
        assert!(
            error.to_string().contains("refuses local writes"),
            "{error}"
        );

        fs::write(target.join(MARKER_FILE), marker("allow")).unwrap();
        assert!(
            refuse(&skills_root, &[target.join(SKILL_FILE)], None).is_ok(),
            "an allow policy must keep a linked skill editable"
        );
    }

    #[cfg(unix)]
    #[test]
    fn ownership_walk_skips_an_unreadable_redirect_and_keeps_siblings() {
        let home = tempdir().unwrap();
        let skills_root = home.path().join("skills");
        let plain = skills_root.join("plain");
        write_skill(&plain, "plain", "body");
        // A link to a target this process cannot resolve is skipped, never fatal.
        symlink(home.path().join("missing"), skills_root.join("blocked")).unwrap();

        let files = iter_skill_index_files(&skills_root).unwrap();
        assert_eq!(files, vec![plain.join(SKILL_FILE)]);
    }

    #[cfg(unix)]
    #[test]
    fn hidden_symlink_alias_does_not_suppress_a_managed_marker() {
        let home = tempdir().unwrap();
        let skills_root = home.path().join("skills");
        let managed = skills_root.join("custom/managed");
        write_skill(&managed, "managed", "Original");
        fs::write(managed.join(MARKER_FILE), marker("refuse")).unwrap();
        symlink(&managed, skills_root.join(".aaa")).unwrap();

        let error = refuse(&skills_root, &[managed.join(SKILL_FILE)], Some("managed")).unwrap_err();
        assert!(
            error.to_string().contains("refuses local writes"),
            "a hidden alias must not hide the real managed directory: {error}"
        );

        fs::write(managed.join(MARKER_FILE), marker("allow")).unwrap();
        assert!(
            refuse(&skills_root, &[managed.join(SKILL_FILE)], None).is_ok(),
            "the real managed directory must still be editable under an allow policy"
        );
    }

    #[test]
    fn changed_after_move_ignores_its_own_rename_and_detects_marker_replacement() {
        let home = tempdir().unwrap();
        let skills_root = home.path().join("skills");
        let skill = skills_root.join("custom/managed");
        write_skill(&skill, "managed", "Original");
        fs::write(skill.join(MARKER_FILE), marker("allow")).unwrap();
        let claim = claim(&skill);
        let aside = skills_root.join("aside");
        fs::rename(&skill, &aside).unwrap();

        assert!(
            !changed_after_move(&skills_root, &aside, &claim),
            "a rename performed by rollback must not look like a provider replacement"
        );
        assert!(
            !marker_changed_after_move(&claim, &aside),
            "non-Unix marker comparison must ignore the changed path"
        );

        fs::write(aside.join(MARKER_FILE), marker("refuse")).unwrap();
        assert!(
            changed_after_move(&skills_root, &aside, &claim),
            "a marker replaced inside the moved directory must be detected"
        );
        assert!(
            marker_changed_after_move(&claim, &aside),
            "non-Unix marker comparison must detect a replaced marker"
        );
    }

    #[cfg(unix)]
    #[test]
    fn changed_after_move_detects_directory_identity_replacement() {
        let home = tempdir().unwrap();
        let skills_root = home.path().join("skills");
        let skill = skills_root.join("custom/managed");
        write_skill(&skill, "managed", "Original");
        fs::write(skill.join(MARKER_FILE), marker("allow")).unwrap();
        let claim = claim(&skill);
        let aside = skills_root.join("aside");
        let kept_original = skills_root.join("kept-original");
        fs::rename(&skill, &kept_original).unwrap();
        write_skill(&aside, "managed", "Replacement");
        fs::write(aside.join(MARKER_FILE), marker("allow")).unwrap();

        assert!(
            changed_after_move(&skills_root, &aside, &claim),
            "a directory replaced after the move must be detected by its (dev, ino)"
        );
        let _ = kept_original;
    }

    #[test]
    fn ownership_walk_fails_closed_when_a_bound_is_hit() {
        let directory = tempdir().unwrap();
        for index in 0..8 {
            write_skill(
                &directory.path().join(format!("skill-{index}")),
                &format!("skill-{index}"),
                "body",
            );
        }

        let mut state = WalkState {
            visited: BTreeSet::new(),
            entries: 0,
            matches: Vec::new(),
        };
        let entries_error = walk_index(
            directory.path(),
            0,
            &mut state,
            WalkLimits {
                max_files: 64,
                max_entries: 4,
                max_dir_entries: 64,
            },
        )
        .unwrap_err();
        assert!(
            matches!(entries_error, SkillError::Conflict(_))
                && entries_error.to_string().contains("safety bounds"),
            "{entries_error}"
        );

        let mut state = WalkState {
            visited: BTreeSet::new(),
            entries: 0,
            matches: Vec::new(),
        };
        let files_error = walk_index(
            directory.path(),
            0,
            &mut state,
            WalkLimits {
                max_files: 1,
                max_entries: 64,
                max_dir_entries: 64,
            },
        )
        .unwrap_err();
        assert!(
            matches!(files_error, SkillError::Conflict(_))
                && files_error.to_string().contains("safety bounds"),
            "{files_error}"
        );

        let mut state = WalkState {
            visited: BTreeSet::new(),
            entries: 0,
            matches: Vec::new(),
        };
        let dir_entries_error = walk_index(
            directory.path(),
            0,
            &mut state,
            WalkLimits {
                max_files: 100,
                max_entries: 100,
                max_dir_entries: 2,
            },
        )
        .unwrap_err();
        assert!(
            matches!(dir_entries_error, SkillError::Conflict(_))
                && dir_entries_error.to_string().contains("safety bounds"),
            "{dir_entries_error}"
        );
    }

    #[test]
    fn ownership_walk_fails_closed_at_excess_depth_without_visiting_the_directory() {
        let directory = tempdir().unwrap();
        let mut state = WalkState {
            visited: BTreeSet::new(),
            entries: 0,
            matches: Vec::new(),
        };

        let error = walk_index(
            directory.path(),
            MAX_WALK_DEPTH + 1,
            &mut state,
            WALK_LIMITS,
        )
        .unwrap_err();

        assert!(error.to_string().contains("safety bounds"), "{error}");
        assert!(state.visited.is_empty());
    }

    #[test]
    fn ancestor_skill_document_does_not_disarm_nested_marker_protection() {
        let home = tempdir().unwrap();
        let skills_root = home.path().join("skills");
        let category = skills_root.join("category");
        let managed = category.join("managed");
        write_skill(&category, "category", "Category document");
        write_skill(&managed, "managed", "Managed document");
        fs::write(managed.join(MARKER_FILE), marker("refuse")).unwrap();

        assert_eq!(
            marker_file(&skills_root, &managed),
            Some(managed.join(MARKER_FILE))
        );
        let error = refuse(&skills_root, &[managed.join(SKILL_FILE)], None).unwrap_err();
        assert!(
            error.to_string().contains("refuses local writes"),
            "{error}"
        );
    }

    #[test]
    fn claim_uses_bounded_regular_marker_files_only() {
        let directory = tempdir().unwrap();
        let marker_path = directory.path().join(MARKER_FILE);
        fs::write(&marker_path, marker("allow")).unwrap();
        assert_eq!(
            read_claim_marker(&marker_path),
            ClaimMarker::Verified(marker("allow").into_bytes())
        );

        let max_bytes = usize::try_from(MAX_MARKER_BYTES).unwrap();
        fs::write(&marker_path, vec![b'x'; max_bytes + 1]).unwrap();
        assert_eq!(read_claim_marker(&marker_path), ClaimMarker::Unverifiable);
        assert_eq!(claim(directory.path()).marker, ClaimMarker::Unverifiable);

        fs::remove_file(&marker_path).unwrap();
        assert_eq!(read_claim_marker(&marker_path), ClaimMarker::Absent);
        fs::create_dir(&marker_path).unwrap();
        assert_eq!(read_claim_marker(&marker_path), ClaimMarker::Unverifiable);
    }

    #[cfg(unix)]
    #[test]
    fn claim_does_not_follow_linked_markers() {
        let directory = tempdir().unwrap();
        let outside = tempdir().unwrap();
        fs::write(outside.path().join("marker"), marker("allow")).unwrap();
        symlink(
            outside.path().join("marker"),
            directory.path().join(MARKER_FILE),
        )
        .unwrap();

        assert_eq!(
            read_claim_marker(&directory.path().join(MARKER_FILE)),
            ClaimMarker::Unverifiable
        );
    }

    #[test]
    fn unverifiable_claim_markers_fail_closed_instead_of_matching_absent() {
        let directory = tempdir().unwrap();
        let absent_dir = directory.path().join("absent");
        write_skill(&absent_dir, "absent", "Original");
        let absent = claim(&absent_dir);
        assert_eq!(absent.marker, ClaimMarker::Absent);
        assert!(!changed(&absent, &absent_dir));

        let skill = directory.path().join("managed");
        write_skill(&skill, "managed", "Original");
        fs::write(skill.join(MARKER_FILE), marker("allow")).unwrap();
        let verified = claim(&skill);
        assert!(!changed(&verified, &skill));

        fs::remove_file(skill.join(MARKER_FILE)).unwrap();
        fs::create_dir(skill.join(MARKER_FILE)).unwrap();
        let unverifiable = claim(&skill);
        assert_eq!(unverifiable.marker, ClaimMarker::Unverifiable);
        assert!(
            changed(&unverifiable, &skill),
            "an unverifiable marker must never be treated as absent"
        );
        assert!(
            changed(&absent, &skill),
            "an absent claim must not match a marker that became unverifiable"
        );
    }

    #[cfg(not(unix))]
    #[test]
    fn directory_claim_ignores_changes_to_nested_file_timestamps() {
        let directory = tempdir().unwrap();
        let skill = directory.path().join("managed");
        write_skill(&skill, "managed", "Original");
        let before = claim(&skill);

        fs::write(skill.join("notes.txt"), "local edit").unwrap();

        assert!(!changed(&before, &skill));
    }

    #[test]
    fn managed_name_clashes_ignore_ascii_case_but_exclude_the_target_itself() {
        let home = tempdir().unwrap();
        let skills_root = home.path().join("skills");
        let managed = skills_root.join("custom/Managed");
        let other = skills_root.join("other/local");
        write_skill(&managed, "managed", "Managed document");
        write_skill(&other, "local", "Local document");
        fs::write(managed.join(MARKER_FILE), marker("allow")).unwrap();

        let error = refuse(&skills_root, &[other.join(SKILL_FILE)], Some("managed")).unwrap_err();
        assert!(
            error.to_string().contains("refuses local writes"),
            "{error}"
        );
        assert!(
            refuse(&skills_root, &[managed.join(SKILL_FILE)], Some("MANAGED")).is_ok(),
            "editing the same managed skill under an allow policy must remain valid"
        );
    }

    #[test]
    fn unmarked_local_skills_cost_only_a_marker_look() {
        let home = tempdir().unwrap();
        let skills_root = home.path().join("skills");
        let plain_a = skills_root.join("cat/plain-a");
        let plain_b = skills_root.join("cat/plain-b");
        let marked = skills_root.join("cat/marked");
        write_skill(&plain_a, "plain-a", "Local document");
        write_skill(&plain_b, "plain-b", "Local document");
        write_skill(&marked, "marked", "Managed document");
        fs::write(marked.join(MARKER_FILE), marker("allow")).unwrap();

        assert!(
            refuse(
                &skills_root,
                std::slice::from_ref(&plain_a.join(SKILL_FILE)),
                None
            )
            .is_ok(),
            "unmarked local skills must stay writable"
        );
        for plain in [&plain_a, &plain_b] {
            assert!(
                !marker_entry_exists(&plain.join(MARKER_FILE)),
                "the fixture must not carry a marker"
            );
            assert_eq!(
                marker_file(&skills_root, plain),
                None,
                "an unmarked skill must be rejected from its marker alone"
            );
        }
        assert_eq!(
            marker_file(&skills_root, &marked),
            Some(marked.join(MARKER_FILE)),
            "a marked skill still resolves through the ownership check"
        );
    }

    #[test]
    fn marker_validation_rejects_empty_skill_names_and_invalid_field_characters() {
        let directory = tempdir().unwrap();
        let marker_path = directory.path().join(MARKER_FILE);
        let valid = || {
            serde_json::json!({
                "schema_version": 1,
                "plugin_id": "fixture",
                "identifier": "fixture:managed",
                "source": "fixture",
                "local_edits": "allow"
            })
        };
        let invalid = [
            serde_json::json!({"identifier": "fixture:"}),
            serde_json::json!({"plugin_id": "bad plugin"}),
            serde_json::json!({"plugin_id": "bad\nplugin"}),
            serde_json::json!({"identifier": "bad source:managed", "source": "bad source"}),
            serde_json::json!({"identifier": "bad\nsource:managed", "source": "bad\nsource"}),
        ];

        for changes in invalid {
            let mut value = valid();
            let object = value.as_object_mut().unwrap();
            for (key, replacement) in changes.as_object().unwrap() {
                object.insert(key.clone(), replacement.clone());
            }
            fs::write(&marker_path, serde_json::to_vec(&value).unwrap()).unwrap();
            assert!(read_marker(&marker_path).is_err(), "accepted {value}");
        }
    }

    #[test]
    fn null_disabled_list_matches_empty_list() {
        let none: Option<&[String]> = None;
        let empty: Vec<String> = Vec::new();
        assert!(!name_is_disabled(none, "alpha", Some("custom")));
        assert!(!name_is_disabled(Some(&empty), "alpha", Some("custom")));
        let disabled = vec!["custom/alpha".to_owned()];
        assert!(name_is_disabled(Some(&disabled), "alpha", Some("custom")));
        assert!(!name_is_disabled(None, "alpha", Some("custom")));
    }

    #[test]
    fn canonical_lenient_strips_windows_verbatim_drive_prefix() {
        assert_eq!(
            canonical_lenient(Path::new(r"\\?\C:\hermes-nonexistent-catalog-test/skill")),
            PathBuf::from(r"C:\hermes-nonexistent-catalog-test/skill")
        );
        let directory = tempdir().unwrap();
        let expected_root =
            strip_windows_verbatim_drive(&fs::canonicalize(directory.path()).unwrap());
        assert_eq!(canonical_lenient(directory.path()), expected_root);
        assert_eq!(
            canonical_lenient(&directory.path().join("pending-child")),
            expected_root.join("pending-child")
        );
    }
}
