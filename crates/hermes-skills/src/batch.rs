//! Atomic multi-operation skill batches with path-bound rollback.
//!
//! Every touched skill is snapshotted before the first edit. A failure then
//! rolls back only the exact directories the batch resolved and completed
//! operations against, never a fresh name lookup that could hit a same-name
//! provider install in another category.
//!
//! Short and category-qualified aliases that resolve to the same directory are
//! grouped so their edits restore once. Restoration stages the slow copy in an
//! index-excluded swap directory beside the destination, rechecks catalog
//! ownership, and only then swaps directories. A provider that replaced the
//! marker or directory identity during the batch keeps its replacement.

#[cfg(unix)]
use std::collections::BTreeMap;
use std::collections::BTreeSet;
#[cfg(unix)]
use std::sync::atomic::Ordering;

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

#[cfg(unix)]
use hermes_security::PathPolicy;
#[cfg(unix)]
use std::path::Component;
use walkdir::WalkDir;

#[cfg(unix)]
use crate::catalog;
#[cfg(unix)]
use crate::catalog::CatalogClaim;
use crate::catalog::{MARKER_FILE, SKILL_SUPPORT_DIRS, is_excluded_dir_name};
use crate::error::SkillError;
use crate::frontmatter;
#[cfg(unix)]
use crate::frontmatter::SkillFrontmatter;
use crate::registry::SkillManager;
#[cfg(unix)]
use crate::registry::{
    DEFAULT_CATEGORY_DIR, FILE_CACHE_MAX_DOCUMENT_BYTES, MAX_DISCOVERED_SKILLS, MAX_INSTALL_DEPTH,
    MAX_INSTALL_FILE_BYTES, MAX_INSTALL_FILES, MAX_INSTALL_TOTAL_BYTES, STAGING_COUNTER,
    STAGING_DIR_PREFIX, SkillRecord, SkillSource, category_dir_name, read_bounded_file,
};
use crate::registry::{MAX_SKILL_DISCOVERY_DEPTH, SKILL_FILE, effective_root};
use hermes_core::{HermesError, HermesResult};

/// Maximum number of operations accepted in one batch.
#[cfg(unix)]
const MAX_BATCH_OPS: usize = 20;

/// Maximum number of files and directories retained in one rollback snapshot.
#[cfg(unix)]
const MAX_SNAPSHOT_ENTRIES: usize = MAX_INSTALL_FILES * 4;

/// Maximum bytes accepted for one batch text or file payload.
#[cfg(unix)]
const MAX_BATCH_PAYLOAD_BYTES: usize = frontmatter::MAX_SKILL_FILE_BYTES;

/// Maximum bytes accepted across every payload in one batch.
#[cfg(unix)]
const MAX_BATCH_TOTAL_PAYLOAD_BYTES: usize = 4 * 1024 * 1024;

/// Bound on pinned directory entries inspected while resolving batch targets.
const MAX_PINNED_SCAN_ENTRIES: usize = 4_096;

/// Maximum bytes accepted for one batch skill name or category.
#[cfg(unix)]
const MAX_BATCH_NAME_BYTES: usize = 256;

/// Maximum bytes accepted for one batch supporting-file path.
#[cfg(unix)]
const MAX_BATCH_PATH_BYTES: usize = 4_096;

/// One operation in an atomic skill batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkillBatchAction {
    /// Create a new skill from a complete `SKILL.md` document.
    Create,
    /// Replace one occurrence of text in a skill file.
    Patch,
    /// Write a supporting file below a skill directory.
    WriteFile,
    /// Remove a supporting file below a skill directory.
    RemoveFile,
}

impl SkillBatchAction {
    /// Stable wire name used in result rows and error messages.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Create => "create",
            Self::Patch => "patch",
            Self::WriteFile => "write_file",
            Self::RemoveFile => "remove_file",
        }
    }
}

/// One requested batch operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillBatchOp {
    /// Operation to apply.
    pub action: SkillBatchAction,
    /// Skill name, optionally category-qualified as `category/name`.
    pub name: String,
    /// Category override used when creating a skill.
    pub category: Option<String>,
    /// Complete `SKILL.md` document for a create.
    pub content: Option<String>,
    /// Exact text to replace for a patch.
    pub old_text: Option<String>,
    /// Replacement text for a patch.
    pub new_text: Option<String>,
    /// Whether a patch replaces every occurrence instead of exactly one.
    pub replace_all: bool,
    /// Supporting file path relative to the skill directory.
    pub file_path: Option<String>,
    /// Supporting file bytes for a write.
    pub file_content: Option<String>,
}

impl SkillBatchOp {
    /// Build a create operation from a complete skill document.
    #[must_use]
    pub fn create(name: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            action: SkillBatchAction::Create,
            name: name.into(),
            category: None,
            content: Some(content.into()),
            old_text: None,
            new_text: None,
            replace_all: false,
            file_path: None,
            file_content: None,
        }
    }

    /// Build a targeted patch operation.
    #[must_use]
    pub fn patch(
        name: impl Into<String>,
        old_text: impl Into<String>,
        new_text: impl Into<String>,
    ) -> Self {
        Self {
            action: SkillBatchAction::Patch,
            name: name.into(),
            category: None,
            content: None,
            old_text: Some(old_text.into()),
            new_text: Some(new_text.into()),
            replace_all: false,
            file_path: None,
            file_content: None,
        }
    }

    /// Build a supporting-file write operation.
    #[must_use]
    pub fn write_file(
        name: impl Into<String>,
        file_path: impl Into<String>,
        file_content: impl Into<String>,
    ) -> Self {
        Self {
            action: SkillBatchAction::WriteFile,
            name: name.into(),
            category: None,
            content: None,
            old_text: None,
            new_text: None,
            replace_all: false,
            file_path: Some(file_path.into()),
            file_content: Some(file_content.into()),
        }
    }

    /// Build a supporting-file removal operation.
    #[must_use]
    pub fn remove_file(name: impl Into<String>, file_path: impl Into<String>) -> Self {
        Self {
            action: SkillBatchAction::RemoveFile,
            name: name.into(),
            category: None,
            content: None,
            old_text: None,
            new_text: None,
            replace_all: false,
            file_path: Some(file_path.into()),
            file_content: None,
        }
    }

    /// Override the category used by a create operation.
    #[must_use]
    pub fn with_category(mut self, category: impl Into<String>) -> Self {
        self.category = Some(category.into());
        self
    }

    /// Replace every exact occurrence in a patch instead of requiring one.
    #[must_use]
    pub fn with_replace_all(mut self) -> Self {
        self.replace_all = true;
        self
    }
}

/// One successfully applied operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillBatchApplied {
    /// Requested skill name.
    pub name: String,
    /// Applied action.
    pub action: SkillBatchAction,
    /// Normalized supporting file path, when the action used one.
    pub file_path: Option<String>,
    /// Always `true`; failed operations are reported through the outcome.
    pub success: bool,
}

/// Outcome of an atomic batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillBatchOutcome {
    /// Whether every operation applied and committed.
    pub success: bool,
    /// Number of operations applied before success or failure.
    pub operations_applied: usize,
    /// Applied operation rows.
    pub results: Vec<SkillBatchApplied>,
    /// Index of the operation that failed, when any.
    pub failed_index: Option<usize>,
    /// Failure detail including the rollback note.
    pub error: Option<String>,
    /// Rollback summary; `None` when the batch committed.
    pub rollback_note: Option<String>,
    /// Whether rollback skipped or failed for at least one skill.
    pub rollback_failed: bool,
}

impl SkillBatchOutcome {
    fn before_apply(index: Option<usize>, error: String) -> Self {
        Self {
            success: false,
            operations_applied: 0,
            results: Vec::new(),
            failed_index: index,
            error: Some(error),
            rollback_note: None,
            rollback_failed: false,
        }
    }
}

#[cfg(unix)]
#[derive(Debug, Clone)]
struct OpPlan {
    directory: PathBuf,
    canonical: PathBuf,
    existing: bool,
    /// The directory is an orphan folder this batch gives its `SKILL.md`
    /// back to, so a `write_file` of the document may restore it.
    orphan_restore: bool,
    create_data: Option<(SkillFrontmatter, String)>,
}

#[cfg(unix)]
#[derive(Debug, Clone)]
struct LinkedFileSnapshot {
    path: PathBuf,
    bytes: Vec<u8>,
    expected: Vec<u8>,
}

#[cfg(unix)]
#[derive(Debug, Clone)]
struct TargetSnapshot {
    directory: PathBuf,
    snapshot: Option<PathBuf>,
    pre_existed: bool,
    external: Option<LinkedFileSnapshot>,
    existed: bool,
}

#[cfg(unix)]
type CapturedSnapshots = (
    BTreeMap<PathBuf, TargetSnapshot>,
    BTreeMap<PathBuf, CatalogClaim>,
);

#[cfg(unix)]
#[derive(Debug, Clone)]
struct AppliedOp {
    target: PathBuf,
    result: SkillBatchApplied,
}

#[cfg(unix)]
#[derive(Debug, Clone)]
struct RollbackReport {
    note: String,
    failed: bool,
    preserve_snapshots: bool,
}

/// One patch already applied to a file in the current batch: the anchor it
/// replaced and the document text that existed before it.
#[cfg(unix)]
#[derive(Debug, Clone)]
struct PatchHistoryEntry {
    anchor: String,
    before: String,
}

/// Per-file patch history for one batch.
///
/// A later operation that reuses text an earlier anchor already replaced must
/// not silently land on a similar passage the batch never wrote. The history
/// exists only for the duration of one `apply_batch` call.
#[cfg(unix)]
#[derive(Debug, Default)]
struct PatchHistory {
    entries: BTreeMap<PathBuf, Vec<PatchHistoryEntry>>,
}

#[cfg(unix)]
impl PatchHistory {
    fn record(&mut self, target: &Path, anchor: &str, before: &str) {
        self.entries
            .entry(batch_target_key(target))
            .or_default()
            .push(PatchHistoryEntry {
                anchor: anchor.to_owned(),
                before: before.to_owned(),
            });
    }

    /// Refuse a patch that only matches an unchanged twin of text an earlier
    /// operation of this batch replaced.
    ///
    /// The match must be unique in the current document and its whole lines
    /// must survive verbatim in every snapshot recorded for the file. A block
    /// the batch itself wrote fails that survival test and stays patchable.
    fn stale_error(&self, target: &Path, content: &str, old_text: &str) -> Option<String> {
        let entries = self.entries.get(&batch_target_key(target))?;
        if !entries.iter().any(|entry| entry.anchor.contains(old_text)) {
            return None;
        }
        let mut matches = content.match_indices(old_text);
        let (start, found) = matches.next()?;
        if matches.next().is_some() {
            return None;
        }
        let end = start.saturating_add(found.len());
        let left = content
            .get(..start)
            .and_then(|head| head.rfind('\n'))
            .map_or(0, |index| index.saturating_add(1));
        let search_from = start.max(end.saturating_sub(1));
        let right = content.get(search_from..).map_or(content.len(), |tail| {
            tail.find('\n')
                .map_or(content.len(), |index| search_from.saturating_add(index))
        });
        let block = content.get(left..right)?;
        let block = block.trim_end_matches('\r');
        if block.is_empty() {
            return None;
        }
        if !old_text.contains('\n') && block.trim_end() != old_text.trim_end() {
            // An exact substring of a larger line is not the same passage a
            // line-anchored earlier operation replaced.
            return None;
        }
        let needle = format!("\n{block}\n");
        let unchanged_everywhere = entries
            .iter()
            .all(|entry| format!("\n{}\n", entry.before.replace("\r\n", "\n")).contains(&needle));
        if !unchanged_everywhere {
            return None;
        }
        Some(
            "old_string is text that an earlier operation in this batch already replaced. The closest text left is a different passage, so it was not changed. Write old_string as the earlier operations leave the file, or combine both changes into one operation."
                .to_owned(),
        )
    }
}

impl SkillManager {
    /// Apply a list of skill operations atomically.
    ///
    /// All targets are resolved and snapshotted before the first edit. On any
    /// failure the completed operations are rolled back against their original
    /// resolved directories; aliases that share one directory restore once.
    ///
    /// Platforms without descriptor-relative directory confinement refuse the
    /// batch instead of falling back to path-based mutations.
    #[must_use]
    pub fn apply_batch(&self, operations: &[SkillBatchOp]) -> SkillBatchOutcome {
        #[cfg(unix)]
        {
            self.apply_batch_with_restores(operations, &Self::restore_names(operations))
        }
        #[cfg(not(unix))]
        {
            let _ = operations;
            SkillBatchOutcome::before_apply(
                None,
                "atomic skill batches require descriptor-relative directory confinement, which this platform does not provide".to_owned(),
            )
        }
    }

    /// Apply a batch with an explicit set of the names an earlier operation
    /// gives a `SKILL.md` back to.
    ///
    /// A caller that resolves targets itself (an approved pending record, for
    /// instance) passes the restores it saw, so every operation on such a
    /// name targets the orphan folder the restore brings back.
    #[must_use]
    pub fn apply_batch_with_restores(
        &self,
        operations: &[SkillBatchOp],
        restores: &BTreeSet<String>,
    ) -> SkillBatchOutcome {
        #[cfg(unix)]
        {
            self.apply_batch_inner(operations, restores)
        }
        #[cfg(not(unix))]
        {
            let _ = (operations, restores);
            SkillBatchOutcome::before_apply(
                None,
                "atomic skill batches require descriptor-relative directory confinement, which this platform does not provide".to_owned(),
            )
        }
    }

    /// The names of the `write_file` operations that restore a `SKILL.md`.
    #[cfg(unix)]
    fn restore_names(operations: &[SkillBatchOp]) -> BTreeSet<String> {
        operations
            .iter()
            .filter(|operation| {
                operation.action == SkillBatchAction::WriteFile
                    && operation.file_path.as_deref() == Some(SKILL_FILE)
            })
            .map(|operation| operation.name.clone())
            .collect()
    }
}

#[cfg(unix)]
impl SkillManager {
    fn apply_batch_inner(
        &self,
        operations: &[SkillBatchOp],
        restores: &BTreeSet<String>,
    ) -> SkillBatchOutcome {
        let _write_guard = self.write_lock();
        if let Err((index, message)) = validate_operations(operations) {
            return SkillBatchOutcome::before_apply(index, message);
        }
        let mut pending_creates = BTreeMap::new();
        let mut plans = Vec::with_capacity(operations.len());
        for (index, operation) in operations.iter().enumerate() {
            match self.plan_operation(operation, &pending_creates, restores) {
                Ok(plan) => {
                    if operation.action == SkillBatchAction::Create {
                        register_pending_create(&mut pending_creates, operation, &plan);
                    }
                    plans.push(plan);
                }
                Err(error) => {
                    return SkillBatchOutcome::before_apply(
                        Some(index),
                        format!(
                            "operations[{index}] ({} on '{}') failed: {error}",
                            operation.action.as_str(),
                            operation.name
                        ),
                    );
                }
            }
        }
        if let Err((index, message)) = validate_batch_targets(operations, &plans) {
            return SkillBatchOutcome::before_apply(Some(index), message);
        }
        let skills_root = self.skills_root().to_path_buf();
        let snapshot_root = match allocate_staging_dir(&skills_root, "batch") {
            Ok(path) => path,
            Err(error) => return SkillBatchOutcome::before_apply(None, error.to_string()),
        };
        let (mut snapshots, claims) =
            match Self::capture_snapshots(&skills_root, &snapshot_root, &plans) {
                Ok(captured) => captured,
                Err(outcome) => return outcome,
            };
        if plans.iter().any(|plan| {
            plan.existing
                && snapshots
                    .get(&plan.canonical)
                    .is_none_or(|snapshot| snapshot.snapshot.is_none())
        }) {
            let _ = remove_confined_tree(&skills_root, &snapshot_root);
            return SkillBatchOutcome::before_apply(
                None,
                "Could not take an undo copy of every skill in this batch; nothing was changed"
                    .to_owned(),
            );
        }

        let mut applied = Vec::new();
        let mut patch_history = PatchHistory::default();
        for (index, (operation, plan)) in operations.iter().zip(&plans).enumerate() {
            let failure = match self.apply_one(operation, plan, &skills_root, &mut patch_history) {
                Ok((file_path, skill_document)) => {
                    let wrote_skill_md = operation.action == SkillBatchAction::Patch
                        && file_path.as_deref().is_none_or(|path| path == SKILL_FILE);
                    applied.push(AppliedOp {
                        target: plan.canonical.clone(),
                        result: SkillBatchApplied {
                            name: operation.name.clone(),
                            action: operation.action,
                            file_path,
                            success: true,
                        },
                    });
                    if wrote_skill_md
                        && let (Some(document), Some(linked)) = (
                            skill_document,
                            snapshots
                                .get_mut(&plan.canonical)
                                .and_then(|snapshot| snapshot.external.as_mut()),
                        )
                    {
                        linked.expected = document;
                    }
                    None
                }
                Err(error) => Some(error),
            };
            if let Some(error) = failure {
                let rollback = rollback_batch_locked(self, &snapshots, &applied, &claims);
                if !rollback.preserve_snapshots {
                    let _ = remove_confined_tree(&skills_root, &snapshot_root);
                }
                return SkillBatchOutcome {
                    success: false,
                    operations_applied: applied.len(),
                    results: applied.iter().map(|entry| entry.result.clone()).collect(),
                    failed_index: Some(index),
                    error: Some(format!(
                        "operations[{index}] ({} on '{}') failed: {error} - batch aborted, {}.",
                        operation.action.as_str(),
                        operation.name,
                        rollback.note
                    )),
                    rollback_note: Some(rollback.note),
                    rollback_failed: rollback.failed,
                };
            }
        }
        let _ = remove_confined_tree(&skills_root, &snapshot_root);
        SkillBatchOutcome {
            success: true,
            operations_applied: applied.len(),
            results: applied.into_iter().map(|entry| entry.result).collect(),
            failed_index: None,
            error: None,
            rollback_note: None,
            rollback_failed: false,
        }
    }

    fn capture_snapshots(
        skills_root: &Path,
        snapshot_root: &Path,
        plans: &[OpPlan],
    ) -> Result<CapturedSnapshots, SkillBatchOutcome> {
        let mut snapshots = BTreeMap::new();
        let mut claims = BTreeMap::new();
        for plan in plans {
            if snapshots.contains_key(&plan.canonical) {
                continue;
            }
            let snapshot = if plan.existing {
                let path = snapshot_root.join(format!("snapshot-{}", snapshots.len()));
                if let Err(error) = copy_tree(skills_root, &plan.directory, &path) {
                    let _ = remove_confined_tree(skills_root, snapshot_root);
                    return Err(SkillBatchOutcome::before_apply(
                        None,
                        format!(
                            "Could not snapshot '{}' for atomic batch: {error}",
                            plan.directory.display()
                        ),
                    ));
                }
                Some(path)
            } else {
                None
            };
            let external = if plan.existing {
                match external_skill_md(skills_root, &plan.directory) {
                    Ok(external) => external,
                    Err(error) => {
                        let _ = remove_confined_tree(skills_root, snapshot_root);
                        return Err(SkillBatchOutcome::before_apply(
                            None,
                            format!(
                                "Could not snapshot '{}' for atomic batch: {error}",
                                plan.directory.join(SKILL_FILE).display()
                            ),
                        ));
                    }
                }
            } else {
                None
            };
            claims.insert(plan.canonical.clone(), catalog::claim(&plan.directory));
            snapshots.insert(
                plan.canonical.clone(),
                TargetSnapshot {
                    directory: plan.directory.clone(),
                    snapshot,
                    pre_existed: plan.existing,
                    external,
                    existed: plan.existing,
                },
            );
        }
        Ok((snapshots, claims))
    }

    fn plan_operation(
        &self,
        operation: &SkillBatchOp,
        pending_creates: &BTreeMap<String, OpPlan>,
        restores: &BTreeSet<String>,
    ) -> HermesResult<OpPlan> {
        if operation.action == SkillBatchAction::Create {
            let raw = operation.content.as_deref().ok_or_else(|| {
                HermesError::Validation("content is required for 'create'".to_owned())
            })?;
            frontmatter::validate_ingested_document(raw)?;
            let parsed = frontmatter::parse_skill_markdown(raw)?;
            frontmatter::validate_ingested_frontmatter(&parsed.frontmatter)?;
            let mut fm = parsed.frontmatter;
            let (qualified_category, leaf) = split_qualified(&operation.name);
            if fm.name.as_str() != leaf {
                return Err(HermesError::Validation(format!(
                    "create content declares skill '{}' but operation targets '{leaf}'",
                    fm.name
                )));
            }
            if let Some(category) = operation.category.as_deref().or(qualified_category) {
                fm.category = Some(category.to_owned());
            }
            let category = category_dir_name(&fm)?;
            let directory = self.skills_root().join(category).join(&fm.name);
            if pending_creates
                .values()
                .any(|planned| planned.directory == directory)
            {
                return Err(HermesError::from(SkillError::Conflict(format!(
                    "skill '{}' is already created earlier in this batch",
                    fm.name
                ))));
            }
            hermes_core::ensure_private_dir(self.skills_root())?;
            let policy = PathPolicy::new(effective_root(self.skills_root()))?;
            let existing = confined_entry_exists(&policy, self.skills_root(), &directory)?;
            if existing {
                return Err(HermesError::from(SkillError::Conflict(format!(
                    "skill '{}' already exists at {}. If it is this skill's own folder missing its \
                     SKILL.md, restore it with action='write_file', file_path='SKILL.md'.",
                    fm.name,
                    directory.join(SKILL_FILE).display()
                ))));
            }
            if let Some(record) = self.find_batch_skill(&fm.name)? {
                return Err(HermesError::from(SkillError::Conflict(format!(
                    "skill '{}' already exists at {}",
                    fm.name,
                    record.path.display()
                ))));
            }
            let canonical = catalog::canonical_lenient(&directory);
            Ok(OpPlan {
                directory,
                canonical,
                existing,
                orphan_restore: false,
                create_data: Some((fm, parsed.body)),
            })
        } else {
            if let Some(planned) = pending_create(pending_creates, &operation.name) {
                let mut plan = planned.clone();
                plan.create_data = None;
                return Ok(plan);
            }
            if let Some(record) = self.find_batch_skill(&operation.name)? {
                let directory = record.path.parent().map_or_else(
                    || self.skills_root().join(DEFAULT_CATEGORY_DIR),
                    Path::to_path_buf,
                );
                let canonical = catalog::canonical_lenient(&directory);
                return Ok(OpPlan {
                    directory,
                    canonical,
                    existing: true,
                    orphan_restore: false,
                    create_data: None,
                });
            }
            // A folder this batch gives its `SKILL.md` back to is a target
            // like any other. A bare name two such folders share resolves to
            // nothing: once an earlier operation restores one of them, it
            // would mean that one.
            let directory = match find_orphan_skill_dir(self.skills_root(), &operation.name) {
                Ok(Some(orphan)) if restores.contains(&operation.name) => orphan,
                Ok(_) => {
                    return Err(HermesError::from(SkillError::NotFound(format!(
                        "skill '{}' not found in the writable user skills root",
                        operation.name
                    ))));
                }
                Err(message) => {
                    return Err(HermesError::from(SkillError::Conflict(message)));
                }
            };
            let canonical = catalog::canonical_lenient(&directory);
            Ok(OpPlan {
                directory,
                canonical,
                existing: true,
                orphan_restore: true,
                create_data: None,
            })
        }
    }

    /// Every readable user skill, including same-display-name copies that
    /// full discovery would de-duplicate.
    fn user_skill_records(&self) -> HermesResult<Vec<SkillRecord>> {
        let root = self.skills_root().to_path_buf();
        let effective = effective_root(&root);
        if !effective.is_dir() {
            return Ok(Vec::new());
        }
        let policy = PathPolicy::new(&effective)?;
        let walk = WalkDir::new(&effective)
            .follow_links(false)
            .max_depth(MAX_SKILL_DISCOVERY_DEPTH + 1)
            .sort_by_file_name()
            .into_iter()
            .filter_entry(|entry| {
                entry.depth() == 0
                    || !entry.file_type().is_dir()
                    || !entry
                        .file_name()
                        .as_encoded_bytes()
                        .starts_with(STAGING_DIR_PREFIX.as_bytes())
            });
        let mut records = Vec::new();
        let mut walked = 0_usize;
        for entry in walk {
            walked = walked.saturating_add(1);
            if walked > MAX_DISCOVERED_SKILLS.saturating_mul(16) {
                break;
            }
            let Ok(entry) = entry else {
                continue;
            };
            if !entry.file_type().is_file() || entry.file_name() != OsStr::new(SKILL_FILE) {
                continue;
            }
            let file = match policy.open_read(entry.path()) {
                Ok(file) => file,
                Err(error) => {
                    tracing::debug!(
                        path = %entry.path().display(),
                        error = %error,
                        "skipping unreadable user skill in batch lookup"
                    );
                    continue;
                }
            };
            match self.cached_record_from_file(SkillSource::UserHome, entry.path(), &file) {
                Ok(record) => {
                    records.push(record);
                    if records.len() >= MAX_DISCOVERED_SKILLS {
                        break;
                    }
                }
                Err(error) => tracing::debug!(
                    path = %entry.path().display(),
                    error = %error,
                    "skipping malformed user skill in batch lookup"
                ),
            }
        }
        Ok(records)
    }

    /// Resolve a batch target directory-first, then by a unique display name.
    ///
    /// Directory spellings win over display names. A display name held by two
    /// distinct skills resolves to nothing, because guessing could mutate the
    /// wrong skill; callers can retry with a directory spelling.
    fn find_batch_skill(&self, name: &str) -> HermesResult<Option<SkillRecord>> {
        let records = self.user_skill_records()?;
        let (qualified_category, qualified_leaf) = split_qualified(name);
        let mut directory_matches: Vec<&SkillRecord> = records
            .iter()
            .filter(|record| {
                let Some(directory) = record.path.parent() else {
                    return false;
                };
                match qualified_category {
                    Some(category) => {
                        directory
                            .file_name()
                            .is_some_and(|value| value == OsStr::new(qualified_leaf))
                            && directory
                                .parent()
                                .and_then(Path::file_name)
                                .is_some_and(|value| value == OsStr::new(category))
                    }
                    None => directory
                        .file_name()
                        .is_some_and(|value| value == OsStr::new(name)),
                }
            })
            .collect();
        directory_matches.sort_by(|left, right| left.path.cmp(&right.path));
        if let Some(record) = directory_matches.first() {
            return Ok(Some(SkillRecord::clone(*record)));
        }
        let mut display_matches = records
            .iter()
            .filter(|record| record.name == name)
            .collect::<Vec<_>>();
        display_matches.sort_by(|left, right| left.path.cmp(&right.path));
        match display_matches.as_slice() {
            [only] => Ok(Some(SkillRecord::clone(*only))),
            _ => Ok(None),
        }
    }

    fn apply_one(
        &self,
        operation: &SkillBatchOp,
        plan: &OpPlan,
        skills_root: &Path,
        patch_history: &mut PatchHistory,
    ) -> HermesResult<(Option<String>, Option<Vec<u8>>)> {
        match operation.action {
            SkillBatchAction::Create => {
                let (fm, body) = plan.create_data.as_ref().ok_or_else(|| {
                    HermesError::Validation("create plan is missing parsed content".to_owned())
                })?;
                catalog::refuse(
                    skills_root,
                    std::slice::from_ref(&plan.directory),
                    Some(operation.name.as_str()),
                )?;
                self.create_locked(fm, body)?;
                Ok((None, None))
            }
            SkillBatchAction::Patch => {
                Self::apply_patch(operation, plan, skills_root, patch_history)
            }
            SkillBatchAction::WriteFile => {
                let action = SkillBatchAction::WriteFile;
                let file_path = operation.file_path.as_deref();
                let (target, normalized) = operation_target(plan, action, file_path)?;
                let policy = PathPolicy::new(effective_root(skills_root))?;
                let resolved = resolve_operation_target(&policy, plan, action, file_path, &target)?;
                refuse_targets(skills_root, plan, &resolved, None)?;
                let bytes = operation.file_content.as_deref().ok_or_else(|| {
                    HermesError::Validation("file_content is required for 'write_file'".to_owned())
                })?;
                // The document a restore writes back becomes the skill's own,
                // so it is held to the same bar as a created one.
                if plan.orphan_restore && target == plan.directory.join(SKILL_FILE) {
                    validate_restore_document(&plan.directory, bytes)?;
                }
                policy.write_atomic(policy_path(skills_root, &target), bytes.as_bytes(), true)?;
                Ok((normalized, None))
            }
            SkillBatchAction::RemoveFile => {
                let action = SkillBatchAction::RemoveFile;
                let file_path = operation.file_path.as_deref();
                let (target, normalized) = operation_target(plan, action, file_path)?;
                let policy = PathPolicy::new(effective_root(skills_root))?;
                let resolved = resolve_operation_target(&policy, plan, action, file_path, &target)?;
                refuse_targets(skills_root, plan, &resolved, None)?;
                let _ = policy.check_write(&target)?;
                if !unlink_regular_at(&policy, skills_root, &target)? {
                    return Err(HermesError::from(SkillError::NotFound(format!(
                        "skill file to remove is missing: {}",
                        target.display()
                    ))));
                }
                // Tidy-up after a removal that already happened: directories
                // the removed file emptied are pruned, strictly inside the
                // skill directory, and a failure to tidy never fails the
                // completed removal.
                tidy_empty_parents(&policy, skills_root, &target, &plan.directory);
                Ok((normalized, None))
            }
        }
    }

    fn apply_patch(
        operation: &SkillBatchOp,
        plan: &OpPlan,
        skills_root: &Path,
        patch_history: &mut PatchHistory,
    ) -> HermesResult<(Option<String>, Option<Vec<u8>>)> {
        let action = SkillBatchAction::Patch;
        let file_path = operation.file_path.as_deref();
        let (target, normalized) = operation_target(plan, action, file_path)?;
        let policy = PathPolicy::new(effective_root(skills_root))?;
        let resolved = resolve_operation_target(&policy, plan, action, file_path, &target)?;
        refuse_targets(skills_root, plan, &resolved, None)?;
        let old_text = operation.old_text.as_deref().ok_or_else(|| {
            HermesError::Validation("old_text is required for 'patch'".to_owned())
        })?;
        if old_text.is_empty() {
            return Err(HermesError::Validation(
                "patch old_text must not be empty".to_owned(),
            ));
        }
        let new_text = operation.new_text.as_deref().ok_or_else(|| {
            HermesError::Validation("new_text is required for 'patch'".to_owned())
        })?;
        let is_skill_md = target == plan.directory.join(SKILL_FILE);
        let mut patched_document = None;
        let mut applied_base = None;
        write_document(
            skills_root,
            plan,
            action,
            file_path,
            &target,
            |resolved, bytes| {
                let raw = std::str::from_utf8(bytes).map_err(|_| {
                    HermesError::from(SkillError::Validation(
                        "skill document is not valid UTF-8".to_owned(),
                    ))
                })?;
                let occurrences = raw.matches(old_text).count();
                if occurrences == 0 {
                    return Err(HermesError::from(SkillError::NotFound(format!(
                        "patch target text not found in skill '{}'",
                        operation.name
                    ))));
                }
                if occurrences > 1 && !operation.replace_all {
                    return Err(HermesError::from(SkillError::Conflict(format!(
                        "patch target text is ambiguous: {occurrences} occurrences in skill '{}'",
                        operation.name
                    ))));
                }
                if let Some(error) = patch_history.stale_error(&target, raw, old_text) {
                    return Err(HermesError::from(SkillError::Conflict(error)));
                }
                let patched = if operation.replace_all {
                    raw.replace(old_text, new_text)
                } else {
                    raw.replacen(old_text, new_text, 1)
                };
                if is_skill_md {
                    frontmatter::validate_ingested_document(&patched)?;
                    let parsed = frontmatter::parse_skill_markdown(&patched)?;
                    frontmatter::validate_ingested_frontmatter(&parsed.frontmatter)?;
                    let directory_name = plan.directory.file_name().ok_or_else(|| {
                        HermesError::from(SkillError::NotFound(format!(
                            "skill directory '{}' has no name",
                            plan.directory.display()
                        )))
                    })?;
                    if directory_name != OsStr::new(&parsed.frontmatter.name) {
                        return Err(HermesError::Validation(format!(
                            "patch must not rename skill '{}' to '{}'",
                            directory_name.to_string_lossy(),
                            parsed.frontmatter.name
                        )));
                    }
                    refuse_targets(
                        skills_root,
                        plan,
                        resolved,
                        Some(parsed.frontmatter.name.as_str()),
                    )?;
                }
                applied_base = Some(raw.to_owned());
                patched_document = Some(patched.as_bytes().to_vec());
                Ok(patched.into_bytes())
            },
        )?;
        if let Some(before) = applied_base {
            patch_history.record(&target, old_text, &before);
        }
        Ok((normalized, patched_document))
    }
}

#[cfg(unix)]
fn unlink_regular_at(policy: &PathPolicy, skills_root: &Path, target: &Path) -> HermesResult<bool> {
    let Some(parent) = target.parent() else {
        return Err(HermesError::from(SkillError::Security(format!(
            "skill file has no parent: {}",
            target.display()
        ))));
    };
    let name = path_file_name_str(target, "skill file")?;
    let (parent_fd, _) = match policy.open_dir(policy_path(skills_root, parent)) {
        Ok(opened) => opened,
        Err(HermesError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(false);
        }
        Err(error) => return Err(error),
    };
    Ok(PathPolicy::unlink_regular_in_dir(&parent_fd, name)?)
}

/// Prune directories a removed file emptied, walking up strictly inside the
/// skill directory and stopping at the first directory that still holds entries.
///
/// This is tidy-up after a removal that already happened: every directory is
/// proven empty before a removal is attempted, and any failure is logged at
/// debug level instead of failing the completed removal.
#[cfg(unix)]
fn tidy_empty_parents(
    policy: &PathPolicy,
    skills_root: &Path,
    removed_file: &Path,
    skill_directory: &Path,
) {
    let mut candidate = removed_file.parent().map(Path::to_path_buf);
    while let Some(directory) = candidate {
        if directory == skill_directory || !directory.starts_with(skill_directory) {
            break;
        }
        let (Some(parent), Some(name)) = (directory.parent(), directory.file_name()) else {
            break;
        };
        let Some(name) = name.to_str() else {
            break;
        };
        let opened = policy
            .open_dir(policy_path(skills_root, &directory))
            .map(|(fd, _)| fd);
        let Ok(dir_fd) = opened else {
            break;
        };
        let empty = PathPolicy::read_dir_entries_in_dir_bounded(&dir_fd, 1)
            .is_ok_and(|(entries, truncated)| !truncated && entries.is_empty());
        drop(dir_fd);
        if !empty {
            break;
        }
        let opened = policy
            .open_dir(policy_path(skills_root, parent))
            .map(|(fd, _)| fd);
        let Ok(parent_fd) = opened else {
            break;
        };
        if let Err(error) = PathPolicy::remove_empty_dir_in_dir(&parent_fd, name) {
            tracing::debug!(
                path = %directory.display(),
                error = %error,
                "skill file cleanup could not remove an emptied directory"
            );
            break;
        }
        candidate = Some(parent.to_path_buf());
    }
}

#[cfg(unix)]
fn pending_create<'a>(pending: &'a BTreeMap<String, OpPlan>, name: &str) -> Option<&'a OpPlan> {
    let (category, leaf) = split_qualified(name);
    if category.is_some() {
        pending.get(name)
    } else {
        pending.get(name).or_else(|| pending.get(leaf))
    }
}

#[cfg(unix)]
fn register_pending_create(
    pending: &mut BTreeMap<String, OpPlan>,
    operation: &SkillBatchOp,
    plan: &OpPlan,
) {
    pending.insert(operation.name.clone(), plan.clone());
    let Some((frontmatter, _)) = plan.create_data.as_ref() else {
        return;
    };
    pending.insert(frontmatter.name.clone(), plan.clone());
    if let Some(category) = plan
        .directory
        .parent()
        .and_then(Path::file_name)
        .and_then(OsStr::to_str)
    {
        pending.insert(format!("{category}/{}", frontmatter.name), plan.clone());
    }
}

/// Resolve the real file an operation writes, so aliases that spell the same
/// skill differently share one key.
#[cfg(unix)]
fn batch_target_key(path: &Path) -> PathBuf {
    let canonical = catalog::canonical_lenient(path);
    #[cfg(windows)]
    {
        return PathBuf::from(canonical.to_string_lossy().to_lowercase());
    }
    #[cfg(not(windows))]
    {
        canonical
    }
}

/// Whether `path` is a real directory: a symlink to one is a redirect, never
/// a skill folder of its own.
fn is_real_directory(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.is_dir())
}

/// Whether any skill document lies below `directory`, which makes it a
/// category of live skills rather than one orphan folder.
///
/// The walk is bounded; a folder that cannot be walked within the bounds, or
/// whose walk reports an I/O error, counts as a category, so an unreadable
/// nested document or oversized tree is never resurrected as an orphan.
fn has_skill_document_below(directory: &Path) -> bool {
    let walk = WalkDir::new(directory)
        .follow_links(false)
        .max_depth(MAX_SKILL_DISCOVERY_DEPTH)
        .sort_by_file_name()
        .into_iter()
        .map(|entry| {
            entry.map(|entry| {
                entry.file_type().is_file() && entry.file_name() == OsStr::new(SKILL_FILE)
            })
        });
    walk_reaches_skill_document(walk)
}

/// Whether a bounded subtree walk reaches a `SKILL.md` regular file.
///
/// A walk error or a walk that exceeds [`MAX_PINNED_SCAN_ENTRIES`] counts as a
/// document below: an unwalkable or oversized folder is treated as a category,
/// never restored as an orphan.
fn walk_reaches_skill_document<I, E>(walk: I) -> bool
where
    I: IntoIterator<Item = Result<bool, E>>,
{
    let mut visited = 0_usize;
    for entry in walk {
        visited += 1;
        if visited > MAX_PINNED_SCAN_ENTRIES {
            return true;
        }
        let Ok(is_skill_document) = entry else {
            return true;
        };
        if is_skill_document {
            return true;
        }
    }
    false
}

/// Whether a top-level folder is a category rather than one orphan skill: it
/// carries the catalog's own marker, or holds a folder no skill package has.
fn is_category_root(directory: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return true;
    };
    let mut visited = 0_usize;
    for entry in entries {
        visited += 1;
        if visited > MAX_PINNED_SCAN_ENTRIES {
            return true;
        }
        let Ok(entry) = entry else {
            return true;
        };
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name == MARKER_FILE {
            return true;
        }
        let Ok(metadata) = entry.metadata() else {
            return true;
        };
        if metadata.is_dir() && !SKILL_SUPPORT_DIRS.contains(&name.as_ref()) {
            return true;
        }
    }
    false
}

/// Resolve a skill folder missing its `SKILL.md`, for an explicit `write_file`
/// of the document that would restore it.
///
/// Only the writable user skills root is scanned, a category is never
/// resurrected as a skill, and a bare name shared by two folders resolves to
/// nothing: once an earlier operation restores one of them, it would mean
/// that one. A root that cannot be scanned within the entry cap is refused
/// rather than partially searched.
pub(crate) fn find_orphan_skill_dir(
    skills_root: &Path,
    name: &str,
) -> Result<Option<PathBuf>, String> {
    let normalized = name.replace('\\', "/");
    let parts: Vec<&str> = normalized.split('/').collect();
    if !(1..=2).contains(&parts.len()) {
        return Ok(None);
    }
    for part in &parts {
        if frontmatter::validate_slug(part).is_err() {
            return Ok(None);
        }
    }
    let root = effective_root(skills_root);
    if !root.is_dir() {
        return Ok(None);
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if parts.len() == 2 {
        candidates.push(root.join(parts[0]).join(parts[1]));
    } else {
        candidates.push(root.join(parts[0]));
        let Ok(entries) = std::fs::read_dir(&root) else {
            return Ok(None);
        };
        let mut visited = 0_usize;
        for entry in entries {
            visited += 1;
            if visited > MAX_PINNED_SCAN_ENTRIES {
                return Err(format!(
                    "The user skills root holds more than {MAX_PINNED_SCAN_ENTRIES} entries; refusing bare-name orphan scan for '{name}' so the wrong folder is never changed."
                ));
            }
            let entry = entry.map_err(|error| {
                format!("Could not scan the user skills root for bare skill name '{name}': {error}")
            })?;
            let path = entry.path();
            if is_real_directory(&path) {
                candidates.push(path.join(parts[0]));
            }
        }
    }
    let mut matches: Vec<PathBuf> = Vec::new();
    for candidate in candidates {
        if !is_real_directory(&candidate) {
            continue;
        }
        let Some(parent) = candidate.parent() else {
            continue;
        };
        let top_level = parent == root;
        if !top_level
            && (!is_real_directory(parent)
                || parent.join(SKILL_FILE).exists()
                || SKILL_SUPPORT_DIRS
                    .contains(&candidate.file_name().and_then(OsStr::to_str).unwrap_or("")))
        {
            continue;
        }
        if std::fs::symlink_metadata(candidate.join(SKILL_FILE)).is_ok() {
            continue;
        }
        if candidate.strip_prefix(&root).ok().is_none_or(|relative| {
            relative.components().any(|component| {
                component
                    .as_os_str()
                    .to_str()
                    .is_some_and(is_excluded_dir_name)
            })
        }) {
            continue;
        }
        if has_skill_document_below(&candidate) {
            continue;
        }
        if top_level && is_category_root(&candidate) {
            continue;
        }
        matches.push(candidate);
    }
    match matches.as_slice() {
        [] => Ok(None),
        [only] => Ok(Some(only.clone())),
        _ => Err(format!(
            "Multiple orphan directories match '{name}'; use '<category>/<name>'."
        )),
    }
}

/// Validate the document a `write_file` restore puts back: it must parse,
/// pass ingestion validation, and name the folder it lands in.
pub(crate) fn validate_restore_document(directory: &Path, content: &str) -> HermesResult<()> {
    frontmatter::validate_ingested_document(content)?;
    let parsed = frontmatter::parse_skill_markdown(content)?;
    frontmatter::validate_ingested_frontmatter(&parsed.frontmatter)?;
    let leaf = directory
        .file_name()
        .and_then(OsStr::to_str)
        .ok_or_else(|| {
            HermesError::from(SkillError::Validation(format!(
                "skill folder '{}' has no name",
                directory.display()
            )))
        })?;
    if parsed.frontmatter.name != leaf {
        return Err(HermesError::from(SkillError::Validation(format!(
            "restore must not name skill '{}' in folder '{leaf}'",
            parsed.frontmatter.name
        ))));
    }
    Ok(())
}

/// Refuse a destructive batch operation on a file an earlier operation
/// already touched: writing one file twice through two names would silently
/// discard the first write.
#[cfg(unix)]
fn validate_batch_targets(
    operations: &[SkillBatchOp],
    plans: &[OpPlan],
) -> Result<(), (usize, String)> {
    let mut touched: BTreeMap<PathBuf, usize> = BTreeMap::new();
    for (index, (operation, plan)) in operations.iter().zip(plans).enumerate() {
        let target = match operation.action {
            SkillBatchAction::Create => plan.directory.join(SKILL_FILE),
            SkillBatchAction::Patch
            | SkillBatchAction::WriteFile
            | SkillBatchAction::RemoveFile => {
                // An unusable path still fails at apply time with the usual
                // rollback note; the clobber check only needs resolvable ones.
                let Ok((target, _)) =
                    operation_target(plan, operation.action, operation.file_path.as_deref())
                else {
                    continue;
                };
                target
            }
        };
        let key = batch_target_key(&target);
        let destructive = matches!(
            operation.action,
            SkillBatchAction::Create | SkillBatchAction::WriteFile | SkillBatchAction::RemoveFile
        );
        if destructive && let Some(previous) = touched.get(&key) {
            return Err((
                index,
                format!(
                    "operations[{index}] ({} on '{}') failed: {} on '{}' would silently discard operations[{previous}]; \
                     a destructive operation may touch each file only once per batch",
                    operation.action.as_str(),
                    operation.name,
                    operation.action.as_str(),
                    target.display()
                ),
            ));
        }
        touched.entry(key).or_insert(index);
    }
    Ok(())
}

#[cfg(unix)]
fn validate_operations(operations: &[SkillBatchOp]) -> Result<(), (Option<usize>, String)> {
    if operations.is_empty() {
        return Err((None, "operations must be a non-empty array".to_owned()));
    }
    if operations.len() > MAX_BATCH_OPS {
        return Err((
            None,
            format!("operations is capped at {MAX_BATCH_OPS} ops per call"),
        ));
    }
    let mut total_payload_bytes = 0_usize;
    for (index, operation) in operations.iter().enumerate() {
        let fail = |message: &str| {
            Err((
                Some(index),
                format!(
                    "operations[{index}] ({} on '{}'): {message}",
                    operation.action.as_str(),
                    operation.name
                ),
            ))
        };
        if operation.name.trim().is_empty() {
            return fail("needs a 'name' (the skill it targets)");
        }
        if operation.name.len() > MAX_BATCH_NAME_BYTES
            || operation
                .category
                .as_deref()
                .is_some_and(|category| category.len() > MAX_BATCH_NAME_BYTES)
        {
            return Err((
                Some(index),
                format!(
                    "operations[{index}] ({} on '{}'): skill name or category exceeds the {MAX_BATCH_NAME_BYTES}-byte limit",
                    operation.action.as_str(),
                    operation.name
                ),
            ));
        }
        if operation
            .file_path
            .as_deref()
            .is_some_and(|path| path.len() > MAX_BATCH_PATH_BYTES)
        {
            return Err((
                Some(index),
                format!(
                    "operations[{index}] ({} on '{}'): file path exceeds the {MAX_BATCH_PATH_BYTES}-byte limit",
                    operation.action.as_str(),
                    operation.name
                ),
            ));
        }
        let payload_bytes = operation
            .content
            .as_deref()
            .map_or(0, str::len)
            .saturating_add(operation.old_text.as_deref().map_or(0, str::len))
            .saturating_add(operation.new_text.as_deref().map_or(0, str::len))
            .saturating_add(operation.file_content.as_deref().map_or(0, str::len));
        if payload_bytes > MAX_BATCH_PAYLOAD_BYTES {
            return Err((
                Some(index),
                format!(
                    "operations[{index}] ({} on '{}'): payload exceeds the {MAX_BATCH_PAYLOAD_BYTES}-byte per-operation limit",
                    operation.action.as_str(),
                    operation.name
                ),
            ));
        }
        total_payload_bytes = total_payload_bytes.saturating_add(payload_bytes);
        if total_payload_bytes > MAX_BATCH_TOTAL_PAYLOAD_BYTES {
            return Err((
                Some(index),
                format!(
                    "operations[{index}] ({} on '{}'): batch payload exceeds the {MAX_BATCH_TOTAL_PAYLOAD_BYTES}-byte total limit",
                    operation.action.as_str(),
                    operation.name
                ),
            ));
        }
        match operation.action {
            SkillBatchAction::Create => {
                if operation
                    .content
                    .as_deref()
                    .is_none_or(|content| content.trim().is_empty())
                {
                    return fail("content is required for 'create'");
                }
            }
            SkillBatchAction::Patch => {
                if operation.old_text.is_none() {
                    return fail("old_text is required for 'patch'");
                }
                if operation.new_text.is_none() {
                    return fail("new_text is required for 'patch'");
                }
            }
            SkillBatchAction::WriteFile => {
                if operation.file_path.as_deref().is_none_or(str::is_empty) {
                    return fail("file_path is required for 'write_file'");
                }
                if operation.file_content.is_none() {
                    return fail("file_content is required for 'write_file'");
                }
            }
            SkillBatchAction::RemoveFile => {
                if operation.file_path.as_deref().is_none_or(str::is_empty) {
                    return fail("file_path is required for 'remove_file'");
                }
            }
        }
    }
    Ok(())
}

#[cfg(unix)]
fn split_qualified(name: &str) -> (Option<&str>, &str) {
    let mut parts = name.split('/');
    let Some(category) = parts.next() else {
        return (None, name);
    };
    let Some(leaf) = parts.next() else {
        return (None, name);
    };
    if category.is_empty() || leaf.is_empty() || parts.next().is_some() {
        return (None, name);
    }
    (Some(category), leaf)
}

#[cfg(unix)]
fn operation_target(
    plan: &OpPlan,
    action: SkillBatchAction,
    file_path: Option<&str>,
) -> HermesResult<(PathBuf, Option<String>)> {
    let Some(raw) = file_path else {
        return Ok((plan.directory.join(SKILL_FILE), None));
    };
    let path = Path::new(raw);
    if path.is_absolute() {
        return Err(HermesError::from(SkillError::Security(format!(
            "refusing absolute skill file path: {raw}"
        ))));
    }
    let mut relative = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Normal(part) => relative.push(part),
            Component::CurDir => {}
            _ => {
                return Err(HermesError::from(SkillError::Security(format!(
                    "refusing traversal in skill file path: {raw}"
                ))));
            }
        }
    }
    if relative.as_os_str().is_empty() {
        return Err(HermesError::from(SkillError::Security(
            "skill file path must name a file".to_owned(),
        )));
    }
    if file_name_matches(&relative, MARKER_FILE) {
        return Err(HermesError::from(SkillError::Security(format!(
            "catalog ownership markers cannot be changed by skill batches: {raw}"
        ))));
    }
    // A batch that restores an orphan folder writes its `SKILL.md` back
    // explicitly; every other document change goes through `patch`.
    let direct_restore = plan.orphan_restore
        && action == SkillBatchAction::WriteFile
        && relative == Path::new(SKILL_FILE);
    if relative == Path::new(SKILL_FILE)
        && matches!(
            action,
            SkillBatchAction::WriteFile | SkillBatchAction::RemoveFile
        )
        && !direct_restore
    {
        return Err(HermesError::Validation(format!(
            "{SKILL_FILE} must be changed with 'patch' and cannot be removed"
        )));
    }
    if file_name_matches(&relative, SKILL_FILE)
        && !direct_restore
        && (relative != Path::new(SKILL_FILE) || action != SkillBatchAction::Patch)
    {
        return Err(HermesError::from(SkillError::Security(format!(
            "skill documents cannot be changed through supporting file paths: {raw}"
        ))));
    }
    let normalized = relative
        .components()
        .map(|component| component.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/");
    Ok((plan.directory.join(relative), Some(normalized)))
}

#[cfg(unix)]
fn file_name_matches(path: &Path, expected: &str) -> bool {
    path.file_name()
        .is_some_and(|name| name.eq_ignore_ascii_case(OsStr::new(expected)))
}

#[cfg(unix)]
fn resolve_operation_target(
    policy: &PathPolicy,
    plan: &OpPlan,
    action: SkillBatchAction,
    file_path: Option<&str>,
    target: &Path,
) -> HermesResult<PathBuf> {
    let resolved = if let Some(parent) = target.parent() {
        match policy.check_read(parent) {
            Ok(parent_resolved) => {
                let (parent_fd, _) = policy.open_dir(&parent_resolved)?;
                let name = path_file_name_str(target, "skill file target")?;
                if entry_exists_at(&parent_fd, name)? {
                    policy.check_read(target)?
                } else if action == SkillBatchAction::WriteFile {
                    policy.check_write(target)?
                } else {
                    policy.check_read(target)?
                }
            }
            Err(_) if action == SkillBatchAction::WriteFile => policy.check_write(target)?,
            Err(error) => return Err(error),
        }
    } else {
        policy.check_write(target)?
    };
    // An orphan folder has no document yet: the restore write creates it, so
    // there is no canonical document to alias-protect and the target itself
    // stands in for one.
    let canonical_skill_md = if plan.orphan_restore {
        plan.directory.join(SKILL_FILE)
    } else {
        policy.check_read(&plan.directory.join(SKILL_FILE))?
    };
    refuse_resolved_operation_target(
        plan,
        action,
        file_path,
        target,
        &resolved,
        &canonical_skill_md,
    )?;
    Ok(resolved)
}

#[cfg(unix)]
fn refuse_resolved_operation_target(
    plan: &OpPlan,
    action: SkillBatchAction,
    file_path: Option<&str>,
    target: &Path,
    resolved: &Path,
    canonical_skill_md: &Path,
) -> HermesResult<()> {
    if file_name_matches(resolved, MARKER_FILE) {
        return Err(HermesError::from(SkillError::Security(format!(
            "catalog ownership markers cannot be changed by skill batches: {}",
            target.display()
        ))));
    }
    let direct_skill_patch =
        action == SkillBatchAction::Patch && target == plan.directory.join(SKILL_FILE);
    let direct_restore = plan.orphan_restore
        && action == SkillBatchAction::WriteFile
        && target == plan.directory.join(SKILL_FILE);
    if file_path.is_some()
        && !direct_skill_patch
        && !direct_restore
        && (file_name_matches(resolved, SKILL_FILE) || resolved == canonical_skill_md)
    {
        return Err(HermesError::from(SkillError::Security(format!(
            "skill documents cannot be changed through supporting file paths: {}",
            target.display()
        ))));
    }
    Ok(())
}

#[cfg(unix)]
fn refuse_targets(
    skills_root: &Path,
    plan: &OpPlan,
    target: &Path,
    name: Option<&str>,
) -> HermesResult<()> {
    catalog::refuse(
        skills_root,
        &[plan.directory.clone(), target.to_path_buf()],
        name,
    )?;
    Ok(())
}

#[cfg(all(test, unix))]
fn read_document(skills_root: &Path, path: &Path) -> HermesResult<String> {
    let policy = PathPolicy::new(effective_root(skills_root))?;
    let resolved = policy.check_read(path)?;
    let file = policy.open_read(&resolved)?;
    let bytes = read_bounded_file(&file, path, FILE_CACHE_MAX_DOCUMENT_BYTES)?;
    String::from_utf8(bytes).map_err(|_| {
        HermesError::from(SkillError::Validation(
            "skill document is not valid UTF-8".to_owned(),
        ))
    })
}

#[cfg(unix)]
fn write_document<F>(
    skills_root: &Path,
    plan: &OpPlan,
    action: SkillBatchAction,
    file_path: Option<&str>,
    target: &Path,
    transform: F,
) -> HermesResult<()>
where
    F: FnOnce(&Path, &[u8]) -> HermesResult<Vec<u8>>,
{
    let policy = PathPolicy::new(effective_root(skills_root))?;
    let resolved = resolve_operation_target(&policy, plan, action, file_path, target)?;
    let canonical_skill_md = policy.check_read(&plan.directory.join(SKILL_FILE))?;
    let _ = policy.update_file_atomic_bounded(
        &resolved,
        FILE_CACHE_MAX_DOCUMENT_BYTES,
        |resolved, current| {
            refuse_resolved_operation_target(
                plan,
                action,
                file_path,
                target,
                resolved,
                &canonical_skill_md,
            )?;
            transform(resolved, current)
        },
    )?;
    Ok(())
}

#[cfg(unix)]
pub(crate) fn allocate_staging_dir(parent: &Path, label: &str) -> HermesResult<PathBuf> {
    hermes_core::ensure_private_dir(parent)?;
    let policy = PathPolicy::new(parent)?;
    let (parent_fd, _) = policy.open_dir(Path::new("."))?;
    for _ in 0..1_024 {
        let sequence = STAGING_COUNTER.fetch_add(1, Ordering::Relaxed);
        let name = format!(
            "{STAGING_DIR_PREFIX}{label}-{sequence}-{}",
            std::process::id()
        );
        match PathPolicy::mkdir_private_at(&parent_fd, &name) {
            Ok(()) => return Ok(parent.join(name)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error.into()),
        }
    }
    Err(HermesError::from(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "failed to allocate unique skill batch staging directory",
    )))
}

#[cfg(unix)]
#[derive(Debug, Default)]
struct CopyState {
    entries: usize,
    files: usize,
    total_bytes: u64,
}

#[cfg(unix)]
pub(crate) fn copy_tree(skills_root: &Path, source: &Path, destination: &Path) -> HermesResult<()> {
    let policy = PathPolicy::new(effective_root(skills_root))?;
    let resolved_source = policy.check_read(source).map_err(|error| {
        HermesError::from(SkillError::Security(format!(
            "skill snapshot source is not a confined directory: {}: {error}",
            source.display()
        )))
    })?;
    let _ = policy.open_dir(&resolved_source).map_err(|error| {
        HermesError::from(SkillError::Security(format!(
            "skill snapshot source is not a confined directory: {}: {error}",
            source.display()
        )))
    })?;
    let destination = policy.check_write(destination)?;
    ensure_directory_at(&policy, &destination)?;
    copy_tree_inner(
        &policy,
        &resolved_source,
        &destination,
        0,
        &mut CopyState::default(),
    )
}

#[cfg(unix)]
fn ensure_directory_at(policy: &PathPolicy, path: &Path) -> HermesResult<()> {
    let parent = path.parent().ok_or_else(|| {
        HermesError::from(SkillError::Security(format!(
            "snapshot directory has no parent: {}",
            path.display()
        )))
    })?;
    let name = path.file_name().and_then(OsStr::to_str).ok_or_else(|| {
        HermesError::from(SkillError::Security(format!(
            "snapshot directory name is not valid UTF-8: {}",
            path.display()
        )))
    })?;
    let (parent_fd, _) = policy.open_dir(parent)?;
    match PathPolicy::mkdir_private_at(&parent_fd, name) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(error) => return Err(error.into()),
    }
    let _ = policy.open_dir(path)?;
    Ok(())
}

#[cfg(unix)]
fn copy_tree_inner(
    policy: &PathPolicy,
    source: &Path,
    destination: &Path,
    depth: usize,
    state: &mut CopyState,
) -> HermesResult<()> {
    if depth > MAX_INSTALL_DEPTH {
        return Err(copy_limit_error(source, "maximum directory depth"));
    }
    let (source_fd, _) = policy.open_dir(source)?;
    let remaining = MAX_SNAPSHOT_ENTRIES.saturating_sub(state.entries);
    let (mut entries, truncated) =
        PathPolicy::read_dir_entries_in_dir_bounded(&source_fd, remaining.saturating_add(1))
            .map_err(|error| {
                HermesError::from(SkillError::Security(format!(
                    "could not enumerate confined snapshot source '{}': {error}",
                    source.display()
                )))
            })?;
    if truncated || entries.len() > remaining {
        return Err(copy_limit_error(source, "maximum directory entry count"));
    }
    state.entries = state.entries.saturating_add(entries.len());
    entries.sort_by(|left, right| left.name().cmp(right.name()));
    for entry in entries {
        let name = entry.name();
        let source_path = source.join(name);
        let target_path = destination.join(name);
        let target = policy.check_write(&target_path)?;
        if entry.is_dir() {
            if depth.saturating_add(1) > MAX_INSTALL_DEPTH {
                return Err(copy_limit_error(&source_path, "maximum directory depth"));
            }
            ensure_directory_at(policy, &target)?;
            copy_tree_inner(
                policy,
                &source_path,
                &target,
                depth.saturating_add(1),
                state,
            )?;
        } else if entry.is_regular_file() {
            if state.files >= MAX_INSTALL_FILES {
                return Err(copy_limit_error(&source_path, "maximum file count"));
            }
            state.files = state.files.saturating_add(1);
            let file = policy.open_read(&source_path)?;
            let metadata = file.metadata()?;
            if metadata.len() > MAX_INSTALL_FILE_BYTES {
                return Err(copy_limit_error(&source_path, "maximum file size"));
            }
            if state.total_bytes.saturating_add(metadata.len()) > MAX_INSTALL_TOTAL_BYTES {
                return Err(copy_limit_error(&source_path, "maximum total byte count"));
            }
            let bytes = read_bounded_file(&file, &source_path, MAX_INSTALL_FILE_BYTES)?;
            state.total_bytes = state
                .total_bytes
                .saturating_add(u64::try_from(bytes.len()).unwrap_or(u64::MAX));
            if state.total_bytes > MAX_INSTALL_TOTAL_BYTES {
                return Err(copy_limit_error(&source_path, "maximum total byte count"));
            }
            policy.write_atomic(&target, &bytes, true)?;
            let staged = policy.open_read(&target)?;
            staged.set_permissions(metadata.permissions())?;
        } else {
            copy_symlink(policy, &source_path, &target)?;
        }
    }
    Ok(())
}

#[cfg(unix)]
fn copy_limit_error(path: &Path, limit: &str) -> HermesError {
    HermesError::from(SkillError::Validation(format!(
        "skill snapshot exceeds the {limit}: {}",
        path.display()
    )))
}

#[cfg(unix)]
fn copy_symlink(policy: &PathPolicy, source: &Path, destination: &Path) -> HermesResult<()> {
    let source_parent = source.parent().ok_or_else(|| {
        HermesError::from(SkillError::Security(format!(
            "skill symlink has no parent: {}",
            source.display()
        )))
    })?;
    let source_name = source.file_name().and_then(OsStr::to_str).ok_or_else(|| {
        HermesError::from(SkillError::Security(format!(
            "skill symlink name is not valid UTF-8: {}",
            source.display()
        )))
    })?;
    let (source_parent_fd, _) = policy.open_dir(source_parent)?;
    let (entries, truncated) = PathPolicy::read_dir_entries_in_dir_bounded(
        &source_parent_fd,
        MAX_SNAPSHOT_ENTRIES.saturating_add(1),
    )
    .map_err(|error| {
        HermesError::from(SkillError::Security(format!(
            "could not inspect confined skill symlink parent '{}': {error}",
            source_parent.display()
        )))
    })?;
    if truncated {
        return Err(copy_limit_error(
            source_parent,
            "maximum directory entry count",
        ));
    }
    let Some(entry) = entries
        .iter()
        .find(|entry| entry.name() == OsStr::new(source_name))
    else {
        return Err(HermesError::from(SkillError::NotFound(format!(
            "skill symlink disappeared: {}",
            source.display()
        ))));
    };
    if entry.is_regular_file() || entry.is_dir() {
        return Err(HermesError::from(SkillError::Security(format!(
            "refusing to copy non-symlink entry as a symbolic link: {}",
            source.display()
        ))));
    }
    let link_target = PathPolicy::read_link_in_dir(&source_parent_fd, source_name)?;
    let resolved_target = if link_target.is_absolute() {
        link_target.clone()
    } else {
        source_parent.join(&link_target)
    };
    let _ = policy.check_read(&resolved_target)?;
    let destination_parent = destination.parent().ok_or_else(|| {
        HermesError::from(SkillError::Security(format!(
            "skill symlink destination has no parent: {}",
            destination.display()
        )))
    })?;
    let destination_name = path_file_name_str(destination, "skill symlink destination")?;
    let (destination_parent_fd, _) = policy.open_dir(destination_parent)?;
    PathPolicy::symlink_in_dir(&destination_parent_fd, &link_target, destination_name)?;
    Ok(())
}

#[cfg(unix)]
fn external_skill_md(
    skills_root: &Path,
    directory: &Path,
) -> HermesResult<Option<LinkedFileSnapshot>> {
    let policy = PathPolicy::new(effective_root(skills_root))?;
    let (directory_fd, _) = policy.open_dir(policy_path(skills_root, directory))?;
    let (entries, truncated) = PathPolicy::read_dir_entries_in_dir_bounded(
        &directory_fd,
        MAX_SNAPSHOT_ENTRIES.saturating_add(1),
    )
    .map_err(|error| {
        HermesError::from(SkillError::Security(format!(
            "could not inspect confined skill directory '{}': {error}",
            directory.display()
        )))
    })?;
    if truncated {
        return Err(copy_limit_error(directory, "maximum directory entry count"));
    }
    let Some(entry) = entries
        .iter()
        .find(|entry| entry.name() == OsStr::new(SKILL_FILE))
    else {
        return Ok(None);
    };
    if entry.is_regular_file() || entry.is_dir() {
        return Ok(None);
    }
    let link = directory.join(SKILL_FILE);
    let real = policy.check_read(&link)?;
    let real_directory = policy.check_read(directory)?;
    let file = policy.open_read(&real)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(HermesError::from(SkillError::Security(format!(
            "refusing to snapshot non-regular linked skill document: {}",
            real.display()
        ))));
    }
    if real.starts_with(real_directory) {
        return Ok(None);
    }
    let bytes = read_bounded_file(&file, &real, FILE_CACHE_MAX_DOCUMENT_BYTES)?;
    Ok(Some(LinkedFileSnapshot {
        path: real,
        expected: bytes.clone(),
        bytes,
    }))
}

#[cfg(unix)]
fn restore_external_bytes(skills_root: &Path, snapshot: &LinkedFileSnapshot) -> HermesResult<()> {
    let policy = PathPolicy::new(effective_root(skills_root))?;
    let _ = policy.update_file_atomic_bounded(
        &snapshot.path,
        FILE_CACHE_MAX_DOCUMENT_BYTES,
        |_, current| {
            if current != snapshot.expected {
                return Err(HermesError::from(SkillError::Conflict(format!(
                    "linked skill document was replaced or modified during the batch: {}",
                    snapshot.path.display()
                ))));
            }
            Ok(snapshot.bytes.clone())
        },
    )?;
    Ok(())
}

/// Spell `path` relative to the skills root when it lies below that root.
///
/// [`PathPolicy`] walks an absolute path only from its canonical root, while a planned
/// directory is spelled through the configured root, which may itself lead through a
/// symlink. Below the root the walk still refuses every symlink.
#[cfg(unix)]
fn policy_path<'a>(skills_root: &Path, path: &'a Path) -> &'a Path {
    path.strip_prefix(skills_root).unwrap_or(path)
}

/// Remove `directory` only after proving it is a real directory confined to
/// `parent_root`. Snapshot staging roots are removed with this helper so every
/// rename and removal in a batch goes through [`PathPolicy`] confinement.
#[cfg(unix)]
pub(crate) fn remove_confined_tree(parent_root: &Path, directory: &Path) -> HermesResult<()> {
    let policy = PathPolicy::new(effective_root(parent_root))?;
    let relative = policy_path(parent_root, directory);
    let (_, resolved) = policy.open_dir(relative).map_err(|error| {
        HermesError::from(SkillError::Security(format!(
            "refusing to remove non-directory confined tree '{}': {error}",
            directory.display()
        )))
    })?;
    if resolved.as_path() == policy.root() || !resolved.starts_with(policy.root()) {
        return Err(HermesError::from(SkillError::Security(format!(
            "refusing to remove tree outside the confined root: {}",
            directory.display()
        ))));
    }
    policy.remove_dir_recursive(relative)?;
    Ok(())
}

#[cfg(unix)]
fn path_file_name_str<'a>(path: &'a Path, label: &str) -> HermesResult<&'a str> {
    path.file_name().and_then(OsStr::to_str).ok_or_else(|| {
        HermesError::from(SkillError::Security(format!(
            "{label} name is not valid UTF-8: {}",
            path.display()
        )))
    })
}

#[cfg(unix)]
fn confined_entry_exists(
    policy: &PathPolicy,
    skills_root: &Path,
    path: &Path,
) -> HermesResult<bool> {
    let Some(parent) = path.parent() else {
        return Ok(false);
    };
    let name = path_file_name_str(path, "skill entry")?;
    match policy.open_dir(policy_path(skills_root, parent)) {
        Ok((parent_fd, _)) => entry_exists_at(&parent_fd, name),
        Err(HermesError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error),
    }
}

#[cfg(unix)]
fn entry_exists_at(parent_fd: &std::os::fd::OwnedFd, name: &str) -> HermesResult<bool> {
    let (entries, truncated) = PathPolicy::read_dir_entries_in_dir_bounded(
        parent_fd,
        MAX_PINNED_SCAN_ENTRIES.saturating_add(1),
    )
    .map_err(|error| {
        HermesError::from(SkillError::Security(format!(
            "could not enumerate pinned parent directory: {error}"
        )))
    })?;
    if truncated {
        return Err(copy_limit_error(
            Path::new(name),
            "maximum directory entry count",
        ));
    }
    Ok(entries.iter().any(|entry| entry.name() == OsStr::new(name)))
}

#[cfg(unix)]
fn allocate_swap_name(
    parent_fd: &std::os::fd::OwnedFd,
    parent: &Path,
    label: &str,
) -> HermesResult<(String, PathBuf)> {
    for _ in 0..1_024 {
        let sequence = STAGING_COUNTER.fetch_add(1, Ordering::Relaxed);
        let name = format!(
            "{STAGING_DIR_PREFIX}{label}-{sequence}-{}",
            std::process::id()
        );
        if !entry_exists_at(parent_fd, &name)? {
            let path = parent.join(&name);
            return Ok((name, path));
        }
    }
    Err(HermesError::from(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "failed to allocate unique skill rollback swap name",
    )))
}

#[cfg(unix)]
fn rename_sibling(
    parent_fd: &std::os::fd::OwnedFd,
    old_name: &str,
    new_name: &str,
) -> HermesResult<()> {
    PathPolicy::rename_noreplace_at(parent_fd, old_name, new_name).map_err(HermesError::from)
}

#[cfg(unix)]
fn restore_existing(
    skills_root: &Path,
    directory: &Path,
    claim: &CatalogClaim,
    snapshot: &Path,
    external: Option<&LinkedFileSnapshot>,
) -> HermesResult<bool> {
    let policy = PathPolicy::new(effective_root(skills_root))?;
    let (_, target) = policy.open_dir(policy_path(skills_root, directory))?;
    let parent = target.parent().ok_or_else(|| {
        HermesError::from(SkillError::Security(format!(
            "skill directory has no parent: {}",
            target.display()
        )))
    })?;
    let target_name = path_file_name_str(&target, "skill directory")?.to_owned();
    let (parent_fd, _) = policy.open_dir(parent)?;
    let (staged_name, staged) = allocate_swap_name(&parent_fd, parent, "rollback-staged")?;
    PathPolicy::mkdir_private_at(&parent_fd, &staged_name)?;
    if let Err(error) = copy_tree(skills_root, snapshot, &staged) {
        let _ = policy.remove_dir_recursive(policy_path(skills_root, &staged));
        return Err(error);
    }
    let (aside_name, aside) = allocate_swap_name(&parent_fd, parent, "rollback-previous")?;
    let (failed_name, failed) = allocate_swap_name(&parent_fd, parent, "rollback-failed")?;
    let mut published = false;
    let result = (|| -> HermesResult<bool> {
        if catalog::changed(claim, directory) {
            return Ok(false);
        }
        rename_sibling(&parent_fd, &target_name, &aside_name)?;
        if catalog::changed_after_move(skills_root, &aside, claim) {
            return match rename_sibling(&parent_fd, &aside_name, &target_name) {
                Ok(()) => Ok(false),
                Err(error) => Err(rollback_preserved_error(
                    format!(
                        "catalog provider changed the skill; restoring its directory failed: {error}"
                    ),
                    &aside,
                )),
            };
        }
        if let Err(error) = rename_sibling(&parent_fd, &staged_name, &target_name) {
            return match rename_sibling(&parent_fd, &aside_name, &target_name) {
                Ok(()) => Err(error),
                Err(restore_error) => Err(rollback_preserved_error(
                    format!(
                        "failed to publish rollback: {error}; restoring the previous directory failed: {restore_error}"
                    ),
                    &aside,
                )),
            };
        }
        if let Some(snapshot) = external
            && let Err(error) = restore_external_bytes(skills_root, snapshot)
        {
            if let Err(move_error) = rename_sibling(&parent_fd, &target_name, &failed_name) {
                return Err(rollback_preserved_error(
                    format!(
                        "linked document restoration failed: {error}; moving the incomplete rollback aside failed: {move_error}"
                    ),
                    &aside,
                ));
            }
            if let Err(restore_error) = rename_sibling(&parent_fd, &aside_name, &target_name) {
                return Err(rollback_preserved_error(
                    format!(
                        "linked document restoration failed: {error}; restoring the previous directory failed: {restore_error}"
                    ),
                    &aside,
                ));
            }
            return Err(error);
        }
        published = true;
        Ok(true)
    })();
    let aside_exists = entry_exists_at(&parent_fd, &aside_name)?;
    if published || !aside_exists {
        let _ = policy.remove_dir_recursive(policy_path(skills_root, &aside));
        let _ = policy.remove_dir_recursive(policy_path(skills_root, &staged));
        let _ = policy.remove_dir_recursive(policy_path(skills_root, &failed));
    }
    result
}

#[cfg(unix)]
fn rollback_preserved_error(context: impl std::fmt::Display, holder: &Path) -> HermesError {
    std::io::Error::other(format!(
        "{context}; recovery files remain at '{}'",
        holder.display()
    ))
    .into()
}

/// Roll back the files a batch wrote into a skill directory.
///
/// Every written file is removed in turn even when one of them cannot be: a
/// folder that still holds files the batch did not write is left in place and
/// the rollback continues, and the failures that remain are reported together.
#[cfg(unix)]
fn remove_created(
    skills_root: &Path,
    directory: &Path,
    claim: &CatalogClaim,
    pre_existed: bool,
    written: &[PathBuf],
) -> HermesResult<bool> {
    let policy = PathPolicy::new(effective_root(skills_root))?;
    match policy.open_dir(policy_path(skills_root, directory)) {
        Ok(_) => {}
        Err(HermesError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(true);
        }
        Err(error) => return Err(error),
    }
    if catalog::changed(claim, directory) {
        return Ok(false);
    }
    if !pre_existed {
        policy.remove_dir_recursive(policy_path(skills_root, directory))?;
        return Ok(true);
    }
    let mut relatives = Vec::with_capacity(written.len().saturating_add(1));
    relatives.push(PathBuf::from(SKILL_FILE));
    relatives.extend(written.iter().cloned());
    let mut failures: Vec<String> = Vec::new();
    for relative in relatives {
        let outcome = if relative.is_absolute()
            || relative
                .components()
                .any(|component| matches!(component, Component::ParentDir))
        {
            Err(HermesError::from(SkillError::Security(format!(
                "refusing to roll back an unsafe relative skill path: {}",
                relative.display()
            ))))
        } else {
            let target = directory.join(&relative);
            path_file_name_str(&target, "rollback file").and_then(|name| {
                remove_written_file(skills_root, &policy, directory, &target, name)
            })
        };
        if let Err(error) = outcome {
            failures.push(format!("{}: {error}", directory.join(&relative).display()));
        }
    }
    if failures.is_empty() {
        Ok(true)
    } else {
        Err(HermesError::from(SkillError::Io(std::io::Error::other(
            format!(
                "rollback left {} file(s) of '{}' in place: {}",
                failures.len(),
                directory.display(),
                failures.join("; ")
            ),
        ))))
    }
}

/// Remove one batch-written file and the folders the batch emptied around it.
///
/// A folder that still holds other files is left alone, exactly like a file
/// that is already absent; neither stops the files that follow from being
/// removed.
#[cfg(unix)]
fn remove_written_file(
    skills_root: &Path,
    policy: &PathPolicy,
    directory: &Path,
    target: &Path,
    name: &str,
) -> HermesResult<()> {
    let Some(parent) = target.parent() else {
        return Ok(());
    };
    let (parent_fd, _) = match policy.open_dir(policy_path(skills_root, parent)) {
        Ok(opened) => opened,
        Err(HermesError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(());
        }
        Err(error) => return Err(error),
    };
    let removed = PathPolicy::unlink_regular_in_dir(&parent_fd, name)?;
    if !removed {
        return Ok(());
    }
    // Prune the folders the batch created around the file, stopping at the
    // skill directory or at the first folder that still holds other files.
    let mut candidate = parent;
    while candidate != directory && candidate.starts_with(directory) {
        let Some(grandparent) = candidate.parent() else {
            break;
        };
        let name = path_file_name_str(candidate, "rollback directory")?;
        let (grandparent_fd, _) = match policy.open_dir(policy_path(skills_root, grandparent)) {
            Ok(opened) => opened,
            Err(HermesError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
                break;
            }
            Err(error) => return Err(error),
        };
        match PathPolicy::remove_empty_dir_in_dir(&grandparent_fd, name) {
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::DirectoryNotEmpty => break,
            Err(error) => return Err(HermesError::Io(error)),
        }
        candidate = grandparent;
    }
    Ok(())
}

#[cfg(unix)]
fn rollback_target(
    skills_root: &Path,
    snapshot: &TargetSnapshot,
    operations: &[&AppliedOp],
    claim: &CatalogClaim,
) -> HermesResult<bool> {
    if snapshot.existed {
        let Some(staged) = snapshot.snapshot.as_deref() else {
            return Ok(false);
        };
        let wrote_skill_md = operations.iter().any(|entry| {
            entry.result.action == SkillBatchAction::Patch
                && entry
                    .result
                    .file_path
                    .as_deref()
                    .is_none_or(|path| path == SKILL_FILE)
        });
        let external = if wrote_skill_md {
            snapshot.external.as_ref()
        } else {
            None
        };
        restore_existing(skills_root, &snapshot.directory, claim, staged, external)
    } else if operations
        .iter()
        .any(|entry| entry.result.action == SkillBatchAction::Create)
    {
        let written = operations
            .iter()
            .filter(|entry| entry.result.action == SkillBatchAction::WriteFile)
            .filter_map(|entry| entry.result.file_path.as_deref().map(PathBuf::from))
            .collect::<Vec<_>>();
        remove_created(
            skills_root,
            &snapshot.directory,
            claim,
            snapshot.pre_existed,
            &written,
        )
    } else {
        Ok(false)
    }
}

#[cfg(test)]
#[cfg(unix)]
fn rollback_batch(
    manager: &SkillManager,
    snapshots: &BTreeMap<PathBuf, TargetSnapshot>,
    applied: &[AppliedOp],
    claims: &BTreeMap<PathBuf, CatalogClaim>,
) -> RollbackReport {
    let _write_guard = manager.write_lock();
    rollback_batch_locked(manager, snapshots, applied, claims)
}

#[cfg(unix)]
fn rollback_batch_locked(
    manager: &SkillManager,
    snapshots: &BTreeMap<PathBuf, TargetSnapshot>,
    applied: &[AppliedOp],
    claims: &BTreeMap<PathBuf, CatalogClaim>,
) -> RollbackReport {
    let skills_root = manager.skills_root();
    let mut by_target: BTreeMap<PathBuf, Vec<&AppliedOp>> = BTreeMap::new();
    for entry in applied {
        by_target
            .entry(entry.target.clone())
            .or_default()
            .push(entry);
    }
    let mut notes = Vec::new();
    let mut preserve_snapshots = false;
    for (target, operations) in by_target {
        let Some(snapshot) = snapshots.get(&target) else {
            continue;
        };
        let Some(claim) = claims.get(&target) else {
            continue;
        };
        let name = operations.first().map_or_else(
            || target.display().to_string(),
            |entry| entry.result.name.clone(),
        );
        let preserved = snapshot.snapshot.as_ref().map_or_else(String::new, |path| {
            format!("; snapshot preserved at '{}'", path.display())
        });
        let outcome = rollback_target(skills_root, snapshot, &operations, claim);
        match outcome {
            Ok(true) => {}
            Ok(false) => {
                preserve_snapshots = true;
                notes.push(format!(
                    "ROLLBACK SKIPPED for '{name}' (its catalog provider changed it during the batch){preserved}"
                ));
            }
            Err(error) => {
                preserve_snapshots = true;
                notes.push(format!("ROLLBACK FAILED for '{name}' ({error}){preserved}"));
            }
        }
    }
    if notes.is_empty() {
        RollbackReport {
            note: "all touched skills rolled back".to_owned(),
            failed: false,
            preserve_snapshots: false,
        }
    } else {
        RollbackReport {
            note: notes.join("; "),
            failed: true,
            preserve_snapshots,
        }
    }
}

#[cfg(all(test, unix))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::fs;

    use super::*;
    use hermes_core::HermesHome;
    use tempfile::tempdir;

    fn write_skill(directory: &Path, name: &str, body: &str) {
        fs::create_dir_all(directory).unwrap();
        fs::write(
            directory.join(SKILL_FILE),
            format!("---\nname: {name}\ndescription: fixture\n---\n{body}\n"),
        )
        .unwrap();
    }

    fn empty_manager() -> (tempfile::TempDir, SkillManager) {
        let directory = tempdir().unwrap();
        let home = HermesHome::new(directory.path(), "default").unwrap();
        (directory, SkillManager::new(&home, Vec::new()))
    }

    fn staging_entries(root: &Path) -> Vec<PathBuf> {
        let mut found = Vec::new();
        if let Ok(entries) = fs::read_dir(root) {
            for entry in entries.flatten() {
                let path = entry.path();
                let name = entry.file_name();
                if name.to_string_lossy().starts_with(STAGING_DIR_PREFIX) {
                    found.push(path);
                } else if path.is_dir() {
                    found.extend(staging_entries(&path));
                }
            }
        }
        found
    }

    #[test]
    fn failed_create_rollback_does_not_clobber_same_name_in_another_category() {
        let (_directory, manager) = empty_manager();
        let skills_root = manager.skills_root().to_path_buf();
        let created = skills_root.join("custom/managed");
        let claim = catalog::claim(&created);
        write_skill(&created, "managed", "Mine");
        let other = skills_root.join("provider/managed");
        write_skill(&other, "managed", "Team");
        let canonical = catalog::canonical_lenient(&created);

        let mut snapshots = BTreeMap::new();
        snapshots.insert(
            canonical.clone(),
            TargetSnapshot {
                directory: created.clone(),
                snapshot: None,
                pre_existed: false,
                external: None,
                existed: false,
            },
        );
        let mut claims = BTreeMap::new();
        claims.insert(canonical.clone(), claim);
        let applied = vec![AppliedOp {
            target: canonical,
            result: SkillBatchApplied {
                name: "managed".to_owned(),
                action: SkillBatchAction::Create,
                file_path: None,
                success: true,
            },
        }];

        let report = rollback_batch(&manager, &snapshots, &applied, &claims);
        assert!(!report.failed, "{}", report.note);
        assert!(!created.exists(), "batch-created target should be removed");
        assert_eq!(
            fs::read_to_string(other.join(SKILL_FILE))
                .unwrap()
                .trim_end(),
            "---\nname: managed\ndescription: fixture\n---\nTeam"
        );
    }

    /// One applied operation row for the `managed` skill at `target`.
    fn applied(target: &Path, action: SkillBatchAction, file_path: Option<&str>) -> AppliedOp {
        AppliedOp {
            target: target.to_path_buf(),
            result: SkillBatchApplied {
                name: "managed".to_owned(),
                action,
                file_path: file_path.map(str::to_owned),
                success: true,
            },
        }
    }

    /// A pre-existing folder that became a skill during the batch, with the
    /// files the batch wrote into it still on disk.
    fn batch_written_folder() -> (
        tempfile::TempDir,
        SkillManager,
        BTreeMap<PathBuf, TargetSnapshot>,
        BTreeMap<PathBuf, CatalogClaim>,
        PathBuf,
    ) {
        let (directory, manager) = empty_manager();
        let skill = manager.skills_root().join("custom/managed");
        // The folder existed before the batch and holds a file of its own.
        fs::create_dir_all(skill.join("scripts")).unwrap();
        fs::write(skill.join("scripts/keep.sh"), "keep\n").unwrap();
        let claim = catalog::claim(&skill);
        let canonical = catalog::canonical_lenient(&skill);
        let mut snapshots = BTreeMap::new();
        snapshots.insert(
            canonical.clone(),
            TargetSnapshot {
                directory: skill.clone(),
                snapshot: None,
                pre_existed: true,
                external: None,
                existed: false,
            },
        );
        let mut claims = BTreeMap::new();
        claims.insert(canonical.clone(), claim);
        for file in [SKILL_FILE, "scripts/new.sh", "notes.txt"] {
            fs::write(skill.join(file), "written\n").unwrap();
        }
        (directory, manager, snapshots, claims, canonical)
    }

    #[test]
    fn rollback_keeps_going_past_a_folder_that_still_holds_its_own_files() {
        let (_directory, manager, snapshots, claims, canonical) = batch_written_folder();
        let skill = manager.skills_root().join("custom/managed");
        let applied = vec![
            applied(&canonical, SkillBatchAction::Create, None),
            applied(
                &canonical,
                SkillBatchAction::WriteFile,
                Some("scripts/new.sh"),
            ),
            applied(&canonical, SkillBatchAction::WriteFile, Some("notes.txt")),
        ];

        let report = rollback_batch(&manager, &snapshots, &applied, &claims);
        assert!(!report.failed, "{}", report.note);
        assert_eq!(report.note, "all touched skills rolled back");
        assert!(!skill.join(SKILL_FILE).exists());
        assert!(!skill.join("scripts/new.sh").exists());
        assert!(
            !skill.join("notes.txt").exists(),
            "the file written after the shared folder is still removed"
        );
        assert_eq!(
            fs::read_to_string(skill.join("scripts/keep.sh")).unwrap(),
            "keep\n"
        );
        assert!(
            skill.join("scripts").is_dir(),
            "a folder that still holds other files stays"
        );
    }

    #[test]
    fn rollback_reports_an_unremovable_entry_and_still_removes_the_rest() {
        let (_directory, manager, snapshots, claims, canonical) = batch_written_folder();
        let skill = manager.skills_root().join("custom/managed");
        let applied = vec![
            applied(&canonical, SkillBatchAction::Create, None),
            applied(
                &canonical,
                SkillBatchAction::WriteFile,
                Some("../escape.txt"),
            ),
            applied(&canonical, SkillBatchAction::WriteFile, Some("notes.txt")),
        ];

        let report = rollback_batch(&manager, &snapshots, &applied, &claims);
        assert!(report.failed);
        assert!(report.preserve_snapshots);
        assert!(
            report.note.contains("ROLLBACK FAILED for 'managed'"),
            "{}",
            report.note
        );
        assert!(
            report.note.contains("unsafe relative skill path"),
            "{}",
            report.note
        );
        assert!(
            report.note.contains("left 1 file(s)"),
            "the refusal names what stayed: {}",
            report.note
        );
        assert!(!skill.join(SKILL_FILE).exists());
        assert!(
            !skill.join("notes.txt").exists(),
            "an entry that cannot be removed stops no other: {}",
            report.note
        );
        assert_eq!(
            fs::read_to_string(skill.join("scripts/keep.sh")).unwrap(),
            "keep\n"
        );
    }

    #[test]
    fn batch_create_rolls_back_only_the_user_skill_and_preserves_the_bundled_copy() {
        let home_dir = tempdir().unwrap();
        let bundled = tempdir().unwrap();
        let foo_bundled = bundled.path().join("custom/foo");
        write_skill(&foo_bundled, "foo", "Bundled body");
        let bundled_before = fs::read(foo_bundled.join(SKILL_FILE)).unwrap();
        let home = HermesHome::new(home_dir.path(), "default").unwrap();
        let manager = SkillManager::new(
            &home,
            vec![(SkillSource::Bundled, bundled.path().to_path_buf())],
        );
        let skills_root = manager.skills_root().to_path_buf();
        write_skill(&skills_root.join("custom/alpha"), "alpha", "Alpha body");
        let foo_user = skills_root.join("custom/foo");

        let outcome = manager.apply_batch(&[
            SkillBatchOp::create(
                "foo",
                "---\nname: foo\ndescription: fixture\n---\nUser body\n",
            ),
            SkillBatchOp::patch("alpha", "absent text", "replacement"),
        ]);

        assert!(!outcome.success, "{outcome:?}");
        assert_eq!(outcome.operations_applied, 1, "{outcome:?}");
        assert_eq!(outcome.failed_index, Some(1), "{outcome:?}");
        assert!(
            !foo_user.exists(),
            "rollback must remove only the newly created user-home skill"
        );
        assert_eq!(
            fs::read(foo_bundled.join(SKILL_FILE)).unwrap(),
            bundled_before,
            "the bundled skill must stay byte-identical"
        );
        assert_eq!(
            fs::read_to_string(foo_bundled.join(SKILL_FILE))
                .unwrap()
                .trim_end(),
            "---\nname: foo\ndescription: fixture\n---\nBundled body"
        );
        assert_eq!(staging_entries(&skills_root), Vec::<PathBuf>::new());
    }

    #[test]
    fn batch_rejects_marker_edits_and_rolls_back_earlier_changes() {
        let (_directory, manager) = empty_manager();
        let skills_root = manager.skills_root().to_path_buf();
        let skill = skills_root.join("custom/managed");
        write_skill(&skill, "managed", "Original");
        let marker = |policy: &str| {
            format!(
                "{{\"schema_version\":1,\"plugin_id\":\"fixture\",\"identifier\":\"fixture:managed\",\"source\":\"fixture\",\"local_edits\":\"{policy}\"}}"
            )
        };
        fs::write(skill.join(catalog::MARKER_FILE), marker("allow")).unwrap();
        let original = fs::read(skill.join(SKILL_FILE)).unwrap();

        let outcome = manager.apply_batch(&[
            SkillBatchOp::patch("managed", "Original", "Changed"),
            SkillBatchOp::write_file("managed", catalog::MARKER_FILE, marker("refuse")),
        ]);

        assert!(!outcome.success, "{outcome:?}");
        assert_eq!(outcome.operations_applied, 1, "{outcome:?}");
        assert_eq!(outcome.failed_index, Some(1), "{outcome:?}");
        assert!(!outcome.rollback_failed, "{outcome:?}");
        assert_eq!(fs::read(skill.join(SKILL_FILE)).unwrap(), original);
        assert_eq!(
            fs::read_to_string(skill.join(catalog::MARKER_FILE)).unwrap(),
            marker("allow")
        );
        assert_eq!(staging_entries(&skills_root), Vec::<PathBuf>::new());
    }

    #[test]
    fn batch_aliases_restore_one_directory_and_leave_no_staged_dirs() {
        let (_directory, manager) = empty_manager();
        let skills_root = manager.skills_root().to_path_buf();
        let skill = skills_root.join("custom/jc-context");
        write_skill(&skill, "jc-context", "Local");
        let original = fs::read(skill.join(SKILL_FILE)).unwrap();
        write_skill(&skills_root.join("custom/alpha"), "alpha", "Alpha body");

        let outcome = manager.apply_batch(&[
            SkillBatchOp::write_file("jc-context", "references/new.md", "new"),
            SkillBatchOp::patch("custom/jc-context", "Local", "Changed"),
            SkillBatchOp::patch("alpha", "absent text", "replacement"),
        ]);

        assert!(!outcome.success, "{outcome:?}");
        assert_eq!(outcome.failed_index, Some(2), "{outcome:?}");
        assert_eq!(outcome.operations_applied, 2, "{outcome:?}");
        let applied_names = outcome
            .results
            .iter()
            .map(|entry| entry.name.as_str())
            .collect::<Vec<_>>();
        assert_eq!(applied_names, vec!["jc-context", "custom/jc-context"]);
        assert_eq!(
            outcome.results[0].file_path.as_deref(),
            Some("references/new.md")
        );
        assert_eq!(fs::read(skill.join(SKILL_FILE)).unwrap(), original);
        assert!(!skill.join("references/new.md").exists());
        assert_eq!(staging_entries(&skills_root), Vec::<PathBuf>::new());
        assert_eq!(
            manager.discover().unwrap().len(),
            2,
            "staged rollback copies must stay outside the skill index"
        );
    }

    #[cfg(unix)]
    #[test]
    fn batch_refuses_symlinked_skill_md_and_leaves_external_untouched() {
        let (_directory, manager) = empty_manager();
        let skills_root = manager.skills_root().to_path_buf();
        let external_dir = tempdir().unwrap();
        let external = external_dir.path().join("SKILL.md");
        fs::write(
            &external,
            "---\nname: jc-context\ndescription: fixture\n---\nLocal\n",
        )
        .unwrap();
        let original = fs::read(&external).unwrap();
        let skill = skills_root.join("custom/jc-context");
        fs::create_dir_all(&skill).unwrap();
        std::os::unix::fs::symlink(&external, skill.join(SKILL_FILE)).unwrap();
        write_skill(&skills_root.join("custom/alpha"), "alpha", "Alpha body");

        let outcome = manager.apply_batch(&[
            SkillBatchOp::write_file("jc-context", "references/new.md", "new"),
            SkillBatchOp::patch("custom/jc-context", "Local", "Changed"),
            SkillBatchOp::patch("alpha", "absent text", "replacement"),
        ]);

        assert!(!outcome.success, "{outcome:?}");
        assert_eq!(outcome.operations_applied, 0, "{outcome:?}");
        assert_eq!(fs::read(&external).unwrap(), original);
        assert!(!skill.join("references/new.md").exists());
        assert!(
            fs::symlink_metadata(skill.join(SKILL_FILE))
                .unwrap()
                .file_type()
                .is_symlink(),
            "the refused symlinked SKILL.md must be left untouched"
        );
        assert_eq!(staging_entries(&skills_root), Vec::<PathBuf>::new());
    }

    #[test]
    fn batch_catalog_conflict_rolls_back_earlier_edits() {
        let (_directory, manager) = empty_manager();
        let skills_root = manager.skills_root().to_path_buf();
        let alpha = skills_root.join("custom/alpha");
        write_skill(&alpha, "alpha", "Alpha Original");
        let alpha_original = fs::read(alpha.join(SKILL_FILE)).unwrap();
        let managed_dir = skills_root.join("custom/managed");
        write_skill(&managed_dir, "managed", "Managed Original");
        fs::write(
            managed_dir.join(catalog::MARKER_FILE),
            "{\"schema_version\":1,\"plugin_id\":\"fixture\",\"identifier\":\"fixture:managed\",\"source\":\"fixture\",\"local_edits\":\"refuse\"}",
        )
        .unwrap();

        let outcome = manager.apply_batch(&[
            SkillBatchOp::patch("alpha", "Alpha Original", "Alpha Changed"),
            SkillBatchOp::patch("managed", "Managed Original", "Managed Changed"),
        ]);

        assert!(!outcome.success, "{outcome:?}");
        assert_eq!(outcome.operations_applied, 1, "{outcome:?}");
        assert_eq!(outcome.failed_index, Some(1), "{outcome:?}");
        assert!(
            outcome
                .error
                .as_deref()
                .is_some_and(|error| error.contains("refuses local writes")),
            "{outcome:?}"
        );
        assert_eq!(fs::read(alpha.join(SKILL_FILE)).unwrap(), alpha_original);
        assert!(
            fs::read_to_string(managed_dir.join(SKILL_FILE))
                .unwrap()
                .ends_with("Managed Original\n")
        );
        assert_eq!(staging_entries(&skills_root), Vec::<PathBuf>::new());
    }

    #[test]
    fn rollback_preserves_replacement_when_marker_changes_even_when_edits_are_allowed() {
        let (_directory, manager) = empty_manager();
        let skills_root = manager.skills_root().to_path_buf();
        let skill = skills_root.join("custom/managed");
        write_skill(&skill, "managed", "Original");
        let snapshot = skills_root.join(".rollback-test-snapshot");
        copy_tree(&skills_root, &skill, &snapshot).unwrap();
        let claim = catalog::claim(&skill);

        fs::write(
            skill.join(SKILL_FILE),
            "---\nname: managed\ndescription: fixture\n---\nProvider\n",
        )
        .unwrap();
        fs::write(
            skill.join(catalog::MARKER_FILE),
            "{\"schema_version\":1,\"plugin_id\":\"fixture\",\"identifier\":\"fixture:managed\",\"source\":\"fixture\",\"local_edits\":\"allow\"}",
        )
        .unwrap();

        let canonical = catalog::canonical_lenient(&skill);
        let mut snapshots = BTreeMap::new();
        snapshots.insert(
            canonical.clone(),
            TargetSnapshot {
                directory: skill.clone(),
                snapshot: Some(snapshot),
                pre_existed: false,
                external: None,
                existed: true,
            },
        );
        let mut claims = BTreeMap::new();
        claims.insert(canonical.clone(), claim);
        let applied = vec![AppliedOp {
            target: canonical,
            result: SkillBatchApplied {
                name: "managed".to_owned(),
                action: SkillBatchAction::Patch,
                file_path: None,
                success: true,
            },
        }];

        let report = rollback_batch(&manager, &snapshots, &applied, &claims);
        assert!(report.failed, "{}", report.note);
        assert!(report.note.contains("ROLLBACK SKIPPED"), "{}", report.note);
        assert!(
            fs::read_to_string(skill.join(SKILL_FILE))
                .unwrap()
                .ends_with("Provider\n"),
            "replacement skill content must survive rollback"
        );
        assert_eq!(staging_entries(&skills_root), Vec::<PathBuf>::new());
    }

    #[test]
    fn rollback_preserves_replacement_when_directory_identity_changes() {
        let (_directory, manager) = empty_manager();
        let skills_root = manager.skills_root().to_path_buf();
        let skill = skills_root.join("custom/managed");
        write_skill(&skill, "managed", "Original");
        let snapshot = skills_root.join(".rollback-test-snapshot");
        copy_tree(&skills_root, &skill, &snapshot).unwrap();
        let claim = catalog::claim(&skill);

        fs::remove_dir_all(&skill).unwrap();
        write_skill(&skill, "managed", "Replacement");
        fs::write(
            skill.join(catalog::MARKER_FILE),
            "{\"schema_version\":1,\"plugin_id\":\"fixture\",\"identifier\":\"fixture:managed\",\"source\":\"fixture\",\"local_edits\":\"allow\"}",
        )
        .unwrap();

        let canonical = catalog::canonical_lenient(&skill);
        let mut snapshots = BTreeMap::new();
        snapshots.insert(
            canonical.clone(),
            TargetSnapshot {
                directory: skill.clone(),
                snapshot: Some(snapshot),
                pre_existed: false,
                external: None,
                existed: true,
            },
        );
        let mut claims = BTreeMap::new();
        claims.insert(canonical.clone(), claim);
        let applied = vec![AppliedOp {
            target: canonical,
            result: SkillBatchApplied {
                name: "managed".to_owned(),
                action: SkillBatchAction::Patch,
                file_path: None,
                success: true,
            },
        }];

        let report = rollback_batch(&manager, &snapshots, &applied, &claims);
        assert!(report.failed, "{}", report.note);
        assert!(report.note.contains("ROLLBACK SKIPPED"), "{}", report.note);
        assert!(
            fs::read_to_string(skill.join(SKILL_FILE))
                .unwrap()
                .ends_with("Replacement\n")
        );
        assert_eq!(staging_entries(&skills_root), Vec::<PathBuf>::new());
    }

    fn test_plan(directory: &Path) -> OpPlan {
        OpPlan {
            directory: directory.to_path_buf(),
            canonical: catalog::canonical_lenient(directory),
            existing: true,
            orphan_restore: false,
            create_data: None,
        }
    }

    #[test]
    fn operation_target_rejects_protected_files_for_supporting_file_actions() {
        let directory = tempdir().unwrap();
        let skill = directory.path().join("custom/skill");
        fs::create_dir_all(&skill).unwrap();
        let plan = test_plan(&skill);
        let actions = [
            SkillBatchAction::Patch,
            SkillBatchAction::WriteFile,
            SkillBatchAction::RemoveFile,
        ];
        for action in actions {
            for path in [
                MARKER_FILE,
                ".HERMES-CATALOG.JSON",
                "./.hermes-catalog.json",
                "././.hermes-catalog.json",
                "references/.hermes-catalog.json",
                "references/.Hermes-Catalog.Json",
            ] {
                assert!(
                    operation_target(&plan, action, Some(path)).is_err(),
                    "accepted {path} for {}",
                    action.as_str()
                );
            }
            for path in ["skill.md", "Skill.md", "references/SKILL.md"] {
                assert!(
                    operation_target(&plan, action, Some(path)).is_err(),
                    "accepted {path} for {}",
                    action.as_str()
                );
            }
        }

        for action in [SkillBatchAction::WriteFile, SkillBatchAction::RemoveFile] {
            for path in [SKILL_FILE, "./SKILL.md"] {
                assert!(
                    operation_target(&plan, action, Some(path)).is_err(),
                    "accepted {path} for {}",
                    action.as_str()
                );
            }
        }
        let (target, normalized) =
            operation_target(&plan, SkillBatchAction::Patch, Some("./SKILL.md")).unwrap();
        assert_eq!(target, skill.join(SKILL_FILE));
        assert_eq!(normalized.as_deref(), Some(SKILL_FILE));
        assert!(
            operation_target(
                &plan,
                SkillBatchAction::WriteFile,
                Some("references/notes.md")
            )
            .is_ok()
        );
    }

    #[cfg(unix)]
    #[test]
    fn batch_rejects_patch_through_catalog_marker_alias() {
        let (_directory, manager) = empty_manager();
        let skill = manager.skills_root().join("custom/managed");
        write_skill(&skill, "managed", "Original");
        let marker = skill.join(MARKER_FILE);
        fs::write(&marker, "original marker\n").unwrap();
        std::os::unix::fs::symlink(MARKER_FILE, skill.join("config.json")).unwrap();
        let mut operation = SkillBatchOp::patch("managed", "original", "replacement");
        operation.file_path = Some("config.json".to_owned());

        let outcome = manager.apply_batch(&[operation]);

        assert!(!outcome.success, "{outcome:?}");
        assert_eq!(outcome.failed_index, Some(0), "{outcome:?}");
        assert_eq!(outcome.operations_applied, 0, "{outcome:?}");
        assert!(
            outcome
                .error
                .as_deref()
                .is_some_and(|error| error.contains("catalog ownership markers")),
            "{outcome:?}"
        );
        assert_eq!(fs::read_to_string(marker).unwrap(), "original marker\n");
        assert_eq!(
            staging_entries(manager.skills_root()),
            Vec::<PathBuf>::new()
        );
    }

    #[cfg(unix)]
    #[test]
    fn batch_rejects_patch_through_skill_document_alias() {
        let (_directory, manager) = empty_manager();
        let skill = manager.skills_root().join("custom/managed");
        write_skill(&skill, "managed", "Original");
        let original = fs::read(skill.join(SKILL_FILE)).unwrap();
        std::os::unix::fs::symlink(SKILL_FILE, skill.join("alias.md")).unwrap();
        let mut operation = SkillBatchOp::patch("managed", "name: managed", "name: renamed");
        operation.file_path = Some("alias.md".to_owned());

        let outcome = manager.apply_batch(&[operation]);

        assert!(!outcome.success, "{outcome:?}");
        assert_eq!(outcome.failed_index, Some(0), "{outcome:?}");
        assert_eq!(outcome.operations_applied, 0, "{outcome:?}");
        assert!(
            outcome
                .error
                .as_deref()
                .is_some_and(|error| error.contains("skill documents")),
            "{outcome:?}"
        );
        assert_eq!(fs::read(skill.join(SKILL_FILE)).unwrap(), original);
        assert_eq!(
            staging_entries(manager.skills_root()),
            Vec::<PathBuf>::new()
        );
    }

    #[test]
    fn batch_qualified_name_does_not_use_unqualified_pending_create() {
        let (_directory, manager) = empty_manager();
        let created = manager.skills_root().join("custom/foo");

        let outcome = manager.apply_batch(&[
            SkillBatchOp::create(
                "custom/foo",
                "---\nname: foo\ndescription: fixture\n---\nBody\n",
            ),
            SkillBatchOp::write_file("other/foo", "notes.txt", "other"),
        ]);

        assert!(!outcome.success, "{outcome:?}");
        assert_eq!(outcome.failed_index, Some(1), "{outcome:?}");
        assert_eq!(outcome.operations_applied, 0, "{outcome:?}");
        assert!(!created.exists(), "{outcome:?}");
        assert!(outcome.rollback_note.is_none(), "{outcome:?}");
        assert_eq!(
            staging_entries(manager.skills_root()),
            Vec::<PathBuf>::new()
        );
    }

    #[test]
    fn batch_rejects_read_only_sources_before_mutation() {
        let home_dir = tempdir().unwrap();
        let bundled = tempdir().unwrap();
        let skill = bundled.path().join("custom/readonly");
        write_skill(&skill, "readonly", "Read-only body");
        fs::write(skill.join("notes.txt"), "original notes").unwrap();
        let original = fs::read(skill.join(SKILL_FILE)).unwrap();
        let home = HermesHome::new(home_dir.path(), "default").unwrap();
        let manager = SkillManager::new(
            &home,
            vec![(SkillSource::Bundled, bundled.path().to_path_buf())],
        );

        for operation in [
            SkillBatchOp::patch("readonly", "Read-only", "Changed"),
            SkillBatchOp::write_file("readonly", "notes.txt", "Changed"),
            SkillBatchOp::remove_file("readonly", "notes.txt"),
        ] {
            let outcome = manager.apply_batch(std::slice::from_ref(&operation));
            assert!(!outcome.success, "{outcome:?}");
            assert_eq!(outcome.operations_applied, 0, "{outcome:?}");
            assert!(
                outcome
                    .error
                    .as_deref()
                    .is_some_and(|error| error.contains("writable user skills root")),
                "{outcome:?}"
            );
            assert_eq!(fs::read(skill.join(SKILL_FILE)).unwrap(), original);
            assert_eq!(
                fs::read_to_string(skill.join("notes.txt")).unwrap(),
                "original notes"
            );
        }
    }

    #[test]
    fn batch_create_then_write_and_patch_resolves_the_pending_user_skill() {
        let home_dir = tempdir().unwrap();
        let bundled = tempdir().unwrap();
        let bundled_skill = bundled.path().join("custom/foo");
        write_skill(&bundled_skill, "foo", "Bundled body");
        let bundled_before = fs::read(bundled_skill.join(SKILL_FILE)).unwrap();
        let home = HermesHome::new(home_dir.path(), "default").unwrap();
        let manager = SkillManager::new(
            &home,
            vec![(SkillSource::Bundled, bundled.path().to_path_buf())],
        );

        let outcome = manager.apply_batch(&[
            SkillBatchOp::create(
                "foo",
                "---\nname: foo\ndescription: fixture\n---\nOld body\n",
            ),
            SkillBatchOp::write_file("foo", "references/new.md", "new reference"),
            SkillBatchOp::patch("custom/foo", "Old body", "New body"),
        ]);

        assert!(outcome.success, "{outcome:?}");
        assert_eq!(outcome.operations_applied, 3, "{outcome:?}");
        let user_skill = manager.skills_root().join("custom/foo");
        assert!(
            fs::read_to_string(user_skill.join(SKILL_FILE))
                .unwrap()
                .ends_with("New body\n")
        );
        assert_eq!(
            fs::read_to_string(user_skill.join("references/new.md")).unwrap(),
            "new reference"
        );
        assert_eq!(
            fs::read(bundled_skill.join(SKILL_FILE)).unwrap(),
            bundled_before
        );
    }

    #[test]
    fn batch_refuses_a_stale_anchor_that_only_matches_an_untouched_twin() {
        let (_directory, manager) = empty_manager();
        let skills_root = manager.skills_root().to_path_buf();
        let skill = skills_root.join("custom/probe");
        let lesson = "- Run the smoke tests with a 30 second timeout on the api service.";
        let sibling = "- Run the smoke tests with a 90 second timeout on the web service.";
        write_skill(&skill, "probe", &format!("{lesson}\n{sibling}\n{lesson}"));
        let original = fs::read(skill.join(SKILL_FILE)).unwrap();

        let outcome = manager.apply_batch(&[
            SkillBatchOp::patch("probe", format!("{lesson}\n{sibling}"), sibling),
            SkillBatchOp::patch("probe", lesson, "- Use CI."),
        ]);

        assert!(!outcome.success, "{outcome:?}");
        assert_eq!(outcome.operations_applied, 1, "{outcome:?}");
        assert_eq!(outcome.failed_index, Some(1), "{outcome:?}");
        assert!(
            outcome.error.as_deref().is_some_and(
                |error| error.contains("earlier operation in this batch already replaced")
            ),
            "{outcome:?}"
        );
        assert_eq!(
            fs::read(skill.join(SKILL_FILE)).unwrap(),
            original,
            "the batch must roll the earlier edit back byte for byte"
        );
    }

    #[test]
    fn batch_allows_independent_patches_on_one_document() {
        let (_directory, manager) = empty_manager();
        let skills_root = manager.skills_root().to_path_buf();
        let skill = skills_root.join("custom/alpha");
        write_skill(&skill, "alpha", "Alpha body\nBeta body");

        let outcome = manager.apply_batch(&[
            SkillBatchOp::patch("alpha", "Alpha body", "Changed alpha"),
            SkillBatchOp::patch("alpha", "Beta body", "Changed beta"),
        ]);

        assert!(outcome.success, "{outcome:?}");
        assert_eq!(outcome.operations_applied, 2, "{outcome:?}");
        assert!(
            fs::read_to_string(skill.join(SKILL_FILE))
                .unwrap()
                .ends_with("Changed alpha\nChanged beta\n")
        );
    }

    #[test]
    fn batch_allows_a_follow_up_patch_to_its_own_replacement() {
        let (_directory, manager) = empty_manager();
        let skills_root = manager.skills_root().to_path_buf();
        let skill = skills_root.join("custom/probe");
        // A patch matches the whole document, frontmatter included: an anchor
        // that repeats the skill's own name is ambiguous.
        write_skill(&skill, "probe", "alpha beta");

        let outcome = manager.apply_batch(&[
            SkillBatchOp::patch("probe", "alpha beta", "alpha gamma"),
            SkillBatchOp::patch("probe", "alpha", "alpha delta"),
        ]);

        assert!(outcome.success, "{outcome:?}");
        assert!(
            fs::read_to_string(skill.join(SKILL_FILE))
                .unwrap()
                .ends_with("alpha delta gamma\n"),
            "a patch to lines this batch wrote must stay allowed"
        );
    }

    #[test]
    fn batch_replace_all_leaves_no_untouched_lesson_for_a_later_stale_anchor() {
        let (_directory, manager) = empty_manager();
        let skills_root = manager.skills_root().to_path_buf();
        let skill = skills_root.join("custom/probe");
        let lesson = "- Run the smoke tests with a 30 second timeout on the api service.";
        let sibling = "- Run the smoke tests with a 90 second timeout on the web service.";
        write_skill(&skill, "probe", &format!("{lesson}\n{sibling}\n{lesson}"));
        let original = fs::read(skill.join(SKILL_FILE)).unwrap();

        let outcome = manager.apply_batch(&[
            SkillBatchOp::patch("probe", lesson, "- Use CI.").with_replace_all(),
            SkillBatchOp::patch("probe", lesson, format!("{lesson} Record the result.")),
        ]);

        assert!(!outcome.success, "{outcome:?}");
        assert_eq!(outcome.failed_index, Some(1), "{outcome:?}");
        assert_eq!(
            fs::read(skill.join(SKILL_FILE)).unwrap(),
            original,
            "the replace-all edit must roll back with the stale follow-up"
        );
    }

    #[test]
    fn batch_replace_all_replaces_every_exact_occurrence() {
        let (_directory, manager) = empty_manager();
        let skills_root = manager.skills_root().to_path_buf();
        let skill = skills_root.join("custom/alpha");
        write_skill(&skill, "alpha", "ZED beta\nZED");

        let outcome =
            manager.apply_batch(&[SkillBatchOp::patch("alpha", "ZED", "ZED2").with_replace_all()]);

        assert!(outcome.success, "{outcome:?}");
        assert!(
            fs::read_to_string(skill.join(SKILL_FILE))
                .unwrap()
                .ends_with("ZED2 beta\nZED2\n")
        );
    }

    #[test]
    fn apply_batch_waits_for_the_manager_write_lock() {
        let (_directory, manager) = empty_manager();
        let skills_root = manager.skills_root().to_path_buf();
        let skill = skills_root.join("custom/alpha");
        write_skill(&skill, "alpha", "Original");
        let guard = manager.write_lock();
        let worker_manager = manager.clone();
        let (sender, receiver) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let outcome =
                worker_manager.apply_batch(&[SkillBatchOp::patch("alpha", "Original", "Changed")]);
            sender.send(outcome.success).unwrap();
            outcome
        });

        let early = receiver.recv_timeout(std::time::Duration::from_millis(100));
        drop(guard);
        let outcome = worker.join().unwrap();

        assert!(early.is_err(), "batch completed while the lock was held");
        assert!(outcome.success, "{outcome:?}");
        assert!(
            fs::read_to_string(skill.join(SKILL_FILE))
                .unwrap()
                .ends_with("Changed\n")
        );
    }

    #[cfg(unix)]
    #[test]
    fn linked_skill_document_update_and_rollback_stay_inside_the_root() {
        let directory = tempdir().unwrap();
        let skills_root = directory.path().join("skills");
        let shared = skills_root.join("shared/document.md");
        fs::create_dir_all(shared.parent().unwrap()).unwrap();
        fs::write(&shared, "original linked document\n").unwrap();
        let original = fs::read(&shared).unwrap();
        let skill = skills_root.join("custom/linked");
        fs::create_dir_all(&skill).unwrap();
        std::os::unix::fs::symlink(&shared, skill.join(SKILL_FILE)).unwrap();
        let snapshot = skills_root.join(".linked-snapshot");
        copy_tree(&skills_root, &skill, &snapshot).unwrap();
        let claim = catalog::claim(&skill);
        let mut linked = external_skill_md(&skills_root, &skill).unwrap().unwrap();
        let plan = test_plan(&skill);

        write_document(
            &skills_root,
            &plan,
            SkillBatchAction::Patch,
            None,
            &skill.join(SKILL_FILE),
            |_, _| Ok(b"updated document\n".to_vec()),
        )
        .unwrap();
        assert_eq!(fs::read(&shared).unwrap(), b"updated document\n");
        linked.expected = b"updated document\n".to_vec();
        assert!(restore_existing(&skills_root, &skill, &claim, &snapshot, Some(&linked)).unwrap());

        assert_eq!(fs::read(&shared).unwrap(), original);
        assert!(
            fs::symlink_metadata(skill.join(SKILL_FILE))
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(staging_entries(&skills_root), Vec::<PathBuf>::new());
    }

    #[cfg(unix)]
    #[test]
    fn linked_document_reads_refuse_external_targets_and_enforce_the_size_limit() {
        let directory = tempdir().unwrap();
        let skills_root = directory.path().join("skills");
        let skill = skills_root.join("custom/linked");
        fs::create_dir_all(&skill).unwrap();
        let outside = tempdir().unwrap();
        let external = outside.path().join("document.md");
        fs::write(&external, "unchanged").unwrap();
        std::os::unix::fs::symlink(&external, skill.join(SKILL_FILE)).unwrap();
        let plan = test_plan(&skill);

        assert!(external_skill_md(&skills_root, &skill).is_err());
        assert!(read_document(&skills_root, &skill.join(SKILL_FILE)).is_err());
        assert!(
            write_document(
                &skills_root,
                &plan,
                SkillBatchAction::Patch,
                None,
                &skill.join(SKILL_FILE),
                |_, _| Ok(b"replacement".to_vec()),
            )
            .is_err()
        );
        assert_eq!(fs::read_to_string(&external).unwrap(), "unchanged");

        fs::remove_file(skill.join(SKILL_FILE)).unwrap();
        let internal = skills_root.join("shared/large.md");
        fs::create_dir_all(internal.parent().unwrap()).unwrap();
        let max_bytes = usize::try_from(FILE_CACHE_MAX_DOCUMENT_BYTES).unwrap();
        fs::write(&internal, vec![b'x'; max_bytes + 1]).unwrap();
        std::os::unix::fs::symlink(&internal, skill.join(SKILL_FILE)).unwrap();
        assert!(external_skill_md(&skills_root, &skill).is_err());
        assert!(read_document(&skills_root, &skill.join(SKILL_FILE)).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn linked_file_replacement_restores_the_previous_directory_without_overwriting() {
        let directory = tempdir().unwrap();
        let skills_root = directory.path().join("skills");
        let shared = skills_root.join("shared/document.md");
        fs::create_dir_all(shared.parent().unwrap()).unwrap();
        fs::write(&shared, "original linked document\n").unwrap();
        let skill = skills_root.join("custom/linked");
        fs::create_dir_all(skill.join("references")).unwrap();
        fs::write(skill.join("references/original.txt"), "original").unwrap();
        std::os::unix::fs::symlink(&shared, skill.join(SKILL_FILE)).unwrap();
        let snapshot = skills_root.join(".identity-snapshot");
        copy_tree(&skills_root, &skill, &snapshot).unwrap();
        let claim = catalog::claim(&skill);
        let mut linked = external_skill_md(&skills_root, &skill).unwrap().unwrap();
        let plan = test_plan(&skill);
        write_document(
            &skills_root,
            &plan,
            SkillBatchAction::Patch,
            None,
            &skill.join(SKILL_FILE),
            |_, _| Ok(b"updated document\n".to_vec()),
        )
        .unwrap();
        linked.expected = b"updated document\n".to_vec();

        fs::remove_file(&shared).unwrap();
        fs::write(&shared, "provider replacement\n").unwrap();
        let error =
            restore_existing(&skills_root, &skill, &claim, &snapshot, Some(&linked)).unwrap_err();

        assert!(error.to_string().contains("replaced"), "{error}");
        assert_eq!(
            fs::read_to_string(&shared).unwrap(),
            "provider replacement\n"
        );
        assert_eq!(
            fs::read_to_string(skill.join("references/original.txt")).unwrap(),
            "original"
        );
        assert!(
            fs::symlink_metadata(skill.join(SKILL_FILE))
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(staging_entries(&skills_root), Vec::<PathBuf>::new());
    }

    #[test]
    fn snapshot_copy_enforces_depth_entry_file_and_byte_limits() {
        let depth = tempdir().unwrap();
        let source = depth.path().join("source");
        let deep = (0..=MAX_INSTALL_DEPTH).fold(source.clone(), |path, index| {
            path.join(format!("level-{index}"))
        });
        fs::create_dir_all(&deep).unwrap();
        fs::write(deep.join("file.txt"), "depth").unwrap();
        let error = copy_tree(depth.path(), &source, &depth.path().join("snapshot")).unwrap_err();
        assert!(
            error.to_string().contains("maximum directory depth"),
            "{error}"
        );

        let entries = tempdir().unwrap();
        let source = entries.path().join("source");
        fs::create_dir(&source).unwrap();
        for index in 0..=MAX_SNAPSHOT_ENTRIES {
            fs::create_dir(source.join(format!("entry-{index:04}"))).unwrap();
        }
        let error =
            copy_tree(entries.path(), &source, &entries.path().join("snapshot")).unwrap_err();
        assert!(
            error.to_string().contains("maximum directory entry count"),
            "{error}"
        );

        let files = tempdir().unwrap();
        let source = files.path().join("source");
        fs::create_dir(&source).unwrap();
        for index in 0..=MAX_INSTALL_FILES {
            fs::write(source.join(format!("file-{index:03}.txt")), "file").unwrap();
        }
        let error = copy_tree(files.path(), &source, &files.path().join("snapshot")).unwrap_err();
        assert!(error.to_string().contains("maximum file count"), "{error}");

        let file_bytes = tempdir().unwrap();
        let source = file_bytes.path().join("source");
        fs::create_dir(&source).unwrap();
        let max_file = usize::try_from(MAX_INSTALL_FILE_BYTES).unwrap();
        fs::write(source.join("large.bin"), vec![b'x'; max_file + 1]).unwrap();
        let error = copy_tree(
            file_bytes.path(),
            &source,
            &file_bytes.path().join("snapshot"),
        )
        .unwrap_err();
        assert!(error.to_string().contains("maximum file size"), "{error}");

        let total_bytes = tempdir().unwrap();
        let source = total_bytes.path().join("source");
        fs::create_dir(&source).unwrap();
        for index in 0..9 {
            fs::write(
                source.join(format!("large-{index}.bin")),
                vec![b'x'; max_file],
            )
            .unwrap();
        }
        let error = copy_tree(
            total_bytes.path(),
            &source,
            &total_bytes.path().join("snapshot"),
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("maximum total byte count"),
            "{error}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn snapshot_copy_rejects_links_that_resolve_outside_the_root() {
        let directory = tempdir().unwrap();
        let outside = tempdir().unwrap();
        let victim = outside.path().join("victim.txt");
        fs::write(&victim, "unchanged").unwrap();
        let source = directory.path().join("source");
        fs::create_dir(&source).unwrap();
        std::os::unix::fs::symlink(&victim, source.join("linked.txt")).unwrap();

        let error = copy_tree(
            directory.path(),
            &source,
            &directory.path().join("snapshot"),
        )
        .unwrap_err();

        assert!(matches!(error, HermesError::Security(_)), "{error}");
        assert_eq!(fs::read_to_string(victim).unwrap(), "unchanged");
    }

    #[test]
    fn batch_rejects_oversized_payloads_before_planning_or_staging() {
        let (_directory, manager) = empty_manager();
        let oversized = "x".repeat(MAX_BATCH_PAYLOAD_BYTES.saturating_add(1));
        let outcome = manager.apply_batch(&[SkillBatchOp::create("oversized", oversized)]);
        assert!(!outcome.success, "{outcome:?}");
        assert_eq!(outcome.failed_index, Some(0), "{outcome:?}");
        assert_eq!(outcome.operations_applied, 0, "{outcome:?}");
        assert!(
            outcome
                .error
                .as_deref()
                .is_some_and(|error| error.contains("per-operation limit")),
            "{outcome:?}"
        );

        let operation = || {
            SkillBatchOp::write_file(
                "bulk",
                "references/large.txt",
                "x".repeat(MAX_BATCH_PAYLOAD_BYTES),
            )
        };
        let operations = (0..17).map(|_| operation()).collect::<Vec<_>>();
        let outcome = manager.apply_batch(&operations);
        assert!(!outcome.success, "{outcome:?}");
        assert_eq!(outcome.failed_index, Some(16), "{outcome:?}");
        assert_eq!(outcome.operations_applied, 0, "{outcome:?}");
        assert!(
            outcome
                .error
                .as_deref()
                .is_some_and(|error| error.contains("total limit")),
            "{outcome:?}"
        );
        assert_eq!(
            staging_entries(manager.skills_root()),
            Vec::<PathBuf>::new()
        );
    }

    #[cfg(unix)]
    #[test]
    fn symlink_creation_stays_anchored_if_parent_path_is_swapped_to_external_symlink() {
        let root_dir = tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let outside = tempdir().unwrap_or_else(|error| panic!("outside: {error}"));
        let root = root_dir
            .path()
            .canonicalize()
            .unwrap_or_else(|error| panic!("canonicalize: {error}"));
        let pinned_dir = root.join("stage");
        let displaced_dir = root.join("stage-displaced");
        fs::create_dir_all(&pinned_dir).unwrap_or_else(|error| panic!("mkdir: {error}"));

        let policy = PathPolicy::new(&root).unwrap_or_else(|error| panic!("policy: {error}"));
        let (parent_fd, _) = policy
            .open_dir(&pinned_dir)
            .unwrap_or_else(|error| panic!("open_dir: {error}"));

        // Simulate a concurrent swap replacing the validated parent pathname
        // with a symlink to an external directory before symlink creation.
        fs::rename(&pinned_dir, &displaced_dir).unwrap_or_else(|error| panic!("rename: {error}"));
        std::os::unix::fs::symlink(outside.path(), &pinned_dir)
            .unwrap_or_else(|error| panic!("swap symlink: {error}"));

        PathPolicy::symlink_in_dir(&parent_fd, Path::new("target.md"), "copied-link")
            .unwrap_or_else(|error| panic!("symlink_in_dir: {error}"));

        assert!(
            !outside.path().join("copied-link").exists()
                && fs::symlink_metadata(outside.path().join("copied-link")).is_err(),
            "descriptor-anchored symlinkat must never create entries inside a swapped external target"
        );
        assert_eq!(
            PathPolicy::read_link_in_dir(&parent_fd, "copied-link")
                .unwrap_or_else(|error| panic!("read_link_in_dir: {error}")),
            PathBuf::from("target.md")
        );
    }

    #[test]
    fn batch_remove_file_uses_pinned_regular_unlink_and_refuses_symlinks() {
        let (_directory, manager) = empty_manager();
        let skills_root = manager.skills_root().to_path_buf();
        let skill = skills_root.join("custom/managed");
        write_skill(&skill, "managed", "Original");
        fs::write(skill.join("notes.txt"), "remove me").unwrap();

        let outcome = manager.apply_batch(&[SkillBatchOp::remove_file("managed", "notes.txt")]);
        assert!(outcome.success, "{outcome:?}");
        assert!(!skill.join("notes.txt").exists());

        let target = skill.join("target.txt");
        fs::write(&target, "target unchanged").unwrap();
        std::os::unix::fs::symlink("target.txt", skill.join("alias.txt")).unwrap();
        let outcome = manager.apply_batch(&[SkillBatchOp::remove_file("managed", "alias.txt")]);
        assert!(!outcome.success, "{outcome:?}");
        assert_eq!(
            fs::read_to_string(&target).unwrap(),
            "target unchanged",
            "the symlink target must never be unlinked through an alias"
        );
        assert!(
            fs::symlink_metadata(skill.join("alias.txt"))
                .unwrap()
                .file_type()
                .is_symlink(),
            "the refused symlink must remain untouched"
        );
        assert_eq!(staging_entries(&skills_root), Vec::<PathBuf>::new());
    }

    #[test]
    fn recovery_error_includes_the_preserved_directory() {
        let directory = tempdir().unwrap();
        let holder = directory.path().join("recovery-holder");
        let error = rollback_preserved_error("both rename attempts failed".to_owned(), &holder);
        assert!(
            error.to_string().contains(&holder.display().to_string()),
            "{error}"
        );
    }

    #[test]
    fn remove_created_preserves_a_preexisting_directory_and_reports_removal_errors() {
        let directory = tempdir().unwrap();
        let skills_root = directory.path().join("skills");
        let skill = skills_root.join("custom/created");
        fs::create_dir_all(&skill).unwrap();
        let claim = catalog::claim(&skill);
        write_skill(&skill, "created", "Created document");
        fs::create_dir_all(skill.join("references")).unwrap();
        fs::write(skill.join("references/new.md"), "new").unwrap();

        assert!(
            remove_created(
                &skills_root,
                &skill,
                &claim,
                true,
                &[PathBuf::from("references/new.md")]
            )
            .unwrap()
        );
        assert!(skill.is_dir());
        assert!(!skill.join(SKILL_FILE).exists());
        assert!(!skill.join("references").exists());

        write_skill(&skill, "created", "Created again");
        fs::create_dir_all(skill.join("references/not-a-file")).unwrap();
        let error = remove_created(
            &skills_root,
            &skill,
            &claim,
            true,
            &[PathBuf::from("references/not-a-file")],
        )
        .unwrap_err();
        assert!(matches!(error, HermesError::Io(_)), "{error}");
        assert!(skill.is_dir());
        assert!(skill.join("references/not-a-file").is_dir());
    }

    #[cfg(unix)]
    #[test]
    fn confined_cleanup_uses_the_effective_root() {
        let directory = tempdir().unwrap();
        let base = directory.path().canonicalize().unwrap();
        let actual = base.join("actual-skills");
        let alias = base.join("skills-alias");
        let staging = actual.join(".install-staging-cleanup");
        fs::create_dir_all(&staging).unwrap();
        std::os::unix::fs::symlink(&actual, &alias).unwrap();

        remove_confined_tree(&alias, &staging).unwrap();

        assert!(!staging.exists());
        assert!(actual.is_dir());

        // A created skill is planned below the configured root, here the alias.
        let created = alias.join("custom/created");
        let claim = catalog::claim(&created);
        write_skill(&created, "created", "Created document");
        assert!(remove_created(&alias, &created, &claim, false, &[]).unwrap());
        assert!(!created.exists());
        assert!(actual.join("custom").is_dir());
    }

    #[test]
    fn batch_patch_rejects_frontmatter_renames_without_modifying_the_document() {
        let (_directory, manager) = empty_manager();
        let skill = manager.skills_root().join("custom/managed");
        write_skill(&skill, "managed", "Original");
        let original = fs::read(skill.join(SKILL_FILE)).unwrap();

        let outcome = manager.apply_batch(&[SkillBatchOp::patch(
            "managed",
            "name: managed",
            "name: renamed",
        )]);

        assert!(!outcome.success, "{outcome:?}");
        assert_eq!(outcome.operations_applied, 0, "{outcome:?}");
        assert!(
            outcome
                .error
                .as_deref()
                .is_some_and(|error| error.contains("must not rename")),
            "{outcome:?}"
        );
        assert_eq!(fs::read(skill.join(SKILL_FILE)).unwrap(), original);
    }

    #[test]
    fn null_disabled_list_matches_empty_in_discovery_and_live_checks() {
        let (_directory, manager) = empty_manager();
        let skills_root = manager.skills_root().to_path_buf();
        write_skill(&skills_root.join("custom/alpha"), "alpha", "Alpha");
        write_skill(&skills_root.join("custom/beta"), "beta", "Beta");

        let none: Option<&[String]> = None;
        let empty: Vec<String> = Vec::new();
        assert_eq!(
            manager.discover_with_disabled(none).unwrap(),
            manager.discover_with_disabled(Some(&empty)).unwrap()
        );
        assert_eq!(
            manager.get_with_disabled("alpha", none).unwrap(),
            manager.get_with_disabled("alpha", Some(&empty)).unwrap()
        );

        let disabled = vec!["beta".to_owned()];
        assert!(
            manager
                .get_with_disabled("beta", Some(&disabled))
                .unwrap()
                .is_none()
        );
        assert_eq!(
            manager
                .discover_with_disabled(Some(&disabled))
                .unwrap()
                .len(),
            1
        );
    }

    const ORPHAN_DOCUMENT: &str = "---\nname: probe-skill\ndescription: A synthetic test skill.\n---\n# Probe skill\n\nRun the probe.\n";

    /// An orphan folder: a skill's own files with no `SKILL.md`.
    fn write_orphan(skills_root: &Path, category: &str) -> PathBuf {
        let orphan = skills_root.join(category).join("probe-skill");
        fs::create_dir_all(orphan.join("scripts")).unwrap();
        fs::write(orphan.join("scripts/run.py"), "print('hi')\n").unwrap();
        orphan
    }

    #[test]
    fn orphan_skill_walk_errors_and_overflow_fail_closed() {
        // A subtree walk that reports an I/O error counts as a category, so an
        // unreadable nested `SKILL.md` can never be revived as an orphan.
        assert!(walk_reaches_skill_document([Err::<bool, ()>(())]));
        assert!(walk_reaches_skill_document(
            [Ok(false), Err(()), Ok(false),]
        ));
        assert!(!walk_reaches_skill_document([
            Ok::<bool, ()>(false),
            Ok(false),
        ]));
        assert!(walk_reaches_skill_document([Ok(false), Ok(true), Err(()),]));

        // Hitting the entry cap before the walk ends also counts as a category.
        let overflow = (0..=MAX_PINNED_SCAN_ENTRIES).map(|_| Ok::<bool, ()>(false));
        assert!(walk_reaches_skill_document(overflow));
        let exact = (0..MAX_PINNED_SCAN_ENTRIES).map(|_| Ok::<bool, ()>(false));
        assert!(!walk_reaches_skill_document(exact));
    }

    #[test]
    fn bare_orphan_scan_refuses_an_overflowing_root() {
        let directory = tempdir().unwrap();
        let skills_root = directory.path().join("skills");
        fs::create_dir_all(&skills_root).unwrap();
        for index in 0..=MAX_PINNED_SCAN_ENTRIES {
            fs::write(skills_root.join(format!("entry-{index:05}.txt")), b"").unwrap();
        }
        let error = find_orphan_skill_dir(&skills_root, "probe-skill").unwrap_err();
        assert!(
            error.contains("more than") && error.contains("entries"),
            "an overflowing bare-name scan must fail closed: {error}"
        );
    }

    #[test]
    fn orphan_skill_directory_recovers_through_write_file() {
        let (_directory, manager) = empty_manager();
        let skills_root = manager.skills_root().to_path_buf();
        let orphan = write_orphan(&skills_root, "research");

        // Preserve the create policy: an occupied directory is never adopted
        // implicitly; the refusal points at the explicit restore.
        let refused = manager.apply_batch(&[
            SkillBatchOp::create("probe-skill", ORPHAN_DOCUMENT).with_category("research")
        ]);
        assert!(!refused.success, "{refused:?}");
        let message = refused.error.unwrap_or_default();
        assert!(message.contains("file_path='SKILL.md'"), "{message}");

        // A supporting-file write alone still finds no skill to write into.
        let blocked = manager.apply_batch(&[SkillBatchOp::write_file(
            "probe-skill",
            "scripts/extra.py",
            "print('extra')\n",
        )]);
        assert!(!blocked.success, "{blocked:?}");

        let restored = manager.apply_batch(&[SkillBatchOp::write_file(
            "probe-skill",
            SKILL_FILE,
            ORPHAN_DOCUMENT,
        )]);
        assert!(restored.success, "{restored:?}");
        assert_eq!(
            fs::read_to_string(orphan.join(SKILL_FILE)).unwrap(),
            ORPHAN_DOCUMENT
        );
        assert_eq!(
            fs::read_to_string(orphan.join("scripts/run.py")).unwrap(),
            "print('hi')\n"
        );
        assert_eq!(
            fs::canonicalize(
                manager
                    .find_skill("probe-skill")
                    .unwrap()
                    .map(|record| record.path)
                    .unwrap(),
            )
            .unwrap(),
            fs::canonicalize(orphan.join(SKILL_FILE)).unwrap()
        );
    }

    #[test]
    fn failed_batch_leaves_the_folder_as_it_was() {
        // The repair and its supporting edits are one batch: a later failure
        // must undo all of it.
        let (_directory, manager) = empty_manager();
        let skills_root = manager.skills_root().to_path_buf();
        let orphan = write_orphan(&skills_root, "research");
        fs::write(orphan.join("scripts/run.py"), "print('mine')\n").unwrap();

        let failed = manager.apply_batch(&[
            SkillBatchOp::write_file("probe-skill", SKILL_FILE, ORPHAN_DOCUMENT),
            SkillBatchOp::write_file("probe-skill", "scripts/run.py", "print('new')\n"),
            SkillBatchOp::patch("probe-skill", "absent", "x"),
        ]);
        assert!(!failed.success, "{failed:?}");
        assert!(
            failed
                .error
                .as_deref()
                .is_some_and(|message| message.contains("all touched skills rolled back")),
            "{failed:?}"
        );
        let mut files: Vec<String> = walkdir::WalkDir::new(&orphan)
            .into_iter()
            .filter_map(Result::ok)
            .filter(|entry| entry.file_type().is_file())
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect();
        files.sort();
        assert_eq!(files, vec!["run.py"]);
        assert_eq!(
            fs::read_to_string(orphan.join("scripts/run.py")).unwrap(),
            "print('mine')\n"
        );

        let done = manager.apply_batch(&[
            SkillBatchOp::write_file("probe-skill", SKILL_FILE, ORPHAN_DOCUMENT),
            SkillBatchOp::write_file("probe-skill", "scripts/run.py", "print('new')\n"),
        ]);
        assert!(done.success, "{done:?}");
        assert_eq!(
            fs::read_to_string(orphan.join("scripts/run.py")).unwrap(),
            "print('new')\n"
        );
        assert_eq!(
            fs::read_to_string(orphan.join(SKILL_FILE)).unwrap(),
            ORPHAN_DOCUMENT
        );
    }

    #[test]
    fn orphan_skill_recovery_requires_unambiguous_name() {
        let (_directory, manager) = empty_manager();
        let skills_root = manager.skills_root().to_path_buf();
        write_orphan(&skills_root, "research");
        write_orphan(&skills_root, "development");

        let denied = manager.apply_batch(&[SkillBatchOp::write_file(
            "probe-skill",
            SKILL_FILE,
            ORPHAN_DOCUMENT,
        )]);
        assert!(!denied.success, "{denied:?}");
        assert!(
            denied
                .error
                .as_deref()
                .is_some_and(|message| message.contains("Multiple orphan directories")),
            "{denied:?}"
        );

        let resolved = manager.apply_batch(&[SkillBatchOp::write_file(
            "research/probe-skill",
            SKILL_FILE,
            ORPHAN_DOCUMENT,
        )]);
        assert!(resolved.success, "{resolved:?}");
        assert!(
            !skills_root
                .join("development/probe-skill")
                .join(SKILL_FILE)
                .exists()
        );

        // A category folder holding skills is never an orphan: it must not
        // become a skill itself.
        let category = manager.apply_batch(&[SkillBatchOp::write_file(
            "research",
            SKILL_FILE,
            ORPHAN_DOCUMENT.replace("probe-skill", "research"),
        )]);
        assert!(!category.success, "{category:?}");
        assert!(!skills_root.join("research").join(SKILL_FILE).exists());
    }

    #[test]
    fn a_folder_inside_a_skill_is_not_restored_as_a_skill() {
        let (_directory, manager) = empty_manager();
        let skills_root = manager.skills_root().to_path_buf();
        fs::create_dir_all(skills_root.join("foo/examples")).unwrap();
        fs::write(
            skills_root.join("foo").join(SKILL_FILE),
            ORPHAN_DOCUMENT.replace("probe-skill", "foo"),
        )
        .unwrap();
        fs::create_dir_all(skills_root.join("lost/scripts")).unwrap();
        for name in ["examples", "foo/examples", "lost/scripts"] {
            let denied =
                manager.apply_batch(&[SkillBatchOp::write_file(name, SKILL_FILE, ORPHAN_DOCUMENT)]);
            assert!(!denied.success, "{name}: {denied:?}");
        }
    }

    #[test]
    fn category_containing_only_orphan_skills_is_not_a_skill() {
        // A category with no surviving `SKILL.md` also needs category
        // protection.
        let (_directory, manager) = empty_manager();
        let skills_root = manager.skills_root().to_path_buf();
        let orphan = write_orphan(&skills_root, "research");

        let rejected = manager.apply_batch(&[SkillBatchOp::write_file(
            "research",
            SKILL_FILE,
            ORPHAN_DOCUMENT.replace("probe-skill", "research"),
        )]);
        assert!(!rejected.success, "{rejected:?}");
        assert!(!skills_root.join("research").join(SKILL_FILE).exists());

        // Qualified recovery still works for the actual orphan leaf.
        let restored = manager.apply_batch(&[SkillBatchOp::write_file(
            "research/probe-skill",
            SKILL_FILE,
            ORPHAN_DOCUMENT,
        )]);
        assert!(restored.success, "{restored:?}");
        assert_eq!(
            fs::read_to_string(orphan.join("scripts/run.py")).unwrap(),
            "print('hi')\n"
        );
    }
}
