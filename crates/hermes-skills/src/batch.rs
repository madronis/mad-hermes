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

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::Ordering;

use hermes_core::{HermesError, HermesResult};
use hermes_security::PathPolicy;

use crate::catalog::{self, CatalogClaim, DIST_SWAP_DIR, MARKER_FILE};
use crate::error::SkillError;
use crate::frontmatter::{self, SkillFrontmatter};
use crate::registry::{
    DEFAULT_CATEGORY_DIR, FILE_CACHE_MAX_DOCUMENT_BYTES, MAX_INSTALL_DEPTH, MAX_INSTALL_FILE_BYTES,
    MAX_INSTALL_FILES, MAX_INSTALL_TOTAL_BYTES, SKILL_FILE, STAGING_COUNTER, STAGING_DIR_PREFIX,
    SkillManager, SkillRecord, SkillSource, category_dir_name, effective_root, read_bounded_file,
};

/// Maximum number of operations accepted in one batch.
const MAX_BATCH_OPS: usize = 20;

/// Maximum number of files and directories retained in one rollback snapshot.
const MAX_SNAPSHOT_ENTRIES: usize = MAX_INSTALL_FILES * 4;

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

#[derive(Debug, Clone)]
struct OpPlan {
    directory: PathBuf,
    canonical: PathBuf,
    existing: bool,
    create_data: Option<(SkillFrontmatter, String)>,
}

#[derive(Debug, Clone)]
struct LinkedFileSnapshot {
    path: PathBuf,
    bytes: Vec<u8>,
    expected: Vec<u8>,
}

#[derive(Debug, Clone)]
struct TargetSnapshot {
    directory: PathBuf,
    snapshot: Option<PathBuf>,
    pre_existed: bool,
    external: Option<LinkedFileSnapshot>,
    existed: bool,
}

type CapturedSnapshots = (
    BTreeMap<PathBuf, TargetSnapshot>,
    BTreeMap<PathBuf, CatalogClaim>,
);

#[derive(Debug, Clone)]
struct AppliedOp {
    target: PathBuf,
    result: SkillBatchApplied,
}

#[derive(Debug, Clone)]
struct RollbackReport {
    note: String,
    failed: bool,
    preserve_snapshots: bool,
}

impl SkillManager {
    /// Apply a list of skill operations atomically.
    ///
    /// All targets are resolved and snapshotted before the first edit. On any
    /// failure the completed operations are rolled back against their original
    /// resolved directories; aliases that share one directory restore once.
    #[must_use]
    pub fn apply_batch(&self, operations: &[SkillBatchOp]) -> SkillBatchOutcome {
        let _write_guard = self.write_lock();
        if let Err((index, message)) = validate_operations(operations) {
            return SkillBatchOutcome::before_apply(index, message);
        }
        let mut pending_creates = BTreeMap::new();
        let mut plans = Vec::with_capacity(operations.len());
        for (index, operation) in operations.iter().enumerate() {
            match self.plan_operation(operation, &pending_creates) {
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

        let mut applied = Vec::new();
        for (index, (operation, plan)) in operations.iter().zip(&plans).enumerate() {
            let failure = match self.apply_one(operation, plan, &skills_root) {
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
                        "operations[{index}] ({} on '{}') failed: {error} — batch aborted, {}.",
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
                    pre_existed: plan.directory.is_dir(),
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
            let existing = directory.exists();
            if existing {
                return Err(HermesError::from(SkillError::Conflict(format!(
                    "skill '{}' already exists at {}",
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
                create_data: Some((fm, parsed.body)),
            })
        } else {
            if let Some(planned) = pending_create(pending_creates, &operation.name) {
                let mut plan = planned.clone();
                plan.create_data = None;
                return Ok(plan);
            }
            let record = self.find_batch_skill(&operation.name)?.ok_or_else(|| {
                HermesError::from(SkillError::NotFound(format!(
                    "skill '{}' not found in the writable user skills root",
                    operation.name
                )))
            })?;
            let directory = record.path.parent().map_or_else(
                || self.skills_root().join(DEFAULT_CATEGORY_DIR),
                Path::to_path_buf,
            );
            let canonical = catalog::canonical_lenient(&directory);
            Ok(OpPlan {
                directory,
                canonical,
                existing: true,
                create_data: None,
            })
        }
    }

    fn find_batch_skill(&self, name: &str) -> HermesResult<Option<SkillRecord>> {
        let records = self
            .discover()?
            .into_iter()
            .filter(|record| record.source == SkillSource::UserHome)
            .collect::<Vec<_>>();
        if let (Some(category), leaf) = split_qualified(name)
            && let Some(record) = records.iter().find(|record| {
                record.name == leaf
                    && (record.category.as_deref() == Some(category)
                        || record
                            .path
                            .parent()
                            .and_then(Path::parent)
                            .and_then(Path::file_name)
                            .is_some_and(|parent| parent == OsStr::new(category)))
            })
        {
            return Ok(Some(record.clone()));
        }
        Ok(records.into_iter().find(|record| record.name == name))
    }

    fn apply_one(
        &self,
        operation: &SkillBatchOp,
        plan: &OpPlan,
        skills_root: &Path,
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
                        if occurrences > 1 {
                            return Err(HermesError::from(SkillError::Conflict(format!(
                                "patch target text is ambiguous: {occurrences} occurrences in skill '{}'",
                                operation.name
                            ))));
                        }
                        let patched = raw.replacen(old_text, new_text, 1);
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
                        patched_document = Some(patched.as_bytes().to_vec());
                        Ok(patched.into_bytes())
                    },
                )?;
                Ok((normalized, patched_document))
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
                fs::remove_file(&target)?;
                Ok((normalized, None))
            }
        }
    }
}

fn pending_create<'a>(pending: &'a BTreeMap<String, OpPlan>, name: &str) -> Option<&'a OpPlan> {
    let (category, leaf) = split_qualified(name);
    if category.is_some() {
        pending.get(name)
    } else {
        pending.get(name).or_else(|| pending.get(leaf))
    }
}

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
    if relative == Path::new(SKILL_FILE)
        && matches!(
            action,
            SkillBatchAction::WriteFile | SkillBatchAction::RemoveFile
        )
    {
        return Err(HermesError::Validation(format!(
            "{SKILL_FILE} must be changed with 'patch' and cannot be removed"
        )));
    }
    if file_name_matches(&relative, SKILL_FILE)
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

fn file_name_matches(path: &Path, expected: &str) -> bool {
    path.file_name()
        .is_some_and(|name| name.eq_ignore_ascii_case(OsStr::new(expected)))
}

fn resolve_operation_target(
    policy: &PathPolicy,
    plan: &OpPlan,
    action: SkillBatchAction,
    file_path: Option<&str>,
    target: &Path,
) -> HermesResult<PathBuf> {
    let resolved = match fs::symlink_metadata(target) {
        Ok(_) => policy.check_read(target)?,
        Err(error)
            if error.kind() == std::io::ErrorKind::NotFound
                && action == SkillBatchAction::WriteFile =>
        {
            policy.check_write(target)?
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => policy.check_read(target)?,
        Err(error) => return Err(error.into()),
    };
    let canonical_skill_md = policy.check_read(&plan.directory.join(SKILL_FILE))?;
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
    if file_path.is_some()
        && !direct_skill_patch
        && (file_name_matches(resolved, SKILL_FILE) || resolved == canonical_skill_md)
    {
        return Err(HermesError::from(SkillError::Security(format!(
            "skill documents cannot be changed through supporting file paths: {}",
            target.display()
        ))));
    }
    Ok(())
}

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

fn allocate_staging_dir(parent: &Path, label: &str) -> HermesResult<PathBuf> {
    fs::create_dir_all(parent)?;
    for _ in 0..1_024 {
        let sequence = STAGING_COUNTER.fetch_add(1, Ordering::Relaxed);
        let name = format!(
            "{STAGING_DIR_PREFIX}{label}-{sequence}-{}",
            std::process::id()
        );
        let candidate = parent.join(name);
        match fs::create_dir(&candidate) {
            Ok(()) => {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt as _;
                    fs::set_permissions(&candidate, fs::Permissions::from_mode(0o700))?;
                }
                return Ok(candidate);
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error.into()),
        }
    }
    Err(HermesError::from(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "failed to allocate unique skill batch staging directory",
    )))
}

#[derive(Debug, Default)]
struct CopyState {
    entries: usize,
    files: usize,
    total_bytes: u64,
}

fn copy_tree(skills_root: &Path, source: &Path, destination: &Path) -> HermesResult<()> {
    let policy = PathPolicy::new(effective_root(skills_root))?;
    let resolved_source = policy.check_read(source)?;
    if !fs::metadata(&resolved_source)?.is_dir() {
        return Err(HermesError::from(SkillError::Security(format!(
            "skill snapshot source is not a directory: {}",
            source.display()
        ))));
    }
    let destination = policy.check_write(destination)?;
    fs::create_dir_all(&destination)?;
    copy_tree_inner(
        &policy,
        &resolved_source,
        &destination,
        0,
        &mut CopyState::default(),
    )
}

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
    let mut entries = Vec::new();
    for entry in fs::read_dir(source)? {
        let entry = entry?;
        if depth.saturating_add(1) > MAX_INSTALL_DEPTH {
            return Err(copy_limit_error(&entry.path(), "maximum directory depth"));
        }
        if state.entries >= MAX_SNAPSHOT_ENTRIES {
            return Err(copy_limit_error(
                &entry.path(),
                "maximum directory entry count",
            ));
        }
        state.entries = state.entries.saturating_add(1);
        entries.push(entry);
    }
    entries.sort_by_key(fs::DirEntry::file_name);
    for entry in entries {
        let file_type = entry.file_type()?;
        let target = policy.check_write(&destination.join(entry.file_name()))?;
        if file_type.is_symlink() {
            copy_symlink(policy, &entry.path(), &target)?;
        } else if file_type.is_dir() {
            fs::create_dir(&target)?;
            copy_tree_inner(policy, &entry.path(), &target, depth + 1, state)?;
        } else if file_type.is_file() {
            if state.files >= MAX_INSTALL_FILES {
                return Err(copy_limit_error(&entry.path(), "maximum file count"));
            }
            state.files = state.files.saturating_add(1);
            let file = policy.open_read(&entry.path())?;
            let metadata = file.metadata()?;
            if metadata.len() > MAX_INSTALL_FILE_BYTES {
                return Err(copy_limit_error(&entry.path(), "maximum file size"));
            }
            if state.total_bytes.saturating_add(metadata.len()) > MAX_INSTALL_TOTAL_BYTES {
                return Err(copy_limit_error(&entry.path(), "maximum total byte count"));
            }
            let bytes = read_bounded_file(&file, &entry.path(), MAX_INSTALL_FILE_BYTES)?;
            state.total_bytes = state
                .total_bytes
                .saturating_add(u64::try_from(bytes.len()).unwrap_or(u64::MAX));
            if state.total_bytes > MAX_INSTALL_TOTAL_BYTES {
                return Err(copy_limit_error(&entry.path(), "maximum total byte count"));
            }
            policy.write_atomic(&target, &bytes, true)?;
            fs::set_permissions(&target, metadata.permissions())?;
        } else {
            return Err(HermesError::from(SkillError::Security(format!(
                "refusing to snapshot non-regular skill entry: {}",
                entry.path().display()
            ))));
        }
    }
    Ok(())
}

fn copy_limit_error(path: &Path, limit: &str) -> HermesError {
    HermesError::from(SkillError::Validation(format!(
        "skill snapshot exceeds the {limit}: {}",
        path.display()
    )))
}

#[cfg(unix)]
fn copy_symlink(policy: &PathPolicy, source: &Path, destination: &Path) -> HermesResult<()> {
    let link_target = fs::read_link(source)?;
    let resolved_target = if link_target.is_absolute() {
        link_target.clone()
    } else {
        source
            .parent()
            .ok_or_else(|| {
                HermesError::from(SkillError::Security(format!(
                    "skill symlink has no parent: {}",
                    source.display()
                )))
            })?
            .join(&link_target)
    };
    let _ = policy.check_read(&resolved_target)?;
    std::os::unix::fs::symlink(link_target, destination)?;
    Ok(())
}

#[cfg(not(unix))]
fn copy_symlink(policy: &PathPolicy, source: &Path, destination: &Path) -> HermesResult<()> {
    let _ = (policy, source, destination);
    Err(HermesError::from(SkillError::Security(
        "refusing to copy symbolic links on this platform".to_owned(),
    )))
}

fn external_skill_md(
    skills_root: &Path,
    directory: &Path,
) -> HermesResult<Option<LinkedFileSnapshot>> {
    let link = directory.join(SKILL_FILE);
    let metadata = match fs::symlink_metadata(&link) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    if !metadata.file_type().is_symlink() {
        return Ok(None);
    }
    let policy = PathPolicy::new(effective_root(skills_root))?;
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
fn policy_path<'a>(skills_root: &Path, path: &'a Path) -> &'a Path {
    path.strip_prefix(skills_root).unwrap_or(path)
}

fn confined(policy: &PathPolicy, path: &Path) -> HermesResult<()> {
    policy.check_write(path)?;
    Ok(())
}

/// Remove `directory` only after proving it is a real directory confined to
/// `parent_root`. Snapshot staging roots are removed with this helper so every
/// rename and removal in a batch goes through [`PathPolicy`] confinement.
fn remove_confined_tree(parent_root: &Path, directory: &Path) -> HermesResult<()> {
    let policy = PathPolicy::new(effective_root(parent_root))?;
    let metadata = fs::symlink_metadata(directory)?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(HermesError::from(SkillError::Security(format!(
            "refusing to remove non-directory confined tree: {}",
            directory.display()
        ))));
    }
    let resolved = policy.check_write(directory)?;
    if resolved.as_path() == policy.root() || !resolved.starts_with(policy.root()) {
        return Err(HermesError::from(SkillError::Security(format!(
            "refusing to remove tree outside the confined root: {}",
            directory.display()
        ))));
    }
    fs::remove_dir_all(&resolved)?;
    Ok(())
}

fn restore_existing(
    skills_root: &Path,
    directory: &Path,
    claim: &CatalogClaim,
    snapshot: &Path,
    external: Option<&LinkedFileSnapshot>,
) -> HermesResult<bool> {
    let policy = PathPolicy::new(effective_root(skills_root))?;
    let target = if fs::symlink_metadata(directory)
        .is_ok_and(|metadata| metadata.file_type().is_symlink())
    {
        fs::canonicalize(directory)?
    } else {
        directory.to_path_buf()
    };
    let parent = target.parent().ok_or_else(|| {
        HermesError::from(SkillError::Security(format!(
            "skill directory has no parent: {}",
            target.display()
        )))
    })?;
    confined(&policy, &target)?;
    let holder = allocate_staging_dir(parent, "rollback")?;
    let swap = holder.join(DIST_SWAP_DIR);
    fs::create_dir(&swap)?;
    let aside = swap.join("previous");
    let staged = swap.join("staged");
    if let Err(error) = copy_tree(skills_root, snapshot, &staged) {
        let _ = policy.remove_dir_recursive(policy_path(skills_root, &holder));
        return Err(error);
    }
    confined(&policy, &holder)?;
    confined(&policy, &staged)?;
    let mut published = false;
    let result = (|| -> HermesResult<bool> {
        if catalog::changed(claim, directory) {
            return Ok(false);
        }
        confined(&policy, &target)?;
        confined(&policy, &aside)?;
        fs::rename(&target, &aside)?;
        if catalog::changed_after_move(skills_root, &aside, claim) {
            return match fs::rename(&aside, &target) {
                Ok(()) => Ok(false),
                Err(error) => Err(rollback_preserved_error(
                    format!(
                        "catalog provider changed the skill; restoring its directory failed: {error}"
                    ),
                    &holder,
                )),
            };
        }
        if let Err(error) = fs::rename(&staged, &target) {
            return match fs::rename(&aside, &target) {
                Ok(()) => Err(error.into()),
                Err(restore_error) => Err(rollback_preserved_error(
                    format!(
                        "failed to publish rollback: {error}; restoring the previous directory failed: {restore_error}"
                    ),
                    &holder,
                )),
            };
        }
        if let Some(snapshot) = external
            && let Err(error) = restore_external_bytes(skills_root, snapshot)
        {
            let failed = swap.join("failed");
            if let Err(move_error) = fs::rename(&target, &failed) {
                return Err(rollback_preserved_error(
                    format!(
                        "linked document restoration failed: {error}; moving the incomplete rollback aside failed: {move_error}"
                    ),
                    &holder,
                ));
            }
            if let Err(restore_error) = fs::rename(&aside, &target) {
                return Err(rollback_preserved_error(
                    format!(
                        "linked document restoration failed: {error}; restoring the previous directory failed: {restore_error}"
                    ),
                    &holder,
                ));
            }
            return Err(error);
        }
        published = true;
        Ok(true)
    })();
    if published || !aside.exists() {
        let _ = policy.remove_dir_recursive(policy_path(skills_root, &holder));
    }
    result
}

fn rollback_preserved_error(context: impl std::fmt::Display, holder: &Path) -> HermesError {
    std::io::Error::other(format!(
        "{context}; recovery files remain at '{}'",
        holder.display()
    ))
    .into()
}

fn remove_created(
    skills_root: &Path,
    directory: &Path,
    claim: &CatalogClaim,
    pre_existed: bool,
    written: &[PathBuf],
) -> HermesResult<bool> {
    match fs::symlink_metadata(directory) {
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(true),
        Err(error) => return Err(error.into()),
    }
    let policy = PathPolicy::new(effective_root(skills_root))?;
    confined(&policy, directory)?;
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
    for relative in relatives {
        let target = directory.join(&relative);
        match fs::symlink_metadata(&target) {
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        }
        confined(&policy, &target)?;
        fs::remove_file(&target)?;
        let mut parent = target.parent();
        while let Some(candidate) = parent {
            if candidate == directory || !candidate.starts_with(directory) {
                break;
            }
            match fs::symlink_metadata(candidate) {
                Ok(_) => {
                    confined(&policy, candidate)?;
                    fs::remove_dir(candidate)?;
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
            parent = candidate.parent();
        }
    }
    Ok(true)
}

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
fn rollback_batch(
    manager: &SkillManager,
    snapshots: &BTreeMap<PathBuf, TargetSnapshot>,
    applied: &[AppliedOp],
    claims: &BTreeMap<PathBuf, CatalogClaim>,
) -> RollbackReport {
    let _write_guard = manager.write_lock();
    rollback_batch_locked(manager, snapshots, applied, claims)
}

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

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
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
        let actual = directory.path().join("actual-skills");
        let alias = directory.path().join("skills-alias");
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
}
