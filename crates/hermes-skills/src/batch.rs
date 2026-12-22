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
use std::fs::{self, File};
use std::io::{Read as _, Write as _};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::Ordering;

use hermes_core::{HermesError, HermesResult};
use hermes_security::PathPolicy;

use crate::catalog::{self, CatalogClaim, DIST_SWAP_DIR};
use crate::error::SkillError;
use crate::frontmatter::{self, SkillFrontmatter};
use crate::registry::{
    DEFAULT_CATEGORY_DIR, FILE_CACHE_MAX_DOCUMENT_BYTES, SKILL_FILE, STAGING_COUNTER,
    STAGING_DIR_PREFIX, SkillManager, SkillRecord, SkillSource, category_dir_name, effective_root,
};

/// Maximum number of operations accepted in one batch.
const MAX_BATCH_OPS: usize = 20;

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
struct TargetSnapshot {
    directory: PathBuf,
    snapshot: Option<PathBuf>,
    pre_existed: bool,
    external: Option<(PathBuf, Vec<u8>)>,
    existed: bool,
}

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
        if let Err((index, message)) = validate_operations(operations) {
            return SkillBatchOutcome::before_apply(index, message);
        }
        let plans = match operations
            .iter()
            .enumerate()
            .map(|(index, operation)| {
                self.plan_operation(operation)
                    .map_err(|error| (index, error))
            })
            .collect::<Result<Vec<_>, _>>()
        {
            Ok(plans) => plans,
            Err((index, error)) => {
                return SkillBatchOutcome::before_apply(
                    Some(index),
                    format!(
                        "operations[{index}] ({} on '{}') failed: {error}",
                        operations[index].action.as_str(),
                        operations[index].name
                    ),
                );
            }
        };
        let skills_root = self.skills_root().to_path_buf();
        let snapshot_root = match allocate_staging_dir(&skills_root, "batch") {
            Ok(path) => path,
            Err(error) => return SkillBatchOutcome::before_apply(None, error.to_string()),
        };
        let mut snapshots = BTreeMap::new();
        let mut claims = BTreeMap::new();
        for plan in &plans {
            if snapshots.contains_key(&plan.canonical) {
                continue;
            }
            let snapshot = if plan.existing {
                let path = snapshot_root.join(format!("snapshot-{}", snapshots.len()));
                if let Err(error) = copy_tree(&plan.directory, &path) {
                    let _ = remove_confined_tree(&skills_root, &snapshot_root);
                    return SkillBatchOutcome::before_apply(
                        None,
                        format!(
                            "Could not snapshot '{}' for atomic batch: {error}",
                            plan.directory.display()
                        ),
                    );
                }
                Some(path)
            } else {
                None
            };
            let external = if plan.existing {
                external_skill_md(&plan.directory)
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

        let mut applied = Vec::new();
        for (index, (operation, plan)) in operations.iter().zip(&plans).enumerate() {
            match self.apply_one(operation, plan, &skills_root) {
                Ok(file_path) => applied.push(AppliedOp {
                    target: plan.canonical.clone(),
                    result: SkillBatchApplied {
                        name: operation.name.clone(),
                        action: operation.action,
                        file_path,
                        success: true,
                    },
                }),
                Err(error) => {
                    let rollback = rollback_batch(self, &snapshots, &applied, &claims);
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

    fn plan_operation(&self, operation: &SkillBatchOp) -> HermesResult<OpPlan> {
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
            // A create always targets the writable user-home root computed
            // from its own category and name. Never reuse a discovered
            // bundled/project skill directory for planning or rollback.
            let directory = self.skills_root().join(category).join(&fm.name);
            let existing = directory.exists();
            if existing {
                return Err(HermesError::from(SkillError::Conflict(format!(
                    "skill '{}' already exists at {}",
                    fm.name,
                    directory.join(SKILL_FILE).display()
                ))));
            }
            if let Some(record) = self.find_batch_skill(&fm.name)?
                && record.source == SkillSource::UserHome
            {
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
            let record = self.find_batch_skill(&operation.name)?.ok_or_else(|| {
                HermesError::from(SkillError::NotFound(format!(
                    "skill '{}' not found",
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
        let records = self.discover()?;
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
    ) -> HermesResult<Option<String>> {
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
                self.create(fm, body)?;
                Ok(None)
            }
            SkillBatchAction::Patch => {
                let (target, normalized) = operation_target(plan, operation.file_path.as_deref())?;
                refuse_targets(skills_root, plan, &target)?;
                let raw = read_document(&target)?;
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
                if target.file_name() == Some(OsStr::new(SKILL_FILE)) {
                    frontmatter::validate_ingested_document(&patched)?;
                    let parsed = frontmatter::parse_skill_markdown(&patched)?;
                    frontmatter::validate_ingested_frontmatter(&parsed.frontmatter)?;
                }
                write_document(skills_root, &target, patched.as_bytes())?;
                Ok(normalized)
            }
            SkillBatchAction::WriteFile => {
                let (target, normalized) = operation_target(plan, operation.file_path.as_deref())?;
                refuse_targets(skills_root, plan, &target)?;
                let bytes = operation.file_content.as_deref().ok_or_else(|| {
                    HermesError::Validation("file_content is required for 'write_file'".to_owned())
                })?;
                let policy = PathPolicy::new(effective_root(skills_root))?;
                policy.write_atomic(&target, bytes.as_bytes(), true)?;
                Ok(normalized)
            }
            SkillBatchAction::RemoveFile => {
                let (target, normalized) = operation_target(plan, operation.file_path.as_deref())?;
                refuse_targets(skills_root, plan, &target)?;
                let policy = PathPolicy::new(effective_root(skills_root))?;
                let _ = policy.check_write(&target)?;
                fs::remove_file(&target)?;
                Ok(normalized)
            }
        }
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
    let normalized = relative
        .components()
        .map(|component| component.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/");
    Ok((plan.directory.join(relative), Some(normalized)))
}

fn refuse_targets(skills_root: &Path, plan: &OpPlan, target: &Path) -> HermesResult<()> {
    catalog::refuse(
        skills_root,
        &[plan.directory.clone(), target.to_path_buf()],
        None,
    )?;
    Ok(())
}

fn read_document(path: &Path) -> HermesResult<String> {
    let metadata = fs::metadata(path)?;
    if !metadata.is_file() {
        return Err(HermesError::from(SkillError::Security(format!(
            "refusing to read non-regular skill file: {}",
            path.display()
        ))));
    }
    if metadata.len() > FILE_CACHE_MAX_DOCUMENT_BYTES {
        return Err(HermesError::from(SkillError::Validation(format!(
            "skill document exceeds the {FILE_CACHE_MAX_DOCUMENT_BYTES}-byte limit"
        ))));
    }
    let mut bytes = Vec::new();
    File::open(path)?
        .take(FILE_CACHE_MAX_DOCUMENT_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > FILE_CACHE_MAX_DOCUMENT_BYTES {
        return Err(HermesError::from(SkillError::Validation(format!(
            "skill document exceeds the {FILE_CACHE_MAX_DOCUMENT_BYTES}-byte limit"
        ))));
    }
    String::from_utf8(bytes).map_err(|_| {
        HermesError::from(SkillError::Validation(
            "skill document is not valid UTF-8".to_owned(),
        ))
    })
}

fn write_document(skills_root: &Path, target: &Path, bytes: &[u8]) -> HermesResult<()> {
    let symlink =
        fs::symlink_metadata(target).is_ok_and(|metadata| metadata.file_type().is_symlink());
    if symlink {
        let real = fs::canonicalize(target)?;
        let metadata = fs::metadata(&real)?;
        if !metadata.is_file() {
            return Err(HermesError::from(SkillError::Security(format!(
                "refusing to write through non-regular symlink target: {}",
                real.display()
            ))));
        }
        let mut file = fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&real)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        return Ok(());
    }
    let policy = PathPolicy::new(effective_root(skills_root))?;
    policy.write_atomic(target, bytes, false)?;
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

fn copy_tree(source: &Path, destination: &Path) -> HermesResult<()> {
    fs::create_dir_all(destination)?;
    let mut entries = fs::read_dir(source)?.collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(fs::DirEntry::file_name);
    for entry in entries {
        let file_type = entry.file_type()?;
        let target = destination.join(entry.file_name());
        if file_type.is_symlink() {
            copy_symlink(&entry.path(), &target)?;
        } else if file_type.is_dir() {
            copy_tree(&entry.path(), &target)?;
        } else if file_type.is_file() {
            fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

#[cfg(unix)]
fn copy_symlink(source: &Path, destination: &Path) -> HermesResult<()> {
    std::os::unix::fs::symlink(fs::read_link(source)?, destination)?;
    Ok(())
}

#[cfg(not(unix))]
fn copy_symlink(source: &Path, destination: &Path) -> HermesResult<()> {
    fs::copy(source, destination)?;
    Ok(())
}

fn external_skill_md(directory: &Path) -> Option<(PathBuf, Vec<u8>)> {
    let link = directory.join(SKILL_FILE);
    let metadata = fs::symlink_metadata(&link).ok()?;
    if !metadata.file_type().is_symlink() {
        return None;
    }
    let real = fs::canonicalize(&link).ok()?;
    let real_directory = fs::canonicalize(directory).ok()?;
    if !real.is_file() || real.starts_with(&real_directory) {
        return None;
    }
    let bytes = fs::read(&real).ok()?;
    Some((real, bytes))
}

fn restore_external_bytes(real: &Path, bytes: &[u8]) -> HermesResult<()> {
    if !fs::read(real).is_ok_and(|current| current == bytes) {
        fs::write(real, bytes)?;
    }
    Ok(())
}

fn confined(policy: &PathPolicy, path: &Path) -> HermesResult<()> {
    policy.check_write(path)?;
    Ok(())
}

/// Remove `directory` only after proving it is a real directory confined to
/// `parent_root`. Snapshot staging roots are removed with this helper so every
/// rename and removal in a batch goes through [`PathPolicy`] confinement.
fn remove_confined_tree(parent_root: &Path, directory: &Path) -> HermesResult<()> {
    let policy = PathPolicy::new(parent_root)?;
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
    external: Option<(&Path, &[u8])>,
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
    copy_tree(snapshot, &staged)?;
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
        // The provider may have swapped the directory between the check above
        // and our rename. Re-verify what we actually moved aside before it is
        // ever deleted, and put a replacement back when it does not match.
        if catalog::changed_after_move(skills_root, &aside, claim) {
            let _ = fs::rename(&aside, &target);
            return Ok(false);
        }
        match fs::rename(&staged, &target) {
            Ok(()) => {
                published = true;
                if let Some((real, bytes)) = external {
                    restore_external_bytes(real, bytes)?;
                }
                Ok(true)
            }
            Err(error) => {
                let _ = fs::rename(&aside, &target);
                Err(error.into())
            }
        }
    })();
    if published || !aside.exists() {
        let _ = policy.remove_dir_recursive(&holder);
    }
    result
}

fn remove_created(
    skills_root: &Path,
    directory: &Path,
    claim: &CatalogClaim,
    pre_existed: bool,
    written: &[PathBuf],
) -> HermesResult<bool> {
    if fs::symlink_metadata(directory).is_err() {
        return Ok(true);
    }
    let policy = PathPolicy::new(effective_root(skills_root))?;
    confined(&policy, directory)?;
    // Re-verify under the manager write lock immediately before removal so a
    // provider replacement is never deleted along with the created skill.
    if catalog::changed(claim, directory) {
        return Ok(false);
    }
    if !pre_existed {
        policy.remove_dir_recursive(directory)?;
        return Ok(true);
    }
    let mut relatives = Vec::with_capacity(written.len().saturating_add(1));
    relatives.push(PathBuf::from(SKILL_FILE));
    relatives.extend(written.iter().cloned());
    for relative in relatives {
        let target = directory.join(&relative);
        if fs::symlink_metadata(&target).is_err() {
            continue;
        }
        confined(&policy, &target)?;
        let _ = fs::remove_file(&target);
        let mut parent = target.parent();
        while let Some(candidate) = parent {
            if candidate == directory || !candidate.starts_with(directory) {
                break;
            }
            if fs::symlink_metadata(candidate).is_ok() {
                confined(&policy, candidate)?;
                let _ = fs::remove_dir(candidate);
            }
            parent = candidate.parent();
        }
    }
    if fs::symlink_metadata(directory).is_ok() {
        confined(&policy, directory)?;
        let _ = fs::remove_dir(directory);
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
            snapshot
                .external
                .as_ref()
                .map(|(real, bytes)| (real.as_path(), bytes.as_slice()))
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

fn rollback_batch(
    manager: &SkillManager,
    snapshots: &BTreeMap<PathBuf, TargetSnapshot>,
    applied: &[AppliedOp],
    claims: &BTreeMap<PathBuf, CatalogClaim>,
) -> RollbackReport {
    let _write_guard = manager.write_lock();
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
    fn rollback_skip_preserves_the_advertised_snapshot_on_disk() {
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
        write_skill(&skills_root.join("custom/alpha"), "alpha", "Alpha body");

        let outcome = manager.apply_batch(&[
            SkillBatchOp::patch("managed", "Original", "Changed"),
            SkillBatchOp::write_file("managed", catalog::MARKER_FILE, marker("refuse")),
            SkillBatchOp::patch("alpha", "absent text", "replacement"),
        ]);

        assert!(!outcome.success, "{outcome:?}");
        assert_eq!(outcome.operations_applied, 2, "{outcome:?}");
        assert_eq!(outcome.failed_index, Some(2), "{outcome:?}");
        assert!(outcome.rollback_failed, "{outcome:?}");
        let note = outcome.rollback_note.as_deref().unwrap();
        assert!(note.contains("ROLLBACK SKIPPED"), "{note}");
        let prefix = "snapshot preserved at '";
        let start = note.find(prefix).unwrap() + prefix.len();
        let end = note[start..].find('\'').unwrap() + start;
        let preserved = PathBuf::from(&note[start..end]);
        assert!(
            preserved.join(SKILL_FILE).is_file(),
            "advertised snapshot '{}' must still exist on disk",
            preserved.display()
        );
        assert_eq!(
            fs::read_to_string(skill.join(catalog::MARKER_FILE)).unwrap(),
            marker("refuse"),
            "the replacement marker must survive the preserved rollback"
        );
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
        let snapshot_root = tempdir().unwrap();
        let snapshot = snapshot_root.path().join("snapshot");
        copy_tree(&skill, &snapshot).unwrap();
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
        let snapshot_root = tempdir().unwrap();
        let snapshot = snapshot_root.path().join("snapshot");
        copy_tree(&skill, &snapshot).unwrap();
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
