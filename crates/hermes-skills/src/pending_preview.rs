//! Pending skill writes: staging, one-line gists, staged previews, and approval.
//!
//! A write-gated skill mutation is staged as a pending record instead of
//! applied. Its preview must show exactly what approval will write - including
//! full rewrites carried by a `patch` payload with only `content` - so the
//! diff folds each operation against the staged content of every earlier
//! operation on the same skill rather than stale on-disk bytes, and nested
//! batches share that staged view with their outer operations. Malformed
//! rewrite content and missing replacements are warned about in the preview
//! *before* approval, and a rejected operation never contributes staged content
//! for the operations after it.
//!
//! Approval first preflights the whole payload tree - payload bounds, patch
//! shapes, skill resolution, patch anchors against the staged content, and
//! consolidation guards - before the first mutation, then applies the exact
//! planned writes. A multi-operation record is applied under snapshot and
//! rollback so a failed approval never leaves partial writes on disk.
//!
//! Deleting a skill that was consolidated into another skill waits while that
//! destination still has a pending write, so the source stays available until
//! the covering update lands - including when the delete is nested inside a
//! batch.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fs::File;
use std::io::Read as _;
use std::path::Component;
use std::path::{Path, PathBuf};
#[cfg(any(not(unix), test))]
use std::sync::atomic::{AtomicU64, Ordering};

use hermes_core::HermesError;
#[cfg(any(not(unix), test))]
use hermes_security::PathPolicy;
use hermes_security::{Redactor, strip_windows_verbatim_drive};
use serde::{Deserialize, Serialize};

#[cfg(unix)]
use crate::batch::SkillBatchOp;
use crate::error::SkillError;
use crate::frontmatter;
use crate::registry::{
    DEFAULT_CATEGORY_DIR, FILE_CACHE_MAX_DOCUMENT_BYTES, SkillManager, SkillRecord, SkillSource,
    category_dir_name,
};

/// Label of the canonical skill document inside a skill directory.
const SKILL_LABEL: &str = "SKILL.md";

/// Number of characters of a create's content inspected for its declared
/// frontmatter name.
const CREATE_NAME_SCAN_CHARS: usize = 4_000;

/// Context lines shown around each unified-diff hunk.
const DIFF_CONTEXT_LINES: usize = 3;

/// Maximum number of records kept in the pending queue.
const MAX_PENDING_RECORDS: usize = 256;

/// Maximum nesting depth of pending batch payloads.
const MAX_PENDING_BATCH_DEPTH: usize = 4;

/// Maximum flattened operations and batch nodes in one pending record.
const MAX_PENDING_BATCH_OPS: usize = 20;

/// Maximum payload bytes of a single pending operation.
const MAX_PENDING_OP_BYTES: usize = 256 * 1024;

/// Maximum payload bytes across every operation of one pending record.
const MAX_PENDING_TOTAL_BYTES: usize = 4 * 1024 * 1024;

/// Maximum characters of a rendered approval preview.
const MAX_PENDING_PREVIEW_CHARS: usize = 64 * 1024;

/// Prefix for clean rollback snapshots staged directly below the skills root.
#[cfg(any(not(unix), test))]
const PENDING_ROLLBACK_STAGING_PREFIX: &str = ".install-staging-pending-";

/// Maximum directory depth retained in one pending rollback snapshot.
#[cfg(any(not(unix), test))]
const MAX_PENDING_ROLLBACK_DEPTH: usize = 64;

/// Maximum entries retained in one pending rollback snapshot.
#[cfg(any(not(unix), test))]
const MAX_PENDING_ROLLBACK_ENTRIES: usize = 16_384;

/// Maximum file bytes retained in one pending rollback snapshot.
#[cfg(any(not(unix), test))]
const MAX_PENDING_ROLLBACK_BYTES: u64 = 64 * 1024 * 1024;

/// Monotonic counter keeping pending rollback staging directories unique.
#[cfg(any(not(unix), test))]
static PENDING_ROLLBACK_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Deepest nested batch a preview walks before giving up on finding a
/// revoked skill name.
const MAX_PREVIEW_REVOCATION_DEPTH: usize = 32;

/// The revocation reason for the first skill a pending payload names, if one
/// is revoked. A preview shows the reason instead of a diff that could never
/// apply.
fn revoked_preview_notice(
    manager: &SkillManager,
    payload: &PendingSkillOp,
    depth: usize,
) -> Option<String> {
    if depth > MAX_PREVIEW_REVOCATION_DEPTH {
        return None;
    }
    if !payload.name.is_empty()
        && let Some(notice) = manager.revocation_notice_for_name(&payload.name)
    {
        return Some(notice);
    }
    if let Some(operations) = payload.operations.as_deref() {
        for nested in operations {
            if let Some(notice) = revoked_preview_notice(manager, nested, depth.saturating_add(1)) {
                return Some(notice);
            }
        }
    }
    None
}

/// One pending skill operation.
///
/// Every optional field distinguishes an omitted value from an explicitly
/// empty one: a `patch` payload with `content` and no `new_string` at all is a
/// full rewrite, while an explicit `""` replacement is a targeted patch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingSkillOp {
    /// Operation to apply.
    pub action: PendingAction,
    /// Skill name, optionally category-qualified (`category/name`) or a
    /// display-name alias.
    #[serde(default)]
    pub name: String,
    /// Category override used when creating a skill.
    #[serde(default)]
    pub category: Option<String>,
    /// Complete `SKILL.md` document (create/edit, or a full-rewrite patch).
    #[serde(default)]
    pub content: Option<String>,
    /// Exact text to replace for a targeted patch.
    #[serde(default)]
    pub old_string: Option<String>,
    /// Replacement text for a targeted patch.
    #[serde(default)]
    pub new_string: Option<String>,
    /// Whether a targeted patch replaces every occurrence.
    #[serde(default)]
    pub replace_all: bool,
    /// Supporting file path relative to the skill directory.
    #[serde(default)]
    pub file_path: Option<String>,
    /// Supporting file contents for a `write_file`.
    #[serde(default)]
    pub file_content: Option<String>,
    /// Destination skill a delete was consolidated into.
    #[serde(default)]
    pub absorbed_into: Option<String>,
    /// Nested operations (batch).
    #[serde(default)]
    pub operations: Option<Vec<PendingSkillOp>>,
    /// Version pins, recorded at staging time, of every file this payload
    /// would replace. `None` on a record staged before pinning, which has
    /// nothing to compare and replays as it always did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replaces: Option<Vec<StagedPin>>,
}

impl PendingSkillOp {
    /// Build a minimal operation from its action and name.
    #[must_use]
    pub fn new(action: PendingAction, name: impl Into<String>) -> Self {
        Self {
            action,
            name: name.into(),
            category: None,
            content: None,
            old_string: None,
            new_string: None,
            replace_all: false,
            file_path: None,
            file_content: None,
            absorbed_into: None,
            operations: None,
            replaces: None,
        }
    }

    /// Attach a complete document (create/edit or full-rewrite patch).
    #[must_use]
    pub fn with_content(mut self, content: impl Into<String>) -> Self {
        self.content = Some(content.into());
        self
    }

    /// Attach a targeted replacement pair.
    #[must_use]
    pub fn with_replacement(
        mut self,
        old_string: impl Into<String>,
        new_string: impl Into<String>,
    ) -> Self {
        self.old_string = Some(old_string.into());
        self.new_string = Some(new_string.into());
        self
    }

    /// Mark a targeted patch as replacing every occurrence.
    #[must_use]
    pub fn with_replace_all(mut self) -> Self {
        self.replace_all = true;
        self
    }

    /// Attach a supporting file target.
    #[must_use]
    pub fn with_file_path(mut self, file_path: impl Into<String>) -> Self {
        self.file_path = Some(file_path.into());
        self
    }

    /// Attach supporting file contents.
    #[must_use]
    pub fn with_file_content(mut self, file_content: impl Into<String>) -> Self {
        self.file_content = Some(file_content.into());
        self
    }

    /// Attach the destination of a consolidation delete.
    #[must_use]
    pub fn with_absorbed_into(mut self, absorbed_into: impl Into<String>) -> Self {
        self.absorbed_into = Some(absorbed_into.into());
        self
    }

    /// Attach nested batch operations.
    #[must_use]
    pub fn with_operations(mut self, operations: Vec<PendingSkillOp>) -> Self {
        self.operations = Some(operations);
        self
    }

    /// Bytes retained by every string field of this operation.
    fn retained_string_bytes(&self) -> usize {
        self.name
            .len()
            .saturating_add(self.category.as_deref().map_or(0, str::len))
            .saturating_add(self.file_path.as_deref().map_or(0, str::len))
            .saturating_add(self.absorbed_into.as_deref().map_or(0, str::len))
            .saturating_add(self.content.as_deref().map_or(0, str::len))
            .saturating_add(self.old_string.as_deref().map_or(0, str::len))
            .saturating_add(self.new_string.as_deref().map_or(0, str::len))
            .saturating_add(self.file_content.as_deref().map_or(0, str::len))
            .saturating_add(
                self.replaces
                    .as_ref()
                    .map_or(0, |pins| pins.iter().map(StagedPin::retained_bytes).sum()),
            )
    }
}

/// The operation a pending skill write applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PendingAction {
    /// Create a new skill from a complete document.
    Create,
    /// Replace a skill's document with a complete one.
    Edit,
    /// Replace text in a skill file, or rewrite it when only `content` is given.
    Patch,
    /// Write a supporting file below a skill directory.
    WriteFile,
    /// Remove a supporting file below a skill directory.
    RemoveFile,
    /// Remove a skill.
    Delete,
    /// Apply a list of operations.
    Batch,
}

impl PendingAction {
    /// Stable wire name used in gists and error messages.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Create => "create",
            Self::Edit => "edit",
            Self::Patch => "patch",
            Self::WriteFile => "write_file",
            Self::RemoveFile => "remove_file",
            Self::Delete => "delete",
            Self::Batch => "batch",
        }
    }
}

/// One staged skill write awaiting approval.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingSkillRecord {
    /// Unique id of the staged write.
    pub id: String,
    /// Payload staged for approval.
    pub payload: PendingSkillOp,
}

/// Outcome of applying one pending record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingApplyOutcome {
    /// Id of the record the approval attempted.
    pub id: String,
    /// Whether the payload was applied and removed from the queue.
    pub success: bool,
    /// Error detail when the record was not applied.
    pub error: Option<String>,
    /// Non-fatal warning from a post-commit side effect (for example,
    /// scheduled job references that could not be forwarded).
    pub warning: Option<String>,
}

impl PendingApplyOutcome {
    /// Non-fatal post-commit warning, when any.
    #[must_use]
    pub fn warning(&self) -> Option<&str> {
        self.warning.as_deref()
    }

    /// Scheduled-reference warning, when forwarding after commit failed.
    #[must_use]
    pub fn cron_warning(&self) -> Option<&str> {
        self.warning.as_deref()
    }
}

/// Queue of staged skill writes.
///
/// Records keep their insertion order; a record whose approval fails or waits
/// stays pending so it can be reviewed again. Staging enforces the
/// pending-store bounds - queue length, batch nesting depth, operation count,
/// and payload bytes - so a bounded record is the only kind the preview and
/// approval paths ever walk.
#[derive(Debug, Default)]
pub struct SkillPendingStore {
    records: BTreeMap<String, PendingSkillRecord>,
    next_id: u64,
}

impl SkillPendingStore {
    /// An empty queue.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Stage a payload, returning the id of the new record.
    ///
    /// # Errors
    ///
    /// Returns an error when the queue is full or the payload exceeds the
    /// pending-store bounds (batch nesting depth, operation count, or payload
    /// bytes); nothing is staged then.
    pub fn stage(&mut self, payload: PendingSkillOp) -> Result<String, String> {
        validate_payload_bounds(&payload)?;
        if self.records.len() >= MAX_PENDING_RECORDS {
            return Err(format!(
                "the pending skill queue is full ({MAX_PENDING_RECORDS} records); \
                 approve or discard staged writes first"
            ));
        }
        self.next_id = self.next_id.saturating_add(1);
        let id = format!("skills-{:06}", self.next_id);
        self.records.insert(
            id.clone(),
            PendingSkillRecord {
                id: id.clone(),
                payload,
            },
        );
        Ok(id)
    }

    /// Stage a payload with the version of every file it would replace pinned
    /// onto it, returning the id of the new record.
    ///
    /// The pins are what approval compares against the live files, so a newer
    /// edit made after staging refuses the approval instead of being silently
    /// discarded by it. A payload whose own read is already unresolvable
    /// stages with `absent` pins and is refused by the write itself on
    /// approval.
    ///
    /// # Errors
    ///
    /// Returns an error under the same conditions as [`Self::stage`].
    pub fn stage_with_pins(
        &mut self,
        manager: &SkillManager,
        payload: PendingSkillOp,
    ) -> Result<String, String> {
        let mut payload = payload;
        pin_staged_targets(manager, &mut payload);
        self.stage(payload)
    }

    /// The pins of queued writes after `approved_id` that name a skill the
    /// approved write touches and were still current before it ran. A pin
    /// whose anchor text is still present is left alone;
    /// [`changed_since_staged`] looks for that text itself.
    fn follow_pins(
        &self,
        manager: &SkillManager,
        approved_id: &str,
        payload: &PendingSkillOp,
    ) -> Vec<(String, usize)> {
        let Some(pins) = payload.replaces.as_ref() else {
            return Vec::new();
        };
        let names: BTreeSet<&str> = pins.iter().map(|pin| pin.name.as_str()).collect();
        if names.is_empty() {
            return Vec::new();
        }
        let mut candidates = Vec::new();
        // Queue order is the monotonic id order; everything after the record
        // about to be applied follows it.
        let queued = self.records.range(approved_id.to_owned()..);
        for (queued_id, record) in
            queued.skip_while(|(queued_id, _)| queued_id.as_str() == approved_id)
        {
            let Some(queued_pins) = record.payload.replaces.as_ref() else {
                continue;
            };
            for (index, pin) in queued_pins.iter().enumerate() {
                if !names.contains(pin.name.as_str()) {
                    continue;
                }
                let (skill, version) = staged_file_version(manager, &pin.name, &pin.file);
                let anchor_still_there =
                    still_has_anchor(manager, skill.as_ref(), &pin.file, pin.old.as_deref());
                if version == pin.version && !anchor_still_there {
                    candidates.push((queued_id.clone(), index));
                }
            }
        }
        candidates
    }

    /// Move the still-current pins a successful approval collected to the
    /// version its write left behind.
    fn apply_follow_pins(&mut self, manager: &SkillManager, candidates: Vec<(String, usize)>) {
        for (queued_id, index) in candidates {
            let Some(queued) = self.records.get_mut(&queued_id) else {
                continue;
            };
            let Some(pin) = queued
                .payload
                .replaces
                .as_mut()
                .and_then(|pins| pins.get_mut(index))
            else {
                continue;
            };
            pin.version = staged_file_version(manager, &pin.name, &pin.file).1;
        }
    }

    /// Staged records in queue order.
    #[must_use]
    pub fn list_pending(&self) -> Vec<&PendingSkillRecord> {
        self.records.values().collect()
    }

    /// One staged record, when present.
    #[must_use]
    pub fn get_pending(&self, id: &str) -> Option<&PendingSkillRecord> {
        self.records.get(id)
    }

    /// Drop one staged record; returns `false` when it was already gone.
    pub fn discard_pending(&mut self, id: &str) -> bool {
        self.records.remove(id).is_some()
    }

    /// Number of staged records.
    #[must_use]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Whether no write is staged.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Render the approval preview of one staged record: its gist header with
    /// the diff below, each batch operation folded against the staged content
    /// of the earlier operations.
    ///
    /// The manager is optional: without it, previews degrade to placeholder
    /// text instead of failing.
    #[must_use]
    pub fn preview_diff(&self, manager: Option<&SkillManager>, id: &str) -> Option<String> {
        let record = self.records.get(id)?;
        Some(self.preview_record_diff(manager, record))
    }

    /// Render the approval preview of one staged record.
    #[must_use]
    pub fn preview_record_diff(
        &self,
        manager: Option<&SkillManager>,
        record: &PendingSkillRecord,
    ) -> String {
        let payload = &record.payload;
        let gist = skill_gist(payload.action, &payload.name, gist_fields(payload));
        if let Some(manager) = manager
            && let Some(notice) = revoked_preview_notice(manager, payload, 0)
        {
            return bound_preview_text(format!("## {gist}\n\n{notice}\n"));
        }
        let diff = preview_op(
            manager,
            payload,
            &mut BTreeMap::new(),
            0,
            &mut PreviewPatchHistory::default(),
        )
        .text;
        bound_preview_text(format!("## {gist}\n\n{diff}"))
    }

    /// The id of the pending write standing between a consolidation delete and
    /// its `destination`, if any.
    ///
    /// The live queue is checked - recursively through nested batches, bounded
    /// by the pending batch depth - because earlier approvals may have
    /// succeeded or rolled back. Literal display-name aliases resolve before
    /// any fallback so a valid alias is never rewritten into the name of a
    /// different skill, and an explicitly category-qualified destination never
    /// conflates same-named skills living in different categories.
    #[must_use]
    pub fn pending_destination_write(
        &self,
        manager: &SkillManager,
        destination: &str,
        current_id: &str,
    ) -> Option<String> {
        // The replay resolver accepts literal display names, including slashes.
        let mut destination = destination.to_owned();
        let mut target = find_skill(manager, &destination);
        if target.is_none() {
            destination = normalize_reference(&destination);
            target = find_skill(manager, &destination);
        }
        let directory_match = target.as_ref().is_some_and(|record| {
            skill_directory(record)
                .is_some_and(|directory| directory_matches(&directory, &destination, manager))
        });
        let mut flattened: Vec<(&PendingSkillOp, &str)> = Vec::new();
        for record in self.records.values() {
            if record.id == current_id {
                continue;
            }
            flattened.clear();
            flattened_operations(&record.payload, 0, &mut flattened);
            for (op, container) in flattened.iter().copied() {
                let mut name = if op.name.is_empty() {
                    container.to_owned()
                } else {
                    op.name.clone()
                };
                if name.is_empty() {
                    continue;
                }
                // Resolve display-name aliases and distinguish same-named
                // skills in different categories. A pending create may not
                // resolve yet, so its declared document name is checked too.
                if op.action == PendingAction::Create {
                    if let Some(category) = op.category.as_deref().filter(|c| !c.is_empty()) {
                        name = format!("{category}/{name}");
                    }
                    if !directory_match {
                        let content = op.content.as_deref().unwrap_or("");
                        let prefix: String = content.chars().take(CREATE_NAME_SCAN_CHARS).collect();
                        if lenient_frontmatter_field(&prefix, "name").as_deref()
                            == Some(destination.as_str())
                        {
                            return Some(record.id.clone());
                        }
                    }
                }
                let mut found = find_skill(manager, &name);
                if found.is_none() {
                    name = normalize_reference(&name);
                    found = find_skill(manager, &name);
                }
                if name == destination {
                    return Some(record.id.clone());
                }
                match (&target, &found) {
                    (Some(target_record), Some(found_record)) => {
                        if let (Some(target_dir), Some(found_dir)) = (
                            skill_directory(target_record),
                            skill_directory(found_record),
                        ) && same_resolved_path(&target_dir, &found_dir)
                        {
                            return Some(record.id.clone());
                        }
                    }
                    _ => {
                        if (!name.contains('/') || !destination.contains('/'))
                            && name.rsplit('/').next().unwrap_or(name.as_str())
                                == destination
                                    .rsplit('/')
                                    .next()
                                    .unwrap_or(destination.as_str())
                        {
                            return Some(record.id.clone());
                        }
                    }
                }
            }
        }
        None
    }

    /// Apply one staged record.
    ///
    /// Every operation is preflighted before the first mutation, including
    /// the consolidation guard of a delete nested anywhere in the payload,
    /// and a multi-operation record applies under snapshot and rollback. A
    /// delete consolidating into `absorbed_into` waits while the destination
    /// still has another pending write, keeping the source skill available
    /// until the covering update lands. Any other failure keeps the record
    /// pending so it can be reviewed again.
    pub fn approve(&mut self, manager: &SkillManager, id: &str) -> Option<PendingApplyOutcome> {
        self.approve_with_forwarding(manager, id, |_| Ok(()))
    }

    /// Apply one staged record, then forward its consolidated deletions.
    ///
    /// Forwarding runs only after the mutation commits and only for the
    /// flattened delete operations the preflight resolved. If forwarding
    /// fails, the committed record is still removed (a retry must not apply
    /// the delete twice) and the outcome carries an approver warning instead.
    pub fn approve_with_forwarding<F>(
        &mut self,
        manager: &SkillManager,
        id: &str,
        forward: F,
    ) -> Option<PendingApplyOutcome>
    where
        F: FnOnce(&BTreeMap<String, String>) -> Result<(), String>,
    {
        let record = self.records.get(id)?.clone();
        // A file the staged write would replace that someone edited after the
        // write was proposed is never discarded by approving it: the record
        // stays pending for a fresh review instead.
        let changed = changed_since_staged(manager, &record.payload);
        if !changed.is_empty() {
            return Some(PendingApplyOutcome {
                id: record.id,
                success: false,
                error: Some(format!(
                    "Not applied: {} changed after this write was proposed, and approving it would \
                     discard the newer edit. It stays pending: reject it, or ask for the change again.",
                    changed.join(", ")
                )),
                warning: None,
            });
        }
        let plan = match self.preflight_record(manager, &record) {
            Ok(plan) => plan,
            Err(error) => {
                return Some(PendingApplyOutcome {
                    id: record.id,
                    success: false,
                    error: Some(error),
                    warning: None,
                });
            }
        };
        let consolidated = plan.consolidated_deletions();
        // Writes queued after this one that are still current now expect the
        // files as this write leaves them, so only an edit made since refuses
        // them. The still-current check runs before the write; the pins move
        // to what it left behind only once it succeeded.
        let follow_pins = self.follow_pins(manager, id, &record.payload);
        match apply_plan(manager, &plan.operations) {
            Ok(()) => {
                self.records.remove(id);
                self.apply_follow_pins(manager, follow_pins);
                let warning = if consolidated.is_empty() {
                    None
                } else {
                    forward(&consolidated)
                        .err()
                        .map(|_| forward_warning(&consolidated))
                };
                Some(PendingApplyOutcome {
                    id: record.id,
                    success: true,
                    error: None,
                    warning,
                })
            }
            Err(error) => Some(PendingApplyOutcome {
                id: record.id,
                success: false,
                error: Some(error.to_string()),
                warning: None,
            }),
        }
    }

    /// Apply every staged record in queue order; a record that fails or waits
    /// stays pending for review.
    pub fn approve_all(&mut self, manager: &SkillManager) -> Vec<PendingApplyOutcome> {
        self.approve_all_with_forwarding(manager, |_| Ok(()))
    }

    /// Apply every staged record in queue order, forwarding each committed
    /// consolidated deletion exactly as [`Self::approve_with_forwarding`] does.
    ///
    /// The forwarder runs once per committed record that names a consolidated
    /// deletion, in the same queue order as the approvals. A forwarding failure
    /// leaves that record committed and carries an approver warning in its
    /// outcome.
    pub fn approve_all_with_forwarding<F>(
        &mut self,
        manager: &SkillManager,
        mut forward: F,
    ) -> Vec<PendingApplyOutcome>
    where
        F: FnMut(&BTreeMap<String, String>) -> Result<(), String>,
    {
        let ids: Vec<String> = self.records.keys().cloned().collect();
        ids.iter()
            .filter_map(|id| self.approve_with_forwarding(manager, id, &mut forward))
            .collect()
    }

    /// Preflight one staged record: validate every operation of its payload
    /// tree without mutating anything, returning the exact mutations approval
    /// will apply.
    fn preflight_record(
        &self,
        manager: &SkillManager,
        record: &PendingSkillRecord,
    ) -> Result<PendingPlan, String> {
        validate_payload_bounds(&record.payload)?;
        let restores = payload_restore_names(&record.payload);
        let mut plan = PendingPlan {
            operations: Vec::new(),
        };
        let mut staged: StagedFiles = BTreeMap::new();
        self.preflight_op(
            manager,
            record,
            &record.payload,
            0,
            &mut staged,
            &mut plan.operations,
            &restores,
        )?;
        Ok(plan)
    }

    /// Validate one payload (recursing through batches) and append its planned
    /// mutation, folding the staged view the same way the preview does.
    fn preflight_op(
        &self,
        manager: &SkillManager,
        record: &PendingSkillRecord,
        payload: &PendingSkillOp,
        depth: usize,
        staged: &mut StagedFiles,
        operations: &mut Vec<PlannedOp>,
        restores: &BTreeSet<String>,
    ) -> Result<(), String> {
        if payload.action == PendingAction::Batch {
            if depth >= MAX_PENDING_BATCH_DEPTH {
                return Err(format!(
                    "pending batches may nest at most {MAX_PENDING_BATCH_DEPTH} levels deep"
                ));
            }
            let nested = payload.operations.as_deref().unwrap_or(&[]);
            if nested.is_empty() {
                return Err("operations must be a non-empty array".to_owned());
            }
            for op in nested {
                self.preflight_op(manager, record, op, depth + 1, staged, operations, restores)?;
            }
            return Ok(());
        }
        match payload.action {
            PendingAction::Create => {
                preflight_create_op(manager, payload, operations)?;
                fold_staged(Some(manager), staged, PendingAction::Create, payload);
                Ok(())
            }
            PendingAction::Edit => {
                preflight_rewrite_op(manager, payload, operations)?;
                fold_staged(Some(manager), staged, PendingAction::Edit, payload);
                Ok(())
            }
            PendingAction::Patch => {
                // The preflight enforces the same shape the preview warned
                // about, so a rejected preview can never approve.
                validate_patch_shape(payload)?;
                if is_full_rewrite(payload) {
                    preflight_rewrite_op(manager, payload, operations)?;
                } else {
                    preflight_targeted_patch_op(manager, payload, staged, operations)?;
                }
                fold_staged(Some(manager), staged, preview_action(payload), payload);
                Ok(())
            }
            PendingAction::WriteFile => {
                let file_path = required_file_path(payload).map_err(|error| error.to_string())?;
                let file_content = payload
                    .file_content
                    .as_deref()
                    .ok_or_else(|| "file_content is required for 'write_file'".to_owned())?;
                let (name, directory) = match resolved_user_record(manager, &payload.name) {
                    Ok(skill) => (skill.name.clone(), planned_directory(&skill)?),
                    Err(error) if file_path == SKILL_LABEL || restores.contains(&payload.name) => {
                        // An explicit `SKILL.md` write restores an orphan
                        // folder, and every operation on a name this record
                        // restores targets the folder it brings back; the
                        // batch resolves them the same way at apply time.
                        let directory = match crate::batch::find_orphan_skill_dir(
                            manager.skills_root(),
                            &payload.name,
                        ) {
                            Ok(Some(directory)) => directory,
                            Ok(None) => return Err(error),
                            Err(message) => return Err(message),
                        };
                        if file_path == SKILL_LABEL {
                            crate::batch::validate_restore_document(&directory, file_content)
                                .map_err(|error| error.to_string())?;
                        }
                        (payload.name.clone(), directory)
                    }
                    Err(error) => return Err(error),
                };
                operations.push(PlannedOp::WriteFile {
                    name,
                    file_path: file_path.to_owned(),
                    file_content: file_content.to_owned(),
                    directory,
                });
                fold_staged(Some(manager), staged, PendingAction::WriteFile, payload);
                Ok(())
            }
            PendingAction::RemoveFile => {
                let file_path = required_file_path(payload).map_err(|error| error.to_string())?;
                let skill = resolved_user_record(manager, &payload.name)?;
                operations.push(PlannedOp::RemoveFile {
                    name: skill.name.clone(),
                    file_path: file_path.to_owned(),
                    directory: planned_directory(&skill)?,
                });
                fold_staged(Some(manager), staged, PendingAction::RemoveFile, payload);
                Ok(())
            }
            PendingAction::Delete => {
                let skill = resolved_user_record(manager, &payload.name)?;
                let destination = payload
                    .absorbed_into
                    .as_deref()
                    .map(str::trim)
                    .filter(|destination| !destination.is_empty());
                // A delete consolidated into another skill waits while that
                // destination still has another pending write.
                if let Some(destination) = destination
                    && let Some(pending) =
                        self.pending_destination_write(manager, destination, &record.id)
                {
                    return Err(format!(
                        "Kept the source skill. Review pending write {pending} to \
                         '{destination}', then verify it covers the source before approving \
                         deletion."
                    ));
                }
                operations.push(PlannedOp::Delete {
                    name: skill.name.clone(),
                    absorbed_into: destination.map(str::to_owned),
                    directory: planned_directory(&skill)?,
                    content_sha256: skill.content_sha256.clone(),
                });
                fold_staged(Some(manager), staged, PendingAction::Delete, payload);
                Ok(())
            }
            // Batch payloads returned above.
            PendingAction::Batch => Ok(()),
        }
    }
}

/// Validate and plan a `create`: the document must parse, pass ingestion
/// validation, and take a category the manager accepts, and the create must
/// not shadow an existing user skill. Appends one `Create` mutation.
fn preflight_create_op(
    manager: &SkillManager,
    payload: &PendingSkillOp,
    operations: &mut Vec<PlannedOp>,
) -> Result<(), String> {
    let raw = payload
        .content
        .as_deref()
        .filter(|content| !content.is_empty())
        .ok_or_else(|| "content is required for 'create'".to_owned())?;
    frontmatter::validate_ingested_document(raw).map_err(|error| error.to_string())?;
    let parsed = frontmatter::parse_skill_markdown(raw).map_err(|error| error.to_string())?;
    frontmatter::validate_ingested_frontmatter(&parsed.frontmatter)
        .map_err(|error| error.to_string())?;
    let mut fm = parsed.frontmatter;
    let body = parsed.body;
    let (qualified_category, _leaf) = split_qualified(&payload.name);
    if let Some(category) = payload
        .category
        .as_deref()
        .filter(|category| !category.is_empty())
        .or(qualified_category)
    {
        fm.category = Some(category.to_owned());
    }
    let category = category_dir_name(&fm).map_err(|error| error.to_string())?;
    // A create must not shadow an existing user skill: the same
    // conflict the manager refuses at write time, surfaced before
    // any mutation.
    if manager
        .discover()
        .map_err(|error| error.to_string())?
        .iter()
        .any(|existing| existing.name == fm.name && existing.source == SkillSource::UserHome)
    {
        return Err(format!("skill '{}' already exists", fm.name));
    }
    let directory = manager.skills_root().join(&category).join(&fm.name);
    operations.push(PlannedOp::Create {
        frontmatter: fm,
        body,
        directory,
    });
    Ok(())
}

/// Validate and plan a complete-document replacement (an `edit`, or a
/// `patch` carrying only `content`) of a writable user skill. Appends one
/// `Rewrite` mutation.
fn preflight_rewrite_op(
    manager: &SkillManager,
    payload: &PendingSkillOp,
    operations: &mut Vec<PlannedOp>,
) -> Result<(), String> {
    let content = required_content(payload).map_err(|error| error.to_string())?;
    let skill = resolved_user_record(manager, &payload.name)?;
    validate_rewrite(&skill, content)?;
    operations.push(PlannedOp::Rewrite {
        name: skill.name.clone(),
        content: content.to_owned(),
        directory: planned_directory(&skill)?,
    });
    Ok(())
}

/// Validate and plan a targeted `patch` replacement, folded against the
/// staged content of the earlier operations, appending a `Rewrite` mutation
/// for the skill document or a `WriteFile` mutation for a supporting file.
fn preflight_targeted_patch_op(
    manager: &SkillManager,
    payload: &PendingSkillOp,
    staged: &mut StagedFiles,
    operations: &mut Vec<PlannedOp>,
) -> Result<(), String> {
    let old_string = payload.old_string.as_deref().unwrap_or("");
    let new_string = payload.new_string.as_deref().unwrap_or("");
    let skill = resolved_user_record(manager, &payload.name)?;
    let label = payload
        .file_path
        .as_deref()
        .filter(|path| !path.is_empty())
        .unwrap_or(SKILL_LABEL);
    // The anchor is checked against the staged content of the
    // earlier operations - exactly the base the preview
    // diffed against - with the same occurrence semantics the
    // fold (and `replace_all`) applies.
    let base = staged_base(Some(manager), &payload.name, label, staged);
    let folded = fold_patch(&base, old_string, new_string, payload.replace_all)?;
    if label == SKILL_LABEL {
        validate_rewrite(&skill, &folded)?;
        operations.push(PlannedOp::Rewrite {
            name: skill.name.clone(),
            content: folded,
            directory: planned_directory(&skill)?,
        });
    } else {
        operations.push(PlannedOp::WriteFile {
            name: skill.name.clone(),
            file_path: label.to_owned(),
            file_content: folded,
            directory: planned_directory(&skill)?,
        });
    }
    Ok(())
}

/// Fields a one-line gist is derived from.
///
/// `new_string` distinguishes an omitted replacement (`None`) from an
/// explicit empty one (`Some("")`): only an omitted one marks a `patch`
/// payload as a full rewrite.
#[derive(Debug, Clone, Copy, Default)]
pub struct SkillGistInput<'a> {
    /// Complete document, when the payload carries one.
    pub content: Option<&'a str>,
    /// Supporting file path, when the payload targets one.
    pub file_path: Option<&'a str>,
    /// Anchor text of a targeted patch.
    pub old_string: Option<&'a str>,
    /// Replacement text of a targeted patch.
    pub new_string: Option<&'a str>,
    /// Number of nested operations, for a batch payload.
    pub batch_operations: usize,
}

/// One-line heuristic gist (computed locally) for a pending skill write:
/// create/edit use the frontmatter `description:`; patch/write_file describe
/// the size of the change.
#[must_use]
pub fn skill_gist(action: PendingAction, name: &str, fields: SkillGistInput) -> String {
    let full_rewrite_patch = action == PendingAction::Patch
        && fields.old_string.is_none_or(str::is_empty)
        && fields.new_string.is_none();
    let content = fields.content.unwrap_or("");
    if (action == PendingAction::Create || action == PendingAction::Edit || full_rewrite_patch)
        && !content.is_empty()
    {
        let verb = if action == PendingAction::Create {
            "create"
        } else {
            "rewrite"
        };
        let description = frontmatter_description(content);
        let size = size_label(content);
        return if description.is_empty() {
            format!("{verb} '{name}' ({size})")
        } else {
            format!("{verb} '{name}' - {description} ({size})")
        };
    }
    match action {
        PendingAction::WriteFile => {
            format!("write {} in '{name}'", fields.file_path.unwrap_or(""))
        }
        PendingAction::RemoveFile => {
            format!(
                "remove {} from skill '{name}'",
                fields.file_path.unwrap_or("")
            )
        }
        PendingAction::Patch => match fields.old_string {
            Some(old_string) => format!("replace {} chars in '{name}'", old_string.chars().count()),
            None => format!("patch '{name}'"),
        },
        PendingAction::Delete => format!("delete skill '{name}'"),
        PendingAction::Batch => format!("batch: {} operations", fields.batch_operations),
        PendingAction::Create | PendingAction::Edit => {
            format!("{} '{name}' (empty document)", action.as_str())
        }
    }
}

fn gist_fields(payload: &PendingSkillOp) -> SkillGistInput<'_> {
    SkillGistInput {
        content: payload.content.as_deref(),
        file_path: payload.file_path.as_deref(),
        old_string: payload.old_string.as_deref(),
        new_string: payload.new_string.as_deref(),
        batch_operations: payload.operations.as_ref().map_or(0, Vec::len),
    }
}

/// Human-readable size of a document: whole kilobytes once it grows past one.
fn size_label(content: &str) -> String {
    let chars = content.chars().count();
    if chars >= 1024 {
        format!("{} KB", chars / 1024 + 1)
    } else {
        format!("{chars} chars")
    }
}

/// The first line of the frontmatter `description:`, trimmed, unquoted, and
/// capped at 140 characters; empty when absent or malformed.
fn frontmatter_description(content: &str) -> String {
    lenient_frontmatter_field(content, "description").map_or_default(|description| {
        let first_line = description.lines().next().unwrap_or("").trim();
        let stripped = first_line.trim_matches(|c| c == '\'' || c == '"');
        stripped.chars().take(140).collect()
    })
}

/// A frontmatter string field parsed leniently (no schema validation):
/// staging accepts documents the manager would still reject.
fn lenient_frontmatter_field(content: &str, field: &str) -> Option<String> {
    let yaml = frontmatter::frontmatter_yaml(content).ok()?;
    let value: serde_yaml_ng::Value = serde_yaml_ng::from_str(&yaml).ok()?;
    value.get(field)?.as_str().map(str::to_owned)
}

/// Per-skill staged file contents folded from earlier operations of a batch.
type StagedFiles = BTreeMap<String, BTreeMap<String, String>>;

/// Refusal shown when a same-batch patch would only match an unchanged twin
/// of text an earlier operation replaced.
const STALE_PATCH_MESSAGE: &str = "old_string is text that an earlier operation in this batch already replaced. The closest text left is a different passage, so it was not changed. Write old_string as the earlier operations leave the file, or combine both changes into one operation.";

/// One earlier patch of a staged file: the anchor it replaced and the text
/// that existed before it.
struct PreviewPatch {
    anchor: String,
    before: String,
}

/// Per-file patch history across one previewed batch.
///
/// A later operation that reuses text an earlier anchor replaced must not
/// preview a diff against a similar passage the batch never wrote.
#[derive(Default)]
struct PreviewPatchHistory {
    entries: BTreeMap<(String, String), Vec<PreviewPatch>>,
}

impl PreviewPatchHistory {
    fn stale_error(
        &self,
        name: &str,
        label: &str,
        content: &str,
        old_text: &str,
    ) -> Option<String> {
        let entries = self.entries.get(&(name.to_owned(), label.to_owned()))?;
        if !entries.iter().any(|entry| entry.anchor.contains(old_text)) {
            return None;
        }
        let occurrences = content.matches(old_text).count();
        if occurrences == 0 {
            return Some(STALE_PATCH_MESSAGE.to_owned());
        }
        if occurrences > 1 {
            return None;
        }
        let (start, matched) = content.match_indices(old_text).next()?;
        let end = start.saturating_add(matched.len());
        let left = content
            .get(..start)
            .and_then(|head| head.rfind('\n'))
            .map_or(0, |index| index.saturating_add(1));
        let search_from = start.max(end.saturating_sub(1));
        let right = content.get(search_from..).map_or(content.len(), |tail| {
            tail.find('\n')
                .map_or(content.len(), |index| search_from.saturating_add(index))
        });
        let block = content.get(left..right)?.trim_end_matches('\r');
        if block.is_empty() || (!old_text.contains('\n') && block.trim_end() != old_text.trim_end())
        {
            return None;
        }
        let needle = format!("\n{block}\n");
        let unchanged_everywhere = entries
            .iter()
            .all(|entry| format!("\n{}\n", entry.before.replace("\r\n", "\n")).contains(&needle));
        unchanged_everywhere.then(|| STALE_PATCH_MESSAGE.to_owned())
    }

    fn record(&mut self, name: &str, label: &str, anchor: &str, before: &str) {
        self.entries
            .entry((name.to_owned(), label.to_owned()))
            .or_default()
            .push(PreviewPatch {
                anchor: anchor.to_owned(),
                before: before.to_owned(),
            });
    }
}

/// One skill a staged operation resolved to.
struct PreviewOwner {
    path: PathBuf,
    canonical: String,
}

/// Resolve an operation name the way the preview stages it.
///
/// A display name an earlier operation staged wins over the disk resolver, so
/// transferring `name: oldalias` from one skill to another sends later
/// operations to the skill that now owns it.
fn resolve_preview_owner(
    manager: &SkillManager,
    name: &str,
    labels: &BTreeMap<PathBuf, Option<String>>,
    aliases: &mut BTreeMap<PathBuf, String>,
) -> Option<PreviewOwner> {
    if name.is_empty() {
        return None;
    }
    if let Some((path, _)) = labels
        .iter()
        .find(|(_, label)| label.as_deref() == Some(name))
    {
        let canonical = aliases
            .entry(path.clone())
            .or_insert_with(|| name.to_owned())
            .clone();
        return Some(PreviewOwner {
            path: path.clone(),
            canonical,
        });
    }
    let record = find_skill(manager, name)?;
    let canonical = aliases
        .entry(record.path.clone())
        .or_insert_with(|| name.to_owned())
        .clone();
    Some(PreviewOwner {
        path: record.path,
        canonical,
    })
}

/// Normalize a staged file label so `./references/x.md` and
/// `references/x.md` fold into the same staged file.
fn normalize_staged_label(label: &str) -> String {
    let mut normalized = PathBuf::new();
    for component in Path::new(label).components() {
        if component != std::path::Component::CurDir {
            normalized.push(component.as_os_str());
        }
    }
    normalized.to_string_lossy().into_owned()
}

/// The preview text of one operation plus the action its staged folding uses,
/// or `None` when the operation is rejected and must not contribute staged
/// content for the operations after it.
struct PreviewOutcome {
    text: String,
    fold_action: Option<PendingAction>,
}

/// Preview one pending operation against the staged content earlier
/// operations left behind.
fn preview_op(
    manager: Option<&SkillManager>,
    payload: &PendingSkillOp,
    staged: &mut StagedFiles,
    depth: usize,
    history: &mut PreviewPatchHistory,
) -> PreviewOutcome {
    if depth > MAX_PENDING_BATCH_DEPTH {
        return PreviewOutcome {
            text: "(batch nesting exceeds the preview bound)".to_owned(),
            fold_action: None,
        };
    }
    let action = preview_action(payload);
    if payload.action == PendingAction::Patch {
        // Warn about malformed rewrites and missing replacements before
        // approval; without a skill manager, degrade instead of failing.
        if manager.is_none() {
            return PreviewOutcome {
                text: "(patch preview unavailable: skill manager could not load)".to_owned(),
                fold_action: None,
            };
        }
        if let Err(error) = validate_patch_shape(payload) {
            return PreviewOutcome {
                text: format!("(patch would fail: {error})"),
                fold_action: None,
            };
        }
    }
    match action {
        PendingAction::Batch => PreviewOutcome {
            text: batch_pending_diff(manager, payload, staged, depth),
            fold_action: None,
        },
        PendingAction::Create => PreviewOutcome {
            text: payload.content.clone().unwrap_or_default(),
            fold_action: Some(PendingAction::Create),
        },
        PendingAction::RemoveFile => PreviewOutcome {
            text: format!(
                "remove file: {} from skill '{}'",
                payload.file_path.as_deref().unwrap_or(""),
                payload.name
            ),
            fold_action: Some(PendingAction::RemoveFile),
        },
        PendingAction::Delete => PreviewOutcome {
            text: format!("delete skill '{}'", payload.name),
            fold_action: Some(PendingAction::Delete),
        },
        PendingAction::Edit | PendingAction::Patch | PendingAction::WriteFile => {
            // patch/write_file target a file inside the skill; edit always
            // targets SKILL.md.
            let target_label = if action == PendingAction::Edit {
                SKILL_LABEL.to_owned()
            } else {
                payload
                    .file_path
                    .clone()
                    .unwrap_or_else(|| SKILL_LABEL.to_owned())
            };
            let current = staged_base(manager, &payload.name, &target_label, staged);
            let new = if action == PendingAction::Patch && payload.old_string.is_some() {
                let old_string = payload.old_string.as_deref().unwrap_or("");
                let new_string = payload.new_string.as_deref().unwrap_or("");
                if let Some(error) =
                    history.stale_error(&payload.name, &target_label, &current, old_string)
                {
                    return PreviewOutcome {
                        text: format!("(patch would fail: {error})"),
                        fold_action: None,
                    };
                }
                match fold_patch(&current, old_string, new_string, payload.replace_all) {
                    Ok(folded) => folded,
                    Err(error) => {
                        return PreviewOutcome {
                            text: format!("(patch would fail: {error})"),
                            fold_action: None,
                        };
                    }
                }
            } else if action == PendingAction::Edit {
                payload.content.clone().unwrap_or_default()
            } else {
                payload.file_content.clone().unwrap_or_default()
            };
            PreviewOutcome {
                text: unified_diff(&current, &new, &target_label),
                fold_action: Some(action),
            }
        }
    }
}

/// The action a preview (and its staged folding) treats a payload as.
///
/// A content-only patch runs the same `SKILL.md` rewrite as legacy edit.
fn preview_action(payload: &PendingSkillOp) -> PendingAction {
    if is_full_rewrite(payload) {
        PendingAction::Edit
    } else {
        payload.action
    }
}

/// Whether a `patch` payload carries a complete document rewrite.
fn is_full_rewrite(payload: &PendingSkillOp) -> bool {
    payload.action == PendingAction::Patch
        && payload
            .content
            .as_deref()
            .is_some_and(|content| !content.is_empty())
}

/// Shape and content validation the applier enforces, surfaced in the preview
/// before approval.
fn validate_patch_shape(payload: &PendingSkillOp) -> Result<(), String> {
    if is_full_rewrite(payload) {
        if payload.old_string.is_some() || payload.new_string.is_some() {
            return Err("a full-rewrite patch takes only 'content'".to_owned());
        }
        let content = payload.content.as_deref().unwrap_or("");
        if let Err(error) = frontmatter::parse_skill_markdown(content) {
            return Err(error.to_string());
        }
        Ok(())
    } else if payload.old_string.is_none() {
        Err("'old_string' is required for 'patch'".to_owned())
    } else if payload.new_string.is_none() {
        Err("'new_string' is required for 'patch'".to_owned())
    } else {
        Ok(())
    }
}

/// Fold one targeted replacement into `base`, surfacing the same failures the
/// applier would report: an empty anchor, no occurrence, or an ambiguous
/// anchor without `replace_all`.
fn fold_patch(
    base: &str,
    old_string: &str,
    new_string: &str,
    replace_all: bool,
) -> Result<String, String> {
    if old_string.is_empty() {
        return Err("patch target text must not be empty".to_owned());
    }
    let occurrences = base.matches(old_string).count();
    if occurrences == 0 {
        return Err("patch target text not found".to_owned());
    }
    if occurrences > 1 && !replace_all {
        return Err(format!(
            "patch target text is ambiguous: {occurrences} occurrences"
        ));
    }
    if replace_all {
        Ok(base.replace(old_string, new_string))
    } else {
        Ok(base.replacen(old_string, new_string, 1))
    }
}

/// Render a staged batch: each operation's diff under its gist header, with
/// later operations folding against the staged content of earlier ones. The
/// staged view is shared with the outer batch, so nested operations see every
/// earlier outer write.
fn batch_pending_diff(
    manager: Option<&SkillManager>,
    payload: &PendingSkillOp,
    staged: &mut StagedFiles,
    depth: usize,
) -> String {
    let operations = payload.operations.as_deref().unwrap_or(&[]);
    let total = operations.len();
    let mut parts = Vec::with_capacity(total);
    let mut history = PreviewPatchHistory::default();
    let mut aliases = BTreeMap::new();
    let mut labels = BTreeMap::new();
    for (index, op) in operations.iter().enumerate() {
        let gist = skill_gist(op.action, &op.name, gist_fields(op));
        let owner = manager
            .and_then(|manager| resolve_preview_owner(manager, &op.name, &labels, &mut aliases));
        let mut resolved = op.clone();
        if let Some(owner) = &owner {
            resolved.name.clone_from(&owner.canonical);
        }
        if let Some(label) = resolved
            .file_path
            .as_deref()
            .filter(|label| !label.is_empty())
        {
            resolved.file_path = Some(normalize_staged_label(label));
        }
        let outcome = preview_op(manager, &resolved, staged, depth + 1, &mut history);
        parts.push(format!(
            "## op {}/{}: {gist}\n\n{}",
            index + 1,
            total,
            outcome.text
        ));
        if let Some(fold_action) = outcome.fold_action {
            fold_staged_with_history(manager, staged, fold_action, &resolved, &mut history);
            if let Some(owner) = owner
                && let Some(text) = staged
                    .get(&resolved.name)
                    .and_then(|files| files.get(SKILL_LABEL))
            {
                labels.insert(owner.path, lenient_frontmatter_field(text, "name"));
            }
        }
    }
    if parts.is_empty() {
        "(empty batch)".to_owned()
    } else {
        parts.join("\n\n")
    }
}

/// Base content a preview diffs against: the staged content earlier
/// operations left behind, or the on-disk file when no earlier op touched it.
fn staged_base(
    manager: Option<&SkillManager>,
    name: &str,
    label: &str,
    staged: &StagedFiles,
) -> String {
    if let Some(files) = staged.get(name)
        && let Some(content) = files.get(label)
    {
        return content.clone();
    }
    let Some(manager) = manager else {
        return String::new();
    };
    match find_skill(manager, name) {
        Some(record) => manager
            .read_skill_file(&record, label)
            .ok()
            .flatten()
            .unwrap_or_default(),
        None => String::new(),
    }
}

/// Fold one applied operation into the staged state later operations diff
/// against.
///
/// Earlier full rewrites supply the base for a subsequent targeted patch; a
/// rejected operation is never folded, so the operations after it diff
/// against the stage without it.
fn fold_staged(
    manager: Option<&SkillManager>,
    staged: &mut StagedFiles,
    action: PendingAction,
    op: &PendingSkillOp,
) {
    let mut history = PreviewPatchHistory::default();
    fold_staged_with_history(manager, staged, action, op, &mut history);
}

/// Fold one operation while retaining the per-file patch history a preview
/// uses to reject stale same-batch anchors.
fn fold_staged_with_history(
    manager: Option<&SkillManager>,
    staged: &mut StagedFiles,
    action: PendingAction,
    op: &PendingSkillOp,
    history: &mut PreviewPatchHistory,
) {
    if action == PendingAction::Delete {
        staged.remove(&op.name);
        return;
    }
    let label = if action == PendingAction::Edit {
        SKILL_LABEL.to_owned()
    } else {
        op.file_path
            .clone()
            .unwrap_or_else(|| SKILL_LABEL.to_owned())
    };
    match action {
        PendingAction::Create | PendingAction::Edit => {
            staged.entry(op.name.clone()).or_default().insert(
                SKILL_LABEL.to_owned(),
                op.content.clone().unwrap_or_default(),
            );
        }
        PendingAction::Patch => {
            if let Some(content) = op.content.as_deref().filter(|content| !content.is_empty()) {
                staged
                    .entry(op.name.clone())
                    .or_default()
                    .insert(SKILL_LABEL.to_owned(), content.to_owned());
                return;
            }
            let (Some(old_string), Some(new_string)) = (&op.old_string, &op.new_string) else {
                return;
            };
            let base = staged_base(manager, &op.name, &label, staged);
            if history
                .stale_error(&op.name, &label, &base, old_string)
                .is_none()
                && let Ok(folded) = fold_patch(&base, old_string, new_string, op.replace_all)
            {
                history.record(&op.name, &label, old_string, &base);
                staged
                    .entry(op.name.clone())
                    .or_default()
                    .insert(label, folded);
            }
        }
        PendingAction::WriteFile => {
            staged
                .entry(op.name.clone())
                .or_default()
                .insert(label, op.file_content.clone().unwrap_or_default());
        }
        PendingAction::RemoveFile => {
            let _ = staged.entry(op.name.clone()).or_default().remove(&label);
        }
        PendingAction::Delete | PendingAction::Batch => {}
    }
}

/// Resolve a skill reference through the manager's canonical resolver.
///
/// Directory spellings (`<leaf>` or `<category>/<leaf>`) are matched first,
/// honouring source precedence and the lexical path tie-break shared with
/// full discovery; a literal display name (the frontmatter `name:`, which may
/// itself contain slashes) resolves only when no directory matches. Preview,
/// preflight, and approval all use this exact resolver, so an alias can never
/// name one skill while a mutation touches another. Returns `None` when the
/// reference matches no installed skill.
#[must_use]
pub fn find_skill(manager: &SkillManager, name: &str) -> Option<SkillRecord> {
    manager.find(name).ok().flatten()
}

/// The skill's directory (the parent of its `SKILL.md`).
fn skill_directory(record: &SkillRecord) -> Option<PathBuf> {
    record.path.parent().map(Path::to_path_buf)
}

/// Normalize a skill reference: trimmed, backslashes become separators, and
/// trailing separators are dropped.
fn normalize_reference(name: &str) -> String {
    let slashed = name.trim().replace('\\', "/");
    slashed.trim_end_matches('/').to_owned()
}

/// Whether two skill directories resolve to the same location.
fn same_resolved_path(left: &Path, right: &Path) -> bool {
    let left = crate::registry::effective_root(left);
    let right = crate::registry::effective_root(right);
    #[cfg(windows)]
    {
        left.to_string_lossy()
            .eq_ignore_ascii_case(&right.to_string_lossy())
    }
    #[cfg(not(windows))]
    {
        left == right
    }
}

/// Whether a skill directory is the one `destination` spells: by its leaf
/// name or by its path relative to the user skills root.
fn directory_matches(directory: &Path, destination: &str, manager: &SkillManager) -> bool {
    directory
        .file_name()
        .is_some_and(|name| name == OsStr::new(destination))
        || skills_relative_posix(manager, directory).is_some_and(|rel| rel == destination)
}

/// A skill directory's path relative to the user skills root, POSIX-spelled.
fn skills_relative_posix(manager: &SkillManager, directory: &Path) -> Option<String> {
    let root = crate::registry::effective_root(manager.skills_root());
    let configured = strip_windows_verbatim_drive(manager.skills_root());
    let directory = strip_windows_verbatim_drive(directory);
    let relative = directory
        .strip_prefix(&root)
        .or_else(|_| directory.strip_prefix(&configured))
        .ok()?;
    let joined = relative
        .components()
        .map(|component| component.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/");
    Some(joined)
}

/// Running totals of a payload-tree bound walk.
struct PayloadTotals {
    operations: usize,
    bytes: usize,
}

/// Validate a payload tree against the pending-store bounds: batch nesting
/// depth, flattened operation/node count, every retained string field's bytes
/// per node and across the tree, and nested operations only on batch nodes.
/// Fails closed cleanly - no panics, no unbounded recursion.
fn validate_payload_bounds(payload: &PendingSkillOp) -> Result<(), String> {
    let mut totals = PayloadTotals {
        operations: 0,
        bytes: 0,
    };
    validate_payload_bounds_inner(payload, 0, &mut totals)
}

fn validate_payload_bounds_inner(
    payload: &PendingSkillOp,
    depth: usize,
    totals: &mut PayloadTotals,
) -> Result<(), String> {
    if payload.action != PendingAction::Batch
        && payload
            .operations
            .as_ref()
            .is_some_and(|operations| !operations.is_empty())
    {
        return Err(format!(
            "action '{}' must not carry nested operations; use the 'batch' action",
            payload.action.as_str()
        ));
    }

    let op_bytes = payload.retained_string_bytes();
    if op_bytes > MAX_PENDING_OP_BYTES {
        return Err(format!(
            "a pending operation or batch node exceeds the {MAX_PENDING_OP_BYTES}-byte payload limit"
        ));
    }
    totals.bytes = totals.bytes.saturating_add(op_bytes);
    if totals.bytes > MAX_PENDING_TOTAL_BYTES {
        return Err(format!(
            "pending operations exceed the {MAX_PENDING_TOTAL_BYTES}-byte total payload limit"
        ));
    }
    totals.operations = totals.operations.saturating_add(1);
    if totals.operations > MAX_PENDING_BATCH_OPS {
        return Err(format!(
            "pending records are capped at {MAX_PENDING_BATCH_OPS} operations, including batch nodes"
        ));
    }

    if payload.action != PendingAction::Batch {
        return Ok(());
    }
    if depth >= MAX_PENDING_BATCH_DEPTH {
        return Err(format!(
            "pending batches may nest at most {MAX_PENDING_BATCH_DEPTH} levels deep"
        ));
    }
    for op in payload.operations.as_deref().unwrap_or(&[]) {
        validate_payload_bounds_inner(op, depth + 1, totals)?;
    }
    Ok(())
}

/// Flatten a payload tree into (operation, containing-batch name) pairs,
/// depth-first and bounded by the pending batch depth. An operation with an
/// empty name inherits the name of the batch directly containing it, matching
/// how the queue's destination detector scans pending writes.
fn flattened_operations<'a>(
    payload: &'a PendingSkillOp,
    depth: usize,
    flattened: &mut Vec<(&'a PendingSkillOp, &'a str)>,
) {
    if payload.action != PendingAction::Batch {
        flattened.push((payload, ""));
        return;
    }
    if depth >= MAX_PENDING_BATCH_DEPTH {
        return;
    }
    for op in payload.operations.as_deref().unwrap_or(&[]) {
        if op.action == PendingAction::Batch {
            flattened_operations(op, depth + 1, flattened);
        } else {
            flattened.push((op, payload.name.as_str()));
        }
    }
}

/// One fully preflighted mutation an approval applies.
#[derive(Debug, Clone)]
enum PlannedOp {
    /// Create a new skill from a parsed document.
    Create {
        /// Validated frontmatter (with the category override applied).
        frontmatter: crate::frontmatter::SkillFrontmatter,
        /// Document body below the frontmatter.
        body: String,
        /// Directory the create will populate.
        directory: PathBuf,
    },
    /// Replace a skill's `SKILL.md` with exact content.
    Rewrite {
        /// Resolved display name of the target skill.
        name: String,
        /// Exact bytes approval writes (a complete document, or a folded
        /// targeted patch).
        content: String,
        /// Directory of the target skill.
        directory: PathBuf,
    },
    /// Write a supporting file with exact content.
    WriteFile {
        /// Resolved display name of the target skill.
        #[cfg_attr(not(unix), allow(dead_code))]
        name: String,
        /// Supporting file path relative to the skill directory.
        file_path: String,
        /// Exact bytes approval writes (given content, or a folded patch).
        file_content: String,
        /// Directory of the target skill.
        directory: PathBuf,
    },
    /// Remove a supporting file.
    RemoveFile {
        /// Resolved display name of the target skill.
        #[cfg_attr(not(unix), allow(dead_code))]
        name: String,
        /// Supporting file path relative to the skill directory.
        file_path: String,
        /// Directory of the target skill.
        directory: PathBuf,
    },
    /// Remove a skill.
    Delete {
        /// Resolved display name of the target skill.
        name: String,
        /// Destination this deletion was consolidated into, when any.
        absorbed_into: Option<String>,
        /// Directory of the target skill.
        directory: PathBuf,
        /// SHA-256 digest of the target document at preflight time.
        content_sha256: String,
    },
}

impl PlannedOp {
    /// The skill directory this operation mutates.
    fn directory(&self) -> &Path {
        match self {
            Self::Create { directory, .. }
            | Self::Rewrite { directory, .. }
            | Self::WriteFile { directory, .. }
            | Self::RemoveFile { directory, .. }
            | Self::Delete { directory, .. } => directory,
        }
    }

    /// The resolved name this operation targets, when it carries one.
    fn name(&self) -> Option<&str> {
        match self {
            Self::Rewrite { name, .. }
            | Self::WriteFile { name, .. }
            | Self::RemoveFile { name, .. }
            | Self::Delete { name, .. } => Some(name),
            Self::Create { .. } => None,
        }
    }
}

/// The names of the planned `write_file` operations that restore a
/// `SKILL.md`, so the batch applying them resolves the orphan folder.
fn planned_restore_names(operations: &[PlannedOp]) -> BTreeSet<String> {
    operations
        .iter()
        .filter(|operation| {
            matches!(operation, PlannedOp::WriteFile { file_path, .. } if file_path == SKILL_LABEL)
        })
        .filter_map(|operation| operation.name())
        .map(str::to_owned)
        .collect()
}

/// The names a staged payload gives a `SKILL.md` back to, flattened over its
/// nested batches: every operation on such a name targets the orphan folder
/// the restore brings back.
fn payload_restore_names(payload: &PendingSkillOp) -> BTreeSet<String> {
    let mut flattened: Vec<(&PendingSkillOp, &str)> = Vec::new();
    flattened_operations(payload, 0, &mut flattened);
    flattened
        .iter()
        .filter(|(op, _)| {
            op.action == PendingAction::WriteFile && op.file_path.as_deref() == Some(SKILL_LABEL)
        })
        .map(|(op, container)| {
            [op.name.as_str(), container]
                .into_iter()
                .find(|candidate| !candidate.is_empty())
                .unwrap_or("")
                .to_owned()
        })
        .filter(|name| !name.is_empty())
        .collect()
}

/// The exact mutations an approval of one record will apply.
struct PendingPlan {
    operations: Vec<PlannedOp>,
}

impl PendingPlan {
    /// Flattened consolidated deletions in operation order: source skill to
    /// destination skill. Nested batches are already flattened by preflight.
    fn consolidated_deletions(&self) -> BTreeMap<String, String> {
        let mut consolidated = BTreeMap::new();
        for operation in &self.operations {
            if let PlannedOp::Delete {
                name,
                absorbed_into: Some(destination),
                ..
            } = operation
            {
                consolidated.insert(name.clone(), destination.clone());
            }
        }
        consolidated
    }
}

/// Warning shown to an approver when post-commit forwarding could not update
/// scheduled job references.
fn forward_warning(consolidated: &BTreeMap<String, String>) -> String {
    match consolidated.iter().next() {
        Some((name, destination)) if consolidated.len() == 1 => format!(
            "Check scheduled jobs: could not update skill references from '{name}' to '{destination}'."
        ),
        Some((name, destination)) => format!(
            "Check scheduled jobs: could not update skill references from '{name}' to '{destination}' and {} more.",
            consolidated.len().saturating_sub(1)
        ),
        None => "Check scheduled jobs: could not update skill references.".to_owned(),
    }
}

/// Apply a preflighted plan. A multi-operation record applies under snapshot
/// and rollback so a failure never leaves partial writes on disk.
fn apply_plan(manager: &SkillManager, operations: &[PlannedOp]) -> Result<(), HermesError> {
    let restores = planned_restore_names(operations);
    match operations.split_first() {
        None => Ok(()),
        Some((only, [])) => apply_planned(manager, only, &restores),
        Some(_) => apply_with_rollback(manager, operations, &restores),
    }
}

/// Apply one preflighted mutation through its platform's confined write path.
fn apply_planned(
    manager: &SkillManager,
    operation: &PlannedOp,
    restores: &BTreeSet<String>,
) -> Result<(), HermesError> {
    match operation {
        PlannedOp::Create {
            frontmatter, body, ..
        } => manager.create(frontmatter, body).map(|_| ()),
        PlannedOp::Rewrite { name, content, .. } => manager.rewrite(name, content).map(|_| ()),
        #[cfg(unix)]
        PlannedOp::WriteFile {
            name,
            file_path,
            file_content,
            ..
        } => run_batch_with_restores(
            manager,
            &[SkillBatchOp::write_file(
                name.as_str(),
                file_path.as_str(),
                file_content.as_str(),
            )],
            restores,
        ),
        #[cfg(not(unix))]
        PlannedOp::WriteFile {
            directory,
            file_path,
            file_content,
            ..
        } => {
            // The document a restore writes back becomes the skill's own, so
            // it is held to the same bar as a created one and never travels
            // through the supporting-file path that refuses it.
            if file_path == SKILL_LABEL {
                crate::batch::validate_restore_document(directory, file_content)?;
                write_restore_document_std(manager.skills_root(), directory, file_content)
            } else {
                write_supporting_file_std(manager.skills_root(), directory, file_path, file_content)
            }
        }
        #[cfg(unix)]
        PlannedOp::RemoveFile {
            name, file_path, ..
        } => run_batch_with_restores(
            manager,
            &[SkillBatchOp::remove_file(name.as_str(), file_path.as_str())],
            restores,
        ),
        #[cfg(not(unix))]
        PlannedOp::RemoveFile {
            directory,
            file_path,
            ..
        } => remove_supporting_file_std(manager.skills_root(), directory, file_path),
        PlannedOp::Delete {
            name,
            directory,
            content_sha256,
            ..
        } => {
            if manager.remove_preflighted(directory, name, content_sha256)? {
                Ok(())
            } else {
                Err(HermesError::from(SkillError::NotFound(format!(
                    "skill '{name}' planned for deletion is no longer present at {}",
                    directory.display()
                ))))
            }
        }
    }
}

/// One skill directory an approval may mutate, with whether it existed before
/// the approval started.
#[cfg(unix)]
struct TouchedSkillDir {
    directory: PathBuf,
    existed: bool,
}

/// Apply a multi-operation record under snapshot and rollback: every touched
/// skill directory is copied into a confined staging directory before the
/// first mutation, and a failure restores each one (removing directories the
/// record created) so a failed approval never leaves partial writes behind.
#[cfg(unix)]
fn apply_with_rollback(
    manager: &SkillManager,
    operations: &[PlannedOp],
    restores: &BTreeSet<String>,
) -> Result<(), HermesError> {
    let skills_root = manager.skills_root().to_path_buf();
    let mut touched: BTreeMap<PathBuf, bool> = BTreeMap::new();
    for operation in operations {
        touched.insert(
            operation.directory().to_path_buf(),
            std::fs::symlink_metadata(operation.directory()).is_ok(),
        );
    }
    let touched: Vec<TouchedSkillDir> = touched
        .into_iter()
        .map(|(directory, existed)| TouchedSkillDir { directory, existed })
        .collect();
    let staging = crate::batch::allocate_staging_dir(&skills_root, "pending")?;
    // Snapshot every pre-existing touched directory before the first
    // mutation; a snapshot failure aborts the approval with nothing written.
    for (index, entry) in touched.iter().enumerate() {
        if entry.existed {
            let snapshot = staging.join(format!("snapshot-{index}"));
            if let Err(error) = crate::batch::copy_tree(&skills_root, &entry.directory, &snapshot) {
                let _ = crate::batch::remove_confined_tree(&skills_root, &staging);
                return Err(error);
            }
        }
    }
    let applied = (|| -> Result<(), HermesError> {
        for operation in operations {
            apply_planned(manager, operation, restores)?;
        }
        Ok(())
    })();
    if let Err(error) = applied {
        let rollback = rollback_touched(&skills_root, &touched, &staging);
        let _ = crate::batch::remove_confined_tree(&skills_root, &staging);
        return Err(HermesError::from(SkillError::Io(std::io::Error::other(
            format!("{error} - the approval was rolled back; {rollback}"),
        ))));
    }
    let _ = crate::batch::remove_confined_tree(&skills_root, &staging);
    Ok(())
}

/// One touched skill directory and its clean snapshot, for platforms without
/// descriptor-relative confinement.
#[cfg(any(not(unix), test))]
struct PendingRollbackEntry {
    directory: PathBuf,
    existed: bool,
    snapshot: Option<PathBuf>,
}

/// Running totals of a standard-library rollback snapshot.
#[cfg(any(not(unix), test))]
#[derive(Default)]
struct SnapshotBudget {
    entries: usize,
    bytes: u64,
}

/// Canonicalize the skills root so every rollback path is checked against its
/// real location rather than a symlinked spelling.
///
/// Any exact Windows local-drive verbatim prefix (`\\?\C:\...`) added by
/// `std::fs::canonicalize` is stripped so the canonical root matches the plain
/// `C:\...` spelling returned by discovery and `PathPolicy`.
#[cfg(any(not(unix), test))]
fn canonical_skills_root(skills_root: &Path) -> Result<PathBuf, HermesError> {
    let canonical = std::fs::canonicalize(skills_root).map_err(|error| {
        HermesError::Security(format!(
            "cannot resolve the user skills root '{}' for rollback snapshots: {error}",
            skills_root.display()
        ))
    })?;
    Ok(strip_windows_verbatim_drive(&canonical))
}

/// Spell `path` as a normal-component-only relative path below the skills
/// root, accepting either the configured or canonical spelling of that root
/// (with or without an exact Windows local-drive verbatim `\\?\` prefix).
#[cfg(any(not(unix), test))]
fn skills_relative_path(
    skills_root: &Path,
    canonical_root: &Path,
    path: &Path,
    label: &str,
) -> Result<PathBuf, HermesError> {
    let configured_root = strip_windows_verbatim_drive(skills_root);
    let canonical_root = strip_windows_verbatim_drive(canonical_root);
    let stripped_path = strip_windows_verbatim_drive(path);
    let relative = stripped_path
        .strip_prefix(&canonical_root)
        .or_else(|_| stripped_path.strip_prefix(&configured_root))
        .map_err(|_| {
            HermesError::Security(format!(
                "{label} '{}' is outside the user skills root '{}'",
                path.display(),
                canonical_root.display()
            ))
        })?;
    if relative.as_os_str().is_empty() {
        return Err(HermesError::Security(format!(
            "refusing to use the user skills root itself as {label}"
        )));
    }
    for component in relative.components() {
        if !matches!(component, Component::Normal(_)) {
            return Err(HermesError::Security(format!(
                "refusing traversal in {label} '{}'",
                path.display()
            )));
        }
    }
    Ok(relative.to_path_buf())
}

/// Resolve a skill directory under the canonical skills root and refuse any
/// symlink or Windows reparse point on the way to it or at the directory itself.
#[cfg(any(not(unix), test))]
fn confined_skill_directory(
    skills_root: &Path,
    canonical_root: &Path,
    directory: &Path,
) -> Result<PathBuf, HermesError> {
    let canonical_root = strip_windows_verbatim_drive(canonical_root);
    let relative =
        skills_relative_path(skills_root, &canonical_root, directory, "skill directory")?;
    let mut confined = canonical_root.clone();
    for component in relative.components() {
        if let Component::Normal(part) = component {
            confined.push(part);
        } else {
            return Err(HermesError::Security(format!(
                "refusing non-normal component in skill directory '{}'",
                directory.display()
            )));
        }
        match std::fs::symlink_metadata(&confined) {
            Ok(metadata) if PathPolicy::metadata_is_link_or_reparse(&metadata) => {
                return Err(HermesError::Security(format!(
                    "refusing symlink in skill directory path '{}'",
                    confined.display()
                )));
            }
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => break,
            Err(error) => return Err(error.into()),
        }
    }
    match std::fs::symlink_metadata(&confined) {
        Ok(metadata) => {
            if PathPolicy::metadata_is_link_or_reparse(&metadata) || !metadata.is_dir() {
                return Err(HermesError::Security(format!(
                    "rollback target '{}' is not a real skill directory",
                    confined.display()
                )));
            }
            let canonical = strip_windows_verbatim_drive(&std::fs::canonicalize(&confined)?);
            if !canonical.starts_with(&canonical_root) {
                return Err(HermesError::Security(format!(
                    "rollback target '{}' escapes the user skills root",
                    confined.display()
                )));
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    Ok(confined)
}

/// Resolve an existing real, non-symlink skill directory for a file mutation.
#[cfg(any(not(unix), test))]
fn existing_skill_directory(
    skills_root: &Path,
    canonical_root: &Path,
    directory: &Path,
) -> Result<PathBuf, HermesError> {
    let directory = confined_skill_directory(skills_root, canonical_root, directory)?;
    match std::fs::symlink_metadata(&directory) {
        Ok(metadata)
            if metadata.is_dir() && !PathPolicy::metadata_is_link_or_reparse(&metadata) =>
        {
            Ok(directory)
        }
        Ok(_) => Err(HermesError::Security(format!(
            "skill directory '{}' is not a real directory",
            directory.display()
        ))),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Err(SkillError::NotFound(
            format!("skill directory '{}' not found", directory.display()),
        )
        .into()),
        Err(error) => Err(error.into()),
    }
}

/// Check a supporting-file target stays a normal relative path below its
/// confined skill directory, refusing Win32 aliases and symlinked or
/// reparse-point ancestors, and return the validated native-separator target.
#[cfg(any(not(unix), test))]
fn confined_supporting_file_target(
    skill_directory: &Path,
    file_path: &str,
) -> Result<PathBuf, HermesError> {
    let relative = Path::new(file_path);
    if relative.as_os_str().is_empty() || relative.is_absolute() {
        return Err(HermesError::Security(format!(
            "refusing non-relative supporting file path: {file_path}"
        )));
    }
    let mut current = skill_directory.to_path_buf();
    let mut saw_normal = false;
    for component in relative.components() {
        if let Component::Normal(part) = component {
            saw_normal = true;
            let name = part.to_string_lossy();
            let lowered = name.to_lowercase();
            if name.trim_end_matches(['.', ' ']) != name
                || name.contains([':', '~'])
                || lowered == SKILL_LABEL.to_lowercase()
                || lowered == crate::catalog::MARKER_FILE.to_lowercase()
            {
                return Err(HermesError::Security(format!(
                    "refusing aliased or protected supporting file path: {file_path}"
                )));
            }
            current.push(part);
        } else {
            return Err(HermesError::Security(format!(
                "refusing traversal in supporting file path: {file_path}"
            )));
        }
        match std::fs::symlink_metadata(&current) {
            Ok(metadata) if PathPolicy::metadata_is_link_or_reparse(&metadata) => {
                return Err(HermesError::Security(format!(
                    "refusing symlink in supporting file path '{}'",
                    current.display()
                )));
            }
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    if !saw_normal {
        return Err(HermesError::Security(format!(
            "refusing empty supporting file path: {file_path}"
        )));
    }
    Ok(current)
}

/// Write a supporting file without descriptor-relative directory confinement,
/// creating real parent directories and refusing symlinks and reserved files.
#[cfg(any(not(unix), test))]
fn write_supporting_file_std(
    skills_root: &Path,
    directory: &Path,
    file_path: &str,
    file_content: &str,
) -> Result<(), HermesError> {
    let canonical_root = canonical_skills_root(skills_root)?;
    let directory = existing_skill_directory(skills_root, &canonical_root, directory)?;
    let target = confined_supporting_file_target(&directory, file_path)?;
    crate::catalog::refuse(skills_root, &[directory.clone(), target.clone()], None)?;
    if file_content.len() > MAX_PENDING_OP_BYTES {
        return Err(HermesError::Validation(format!(
            "supporting file exceeds the {MAX_PENDING_OP_BYTES}-byte payload limit"
        )));
    }

    let relative = Path::new(file_path);
    let mut current = directory.clone();
    if let Some(parent) = relative.parent() {
        for component in parent.components() {
            let Component::Normal(part) = component else {
                return Err(HermesError::Security(format!(
                    "refusing non-normal component in supporting file path: {file_path}"
                )));
            };
            current.push(part);
            match std::fs::symlink_metadata(&current) {
                Ok(metadata) => {
                    if PathPolicy::metadata_is_link_or_reparse(&metadata) || !metadata.is_dir() {
                        return Err(HermesError::Security(format!(
                            "refusing non-directory in supporting file path '{}'",
                            current.display()
                        )));
                    }
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                    std::fs::create_dir(&current)?;
                    let metadata = std::fs::symlink_metadata(&current)?;
                    if PathPolicy::metadata_is_link_or_reparse(&metadata) || !metadata.is_dir() {
                        return Err(HermesError::Security(format!(
                            "refusing non-directory in supporting file path '{}'",
                            current.display()
                        )));
                    }
                }
                Err(error) => return Err(error.into()),
            }
        }
    }

    match std::fs::symlink_metadata(&target) {
        Ok(metadata) if PathPolicy::metadata_is_link_or_reparse(&metadata) => {
            return Err(HermesError::Security(format!(
                "refusing symlink supporting file target '{}'",
                target.display()
            )));
        }
        Ok(metadata) if !metadata.is_file() => {
            return Err(HermesError::Security(format!(
                "supporting file target '{}' is not a regular file",
                target.display()
            )));
        }
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    std::fs::write(&target, file_content.as_bytes())?;
    Ok(())
}

/// Write a restored `SKILL.md` into an orphan folder without descriptor
/// confinement, refusing links along the way.
#[cfg(not(unix))]
fn write_restore_document_std(
    skills_root: &Path,
    directory: &Path,
    content: &str,
) -> Result<(), HermesError> {
    let canonical_root = canonical_skills_root(skills_root)?;
    let directory = existing_skill_directory(skills_root, &canonical_root, directory)?;
    let target = directory.join(SKILL_LABEL);
    match std::fs::symlink_metadata(&target) {
        Ok(metadata) if PathPolicy::metadata_is_link_or_reparse(&metadata) => {
            return Err(HermesError::Security(format!(
                "refusing symlink skill document '{}'",
                target.display()
            )));
        }
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    std::fs::write(&target, content.as_bytes())?;
    Ok(())
}

/// Remove a regular supporting file without following symlinks, then remove
/// emptied parents up to, but never including, the skill directory itself.
#[cfg(any(not(unix), test))]
fn remove_supporting_file_std(
    skills_root: &Path,
    directory: &Path,
    file_path: &str,
) -> Result<(), HermesError> {
    let canonical_root = canonical_skills_root(skills_root)?;
    let directory = existing_skill_directory(skills_root, &canonical_root, directory)?;
    let target = confined_supporting_file_target(&directory, file_path)?;
    crate::catalog::refuse(skills_root, &[directory.clone(), target.clone()], None)?;
    match std::fs::symlink_metadata(&target) {
        Ok(metadata) if PathPolicy::metadata_is_link_or_reparse(&metadata) => {
            return Err(HermesError::Security(format!(
                "refusing symlink supporting file target '{}'",
                target.display()
            )));
        }
        Ok(metadata) if !metadata.is_file() => {
            return Err(HermesError::Security(format!(
                "supporting file target '{}' is not a regular file",
                target.display()
            )));
        }
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(HermesError::from(SkillError::NotFound(format!(
                "supporting file '{file_path}' not found in '{}'",
                directory.display()
            ))));
        }
        Err(error) => return Err(error.into()),
    }
    std::fs::remove_file(&target)?;

    let mut parent = target.parent();
    while let Some(candidate) = parent {
        if candidate == directory || !candidate.starts_with(&directory) {
            break;
        }
        match std::fs::symlink_metadata(candidate) {
            Ok(metadata)
                if metadata.is_dir() && !PathPolicy::metadata_is_link_or_reparse(&metadata) =>
            {
                if std::fs::remove_dir(candidate).is_err() {
                    break;
                }
            }
            _ => break,
        }
        parent = candidate.parent();
    }
    Ok(())
}

/// Allocate a clean snapshot directory directly below the skills root. The
/// name starts with the install-staging prefix so discovery ignores it.
#[cfg(any(not(unix), test))]
fn allocate_rollback_staging_dir(skills_root: &Path) -> Result<PathBuf, HermesError> {
    hermes_core::ensure_private_dir(skills_root)?;
    for _ in 0..1_024 {
        let sequence = PENDING_ROLLBACK_COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = skills_root.join(format!(
            "{PENDING_ROLLBACK_STAGING_PREFIX}{}-{sequence}",
            std::process::id()
        ));
        match std::fs::create_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error.into()),
        }
    }
    Err(HermesError::from(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "failed to allocate unique pending rollback staging directory",
    )))
}

/// Copy a skill directory tree byte-for-byte into a clean snapshot, refusing
/// symlinks, non-regular entries, and snapshot size/depth bombs.
#[cfg(any(not(unix), test))]
fn copy_snapshot_tree(
    source: &Path,
    destination: &Path,
    depth: usize,
    budget: &mut SnapshotBudget,
) -> Result<(), HermesError> {
    if depth > MAX_PENDING_ROLLBACK_DEPTH {
        return Err(HermesError::Validation(format!(
            "rollback snapshot exceeds the {MAX_PENDING_ROLLBACK_DEPTH}-level depth limit"
        )));
    }
    let metadata = std::fs::symlink_metadata(source)?;
    if PathPolicy::metadata_is_link_or_reparse(&metadata) || !metadata.is_dir() {
        return Err(HermesError::Security(format!(
            "refusing to snapshot non-directory skill path '{}'",
            source.display()
        )));
    }
    std::fs::create_dir(destination)?;

    let mut children = Vec::new();
    for entry in std::fs::read_dir(source)? {
        let entry = entry?;
        budget.entries = budget.entries.saturating_add(1);
        if budget.entries > MAX_PENDING_ROLLBACK_ENTRIES {
            return Err(HermesError::Validation(format!(
                "rollback snapshot exceeds the {MAX_PENDING_ROLLBACK_ENTRIES}-entry limit"
            )));
        }
        children.push(entry.path());
    }
    children.sort();

    for child in children {
        let metadata = std::fs::symlink_metadata(&child)?;
        let Some(name) = child.file_name() else {
            return Err(HermesError::Security(format!(
                "refusing snapshot entry without a file name: {}",
                child.display()
            )));
        };
        let target = destination.join(name);
        if PathPolicy::metadata_is_link_or_reparse(&metadata) {
            return Err(HermesError::Security(format!(
                "refusing to snapshot symlink '{}'",
                child.display()
            )));
        }
        if metadata.is_dir() {
            copy_snapshot_tree(&child, &target, depth + 1, budget)?;
        } else if metadata.is_file() {
            budget.bytes = budget.bytes.saturating_add(metadata.len());
            if budget.bytes > MAX_PENDING_ROLLBACK_BYTES {
                return Err(HermesError::Validation(format!(
                    "rollback snapshot exceeds the {MAX_PENDING_ROLLBACK_BYTES}-byte file limit"
                )));
            }
            std::fs::copy(&child, &target)?;
        } else {
            return Err(HermesError::Security(format!(
                "refusing to snapshot non-regular entry '{}'",
                child.display()
            )));
        }
    }
    Ok(())
}

/// Remove a rolled-back path without following a final symlink or reparse point.
#[cfg(any(not(unix), test))]
fn clear_rollback_target(path: &Path) -> Result<(), HermesError> {
    match std::fs::symlink_metadata(path) {
        Ok(metadata) => {
            if metadata.is_dir() && !PathPolicy::metadata_is_link_or_reparse(&metadata) {
                std::fs::remove_dir_all(path)?;
            } else {
                std::fs::remove_file(path)?;
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    Ok(())
}

/// Restore one touched skill directory: remove whatever the partially applied
/// record left behind, then copy a pre-existing directory back from its clean
/// snapshot (or leave a newly created directory absent).
#[cfg(any(not(unix), test))]
fn restore_rollback_entry(
    skills_root: &Path,
    canonical_root: &Path,
    entry: &PendingRollbackEntry,
) -> Result<(), HermesError> {
    let canonical_root = strip_windows_verbatim_drive(canonical_root);
    let configured_root = strip_windows_verbatim_drive(skills_root);
    let directory = confined_skill_directory(skills_root, &canonical_root, &entry.directory)?;
    clear_rollback_target(&directory)?;
    if !entry.existed {
        return Ok(());
    }
    let snapshot = entry.snapshot.as_deref().ok_or_else(|| {
        HermesError::Validation(format!(
            "pending rollback snapshot for '{}' is missing",
            entry.directory.display()
        ))
    })?;
    let parent = directory.parent().ok_or_else(|| {
        HermesError::Security(format!(
            "skill directory '{}' has no rollback parent",
            directory.display()
        ))
    })?;
    if parent != canonical_root.as_path() && parent != configured_root.as_path() {
        let _ = skills_relative_path(
            skills_root,
            &canonical_root,
            parent,
            "rollback parent directory",
        )?;
        hermes_core::ensure_private_dir(parent)?;
    }
    let directory = confined_skill_directory(skills_root, &canonical_root, &entry.directory)?;
    let mut budget = SnapshotBudget::default();
    copy_snapshot_tree(snapshot, &directory, 0, &mut budget)
}

/// Restore every touched skill directory, attempting all of them even when one
/// restore fails, and return a combined note on any incomplete rollback.
#[cfg(any(not(unix), test))]
fn rollback_touched_std(
    skills_root: &Path,
    canonical_root: &Path,
    touched: &[PendingRollbackEntry],
) -> Result<(), String> {
    let mut notes = Vec::new();
    for entry in touched {
        if let Err(error) = restore_rollback_entry(skills_root, canonical_root, entry) {
            notes.push(format!(
                "could not restore '{}': {error}",
                entry.directory.display()
            ));
        }
    }
    if notes.is_empty() {
        Ok(())
    } else {
        Err(notes.join("; "))
    }
}

/// Remove the pending rollback staging directory after proving every component
/// from the skills root down is still a real, non-symlink path. The staging
/// path may be spelled through either the configured or the canonical root;
/// the walk and the removal always use the canonical spelling.
#[cfg(any(not(unix), test))]
fn remove_rollback_staging(skills_root: &Path, staging: &Path) {
    let canonical_root = crate::registry::effective_root(skills_root);
    let configured_root = strip_windows_verbatim_drive(skills_root);
    let staging = strip_windows_verbatim_drive(staging);
    let Ok(relative) = staging
        .strip_prefix(&canonical_root)
        .or_else(|_| staging.strip_prefix(&configured_root))
    else {
        return;
    };
    if relative.as_os_str().is_empty() {
        return;
    }
    let mut current = canonical_root;
    for component in relative.components() {
        let Component::Normal(part) = component else {
            return;
        };
        current.push(part);
        match std::fs::symlink_metadata(&current) {
            Ok(metadata) if PathPolicy::metadata_is_link_or_reparse(&metadata) => return,
            Ok(_) => {}
            Err(_) => return,
        }
    }
    if let Ok(metadata) = std::fs::symlink_metadata(&current)
        && metadata.is_dir()
        && !PathPolicy::metadata_is_link_or_reparse(&metadata)
    {
        let _ = std::fs::remove_dir_all(&current);
    }
}

/// Apply a multi-operation record under a standard-library snapshot and
/// rollback: every touched skill directory is copied to a clean staging
/// directory inside the skills root before the first mutation, and a failure
/// restores each one (removing directories the record created) so a failed
/// approval never leaves partial writes behind.
#[cfg(any(not(unix), test))]
fn apply_with_std_rollback(
    manager: &SkillManager,
    operations: &[PlannedOp],
    restores: &BTreeSet<String>,
) -> Result<(), HermesError> {
    let skills_root = manager.skills_root().to_path_buf();
    hermes_core::ensure_private_dir(&skills_root)?;
    let canonical_root = canonical_skills_root(&skills_root)?;

    let mut directories: BTreeMap<PathBuf, bool> = BTreeMap::new();
    for operation in operations {
        let directory =
            confined_skill_directory(&skills_root, &canonical_root, operation.directory())?;
        if let PlannedOp::WriteFile { file_path, .. } | PlannedOp::RemoveFile { file_path, .. } =
            operation
        {
            // The document a restore writes back is validated as a skill
            // document, not routed through the supporting-file path that
            // refuses it.
            let restore_write =
                matches!(operation, PlannedOp::WriteFile { .. }) && file_path == SKILL_LABEL;
            if !restore_write {
                let _ = confined_supporting_file_target(&directory, file_path)?;
            }
        }
        let existed = match std::fs::symlink_metadata(&directory) {
            Ok(metadata) => {
                if PathPolicy::metadata_is_link_or_reparse(&metadata) || !metadata.is_dir() {
                    return Err(HermesError::Security(format!(
                        "rollback target '{}' is not a real skill directory",
                        directory.display()
                    )));
                }
                true
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
            Err(error) => return Err(error.into()),
        };
        directories.insert(directory, existed);
    }

    let staging = allocate_rollback_staging_dir(&canonical_root)?;
    let mut touched = Vec::with_capacity(directories.len());
    for (index, (directory, existed)) in directories.into_iter().enumerate() {
        let snapshot = if existed {
            let snapshot = staging.join(format!("snapshot-{index}"));
            let mut budget = SnapshotBudget::default();
            if let Err(error) = copy_snapshot_tree(&directory, &snapshot, 0, &mut budget) {
                remove_rollback_staging(&canonical_root, &staging);
                return Err(error);
            }
            Some(snapshot)
        } else {
            None
        };
        touched.push(PendingRollbackEntry {
            directory,
            existed,
            snapshot,
        });
    }

    let applied = (|| -> Result<(), HermesError> {
        for operation in operations {
            apply_planned(manager, operation, restores)?;
        }
        Ok(())
    })();
    if let Err(error) = applied {
        let rollback = rollback_touched_std(&skills_root, &canonical_root, &touched);
        remove_rollback_staging(&canonical_root, &staging);
        let message = match rollback {
            Ok(()) => format!("{error} - the approval was rolled back"),
            Err(note) => {
                format!("{error} - the approval failed and rollback was incomplete: {note}")
            }
        };
        return Err(HermesError::from(SkillError::Io(std::io::Error::other(
            message,
        ))));
    }
    remove_rollback_staging(&canonical_root, &staging);
    Ok(())
}

/// Use the standard-library rollback implementation on platforms without
/// descriptor-relative confinement.
#[cfg(not(unix))]
fn apply_with_rollback(
    manager: &SkillManager,
    operations: &[PlannedOp],
    restores: &BTreeSet<String>,
) -> Result<(), HermesError> {
    apply_with_std_rollback(manager, operations, restores)
}

/// Restore every touched skill directory to its pre-approval state:
/// directories the record created are removed, pre-existing ones are
/// restored from their snapshots. Failures are reported in the returned
/// note, never propagated over the approval's own failure.
#[cfg(unix)]
fn rollback_touched(skills_root: &Path, touched: &[TouchedSkillDir], staging: &Path) -> String {
    let mut notes: Vec<String> = Vec::new();
    for (index, entry) in touched.iter().enumerate() {
        if std::fs::symlink_metadata(&entry.directory).is_ok()
            && let Err(error) = crate::batch::remove_confined_tree(skills_root, &entry.directory)
        {
            notes.push(format!(
                "could not remove '{}' for rollback: {error}",
                entry.directory.display()
            ));
            continue;
        }
        if entry.existed {
            // A delete may have tidied the emptied category away; recreate
            // the parent so the snapshot has somewhere to restore into.
            if let Some(parent) = entry.directory.parent()
                && std::fs::symlink_metadata(parent).is_err()
            {
                let _ = hermes_core::ensure_private_dir(parent);
            }
            let snapshot = staging.join(format!("snapshot-{index}"));
            if let Err(error) = crate::batch::copy_tree(skills_root, &snapshot, &entry.directory) {
                notes.push(format!(
                    "could not restore '{}': {error}",
                    entry.directory.display()
                ));
            }
        }
    }
    if notes.is_empty() {
        "every touched skill directory was restored".to_owned()
    } else {
        notes.join("; ")
    }
}

/// Resolve a reference to a writable user skill, refusing read-only sources
/// exactly as the manager's mutators do.
fn resolved_user_record(manager: &SkillManager, name: &str) -> Result<SkillRecord, String> {
    let record = resolved_record(manager, name).map_err(|error| error.to_string())?;
    if record.source != SkillSource::UserHome {
        return Err(format!(
            "skill '{}' is read-only (source: {:?}); only user skills can be modified",
            record.name, record.source
        ));
    }
    Ok(record)
}

/// The directory a resolved skill lives in, as the mutation target for
/// snapshot and rollback bookkeeping.
fn planned_directory(record: &SkillRecord) -> Result<PathBuf, String> {
    skill_directory(record).ok_or_else(|| format!("skill '{}' has no skill directory", record.name))
}

/// Validate a complete `SKILL.md` replacement the way `SkillManager::rewrite`
/// refuses it: the document must parse, pass ingestion validation, and keep
/// the skill's name and category stable.
fn validate_rewrite(record: &SkillRecord, content: &str) -> Result<(), String> {
    frontmatter::validate_ingested_document(content).map_err(|error| error.to_string())?;
    let parsed = frontmatter::parse_skill_markdown(content).map_err(|error| error.to_string())?;
    frontmatter::validate_ingested_frontmatter(&parsed.frontmatter)
        .map_err(|error| error.to_string())?;
    if parsed.frontmatter.name != record.name {
        return Err(format!(
            "rewrite must not rename skill '{}' to '{}'",
            record.name, parsed.frontmatter.name
        ));
    }
    let new_category = category_dir_name(&parsed.frontmatter).map_err(|error| error.to_string())?;
    let old_category = record.category.as_deref().unwrap_or(DEFAULT_CATEGORY_DIR);
    if new_category != old_category {
        return Err(format!(
            "rewrite must not change category of skill '{}' from '{old_category}' to \
             '{new_category}'",
            record.name
        ));
    }
    Ok(())
}

fn required_content(payload: &PendingSkillOp) -> Result<&str, HermesError> {
    payload
        .content
        .as_deref()
        .filter(|content| !content.is_empty())
        .ok_or_else(|| HermesError::Validation("content is required for this operation".to_owned()))
}

fn required_file_path(payload: &PendingSkillOp) -> Result<&str, HermesError> {
    payload
        .file_path
        .as_deref()
        .filter(|path| !path.is_empty())
        .ok_or_else(|| {
            HermesError::Validation("file_path is required for this operation".to_owned())
        })
}

fn resolved_record(manager: &SkillManager, name: &str) -> Result<SkillRecord, HermesError> {
    find_skill(manager, name).ok_or_else(|| {
        HermesError::from(SkillError::NotFound(format!(
            "skill '{name}' not found in the writable user skills root"
        )))
    })
}

/// Apply one batch of skill operations, letting the named restores resolve
/// the orphan folders a `SKILL.md` write of this record brings back.
#[cfg(unix)]
fn run_batch_with_restores(
    manager: &SkillManager,
    operations: &[SkillBatchOp],
    restores: &BTreeSet<String>,
) -> Result<(), HermesError> {
    let outcome = manager.apply_batch_with_restores(operations, restores);
    if outcome.success {
        Ok(())
    } else {
        Err(HermesError::Validation(
            outcome
                .error
                .unwrap_or_else(|| "skill batch failed".to_owned()),
        ))
    }
}

/// Split an optional `category/name` qualification.
fn split_qualified(name: &str) -> (Option<&str>, &str) {
    match name.split_once('/') {
        Some((category, leaf)) if !category.is_empty() && !leaf.is_empty() => {
            (Some(category), leaf)
        }
        _ => (None, name),
    }
}

/// Clamp a rendered preview to the preview-length bound, marking truncation.
fn bound_preview_text(text: String) -> String {
    if text.chars().count() <= MAX_PENDING_PREVIEW_CHARS {
        return text;
    }
    let mut bounded: String = text.chars().take(MAX_PENDING_PREVIEW_CHARS).collect();
    bounded.push_str("\n(preview truncated at the length bound)");
    bounded
}

/// Split text into lines, keeping each line's terminator.
fn split_lines_keepends(text: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    for (index, ch) in text.char_indices() {
        if ch == '\n' {
            lines.push(&text[start..=index]);
            start = index + 1;
        }
    }
    if start < text.len() {
        lines.push(&text[start..]);
    }
    lines
}

fn common_prefix_len(old: &[&str], new: &[&str]) -> usize {
    old.iter()
        .zip(new.iter())
        .take_while(|(old_line, new_line)| old_line == new_line)
        .count()
}

fn common_suffix_len(old: &[&str], new: &[&str], prefix: usize) -> usize {
    let max = old.len().min(new.len()).saturating_sub(prefix);
    old.iter()
        .rev()
        .zip(new.iter().rev())
        .take(max)
        .take_while(|(old_line, new_line)| old_line == new_line)
        .count()
}

/// Format one `@@ -start,count +start,count @@` range the way unified diffs
/// do: a count of one is omitted, and an empty range addresses the line
/// before it.
fn format_range(start: usize, stop: usize) -> String {
    let beginning = start + 1;
    let length = stop - start;
    if length == 1 {
        return beginning.to_string();
    }
    if length == 0 {
        return format!("{},0", beginning.saturating_sub(1));
    }
    format!("{beginning},{length}")
}

/// Render a difflib-style unified diff between two documents, labeled
/// relatively to the skill directory, or "(no textual change)" when they are
/// byte-identical.
fn unified_diff(old: &str, new: &str, label: &str) -> String {
    let old_lines = split_lines_keepends(old);
    let new_lines = split_lines_keepends(new);
    let prefix = common_prefix_len(&old_lines, &new_lines);
    let suffix = common_suffix_len(&old_lines, &new_lines, prefix);
    let removed_end = old_lines.len() - suffix;
    let added_end = new_lines.len() - suffix;
    let removed = &old_lines[prefix..removed_end];
    let added = &new_lines[prefix..added_end];
    if removed.is_empty() && added.is_empty() {
        return "(no textual change)".to_owned();
    }
    let context_before = prefix.min(DIFF_CONTEXT_LINES);
    let context_after = suffix.min(DIFF_CONTEXT_LINES);
    let old_start = prefix - context_before;
    let new_start = prefix - context_before;
    let mut body = String::new();
    for line in &old_lines[old_start..prefix] {
        body.push(' ');
        body.push_str(line);
    }
    for line in removed {
        body.push('-');
        body.push_str(line);
    }
    for line in added {
        body.push('+');
        body.push_str(line);
    }
    for line in &new_lines[added_end..added_end + context_after] {
        body.push(' ');
        body.push_str(line);
    }
    format!(
        "--- a/{label}\n+++ b/{label}\n@@ -{} +{} @@\n{body}",
        format_range(old_start, removed_end + context_after),
        format_range(new_start, added_end + context_after)
    )
}

/// One pinned target of a staged skill write: the skill and file it would
/// replace, the file's version when the write was staged, and the anchor text
/// a targeted patch matches.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagedPin {
    /// Skill the pinned file belongs to.
    #[serde(default)]
    pub name: String,
    /// File path relative to the skill directory; empty names the whole skill
    /// folder a delete replaces.
    #[serde(default)]
    pub file: String,
    /// Version of the file when the write was staged.
    #[serde(default)]
    pub version: String,
    /// Anchor text of a targeted patch, when it carries one.
    #[serde(default)]
    pub old: Option<String>,
}

impl StagedPin {
    /// Bytes retained by every string field of this pin.
    fn retained_bytes(&self) -> usize {
        self.name
            .len()
            .saturating_add(self.file.len())
            .saturating_add(self.version.len())
            .saturating_add(self.old.as_deref().map_or(0, str::len))
    }
}

/// Version marker of a file a staged write would replace that does not exist.
const PIN_ABSENT: &str = "absent";
/// Version marker of a target that cannot be resolved the way the write would.
const PIN_INVALID: &str = "invalid";
/// Version marker of a skill folder too large to fingerprint whole.
const PIN_UNBOUNDED: &str = "unbounded";

/// Entries and depth bounds of the whole-folder fingerprint a delete pins.
const PIN_FOLDER_MAX_ENTRIES: usize = 4_096;
const PIN_FOLDER_MAX_DEPTH: usize = 16;
/// Largest single file read whole for the whole-folder fingerprint (256 KiB).
const PIN_FOLDER_MAX_FILE_BYTES: u64 = 256 * 1024;
/// Largest total bytes read for one whole-folder fingerprint (4 MiB).
const PIN_FOLDER_MAX_TOTAL_BYTES: u64 = 4 * 1024 * 1024;

/// Running bounds of one whole-folder fingerprint walk.
#[derive(Default)]
struct FolderWalk {
    /// Directory entries visited so far, whether or not they emitted a line.
    visited: usize,
    /// File bytes read so far across the whole walk.
    read_bytes: u64,
}

/// The file a staged operation changes; an empty string names the whole skill
/// folder a delete replaces, found the way the write finds it.
fn staged_op_file(op: &PendingSkillOp) -> String {
    match op.action {
        PendingAction::Delete => String::new(),
        // Batch nodes are flattened before pinning; only leaves reach here.
        PendingAction::Create | PendingAction::Edit | PendingAction::Batch => {
            SKILL_LABEL.to_owned()
        }
        PendingAction::Patch | PendingAction::WriteFile | PendingAction::RemoveFile => op
            .file_path
            .clone()
            .filter(|path| !path.is_empty())
            .unwrap_or_else(|| SKILL_LABEL.to_owned()),
    }
}

/// The skill and version a staged operation would replace, found the way the
/// write finds it: `(record, version)`. The record is `None` when the skill or
/// the file cannot be resolved the way the write would, so approval refuses a
/// write whose own read is already unresolvable.
///
/// An orphan folder a `write_file` of `SKILL.md` would restore is pinned the
/// same way: the files it already holds are versioned, so approval refuses
/// when one of them changed since staging.
fn staged_file_version(
    manager: &SkillManager,
    name: &str,
    file: &str,
) -> (Option<SkillRecord>, String) {
    if let Some(record) = find_skill(manager, name) {
        if file.is_empty() {
            let version = folder_version(record.path.parent());
            return (Some(record), version);
        }
        return match manager.read_skill_file(&record, file) {
            Ok(Some(text)) => (Some(record), Redactor::sha256_hex(text.as_bytes())),
            Ok(None) => (Some(record), PIN_ABSENT.to_owned()),
            Err(_) => (None, PIN_INVALID.to_owned()),
        };
    }
    match crate::batch::find_orphan_skill_dir(manager.skills_root(), name) {
        Ok(Some(directory)) => {
            if file.is_empty() {
                (None, folder_version(Some(&directory)))
            } else {
                match read_orphan_supporting_file(&directory, file) {
                    Ok(Some(text)) => (None, Redactor::sha256_hex(text.as_bytes())),
                    Ok(None) => (None, PIN_ABSENT.to_owned()),
                    Err(_) => (None, PIN_INVALID.to_owned()),
                }
            }
        }
        // Missing or ambiguous: the approval's own resolution refuses it.
        _ => (None, PIN_ABSENT.to_owned()),
    }
}

/// Bounded read of one supporting file of an orphan folder, for pinning.
fn read_orphan_supporting_file(
    directory: &Path,
    file: &str,
) -> hermes_core::HermesResult<Option<String>> {
    let relative = Path::new(file);
    if relative.is_absolute()
        || relative
            .components()
            .any(|component| !matches!(component, Component::Normal(_)))
    {
        return Err(hermes_core::HermesError::from(SkillError::Security(
            format!("refusing unsafe skill file path: {file}"),
        )));
    }
    let target = directory.join(relative);
    let handle = match File::open(&target) {
        Ok(handle) => handle,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let bytes =
        crate::registry::read_bounded_file(&handle, &target, FILE_CACHE_MAX_DOCUMENT_BYTES)?;
    String::from_utf8(bytes).map(Some).map_err(|_| {
        HermesError::from(SkillError::Validation(format!(
            "skill file '{}' is not valid UTF-8",
            target.display()
        )))
    })
}

/// Version of a whole skill folder: a digest over every regular file below it,
/// so approval refuses a delete when anything in the folder changed since
/// staging. Helper-script caches are not edits and are left out.
fn folder_version(directory: Option<&Path>) -> String {
    let Some(directory) = directory else {
        return PIN_ABSENT.to_owned();
    };
    let mut lines = Vec::new();
    let mut walk = FolderWalk::default();
    if collect_folder_lines(directory, directory, 0, &mut lines, &mut walk).is_none() {
        return PIN_UNBOUNDED.to_owned();
    }
    lines.sort();
    Redactor::sha256_hex(lines.join("\n").as_bytes())
}

/// Collect one `relative version` line per regular file below `directory`.
///
/// Returns `None` when the walk exceeds its bounds or the folder itself
/// cannot be read; a single unreadable entry is marked in place instead, so a
/// change between staging and approval still shows. Every directory entry
/// counts against the entry cap whether or not it emits a line, so a tree of
/// empty directories cannot walk past it, and every file read is bounded per
/// file and in total, so an oversized tree is refused as unbounded instead of
/// read whole.
fn collect_folder_lines(
    root: &Path,
    directory: &Path,
    depth: usize,
    lines: &mut Vec<String>,
    walk: &mut FolderWalk,
) -> Option<()> {
    if depth > PIN_FOLDER_MAX_DEPTH {
        return None;
    }
    let entries = std::fs::read_dir(directory).ok()?;
    for entry in entries {
        walk.visited = walk.visited.saturating_add(1);
        if walk.visited > PIN_FOLDER_MAX_ENTRIES {
            return None;
        }
        let Ok(entry) = entry else {
            continue;
        };
        let path = entry.path();
        let Ok(metadata) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        let Ok(relative) = path.strip_prefix(root) else {
            continue;
        };
        if relative
            .components()
            .any(|component| component.as_os_str() == "__pycache__")
        {
            continue;
        }
        if metadata.file_type().is_symlink() {
            // The target is part of the fingerprint, so retargeting a link is
            // a change of the folder even when every file behind it is not.
            let target = std::fs::read_link(&path).map_or_else(
                |_| "unreadable".to_owned(),
                |target| target.display().to_string(),
            );
            lines.push(format!("{} link {}", relative.display(), target));
        } else if metadata.is_dir() {
            collect_folder_lines(root, &path, depth.saturating_add(1), lines, walk)?;
        } else if metadata.is_file() {
            match bounded_file_digest(&path, walk) {
                FileDigest::Digest(digest) => {
                    lines.push(format!("{} {}", relative.display(), digest));
                }
                FileDigest::Unreadable => {
                    lines.push(format!("{} unreadable", relative.display()));
                }
                // The file was not fingerprinted whole, so the folder has no
                // stable version: refuse the walk.
                FileDigest::Unbounded => return None,
            }
        }
    }
    Some(())
}

/// Outcome of one bounded file read inside a folder fingerprint walk.
enum FileDigest {
    /// The file was read whole within the caps and hashed.
    Digest(String),
    /// The file could not be read; it is marked in place.
    Unreadable,
    /// The read passed the per-file or the total cap.
    Unbounded,
}

/// Digest of at most [`PIN_FOLDER_MAX_FILE_BYTES`] bytes of `path`, charged
/// against the walk's total byte cap. The file is never read unbounded.
fn bounded_file_digest(path: &Path, walk: &mut FolderWalk) -> FileDigest {
    let Ok(file) = File::open(path) else {
        return FileDigest::Unreadable;
    };
    let mut bytes = Vec::new();
    let limit = PIN_FOLDER_MAX_FILE_BYTES.saturating_add(1);
    if file.take(limit).read_to_end(&mut bytes).is_err() {
        return FileDigest::Unreadable;
    }
    let read = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    if read > PIN_FOLDER_MAX_FILE_BYTES {
        return FileDigest::Unbounded;
    }
    walk.read_bytes = walk.read_bytes.saturating_add(read);
    if walk.read_bytes > PIN_FOLDER_MAX_TOTAL_BYTES {
        return FileDigest::Unbounded;
    }
    FileDigest::Digest(Redactor::sha256_hex(&bytes))
}

/// Whether a targeted patch's anchor text is still in the file it pins, word
/// for word: such a patch keeps everything around its span, so it stays good
/// even when the file changed elsewhere.
fn still_has_anchor(
    manager: &SkillManager,
    record: Option<&SkillRecord>,
    file: &str,
    old: Option<&str>,
) -> bool {
    let (Some(record), Some(old)) = (record, old) else {
        return false;
    };
    if old.is_empty() || file.is_empty() {
        return false;
    }
    manager
        .read_skill_file(record, file)
        .ok()
        .flatten()
        .is_some_and(|text| text.contains(old))
}

/// Record on a skill write about to be staged the version of every file it
/// would change, so approval can tell a newer edit from the text the proposal
/// was written against. A nested batch is flattened first, and an operation
/// with no resolvable name is skipped: the write itself refuses malformed
/// arguments on approval.
pub fn pin_staged_targets(manager: &SkillManager, payload: &mut PendingSkillOp) {
    let top_name = payload.name.clone();
    let mut pins = Vec::new();
    {
        let mut flattened: Vec<(&PendingSkillOp, &str)> = Vec::new();
        flattened_operations(payload, 0, &mut flattened);
        for (op, container) in flattened {
            let name = [op.name.as_str(), container, top_name.as_str()]
                .into_iter()
                .find(|candidate| !candidate.is_empty());
            let Some(name) = name else {
                continue;
            };
            let file = staged_op_file(op);
            let version = staged_file_version(manager, name, &file).1;
            pins.push(StagedPin {
                name: name.to_owned(),
                file,
                version,
                old: op.old_string.clone(),
            });
        }
    }
    payload.replaces = Some(pins);
}

/// The files a staged write would change that are no longer as they were when
/// it was staged, as sorted, deduplicated `skill/file` labels. A targeted
/// patch whose text is still there word for word stays good, so several small
/// approvals apply one after another. A record staged before pinning has
/// nothing to compare and replays as it always did.
#[must_use]
pub fn changed_since_staged(manager: &SkillManager, payload: &PendingSkillOp) -> Vec<String> {
    let mut changed = BTreeSet::new();
    for pin in payload.replaces.iter().flatten() {
        let (record, version) = staged_file_version(manager, &pin.name, &pin.file);
        let anchor_still_there = record.is_some()
            && !pin.file.is_empty()
            && still_has_anchor(manager, record.as_ref(), &pin.file, pin.old.as_deref());
        // Fail closed: a pin or a live target that cannot be resolved the way
        // the write would is never "unchanged" - not even when both sides
        // carry the same marker - so an unreadable target or a folder too
        // large to fingerprint refuses the approval instead of passing it.
        let unresolvable = matches!(pin.version.as_str(), PIN_INVALID | PIN_UNBOUNDED)
            || matches!(version.as_str(), PIN_INVALID | PIN_UNBOUNDED);
        if unresolvable || (version != pin.version && !anchor_still_there) {
            changed.insert(
                format!("{}/{}", pin.name, pin.file)
                    .trim_end_matches('/')
                    .to_owned(),
            );
        }
    }
    changed.into_iter().collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::{Path, PathBuf};

    use hermes_core::HermesHome;
    use tempfile::tempdir;

    use super::*;

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    const TOP_LEVEL_BEFORE: &str =
        "---\nname: top-level\ndescription: Top-level fixture.\n---\n# Top level\noriginal body\n";
    const TOP_LEVEL_AFTER: &str =
        "---\nname: top-level\ndescription: Top-level fixture.\n---\n# Top level\nrewritten body\n";
    const CATEGORIZED_BEFORE: &str = "---\nname: categorized\ndescription: Categorized fixture.\ncategory: work\n---\n# Categorized\noriginal body\n";
    const CATEGORIZED_AFTER: &str = "---\nname: categorized\ndescription: Categorized fixture.\ncategory: work\n---\n# Categorized\nrewritten body\n";

    fn write_skill(directory: &Path, document: &str) -> std::io::Result<()> {
        fs::create_dir_all(directory)?;
        fs::write(directory.join(SKILL_LABEL), document)
    }

    fn directory_files(root: &Path) -> std::io::Result<BTreeMap<PathBuf, Vec<u8>>> {
        let mut files = BTreeMap::new();
        let mut pending = vec![root.to_path_buf()];
        while let Some(directory) = pending.pop() {
            for entry in fs::read_dir(directory)? {
                let entry = entry?;
                let path = entry.path();
                if entry.file_type()?.is_dir() {
                    pending.push(path);
                } else {
                    files.insert(path.clone(), fs::read(&path)?);
                }
            }
        }
        Ok(files)
    }

    fn fresh_frontmatter() -> crate::frontmatter::SkillFrontmatter {
        crate::frontmatter::SkillFrontmatter {
            name: "fresh".to_owned(),
            description: "Fresh fixture.".to_owned(),
            category: Some("custom".to_owned()),
            ..Default::default()
        }
    }

    #[test]
    fn stale_patch_preview_tracks_the_same_file_across_dot_paths() {
        let home = tempdir().unwrap();
        let hermes = HermesHome::new(home.path(), "default").unwrap();
        let manager = SkillManager::new(&hermes, Vec::new());
        let lesson = "- Run the smoke tests with a 30 second timeout on the api service.";
        let sibling = "- Run the smoke tests with a 90 second timeout on the web service.";
        let label = "references/build.md";
        let payload = PendingSkillOp::new(PendingAction::Batch, "").with_operations(vec![
            PendingSkillOp::new(PendingAction::WriteFile, "probe")
                .with_file_path(label)
                .with_file_content(format!("{lesson}\n{sibling}\n")),
            PendingSkillOp::new(PendingAction::Patch, "probe")
                .with_file_path(label)
                .with_replacement(lesson, "- Run CI."),
            PendingSkillOp::new(PendingAction::Patch, "probe")
                .with_file_path(format!("./{label}"))
                .with_replacement(lesson, "- Use a separate terminal."),
        ]);
        let preview = batch_pending_diff(Some(&manager), &payload, &mut BTreeMap::new(), 0);
        assert!(
            preview.contains("patch would fail: old_string is text"),
            "{preview}"
        );
    }

    #[test]
    fn batch_preview_follows_a_transferred_display_name() {
        let home = tempdir().unwrap();
        let hermes = HermesHome::new(home.path(), "default").unwrap();
        let manager = SkillManager::new(&hermes, Vec::new());
        let skills_root = manager.skills_root().to_path_buf();
        let lesson = "- Run the smoke tests with a 30 second timeout on the api service.";
        let sibling = "- Run the smoke tests with a 90 second timeout on the web service.";
        for (folder, display) in [("alpha", "oldalias"), ("beta", "beta")] {
            write_skill(
                &skills_root.join(folder),
                &format!("---\nname: {display}\ndescription: fixture\n---\n{lesson}\n{sibling}\n"),
            )
            .unwrap();
        }
        let operations = vec![
            PendingSkillOp::new(PendingAction::Patch, "alpha")
                .with_replacement(lesson, "- Use CI."),
            PendingSkillOp::new(PendingAction::Patch, "alpha")
                .with_replacement("name: oldalias", "name: freshalias"),
            PendingSkillOp::new(PendingAction::Patch, "beta")
                .with_replacement("name: beta", "name: oldalias"),
            PendingSkillOp::new(PendingAction::Patch, "oldalias")
                .with_replacement(lesson, "- Run locally."),
        ];
        let payload = PendingSkillOp::new(PendingAction::Batch, "").with_operations(operations);
        let preview = batch_pending_diff(Some(&manager), &payload, &mut BTreeMap::new(), 0);
        assert!(!preview.contains("patch would fail"), "{preview}");
        assert!(preview.contains("+- Run locally."), "{preview}");
    }

    #[test]
    fn std_rollback_restores_top_level_and_categorized_skills() -> TestResult {
        let home = tempdir()?;
        let hermes = HermesHome::new(home.path(), "default")?;
        let manager = SkillManager::new(&hermes, Vec::new());
        let skills_root = manager.skills_root().to_path_buf();
        let top_level_dir = skills_root.join("top-level");
        let categorized_dir = skills_root.join("work").join("categorized");
        let created_dir = skills_root.join("custom").join("fresh");

        write_skill(&top_level_dir, TOP_LEVEL_BEFORE)?;
        write_skill(&categorized_dir, CATEGORIZED_BEFORE)?;
        fs::write(
            top_level_dir.join("reference.txt"),
            b"top-level reference\n",
        )?;
        fs::create_dir_all(top_level_dir.join("notes"))?;
        fs::write(top_level_dir.join("notes/deep.txt"), b"nested note\n")?;
        fs::write(
            categorized_dir.join("reference.txt"),
            b"categorized reference\n",
        )?;
        let top_level_before = directory_files(&top_level_dir)?;
        let categorized_before = directory_files(&categorized_dir)?;

        let operations = vec![
            PlannedOp::Rewrite {
                name: "top-level".to_owned(),
                content: TOP_LEVEL_AFTER.to_owned(),
                directory: top_level_dir.clone(),
            },
            PlannedOp::Rewrite {
                name: "categorized".to_owned(),
                content: CATEGORIZED_AFTER.to_owned(),
                directory: categorized_dir.clone(),
            },
            PlannedOp::Create {
                frontmatter: fresh_frontmatter(),
                body: "fresh body\n".to_owned(),
                directory: created_dir.clone(),
            },
            PlannedOp::Rewrite {
                name: "top-level".to_owned(),
                content: "not a skill document".to_owned(),
                directory: top_level_dir.clone(),
            },
        ];

        let error = apply_with_std_rollback(&manager, &operations, &BTreeSet::new())
            .expect_err("the final rewrite must fail and force a rollback");
        assert!(error.to_string().contains("rolled back"), "{error}");
        assert_eq!(directory_files(&top_level_dir)?, top_level_before);
        assert_eq!(directory_files(&categorized_dir)?, categorized_before);
        assert!(
            !created_dir.exists(),
            "newly created skill directory survived rollback"
        );

        let canonical_root = canonical_skills_root(&skills_root)?;
        for root in [&skills_root, &canonical_root] {
            for entry in fs::read_dir(root)? {
                let entry = entry?;
                assert!(
                    !entry
                        .file_name()
                        .to_string_lossy()
                        .starts_with(PENDING_ROLLBACK_STAGING_PREFIX),
                    "rollback staging was not cleaned up: {}",
                    entry.path().display()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn std_supporting_files_confine_writes_and_tidy_empty_parents() -> TestResult {
        let home = tempdir()?;
        let hermes = HermesHome::new(home.path(), "default")?;
        let manager = SkillManager::new(&hermes, Vec::new());
        let skills_root = manager.skills_root().to_path_buf();
        let directory = skills_root.join("standard-files");
        write_skill(
            &directory,
            "---\nname: standard-files\ndescription: Standard files fixture.\n---\n# Standard files\n",
        )?;

        let nested_file = directory.join("references/generated/note.txt");
        write_supporting_file_std(
            &skills_root,
            &directory,
            "references/generated/note.txt",
            "nested supporting file\n",
        )?;
        assert_eq!(
            fs::read_to_string(&nested_file)?,
            "nested supporting file\n"
        );
        remove_supporting_file_std(&skills_root, &directory, "references/generated/note.txt")?;
        assert!(!nested_file.exists());
        assert!(!directory.join("references").exists());
        assert!(directory.is_dir());
        assert!(directory.join(SKILL_LABEL).is_file());

        for path in [
            SKILL_LABEL,
            "skill.md",
            "references/SKILL.md",
            crate::catalog::MARKER_FILE,
            ".HERMES-CATALOG.JSON",
            "references/.hermes-catalog.json",
        ] {
            assert!(
                write_supporting_file_std(&skills_root, &directory, path, "refused").is_err(),
                "accepted protected write path {path}"
            );
            assert!(
                remove_supporting_file_std(&skills_root, &directory, path).is_err(),
                "accepted protected removal path {path}"
            );
        }
        for path in ["../outside.txt", "references/../../outside.txt"] {
            assert!(
                write_supporting_file_std(&skills_root, &directory, path, "refused").is_err(),
                "accepted traversal write path {path}"
            );
            assert!(
                remove_supporting_file_std(&skills_root, &directory, path).is_err(),
                "accepted traversal removal path {path}"
            );
        }

        let oversized = "x".repeat(MAX_PENDING_OP_BYTES + 1);
        assert!(
            write_supporting_file_std(&skills_root, &directory, "bounded.txt", &oversized).is_err()
        );
        assert!(!directory.join("bounded.txt").exists());
        let missing = remove_supporting_file_std(&skills_root, &directory, "missing.txt")
            .expect_err("removing an absent supporting file must fail");
        assert!(matches!(missing, HermesError::NotFound(_)));

        fs::create_dir(directory.join("directory-target"))?;
        assert!(
            write_supporting_file_std(&skills_root, &directory, "directory-target", "refused",)
                .is_err()
        );
        assert!(remove_supporting_file_std(&skills_root, &directory, "directory-target").is_err());
        assert!(directory.join("directory-target").is_dir());

        assert_eq!(
            fs::read_to_string(directory.join(SKILL_LABEL))?,
            "---\nname: standard-files\ndescription: Standard files fixture.\n---\n# Standard files\n"
        );
        Ok(())
    }

    #[test]
    fn std_supporting_files_reject_win32_aliases() -> TestResult {
        let home = tempdir()?;
        let hermes = HermesHome::new(home.path(), "default")?;
        let manager = SkillManager::new(&hermes, Vec::new());
        let skills_root = manager.skills_root().to_path_buf();
        let directory = skills_root.join("aliased-files");
        write_skill(
            &directory,
            "---\nname: aliased-files\ndescription: Alias fixture.\n---\n# Aliased files\n",
        )?;

        #[allow(clippy::unicode_not_nfc)]
        let paths = [
            "SKILL.md.",
            "SKILL.md ",
            "SKILL~1.md",
            ".hermes-catalog.json.",
            "notes:stream",
            "S\u{212A}ILL.md",
            "absent/SKILL.md",
        ];
        for path in paths {
            assert!(
                write_supporting_file_std(&skills_root, &directory, path, "refused").is_err(),
                "accepted aliased write path {path}"
            );
            assert!(
                remove_supporting_file_std(&skills_root, &directory, path).is_err(),
                "accepted aliased removal path {path}"
            );
        }
        let entries = fs::read_dir(&directory)?.collect::<Result<Vec<_>, _>>()?;
        assert_eq!(entries.len(), 1, "alias probes changed the directory");
        let entry = entries.first().ok_or("aliased directory is empty")?;
        let file_name = entry.file_name();
        assert_eq!(file_name.as_os_str(), std::ffi::OsStr::new(SKILL_LABEL));
        assert_eq!(
            fs::read_to_string(directory.join(SKILL_LABEL))?,
            "---\nname: aliased-files\ndescription: Alias fixture.\n---\n# Aliased files\n"
        );
        Ok(())
    }

    #[test]
    fn std_supporting_files_require_directories_and_honor_catalog_policy() -> TestResult {
        let home = tempdir()?;
        let hermes = HermesHome::new(home.path(), "default")?;
        let manager = SkillManager::new(&hermes, Vec::new());
        let skills_root = manager.skills_root().to_path_buf();
        fs::create_dir_all(&skills_root)?;
        let missing = skills_root.join("missing");
        let write_error = write_supporting_file_std(&skills_root, &missing, "note.txt", "refused")
            .expect_err("a missing skill directory must refuse writes");
        assert!(matches!(write_error, HermesError::NotFound(_)));
        let remove_error = remove_supporting_file_std(&skills_root, &missing, "note.txt")
            .expect_err("a missing skill directory must refuse removals");
        assert!(matches!(remove_error, HermesError::NotFound(_)));
        assert!(!missing.exists(), "an orphan skill directory was created");

        let directory = skills_root.join("managed");
        write_skill(
            &directory,
            "---\nname: managed\ndescription: Managed fixture.\n---\n# Managed\n",
        )?;
        fs::write(directory.join("note.txt"), "unchanged")?;
        fs::write(
            directory.join(crate::catalog::MARKER_FILE),
            "{\"schema_version\":1,\"plugin_id\":\"fixture\",\"identifier\":\"fixture:managed\",\"source\":\"fixture\",\"local_edits\":\"refuse\"}",
        )?;
        let write_error =
            write_supporting_file_std(&skills_root, &directory, "note.txt", "changed")
                .expect_err("provider policy must refuse writes");
        assert!(write_error.to_string().contains("refuses local writes"));
        let remove_error = remove_supporting_file_std(&skills_root, &directory, "note.txt")
            .expect_err("provider policy must refuse removals");
        assert!(remove_error.to_string().contains("refuses local writes"));
        assert_eq!(fs::read_to_string(directory.join("note.txt"))?, "unchanged");
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn std_supporting_files_refuse_symlink_targets_and_ancestors() -> TestResult {
        let home = tempdir()?;
        let hermes = HermesHome::new(home.path(), "default")?;
        let manager = SkillManager::new(&hermes, Vec::new());
        let skills_root = manager.skills_root().to_path_buf();
        let directory = skills_root.join("symlink-files");
        write_skill(
            &directory,
            "---\nname: symlink-files\ndescription: Symlink fixture.\n---\n# Symlink files\n",
        )?;
        let outside = home.path().join("outside-std-supporting-files");
        fs::create_dir(&outside)?;
        std::os::unix::fs::symlink(&outside, directory.join("linked"))?;
        assert!(
            write_supporting_file_std(&skills_root, &directory, "linked/escape.txt", "refused")
                .is_err()
        );
        assert!(remove_supporting_file_std(&skills_root, &directory, "linked/escape.txt").is_err());
        assert!(!outside.join("escape.txt").exists());

        let outside_file = outside.join("existing.txt");
        fs::write(&outside_file, "unchanged\n")?;
        std::os::unix::fs::symlink(&outside_file, directory.join("alias.txt"))?;
        assert!(
            write_supporting_file_std(&skills_root, &directory, "alias.txt", "refused").is_err()
        );
        assert!(remove_supporting_file_std(&skills_root, &directory, "alias.txt").is_err());
        assert_eq!(fs::read_to_string(outside_file)?, "unchanged\n");
        Ok(())
    }

    #[test]
    fn std_rollback_restores_write_file_when_a_later_operation_fails() -> TestResult {
        let home = tempdir()?;
        let hermes = HermesHome::new(home.path(), "default")?;
        let manager = SkillManager::new(&hermes, Vec::new());
        let skills_root = manager.skills_root().to_path_buf();
        let directory = skills_root.join("top-level");
        write_skill(&directory, TOP_LEVEL_BEFORE)?;
        let supporting_file = directory.join("created-before-rollback.txt");
        let operations = vec![
            PlannedOp::WriteFile {
                name: "top-level".to_owned(),
                file_path: "created-before-rollback.txt".to_owned(),
                file_content: "created before failure\n".to_owned(),
                directory: directory.clone(),
            },
            PlannedOp::Delete {
                name: "rollback-stop".to_owned(),
                absorbed_into: None,
                directory: directory.clone(),
                content_sha256: String::new(),
            },
        ];

        let error = apply_with_std_rollback(&manager, &operations, &BTreeSet::new())
            .expect_err("the missing deletion target must force a rollback");
        let message = error.to_string();
        assert!(message.contains("rollback-stop"), "{message}");
        assert!(message.contains("rolled back"), "{message}");
        assert!(!supporting_file.exists());
        assert_eq!(
            fs::read_to_string(directory.join(SKILL_LABEL))?,
            TOP_LEVEL_BEFORE
        );
        Ok(())
    }

    #[test]
    fn skills_relative_path_normalizes_verbatim_drive_prefixes_and_rejects_escapes() -> TestResult {
        // Model Windows 8.3 configured roots, `\\?\C:\...` canonical roots,
        // and stripped `C:\...` discovery paths cleanly on every platform.
        let configured = Path::new(r"C:\hermes-short-home/skills");
        let verbatim_canonical = Path::new(r"\\?\C:\hermes-long-home/skills");
        let discovered_dir = Path::new(r"C:\hermes-long-home/skills/custom/probe");
        let verbatim_dir = Path::new(r"\\?\C:\hermes-long-home/skills/custom/probe");
        let configured_dir = Path::new(r"C:\hermes-short-home/skills/custom/probe");

        let expected = Path::new("custom").join("probe");
        assert_eq!(
            skills_relative_path(configured, verbatim_canonical, discovered_dir, "skill")?,
            expected
        );
        assert_eq!(
            skills_relative_path(configured, verbatim_canonical, verbatim_dir, "skill")?,
            expected
        );
        assert_eq!(
            skills_relative_path(configured, verbatim_canonical, configured_dir, "skill")?,
            expected
        );

        // The root itself, traversal segments, and non-drive verbatim
        // namespaces remain strictly rejected.
        assert!(
            skills_relative_path(configured, verbatim_canonical, verbatim_canonical, "skill")
                .is_err()
        );
        assert!(
            skills_relative_path(
                configured,
                verbatim_canonical,
                Path::new(r"\\?\C:\hermes-long-home/skills/custom/../escape"),
                "skill"
            )
            .is_err()
        );
        for non_drive in [
            r"\\?\UNC\server\share/custom/probe",
            r"\\?\GLOBALROOT\Device\HarddiskVolume1/custom/probe",
        ] {
            assert!(
                skills_relative_path(
                    configured,
                    verbatim_canonical,
                    Path::new(non_drive),
                    "skill"
                )
                .is_err(),
                "non-drive verbatim path must be rejected: {non_drive}"
            );
        }
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn std_rollback_and_supporting_files_accept_discovered_paths_under_aliased_root() -> TestResult
    {
        let real_parent = tempdir()?;
        let real_home = real_parent.path().join("home");
        fs::create_dir_all(&real_home)?;
        let alias_root = tempdir()?;
        let alias_parent = alias_root.path().join("alias-parent");
        std::os::unix::fs::symlink(real_parent.path(), &alias_parent)?;
        let alias_home = alias_parent.join("home");

        let hermes = HermesHome::new(&alias_home, "default")?;
        let manager = SkillManager::new(&hermes, Vec::new());
        let skills_root = manager.skills_root().to_path_buf();
        write_skill(&skills_root.join("custom/top-level"), TOP_LEVEL_BEFORE)?;

        let discovered = manager
            .find("top-level")?
            .ok_or("discovered skill missing")?;
        let discovered_dir = planned_directory(&discovered)?;
        let canonical_root = canonical_skills_root(&skills_root)?;
        assert_ne!(skills_root, canonical_root);
        assert!(discovered_dir.starts_with(&canonical_root));

        write_supporting_file_std(
            &skills_root,
            &discovered_dir,
            "references/api.md",
            "new api\n",
        )?;
        assert_eq!(
            fs::read_to_string(discovered_dir.join("references/api.md"))?,
            "new api\n"
        );
        remove_supporting_file_std(&skills_root, &discovered_dir, "references/api.md")?;
        assert!(!discovered_dir.join("references").exists());

        let operations = vec![
            PlannedOp::Rewrite {
                name: "top-level".to_owned(),
                content: TOP_LEVEL_AFTER.to_owned(),
                directory: discovered_dir.clone(),
            },
            PlannedOp::WriteFile {
                name: "top-level".to_owned(),
                file_path: "notes/extra.md".to_owned(),
                file_content: "rolled back\n".to_owned(),
                directory: discovered_dir.clone(),
            },
            PlannedOp::Delete {
                name: "missing-stop".to_owned(),
                absorbed_into: None,
                directory: discovered_dir.clone(),
                content_sha256: String::new(),
            },
        ];
        // `ensure_private_dir` refuses symlinked ancestors on Unix; verify
        // rollback fails closed on the symlinked home, then verify full
        // std-rollback execution against the real (non-symlink) home using
        // canonical discovered paths.
        let symlink_error = apply_with_std_rollback(&manager, &operations, &BTreeSet::new())
            .expect_err("symlinked home ancestor must fail closed");
        assert!(
            symlink_error
                .to_string()
                .contains("refusing symlink state directory"),
            "{symlink_error}"
        );

        let real_hermes = HermesHome::new(&real_home, "default")?;
        let real_manager = SkillManager::new(&real_hermes, Vec::new());
        let error = apply_with_std_rollback(&real_manager, &operations, &BTreeSet::new())
            .expect_err("the failing delete must force rollback");
        assert!(error.to_string().contains("rolled back"), "{error}");
        assert!(!discovered_dir.join("notes/extra.md").exists());
        assert_eq!(
            fs::read_to_string(discovered_dir.join(SKILL_LABEL))?,
            TOP_LEVEL_BEFORE
        );
        Ok(())
    }

    fn pin_fixture() -> (tempfile::TempDir, SkillManager) {
        let home = tempdir().unwrap();
        let hermes = HermesHome::new(home.path(), "default").unwrap();
        let manager = SkillManager::new(&hermes, Vec::new());
        write_skill(
            &manager.skills_root().join("probe"),
            "---\nname: probe\ndescription: Probe fixture.\n---\n# Probe\nalpha\n",
        )
        .unwrap();
        (home, manager)
    }

    fn probe_digest(manager: &SkillManager) -> String {
        let document =
            fs::read_to_string(manager.skills_root().join("probe").join(SKILL_LABEL)).unwrap();
        Redactor::sha256_hex(document.as_bytes())
    }

    #[test]
    fn pinning_records_the_version_of_every_file_a_write_would_replace() {
        let (_home, manager) = pin_fixture();
        let mut payload =
            PendingSkillOp::new(PendingAction::Patch, "probe").with_replacement("alpha", "beta");
        pin_staged_targets(&manager, &mut payload);
        let pins = payload.replaces.clone().unwrap();
        assert_eq!(pins.len(), 1, "{pins:?}");
        assert_eq!(pins[0].name, "probe");
        assert_eq!(pins[0].file, SKILL_LABEL);
        assert_eq!(pins[0].old.as_deref(), Some("alpha"));
        assert_eq!(pins[0].version, probe_digest(&manager));
        assert_eq!(
            changed_since_staged(&manager, &payload),
            Vec::<String>::new()
        );
    }

    #[test]
    fn an_edit_made_after_staging_refuses_the_approval_and_keeps_the_record() {
        let (_home, manager) = pin_fixture();
        let mut store = SkillPendingStore::new();
        let id = store
            .stage_with_pins(
                &manager,
                PendingSkillOp::new(PendingAction::Patch, "probe")
                    .with_replacement("alpha", "beta"),
            )
            .unwrap();

        // Someone edits the skill after the write was staged, and the text the
        // patch was written against is gone.
        let record = manager.find("probe").unwrap().unwrap();
        manager
            .rewrite(
                record.name.as_str(),
                "---\nname: probe\ndescription: Probe fixture.\n---\n# Probe\nzeta\n",
            )
            .unwrap();

        let outcome = store.approve(&manager, &id).unwrap();
        assert!(!outcome.success, "{outcome:?}");
        let error = outcome.error.unwrap_or_default();
        assert!(
            error.contains("changed after this write was proposed"),
            "{error}"
        );
        assert!(error.contains("probe/SKILL.md"), "{error}");
        // The record stays pending for a fresh review, and the newer edit is
        // the text on disk.
        assert!(store.get_pending(&id).is_some());
        assert_eq!(
            fs::read_to_string(manager.skills_root().join("probe").join(SKILL_LABEL)).unwrap(),
            "---\nname: probe\ndescription: Probe fixture.\n---\n# Probe\nzeta\n"
        );
    }

    #[test]
    fn a_targeted_patch_whose_text_is_still_there_applies_after_an_unrelated_edit() {
        let (_home, manager) = pin_fixture();
        let mut store = SkillPendingStore::new();
        let id = store
            .stage_with_pins(
                &manager,
                PendingSkillOp::new(PendingAction::Patch, "probe")
                    .with_replacement("alpha", "beta"),
            )
            .unwrap();

        // An edit elsewhere in the document: the anchor is still there word
        // for word, so the small patch keeps everything around its span and
        // applies.
        let record = manager.find("probe").unwrap().unwrap();
        manager
            .rewrite(
                record.name.as_str(),
                "---\nname: probe\ndescription: Probe fixture.\n---\n# Probe\nalpha\ndelta\n",
            )
            .unwrap();
        assert_eq!(
            changed_since_staged(&manager, &store.get_pending(&id).unwrap().payload),
            Vec::<String>::new()
        );

        let outcome = store.approve(&manager, &id).unwrap();
        assert!(outcome.success, "{outcome:?}");
        assert_eq!(
            fs::read_to_string(manager.skills_root().join("probe").join(SKILL_LABEL)).unwrap(),
            "---\nname: probe\ndescription: Probe fixture.\n---\n# Probe\nbeta\ndelta\n"
        );
    }

    #[test]
    fn sequential_approvals_follow_each_other_without_refusing_or_stalling() {
        let (_home, manager) = pin_fixture();
        let mut store = SkillPendingStore::new();
        let first = store
            .stage_with_pins(
                &manager,
                PendingSkillOp::new(PendingAction::Patch, "probe")
                    .with_replacement("alpha", "beta"),
            )
            .unwrap();
        let second = store
            .stage_with_pins(
                &manager,
                PendingSkillOp::new(PendingAction::Patch, "probe")
                    .with_replacement("beta", "gamma"),
            )
            .unwrap();

        let outcome = store.approve(&manager, &first).unwrap();
        assert!(outcome.success, "{outcome:?}");
        // The queued write was still current when the first one ran, so its
        // pin follows the file the first one left behind.
        let pins = store
            .get_pending(&second)
            .unwrap()
            .payload
            .replaces
            .clone()
            .unwrap();
        assert_eq!(pins[0].old.as_deref(), Some("beta"));
        assert_eq!(pins[0].version, probe_digest(&manager));

        let outcome = store.approve(&manager, &second).unwrap();
        assert!(outcome.success, "{outcome:?}");
        assert_eq!(store.len(), 0);
        assert_eq!(
            fs::read_to_string(manager.skills_root().join("probe").join(SKILL_LABEL)).unwrap(),
            "---\nname: probe\ndescription: Probe fixture.\n---\n# Probe\ngamma\n"
        );
    }

    #[test]
    fn an_edit_made_since_still_refuses_a_later_queued_write() {
        let (_home, manager) = pin_fixture();
        let mut store = SkillPendingStore::new();
        let first = store
            .stage_with_pins(
                &manager,
                PendingSkillOp::new(PendingAction::Patch, "probe")
                    .with_replacement("alpha", "beta"),
            )
            .unwrap();
        let second = store
            .stage_with_pins(
                &manager,
                PendingSkillOp::new(PendingAction::Patch, "probe")
                    .with_replacement("alpha", "zeta"),
            )
            .unwrap();

        assert!(store.approve(&manager, &first).unwrap().success);
        // Someone edits the file after the first approval, before the second.
        let record = manager.find("probe").unwrap().unwrap();
        manager
            .rewrite(
                record.name.as_str(),
                "---\nname: probe\ndescription: Probe fixture.\n---\n# Probe\nbeta\neta\n",
            )
            .unwrap();
        let outcome = store.approve(&manager, &second).unwrap();
        assert!(!outcome.success, "{outcome:?}");
        assert!(
            outcome
                .error
                .as_deref()
                .unwrap_or_default()
                .contains("changed after this write was proposed"),
            "{outcome:?}"
        );
        assert!(store.get_pending(&second).is_some());
    }

    #[test]
    fn a_delete_pins_the_whole_folder_and_refuses_when_anything_in_it_changed() {
        let (_home, manager) = pin_fixture();
        fs::write(
            manager.skills_root().join("probe").join("notes.txt"),
            "reference\n",
        )
        .unwrap();
        let mut store = SkillPendingStore::new();
        let id = store
            .stage_with_pins(
                &manager,
                PendingSkillOp::new(PendingAction::Delete, "probe"),
            )
            .unwrap();
        assert_eq!(
            changed_since_staged(&manager, &store.get_pending(&id).unwrap().payload),
            Vec::<String>::new()
        );

        fs::write(
            manager.skills_root().join("probe").join("notes.txt"),
            "changed\n",
        )
        .unwrap();
        let outcome = store.approve(&manager, &id).unwrap();
        assert!(!outcome.success, "{outcome:?}");
        assert!(store.get_pending(&id).is_some());
        assert!(manager.skills_root().join("probe").is_dir());
    }

    #[test]
    fn a_record_staged_before_pinning_replays_as_it_always_did() {
        let (_home, manager) = pin_fixture();
        let mut store = SkillPendingStore::new();
        let id = store
            .stage(
                PendingSkillOp::new(PendingAction::Patch, "probe")
                    .with_replacement("alpha", "beta"),
            )
            .unwrap();
        assert!(store.get_pending(&id).unwrap().payload.replaces.is_none());
        assert_eq!(
            changed_since_staged(&manager, &store.get_pending(&id).unwrap().payload),
            Vec::<String>::new()
        );
        assert!(store.approve(&manager, &id).unwrap().success);
    }

    #[test]
    fn pins_survive_a_serde_round_trip_and_are_absent_without_pinning() {
        let payload = PendingSkillOp::new(PendingAction::Patch, "probe").with_replacement("a", "b");
        let encoded = serde_json::to_string(&payload).unwrap();
        assert!(!encoded.contains("replaces"), "{encoded}");
        let decoded: PendingSkillOp = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, payload);

        let mut pinned = payload.clone();
        pinned.replaces = Some(vec![StagedPin {
            name: "probe".to_owned(),
            file: SKILL_LABEL.to_owned(),
            version: "deadbeef".to_owned(),
            old: Some("a".to_owned()),
        }]);
        let encoded = serde_json::to_string(&pinned).unwrap();
        let decoded: PendingSkillOp = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, pinned);
    }

    #[test]
    fn a_target_that_stopped_being_valid_utf8_refuses_the_approval() {
        let (_home, manager) = pin_fixture();
        let mut store = SkillPendingStore::new();
        let id = store
            .stage_with_pins(
                &manager,
                PendingSkillOp::new(PendingAction::Patch, "probe")
                    .with_replacement("alpha", "beta"),
            )
            .unwrap();

        // The document is replaced with bytes that are not valid UTF-8: the
        // write's own read can no longer resolve the file the way it did at
        // staging, and that refuses the approval instead of passing it.
        fs::write(
            manager.skills_root().join("probe").join(SKILL_LABEL),
            b"\xff\xfe broken\n",
        )
        .unwrap();
        let outcome = store.approve(&manager, &id).unwrap();
        assert!(!outcome.success, "{outcome:?}");
        assert!(store.get_pending(&id).is_some());
        assert_eq!(
            changed_since_staged(&manager, &store.get_pending(&id).unwrap().payload),
            vec!["probe/SKILL.md".to_owned()]
        );
    }

    #[test]
    fn an_invalid_pin_fails_closed_even_when_the_live_read_fails_the_same_way() {
        let (_home, manager) = pin_fixture();
        let mut payload =
            PendingSkillOp::new(PendingAction::Patch, "probe").with_replacement("alpha", "beta");
        // A pin recorded against a path the write's own read refuses: pin and
        // live target both resolve to `invalid`, and the two markers must
        // never compare equal as "unchanged".
        payload.replaces = Some(vec![StagedPin {
            name: "probe".to_owned(),
            file: "../escape".to_owned(),
            version: PIN_INVALID.to_owned(),
            old: None,
        }]);
        assert_eq!(
            changed_since_staged(&manager, &payload),
            vec!["probe/../escape".to_owned()]
        );
    }

    #[test]
    fn a_file_too_large_to_fingerprint_refuses_a_delete_that_pinned_the_folder() {
        let (_home, manager) = pin_fixture();
        let mut store = SkillPendingStore::new();
        let id = store
            .stage_with_pins(
                &manager,
                PendingSkillOp::new(PendingAction::Delete, "probe"),
            )
            .unwrap();
        assert_eq!(
            changed_since_staged(&manager, &store.get_pending(&id).unwrap().payload),
            Vec::<String>::new()
        );

        // A file larger than the per-file read cap lands after staging: the
        // folder can no longer be fingerprinted whole, which refuses the
        // delete instead of passing it.
        fs::write(
            manager.skills_root().join("probe").join("big.bin"),
            vec![0_u8; usize::try_from(PIN_FOLDER_MAX_FILE_BYTES).unwrap() + 1],
        )
        .unwrap();
        let outcome = store.approve(&manager, &id).unwrap();
        assert!(!outcome.success, "{outcome:?}");
        assert!(store.get_pending(&id).is_some());
        assert!(manager.skills_root().join("probe").is_dir());
    }

    #[test]
    fn an_unbounded_folder_pin_fails_closed_instead_of_passing() {
        let (_home, manager) = pin_fixture();
        fs::write(
            manager.skills_root().join("probe").join("big.bin"),
            vec![0_u8; usize::try_from(PIN_FOLDER_MAX_FILE_BYTES).unwrap() + 1],
        )
        .unwrap();
        let mut store = SkillPendingStore::new();
        let id = store
            .stage_with_pins(
                &manager,
                PendingSkillOp::new(PendingAction::Delete, "probe"),
            )
            .unwrap();
        // Staging itself records that the folder cannot be fingerprinted
        // whole, and an `unbounded` pin is never "unchanged", not even against
        // a live folder that is unbounded the same way.
        let pins = store
            .get_pending(&id)
            .unwrap()
            .payload
            .replaces
            .clone()
            .unwrap();
        assert_eq!(pins[0].version, PIN_UNBOUNDED, "{pins:?}");
        let outcome = store.approve(&manager, &id).unwrap();
        assert!(!outcome.success, "{outcome:?}");
        assert!(store.get_pending(&id).is_some());
        assert!(manager.skills_root().join("probe").is_dir());
    }

    #[cfg(unix)]
    #[test]
    fn retargeting_a_symlink_inside_a_folder_changes_its_version() {
        use std::os::unix::fs::symlink;

        let (_home, manager) = pin_fixture();
        let folder = manager.skills_root().join("probe");
        let first = folder.join("first.txt");
        let second = folder.join("second.txt");
        fs::write(&first, "first\n").unwrap();
        fs::write(&second, "second\n").unwrap();
        let link = folder.join("alias.txt");
        symlink(&first, &link).unwrap();

        let mut store = SkillPendingStore::new();
        let id = store
            .stage_with_pins(
                &manager,
                PendingSkillOp::new(PendingAction::Delete, "probe"),
            )
            .unwrap();
        assert_eq!(
            changed_since_staged(&manager, &store.get_pending(&id).unwrap().payload),
            Vec::<String>::new()
        );

        // Retargeting the link is a change of the folder the delete pins,
        // even though every file behind it is untouched.
        fs::remove_file(&link).unwrap();
        symlink(&second, &link).unwrap();
        let outcome = store.approve(&manager, &id).unwrap();
        assert!(!outcome.success, "{outcome:?}");
        assert!(store.get_pending(&id).is_some());
        assert!(folder.is_dir());
    }

    const RESTORE_DOCUMENT: &str = "---\nname: probe-skill\ndescription: A synthetic test skill.\n---\n# Probe skill\n\nRun the probe.\n";

    #[test]
    fn approving_a_staged_restore_never_discards_a_newer_edit() {
        let home = tempdir().unwrap();
        let hermes = HermesHome::new(home.path(), "default").unwrap();
        let manager = SkillManager::new(&hermes, Vec::new());
        let skills_root = manager.skills_root().to_path_buf();
        let orphan = skills_root.join("research/probe-skill");
        fs::create_dir_all(orphan.join("scripts")).unwrap();
        let script = orphan.join("scripts/run.py");
        fs::write(&script, "print('mine')\n").unwrap();
        let restore = PendingSkillOp::new(PendingAction::WriteFile, "probe-skill")
            .with_file_path(SKILL_LABEL)
            .with_file_content(RESTORE_DOCUMENT);
        let overwrite = PendingSkillOp::new(PendingAction::WriteFile, "probe-skill")
            .with_file_path("scripts/run.py")
            .with_file_content("print('new')\n");
        let mut store = SkillPendingStore::new();
        let id = store
            .stage_with_pins(
                &manager,
                PendingSkillOp::new(PendingAction::Batch, "")
                    .with_operations(vec![restore, overwrite]),
            )
            .unwrap();
        assert!(!orphan.join(SKILL_LABEL).exists());

        // The script was edited after the write was proposed: approving the
        // staged record must refuse instead of discarding that edit.
        fs::write(&script, "print('edited since')\n").unwrap();
        let refused = store.approve(&manager, &id).unwrap();
        assert!(!refused.success, "{refused:?}");
        assert!(
            refused
                .error
                .as_deref()
                .is_some_and(|message| message.contains("changed after this write was proposed")),
            "{refused:?}"
        );
        assert_eq!(
            fs::read_to_string(&script).unwrap(),
            "print('edited since')\n"
        );
        assert!(!orphan.join(SKILL_LABEL).exists());
        assert!(store.get_pending(&id).is_some());

        // A bare name shared by two orphan folders is refused: once an
        // earlier operation restores one of them, it would mean that one.
        let second = skills_root.join("development/probe-skill");
        fs::create_dir_all(&second).unwrap();
        let bare_restore = PendingSkillOp::new(PendingAction::WriteFile, "probe-skill")
            .with_file_path(SKILL_LABEL)
            .with_file_content(RESTORE_DOCUMENT);
        let bare_overwrite = PendingSkillOp::new(PendingAction::WriteFile, "probe-skill")
            .with_file_path("scripts/run.py")
            .with_file_content("print('new')\n");
        let unclear = store
            .stage_with_pins(
                &manager,
                PendingSkillOp::new(PendingAction::Batch, "")
                    .with_operations(vec![bare_restore, bare_overwrite]),
            )
            .unwrap();
        let outcome = store.approve(&manager, &unclear).unwrap();
        assert!(!outcome.success, "{outcome:?}");
        assert!(
            outcome
                .error
                .as_deref()
                .is_some_and(|message| message.contains("Multiple orphan directories")),
            "{outcome:?}"
        );
        assert!(!second.join(SKILL_LABEL).exists());
    }
}
