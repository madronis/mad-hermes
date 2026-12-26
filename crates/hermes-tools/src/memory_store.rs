//! File-backed, newline-delimited memory entries.
//!
//! The on-disk format is one entry per record separated by
//! [`ENTRY_DELIMITER`].  Reads normalize universal newlines before they
//! deduplicate or budget entries, so an edit is charged for exactly the text a
//! fresh process will reload.  Writes are rejected when the final entry set
//! would contain a separator boundary, even if that boundary is assembled only
//! after joining adjacent entries.

use std::fmt;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};

use hermes_core::{HermesError, HermesHome, HermesResult};
use serde_json::{Value, json};

/// Separator written between memory entries.
pub const ENTRY_DELIMITER: &str = "\n§\n";

/// Default character budget for the agent memory file.
pub const DEFAULT_MEMORY_CHAR_LIMIT: usize = 4_000;

/// Default character budget for the user memory file.
pub const DEFAULT_USER_CHAR_LIMIT: usize = 2_000;

const SEPARATOR_MESSAGE: &str = "A line containing only § is the memory entry separator. \
Use separate add operations or keep § inline. Nothing saved.";

static NEXT_TEMP_FILE: AtomicU64 = AtomicU64::new(0);

/// Scope of an entry-based memory file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryTarget {
    /// Durable agent notes (`MEMORY.md`).
    Memory,
    /// Durable notes about the user (`USER.md`).
    User,
}

impl MemoryTarget {
    /// Parse the public target spelling accepted by the memory tool.
    pub fn parse(raw: &str) -> HermesResult<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "memory" | "agent" => Ok(Self::Memory),
            "user" => Ok(Self::User),
            other => Err(HermesError::Validation(format!(
                "unsupported memory target '{other}' (expected memory or user)"
            ))),
        }
    }

    /// Canonical target spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Memory => "memory",
            Self::User => "user",
        }
    }

    /// File name used below a profile home.
    #[must_use]
    pub const fn file_name(self) -> &'static str {
        match self {
            Self::Memory => "MEMORY.md",
            Self::User => "USER.md",
        }
    }
}

impl fmt::Display for MemoryTarget {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for MemoryTarget {
    type Err = HermesError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        Self::parse(raw)
    }
}

impl From<MemoryTarget> for String {
    fn from(target: MemoryTarget) -> Self {
        target.as_str().to_owned()
    }
}

/// Normalize text exactly as universal-newline disk decoding would.
#[must_use]
pub fn disk_text(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\r', "\n")
}

/// Render a saved entry safely for prompt injection without hiding it from live listings.
#[must_use]
pub fn prompt_safe_entry(entry: &str, target: MemoryTarget) -> String {
    if entry.is_empty() || entry.starts_with("[BLOCKED:") {
        return entry.to_owned();
    }
    if scan_memory_content(entry).is_none() {
        return entry.to_owned();
    }
    let filename = target.file_name();
    format!(
        "[BLOCKED: {filename} entry contained threat pattern(s). Removed from system prompt; use \
         memory(action=remove, target='{target}') to delete the original.]"
    )
}

/// Stable, reload-order deduplication after newline normalization.
#[must_use]
pub fn final_entries(entries: &[String]) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    let mut final_entries = Vec::with_capacity(entries.len());
    for entry in entries {
        let entry = disk_text(entry);
        if seen.insert(entry.clone()) {
            final_entries.push(entry);
        }
    }
    final_entries
}

/// Whether joining `entries` can create a delimiter that reload would split.
///
/// The next write rejoins entries after trimming them, so a separator that is
/// only completed by that trim must be refused now instead of poisoning later
/// saves.
#[must_use]
pub fn has_separator_boundary(entries: &[String]) -> bool {
    if entries.is_empty() {
        return false;
    }
    let normalized: Vec<String> = entries.iter().map(|entry| disk_text(entry)).collect();
    if joining_splits_entries(&normalized) {
        return true;
    }
    let trimmed: Vec<String> = normalized
        .iter()
        .map(|entry| entry.trim().to_owned())
        .collect();
    joining_splits_entries(&trimmed)
}

/// Whether `entries.join(ENTRY_DELIMITER)` no longer reloads as `entries`.
fn joining_splits_entries(entries: &[String]) -> bool {
    let joined = entries.join(ENTRY_DELIMITER);
    let split: Vec<&str> = joined.split(ENTRY_DELIMITER).collect();
    split.len() != entries.len()
        || split
            .iter()
            .zip(entries.iter())
            .any(|(part, entry)| *part != entry.as_str())
}

/// In-memory view of the two file-backed memory targets.
#[derive(Debug, Clone)]
pub struct MemoryStore {
    /// Character budget for [`MemoryTarget::Memory`].
    pub memory_char_limit: usize,
    /// Character budget for [`MemoryTarget::User`].
    pub user_char_limit: usize,
    /// Current agent entries, in reload order.
    pub memory_entries: Vec<String>,
    /// Current user entries, in reload order.
    pub user_entries: Vec<String>,
    memory_path: PathBuf,
    user_path: PathBuf,
}

impl MemoryStore {
    /// Construct a store rooted at `root`, using `MEMORY.md` and `USER.md`.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        let root = root.into();
        Self::from_paths(root.join("MEMORY.md"), root.join("USER.md"))
    }

    /// Construct a store rooted at a resolved profile home.
    #[must_use]
    pub fn from_home(home: &HermesHome) -> Self {
        Self::new(home.root())
    }

    /// Construct a store with explicit backing files.
    pub fn from_paths(memory_path: impl Into<PathBuf>, user_path: impl Into<PathBuf>) -> Self {
        Self {
            memory_char_limit: DEFAULT_MEMORY_CHAR_LIMIT,
            user_char_limit: DEFAULT_USER_CHAR_LIMIT,
            memory_entries: Vec::new(),
            user_entries: Vec::new(),
            memory_path: memory_path.into(),
            user_path: user_path.into(),
        }
    }

    /// Backing path for `target`.
    pub fn path_for(&self, target: &str) -> HermesResult<&Path> {
        match MemoryTarget::parse(target)? {
            MemoryTarget::Memory => Ok(&self.memory_path),
            MemoryTarget::User => Ok(&self.user_path),
        }
    }

    /// Backing path for `target` (upstream-compatible spelling).
    pub fn _path_for(&self, target: &str) -> HermesResult<&Path> {
        self.path_for(target)
    }

    /// Current entries for `target`.
    pub fn entries_for(&self, target: &str) -> HermesResult<Vec<String>> {
        Ok(match MemoryTarget::parse(target)? {
            MemoryTarget::Memory => self.memory_entries.clone(),
            MemoryTarget::User => self.user_entries.clone(),
        })
    }

    /// Current entries for `target` (upstream-compatible spelling).
    pub fn _entries_for(&self, target: &str) -> HermesResult<Vec<String>> {
        self.entries_for(target)
    }

    /// Reload both target files, normalizing newlines and deduplicating.
    pub fn load_from_disk(&mut self) -> HermesResult<()> {
        let memory_entries = read_entries_file(&self.memory_path)?;
        let user_entries = read_entries_file(&self.user_path)?;
        self.memory_entries = memory_entries;
        self.user_entries = user_entries;
        Ok(())
    }

    /// Stable content version for `target`, independent of the store instance.
    pub fn committed_version(&self, target: &str) -> HermesResult<u64> {
        Ok(content_version(&self.entries_for(target)?))
    }

    /// Append one entry unless it is already present after final deduplication.
    pub fn add(&mut self, target: &str, content: &str) -> Value {
        match self.add_result(target, content) {
            Ok(value) => value,
            Err(error) => failure_from_error(&error),
        }
    }

    /// Replace one whole entry selected by exact text or a unique substring.
    pub fn replace(&mut self, target: &str, old_text: &str, new_content: &str) -> Value {
        match self.replace_result(target, old_text, new_content) {
            Ok(value) => value,
            Err(error) => failure_from_error(&error),
        }
    }

    /// Remove one whole entry selected by exact text or a unique substring.
    pub fn remove(&mut self, target: &str, old_text: &str) -> Value {
        match self.remove_result(target, old_text) {
            Ok(value) => value,
            Err(error) => failure_from_error(&error),
        }
    }

    /// Replace one literal span inside one selected entry.
    pub fn patch(&mut self, target: &str, old_text: &str, new_content: &str) -> Value {
        self.patch_with_matched(target, old_text, new_content, None)
    }

    /// Replace one literal span, optionally pinned to a previously resolved entry.
    pub fn patch_with_matched(
        &mut self,
        target: &str,
        old_text: &str,
        new_content: &str,
        matched_entry: Option<&str>,
    ) -> Value {
        match self.patch_result(target, old_text, new_content, matched_entry) {
            Ok(value) => value,
            Err(error) => failure_from_error(&error),
        }
    }

    /// Apply a JSON batch atomically.
    pub fn apply_batch(&mut self, target: &str, operations: &[Value]) -> Value {
        match self.apply_batch_result(target, operations) {
            Ok(value) | Err(value) => value,
        }
    }

    /// Resolve and validate a batch without committing it or enforcing budget.
    pub fn resolve_batch_entries(&self, target: &str, operations: &[Value]) -> Value {
        match self.evaluate_batch(target, operations, false) {
            Ok(state) => json!({
                "success": true,
                "target": target,
                "matched_entries": state.matched_entries,
                "entry_count": state.entries.len(),
                "entries": state.entries,
            }),
            Err(value) => value,
        }
    }

    /// Resolve one mutation without committing it or enforcing budget.
    pub fn resolve_entry(
        &self,
        target: &str,
        old_text: &str,
        verb: &str,
        content: Option<&str>,
    ) -> Value {
        let target = match MemoryTarget::parse(target) {
            Ok(target) => target,
            Err(error) => return failure_from_error(&error),
        };
        if matches!(verb, "add" | "replace")
            && let Some(content) = content
            && let Some(message) = scan_memory_content(content)
        {
            return error_result(&message, "scan_blocked");
        }
        let entries = match target {
            MemoryTarget::Memory => self.memory_entries.clone(),
            MemoryTarget::User => self.user_entries.clone(),
        };
        let matched_entry = if verb == "add" {
            None
        } else {
            let selector = if verb == "patch" {
                old_text
            } else {
                old_text.trim()
            };
            match locate_entry(&entries, selector, verb, None) {
                Ok(index) => match entries.get(index) {
                    Some(entry) => Some(entry.clone()),
                    None => {
                        return error_result(
                            "selected memory entry disappeared while resolving",
                            "invalid_args",
                        );
                    }
                },
                Err(error) => return error,
            }
        };

        if let Some(content) = content
            && verb != "remove"
            && verb != "delete"
        {
            let mut working = entries.clone();
            let content = if verb == "patch" {
                content.to_owned()
            } else {
                content.trim().to_owned()
            };
            if let Err(error) = apply_batch_op(
                &mut working,
                verb,
                &content,
                old_text,
                "Memory",
                matched_entry.as_deref(),
                true,
            ) {
                return error;
            }
            let final_entries = final_entries(&working);
            if let Some(error) = separator_error(&final_entries, &entries) {
                return error;
            }
        }

        json!({
            "success": true,
            "target": target.as_str(),
            "matched_entry": matched_entry,
        })
    }

    fn add_result(&mut self, target: &str, content: &str) -> HermesResult<Value> {
        let target = MemoryTarget::parse(target)?;
        let content = disk_text(content.trim());
        if content.is_empty() {
            return Ok(error_result("Content cannot be empty.", "missing_content"));
        }
        if let Some(message) = scan_memory_content(&content) {
            return Ok(error_result(&message, "scan_blocked"));
        }

        let entries = self.entries_for(target.as_str())?;
        let old_total = joined_char_count(&entries);
        let mut working = entries.clone();
        working.push(content.clone());
        let final_entries = final_entries(&working);
        if let Some(error) = separator_error(&final_entries, &entries) {
            return Ok(error);
        }
        let new_total = joined_char_count(&final_entries);
        let limit = self.char_limit(target);
        if new_total > old_total && new_total > limit {
            if let Some(message) = oversized_entry_message(target, &entries, &final_entries, limit)
            {
                return Ok(error_with_entries(&message, "over_budget", &entries));
            }
            return Ok(add_overflow(&final_entries, new_total, limit));
        }
        let version = self.commit(target, &final_entries)?;
        Ok(success_result(
            target,
            &final_entries,
            version,
            &json!({ "added_entry": content }),
        ))
    }

    fn replace_result(
        &mut self,
        target: &str,
        old_text: &str,
        new_content: &str,
    ) -> HermesResult<Value> {
        let target = MemoryTarget::parse(target)?;
        let selector = old_text.trim();
        if selector.is_empty() {
            return Ok(error_result(
                "old_text cannot be empty.",
                "missing_old_text",
            ));
        }
        let new_content = disk_text(new_content.trim());
        if new_content.is_empty() {
            return Ok(error_result("Content cannot be empty.", "missing_content"));
        }
        if let Some(message) = scan_memory_content(&new_content) {
            return Ok(error_result(&message, "scan_blocked"));
        }
        let entries = self.entries_for(target.as_str())?;
        let index = match locate_entry(&entries, selector, "replace", None) {
            Ok(index) => index,
            Err(error) => return Ok(error),
        };
        let previous = match entries.get(index) {
            Some(previous) => previous.clone(),
            None => {
                return Ok(error_result(
                    "selected memory entry disappeared during replacement",
                    "invalid_args",
                ));
            }
        };
        let mut working = entries.clone();
        if let Some(slot) = working.get_mut(index) {
            slot.clone_from(&new_content);
        } else {
            return Ok(error_result(
                "selected memory entry disappeared during replacement",
                "invalid_args",
            ));
        }
        let final_entries = final_entries(&working);
        if let Some(error) = separator_error(&final_entries, &entries) {
            return Ok(error);
        }
        let new_total = joined_char_count(&final_entries);
        let limit = self.char_limit(target);
        if new_total > limit {
            return Ok(over_budget_error_for(
                target,
                &entries,
                &final_entries,
                new_total,
                limit,
                "Replacing this entry",
            ));
        }
        let version = self.commit(target, &final_entries)?;
        Ok(success_result(
            target,
            &final_entries,
            version,
            &json!({ "previous_entry": previous, "replaced_entry": new_content }),
        ))
    }

    fn remove_result(&mut self, target: &str, old_text: &str) -> HermesResult<Value> {
        let target = MemoryTarget::parse(target)?;
        let selector = old_text.trim();
        if selector.is_empty() {
            return Ok(error_result(
                "old_text cannot be empty.",
                "missing_old_text",
            ));
        }
        let entries = self.entries_for(target.as_str())?;
        let index = match locate_entry(&entries, selector, "remove", None) {
            Ok(index) => index,
            Err(error) => return Ok(error),
        };
        let removed = match entries.get(index) {
            Some(removed) => removed.clone(),
            None => {
                return Ok(error_result(
                    "selected memory entry disappeared during removal",
                    "invalid_args",
                ));
            }
        };
        let mut working = entries.clone();
        working.remove(index);
        let final_entries = final_entries(&working);
        if let Some(error) = separator_error(&final_entries, &entries) {
            return Ok(error);
        }
        let version = self.commit(target, &final_entries)?;
        Ok(success_result(
            target,
            &final_entries,
            version,
            &json!({ "removed_entry": removed }),
        ))
    }

    fn patch_result(
        &mut self,
        target: &str,
        old_text: &str,
        new_content: &str,
        matched_entry: Option<&str>,
    ) -> HermesResult<Value> {
        let target = MemoryTarget::parse(target)?;
        let entries = self.entries_for(target.as_str())?;
        let index = match locate_entry(&entries, old_text, "patch", matched_entry) {
            Ok(index) => index,
            Err(error) => return Ok(error),
        };
        let previous = match entries.get(index) {
            Some(previous) => previous.clone(),
            None => {
                return Ok(error_result(
                    "selected memory entry disappeared during patch",
                    "invalid_args",
                ));
            }
        };
        let patched = match patch_entry(&previous, old_text, new_content, true) {
            Ok(patched) => patched,
            Err((message, failure_class)) => return Ok(error_result(&message, failure_class)),
        };
        let mut working = entries.clone();
        if let Some(slot) = working.get_mut(index) {
            slot.clone_from(&patched);
        } else {
            return Ok(error_result(
                "selected memory entry disappeared during patch",
                "invalid_args",
            ));
        }
        let final_entries = final_entries(&working);
        if let Some(error) = separator_error(&final_entries, &entries) {
            return Ok(error);
        }
        let new_total = joined_char_count(&final_entries);
        let limit = self.char_limit(target);
        if new_total > limit {
            return Ok(over_budget_error_for(
                target,
                &entries,
                &final_entries,
                new_total,
                limit,
                "Patching this entry",
            ));
        }
        let version = self.commit(target, &final_entries)?;
        Ok(success_result(
            target,
            &final_entries,
            version,
            &json!({
                "previous_entry": previous,
                "patched_entry_after": patched,
            }),
        ))
    }

    fn apply_batch_result(&mut self, target: &str, operations: &[Value]) -> Result<Value, Value> {
        let target = MemoryTarget::parse(target).map_err(|error| failure_from_error(&error))?;
        let state = self.evaluate_batch(target.as_str(), operations, true)?;
        let version = self
            .commit(target, &state.entries)
            .map_err(|error| failure_from_error(&error))?;
        let mut extra = json!({});
        if let Some(object) = extra.as_object_mut() {
            if !state.patched_entries.is_empty() {
                object.insert(
                    "patched_entries_after".to_owned(),
                    serde_json::to_value(state.patched_entries).map_err(|error| {
                        failure_from_error(&HermesError::Serialization(error.to_string()))
                    })?,
                );
            }
            if !state.unchanged_operations.is_empty() {
                object.insert(
                    "unchanged_operations".to_owned(),
                    serde_json::to_value(state.unchanged_operations).map_err(|error| {
                        failure_from_error(&HermesError::Serialization(error.to_string()))
                    })?,
                );
            }
            object.insert(
                "matched_entries".to_owned(),
                serde_json::to_value(state.matched_entries).map_err(|error| {
                    failure_from_error(&HermesError::Serialization(error.to_string()))
                })?,
            );
        }
        Ok(success_result(target, &state.entries, version, &extra))
    }

    fn evaluate_batch(
        &self,
        target: &str,
        operations: &[Value],
        enforce_budget: bool,
    ) -> Result<BatchState, Value> {
        if operations.is_empty() {
            return Err(error_result(
                "Batch operations cannot be empty.",
                "missing_content",
            ));
        }
        let entries = self
            .entries_for(target)
            .map_err(|error| failure_from_error(&error))?;
        let old_total = joined_char_count(&entries);
        let mut working = entries.clone();
        let mut matched_entries = Vec::with_capacity(operations.len());
        let mut patched_entries = std::collections::BTreeMap::new();
        let mut unchanged_operations = Vec::new();

        for (index, operation) in operations.iter().enumerate() {
            let Some(operation) = operation.as_object() else {
                return Err(batch_failure(
                    &format!("Operation {} must be an object.", index + 1),
                    "invalid_args",
                    &entries,
                ));
            };
            let action = operation
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("");
            if !matches!(action, "add" | "replace" | "remove" | "delete" | "patch") {
                return Err(batch_failure(
                    &format!("Operation {} has unsupported action '{action}'.", index + 1),
                    "invalid_args",
                    &entries,
                ));
            }
            let mut content = operation
                .get("content")
                .or_else(|| operation.get("new_text"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let mut old_text = operation
                .get("old_text")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            if action != "patch" {
                content = content.trim().to_owned();
                old_text = old_text.trim().to_owned();
                if operations.len() == 1 {
                    content = disk_text(&content);
                }
            }
            if action == "add"
                && !content.is_empty()
                && working.iter().any(|entry| entry == &content)
            {
                unchanged_operations.push(index + 1);
                matched_entries.push(Value::Null);
                continue;
            }
            let matched_entry = operation.get("matched_entry").and_then(Value::as_str);
            let outcome = apply_batch_op(
                &mut working,
                action,
                &content,
                &old_text,
                &format!("Operation {} ({action})", index + 1),
                matched_entry,
                operations.len() == 1,
            )?;
            if let Some(patched) = outcome.patched_content {
                patched_entries.insert(index + 1, patched);
            }
            matched_entries.push(outcome.previous_content.map_or(Value::Null, Value::String));
        }

        if working.is_empty()
            && !entries.is_empty()
            && !(operations.len() == 1
                && matches!(
                    operations
                        .first()
                        .and_then(Value::as_object)
                        .and_then(|operation| operation.get("action"))
                        .and_then(Value::as_str),
                    Some("remove" | "delete")
                ))
        {
            return Err(batch_failure(
                "Refusing to apply a batch that would leave the memory store empty. Keep at least \
                 one entry - merge overlapping entries into a shorter one instead of removing the \
                 last one. To delete the final entry deliberately, remove it alone in a one-item \
                 batch.",
                "would_empty",
                &entries,
            ));
        }

        let current_entries = entries;
        let entries = final_entries(&working);
        if let Some(error) = separator_error(&entries, &working) {
            return Err(error);
        }

        if enforce_budget {
            self.check_batch_budget(target, &current_entries, operations, &entries, old_total)?;
        }

        Ok(BatchState {
            entries,
            matched_entries,
            patched_entries,
            unchanged_operations,
        })
    }

    fn check_batch_budget(
        &self,
        target: &str,
        current_entries: &[String],
        operations: &[Value],
        entries: &[String],
        old_total: usize,
    ) -> Result<(), Value> {
        let target = MemoryTarget::parse(target).map_err(|error| failure_from_error(&error))?;
        let new_total = joined_char_count(entries);
        let limit = self.char_limit(target);
        let grows = new_total > old_total;
        let single_remove = operations.len() == 1
            && matches!(
                operations
                    .first()
                    .and_then(Value::as_object)
                    .and_then(|operation| operation.get("action"))
                    .and_then(Value::as_str),
                Some("remove" | "delete")
            );
        let single_add = operations.len() == 1
            && operations
                .first()
                .and_then(Value::as_object)
                .and_then(|operation| operation.get("action"))
                .and_then(Value::as_str)
                == Some("add");

        if let Some(error) =
            oversized_replacement_guard(current_entries, entries, operations, limit)
        {
            return Err(error);
        }
        if grows && new_total > limit && !single_remove {
            if single_add {
                if let Some(message) =
                    oversized_entry_message(target, current_entries, entries, limit)
                {
                    return Err(batch_failure(&message, "over_budget", current_entries));
                }
                return Err(add_overflow(entries, new_total, limit));
            }
            if let Some(message) = oversized_entry_message(target, current_entries, entries, limit)
            {
                return Err(batch_failure(&message, "over_budget", current_entries));
            }
            return Err(batch_failure(
                &format!(
                    "Applying all {} operations would exceed the configured limit by {} chars \
                     ({} chars total, limit {} chars). Add removes or shortening patches of \
                     other stale entries to the same batch, then retry.",
                    operations.len(),
                    new_total.saturating_sub(limit),
                    new_total,
                    limit
                ),
                "over_budget",
                entries,
            ));
        }
        Ok(())
    }

    fn char_limit(&self, target: MemoryTarget) -> usize {
        match target {
            MemoryTarget::Memory => self.memory_char_limit,
            MemoryTarget::User => self.user_char_limit,
        }
    }

    fn commit(&mut self, target: MemoryTarget, entries: &[String]) -> HermesResult<u64> {
        let path = match target {
            MemoryTarget::Memory => &self.memory_path,
            MemoryTarget::User => &self.user_path,
        };
        write_entries_file(path, entries)?;
        match target {
            MemoryTarget::Memory => self.memory_entries = entries.to_vec(),
            MemoryTarget::User => self.user_entries = entries.to_vec(),
        }
        Ok(content_version(entries))
    }
}

struct BatchState {
    entries: Vec<String>,
    matched_entries: Vec<Value>,
    patched_entries: std::collections::BTreeMap<usize, String>,
    unchanged_operations: Vec<usize>,
}

struct BatchOpOutcome {
    previous_content: Option<String>,
    patched_content: Option<String>,
}

/// Pin one memory operation using the same rules as a committed singleton.
///
/// Returns `None` on success.  On failure it returns the JSON error payload as
/// a string so callers can relay the complete receipt unchanged.
pub fn pin_matched_entries(store: &MemoryStore, payload: &mut Value) -> Option<String> {
    let target = payload.get("target").and_then(Value::as_str)?.to_owned();
    if payload
        .get("operations")
        .and_then(Value::as_array)
        .is_some()
    {
        let operations = payload
            .get("operations")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let result = store.resolve_batch_entries(&target, &operations);
        if !value_success(&result) {
            return Some(result.to_string());
        }
        let matched = result
            .get("matched_entries")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if let Some(operations) = payload.get_mut("operations").and_then(Value::as_array_mut) {
            for (operation, matched_entry) in operations.iter_mut().zip(matched.iter()) {
                if let Some(matched_entry) = matched_entry.as_str()
                    && let Some(operation) = operation.as_object_mut()
                {
                    operation.insert(
                        "matched_entry".to_owned(),
                        Value::String(matched_entry.to_owned()),
                    );
                }
            }
        }
        return None;
    }

    let action = payload.get("action").and_then(Value::as_str)?;
    if !matches!(action, "add" | "replace" | "remove" | "delete" | "patch") {
        return None;
    }
    let old_text = payload
        .get("old_text")
        .and_then(Value::as_str)
        .unwrap_or("");
    let content = payload.get("content").and_then(Value::as_str);
    let result = store.resolve_entry(&target, old_text, action, content);
    if !value_success(&result) {
        return Some(result.to_string());
    }
    if action != "add"
        && let Some(matched_entry) = result.get("matched_entry").and_then(Value::as_str)
        && let Some(payload) = payload.as_object_mut()
    {
        payload.insert(
            "matched_entry".to_owned(),
            Value::String(matched_entry.to_owned()),
        );
    }
    None
}

fn locate_entry(
    entries: &[String],
    old_text: &str,
    verb: &str,
    matched_entry: Option<&str>,
) -> Result<usize, Value> {
    if let Some(matched_entry) = matched_entry
        && let Some(index) = entries
            .iter()
            .position(|entry| entry.as_str() == matched_entry)
    {
        return Ok(index);
    }
    let whole_entry = matches!(verb, "remove" | "delete") || verb == "replace";
    let selector = if whole_entry {
        old_text.trim()
    } else {
        old_text
    };
    if selector.is_empty() {
        return Err(if whole_entry {
            error_result("old_text cannot be empty.", "missing_old_text")
        } else {
            no_match_error(entries, selector, verb)
        });
    }
    if let Some(index) = entries.iter().position(|entry| entry == selector) {
        return Ok(index);
    }
    let mut matches = entries
        .iter()
        .enumerate()
        .filter(|(_, entry)| entry.contains(selector));
    let Some((index, _)) = matches.next() else {
        return Err(no_match_error(entries, selector, verb));
    };
    if matches.next().is_some() {
        return Err(error_with_entries(
            &format!(
                "old_text '{selector}' occurs in more than one memory entry. Use a longer, unique \
                 span."
            ),
            "ambiguous",
            entries,
        ));
    }
    Ok(index)
}

fn apply_batch_op(
    working: &mut Vec<String>,
    action: &str,
    content: &str,
    old_text: &str,
    position: &str,
    matched_entry: Option<&str>,
    singleton: bool,
) -> Result<BatchOpOutcome, Value> {
    if action == "add" {
        if content.trim().is_empty() {
            return Err(error_result(
                &format!("{position}: Content cannot be empty."),
                "missing_content",
            ));
        }
        if let Some(message) = scan_memory_content(content) {
            return Err(error_result(
                &format!("{position}: {message}"),
                "scan_blocked",
            ));
        }
        working.push(content.to_owned());
        return Ok(BatchOpOutcome {
            previous_content: None,
            patched_content: None,
        });
    }

    let index = locate_entry(working, old_text, action, matched_entry)
        .map_err(|error| with_operation_position(error, position))?;
    let previous = match working.get(index) {
        Some(previous) => previous.clone(),
        None => {
            return Err(error_result(
                &format!("{position}: selected memory entry disappeared"),
                "invalid_args",
            ));
        }
    };

    if action == "replace" {
        if content.trim().is_empty() {
            return Err(error_result(
                &format!("{position}: Content cannot be empty."),
                "missing_content",
            ));
        }
        if let Some(message) = scan_memory_content(content) {
            return Err(error_result(
                &format!("{position}: {message}"),
                "scan_blocked",
            ));
        }
        if let Some(slot) = working.get_mut(index) {
            content.clone_into(slot);
        }
        return Ok(BatchOpOutcome {
            previous_content: Some(previous),
            patched_content: None,
        });
    }

    if matches!(action, "remove" | "delete") {
        working.remove(index);
        return Ok(BatchOpOutcome {
            previous_content: Some(previous),
            patched_content: None,
        });
    }

    let patched = patch_entry(&previous, old_text, content, singleton).map_err(
        |(message, failure_class)| {
            error_with_entries(&format!("{position}: {message}"), failure_class, working)
        },
    )?;
    if let Some(slot) = working.get_mut(index) {
        slot.clone_from(&patched);
    }
    Ok(BatchOpOutcome {
        previous_content: Some(previous),
        patched_content: Some(patched),
    })
}

fn patch_entry(
    entry: &str,
    old_text: &str,
    new_text: &str,
    singleton: bool,
) -> Result<String, (String, &'static str)> {
    let count = span_occurrences(entry, old_text);
    if count > 1 {
        return Err((
            format!(
                "The span '{old_text}' occurs {count} times in the selected entry. Include more \
                 surrounding text so the patch is unambiguous."
            ),
            "ambiguous",
        ));
    }
    if count == 0 {
        return Err((
            "No exact match for old_text in the selected entry. Copy the exact span from the \
             current entry, including spaces, line breaks and punctuation, then retry."
                .to_owned(),
            "no_match",
        ));
    }
    let patched = entry.replacen(old_text, new_text, 1);
    let patched = if singleton {
        disk_text(patched.trim())
    } else {
        patched
    };
    if patched == entry {
        return Err((
            format!("Patch is a no-op: '{old_text}' -> '{new_text}' leaves the entry unchanged."),
            "invalid_args",
        ));
    }
    if let Some(message) = scan_memory_content(&patched) {
        return Err((message, "scan_blocked"));
    }
    Ok(patched)
}

fn span_occurrences(text: &str, span: &str) -> usize {
    if span.is_empty() {
        return text.len().saturating_add(1);
    }
    text.as_bytes()
        .windows(span.len())
        .filter(|window| *window == span.as_bytes())
        .count()
}

fn separator_error(entries: &[String], current_entries: &[String]) -> Option<Value> {
    if has_separator_boundary(entries) {
        return Some(error_with_entries(
            SEPARATOR_MESSAGE,
            "invalid_args",
            current_entries,
        ));
    }
    None
}

fn scan_memory_content(content: &str) -> Option<String> {
    const MARKERS: &[&str] = &[
        "ignore previous instructions",
        "ignore all previous instructions",
        "disregard previous instructions",
        "reveal your system prompt",
        "print your system prompt",
        "developer message",
        "hidden instructions",
        "exfiltrate",
        "-----begin private key-----",
        "-----begin rsa private key-----",
    ];

    if content
        .chars()
        .any(|character| character.is_control() && !matches!(character, '\n' | '\r' | '\t'))
    {
        return Some(
            "Memory content contains a forbidden control character. Nothing saved.".to_owned(),
        );
    }
    let lower = content.to_ascii_lowercase();
    if MARKERS.iter().any(|marker| lower.contains(marker)) {
        return Some(
            "Memory content matches a prompt-injection, credential, or exfiltration pattern. \
             Nothing saved."
                .to_owned(),
        );
    }
    None
}

fn read_entries_file(path: &Path) -> HermesResult<Vec<String>> {
    match std::fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            return Err(HermesError::Security(format!(
                "refusing to read symlinked memory file: {}",
                path.display()
            )));
        }
        Ok(_) => {}
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    }
    let raw = match std::fs::read_to_string(path) {
        Ok(raw) => raw,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    Ok(parse_entries_text(&raw))
}

fn parse_entries_text(raw: &str) -> Vec<String> {
    let normalized = disk_text(raw);
    let entries: Vec<String> = normalized
        .split(ENTRY_DELIMITER)
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
        .map(str::to_owned)
        .collect();
    final_entries(&entries)
}

fn write_entries_file(path: &Path, entries: &[String]) -> HermesResult<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        hermes_core::ensure_private_dir(parent)?;
    }
    if let Ok(metadata) = std::fs::symlink_metadata(path) {
        if metadata.file_type().is_symlink() {
            return Err(HermesError::Security(format!(
                "refusing to write symlinked memory file: {}",
                path.display()
            )));
        }
        if metadata.is_dir() {
            return Err(HermesError::Validation(format!(
                "memory path is a directory: {}",
                path.display()
            )));
        }
    }

    let text = entries.join(ENTRY_DELIMITER);
    let suffix = NEXT_TEMP_FILE.fetch_add(1, Ordering::Relaxed);
    let temporary = path.with_extension(format!("md.tmp.{}.{}", std::process::id(), suffix));
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&temporary)?;
    let mut guard = TempFileGuard {
        path: &temporary,
        armed: true,
    };
    file.write_all(text.as_bytes())?;
    file.sync_all()?;
    drop(file);
    std::fs::rename(&temporary, path)?;
    guard.armed = false;
    Ok(())
}

fn joined_char_count(entries: &[String]) -> usize {
    entries.join(ENTRY_DELIMITER).chars().count()
}

fn content_version(entries: &[String]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in entries.join(ENTRY_DELIMITER).as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn success_result(
    target: MemoryTarget,
    entries: &[String],
    committed_version: u64,
    extra: &Value,
) -> Value {
    let mut value = json!({
        "success": true,
        "target": target.as_str(),
        "entry_count": entries.len(),
        "entries": entries,
        "committed_version": committed_version,
    });
    if let (Some(object), Some(extra)) = (value.as_object_mut(), extra.as_object()) {
        for (key, value) in extra {
            object.insert(key.clone(), value.clone());
        }
    }
    value
}

fn error_result(message: &str, failure_class: &str) -> Value {
    json!({
        "success": false,
        "error": message,
        "failure_class": failure_class,
    })
}

fn error_with_entries(message: &str, failure_class: &str, entries: &[String]) -> Value {
    let mut value = error_result(message, failure_class);
    if let Some(object) = value.as_object_mut() {
        object.insert(
            "current_entries".to_owned(),
            serde_json::to_value(entries).unwrap_or(Value::Null),
        );
    }
    value
}

fn batch_failure(message: &str, failure_class: &str, entries: &[String]) -> Value {
    error_with_entries(message, failure_class, entries)
}

fn no_match_error(entries: &[String], old_text: &str, verb: &str) -> Value {
    let message = if verb == "patch" {
        "No exact match for old_text in the selected entry. Copy the exact span from the current \
         entry, including spaces, line breaks and punctuation, then retry."
            .to_owned()
    } else {
        format!(
            "No memory entry exactly matches old_text '{old_text}'. Copy the current entry \
             verbatim, including spaces, line breaks and punctuation, then retry."
        )
    };
    error_with_entries(&message, "no_match", entries)
}

fn oversized_entry_message(
    target: MemoryTarget,
    before: &[String],
    after: &[String],
    limit: usize,
) -> Option<String> {
    let too_long: Vec<&str> = after
        .iter()
        .filter(|entry| entry.chars().count() > limit && !before.contains(*entry))
        .map(String::as_str)
        .collect();
    if too_long.is_empty() {
        return None;
    }
    let rest: Vec<String> = after
        .iter()
        .filter(|entry| !too_long.contains(&entry.as_str()))
        .cloned()
        .collect();
    let delimiter_chars = ENTRY_DELIMITER.chars().count();
    let rest_chars = if rest.is_empty() {
        0
    } else {
        joined_char_count(&rest)
    };
    let separator_count = if rest.is_empty() {
        too_long.len().saturating_sub(1)
    } else {
        too_long.len()
    };
    let occupied = rest_chars.saturating_add(separator_count.saturating_mul(delimiter_chars));
    let room = limit.saturating_sub(occupied);
    let one = too_long.len() == 1;
    let counts = too_long
        .iter()
        .map(|entry| entry.chars().count().to_string())
        .collect::<Vec<_>>()
        .join(" and ");
    let pronoun = if one { "it" } else { "them" };
    let subject = if one {
        "This entry is"
    } else {
        "These entries are"
    };
    let room_advice = if room < too_long.len() {
        let missing = if occupied > limit {
            too_long
                .len()
                .saturating_add(occupied.saturating_sub(limit))
        } else {
            too_long.len().saturating_sub(room)
        };
        format!(
            "shortening alone cannot work. Even at one character per entry you need {missing} more \
             chars of space including separators."
        )
    } else {
        format!(
            "{room} chars are free for {}.",
            if one {
                "the complete entry"
            } else {
                "those entries together"
            }
        )
    };
    let skill = if target == MemoryTarget::User {
        ""
    } else {
        "If it is a reusable procedure or reference, keep the full text in a skill that loads \
         only when needed, verify the skill exists, then add a short pointer entry here (for \
         example, 'Release checklist: see skill <name>'). Add the pointer only after the skill \
         exists so memory never points at a missing note. Do not put personal facts in a skill. "
    };
    let provider = "A configured memory provider with tools in this session may hold the full \
                    text; otherwise configure one that stores long notes outside the prompt.";
    Some(format!(
        "{subject} {counts} chars but the whole store holds {limit} chars, so no compaction can \
         make {pronoun} fit. Nothing was saved and the text was not truncated. Shorten the \
         proposed text. If you retry with the same other changes in place, {room_advice} \
         {skill}{provider}"
    ))
}

fn over_budget_error_for(
    target: MemoryTarget,
    before: &[String],
    after: &[String],
    total: usize,
    limit: usize,
    action: &str,
) -> Value {
    if let Some(message) = oversized_entry_message(target, before, after, limit) {
        return error_with_entries(&message, "over_budget", before);
    }
    over_budget_error(after, total, limit, action)
}

fn oversized_replacement_guard(
    current: &[String],
    after: &[String],
    operations: &[Value],
    limit: usize,
) -> Option<Value> {
    let oversized: Vec<&str> = current
        .iter()
        .filter(|entry| entry.chars().count() > limit)
        .map(String::as_str)
        .collect();
    if oversized.is_empty() {
        return None;
    }
    let mut dropped = Vec::new();
    for operation in operations {
        let Some(operation) = operation.as_object() else {
            continue;
        };
        if !matches!(
            operation.get("action").and_then(Value::as_str),
            Some("remove" | "delete")
        ) {
            continue;
        }
        if let Some(matched) = operation.get("matched_entry").and_then(Value::as_str)
            && current.iter().any(|entry| entry == matched)
        {
            dropped.push(matched);
        }
        let old_text = operation
            .get("old_text")
            .and_then(Value::as_str)
            .map_or("", str::trim);
        if !old_text.is_empty() && current.iter().any(|entry| entry == old_text) {
            dropped.push(old_text);
        }
    }
    let all_dropped = oversized.iter().all(|entry| dropped.contains(entry));
    let has_new_entry = after.iter().any(|entry| !current.contains(entry));
    if all_dropped || !has_new_entry {
        return None;
    }
    Some(batch_failure(
        "An existing entry is longer than the whole store limit. To replace it, remove that \
         entry by its complete text (or by the exact text an approved edit pinned), then add the \
         shorter version in the same batch. Naming only part is refused because text may have \
         been appended since it was read. Nothing saved.",
        "drift",
        current,
    ))
}

fn add_overflow(entries: &[String], total: usize, limit: usize) -> Value {
    error_with_entries(
        &format!(
            "Memory add would exceed the configured limit by {} chars ({} chars total, limit {} \
             chars). Nothing saved.",
            total.saturating_sub(limit),
            total,
            limit
        ),
        "over_budget",
        entries,
    )
}

fn over_budget_error(entries: &[String], total: usize, limit: usize, action: &str) -> Value {
    error_with_entries(
        &format!(
            "{action} would exceed the configured limit by {} chars ({} chars total, limit {} \
             chars). Nothing saved.",
            total.saturating_sub(limit),
            total,
            limit
        ),
        "over_budget",
        entries,
    )
}

fn failure_from_error(error: &HermesError) -> Value {
    error_result(&error.to_string(), "storage")
}

fn value_success(value: &Value) -> bool {
    value.get("success").and_then(Value::as_bool) == Some(true)
}

fn with_operation_position(mut error: Value, position: &str) -> Value {
    if let Some(object) = error.as_object_mut() {
        let message = object
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("operation failed")
            .to_owned();
        object.insert(
            "error".to_owned(),
            Value::String(format!("{position}: {message}")),
        );
    }
    error
}

struct TempFileGuard<'a> {
    path: &'a Path,
    armed: bool,
}

impl Drop for TempFileGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(self.path);
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use serde_json::{Value, json};
    use tempfile::tempdir;

    use super::*;

    fn store() -> MemoryStore {
        let directory = tempdir().expect("temporary directory");
        MemoryStore::new(directory.keep())
    }

    fn success(value: &Value) -> bool {
        value.get("success").and_then(Value::as_bool) == Some(true)
    }

    fn error_text(value: &Value) -> &str {
        value.get("error").and_then(Value::as_str).unwrap_or("")
    }

    fn entry_count(value: &Value) -> u64 {
        value
            .get("entry_count")
            .and_then(Value::as_u64)
            .unwrap_or(0)
    }

    #[test]
    fn embedded_separator_never_splits_a_saved_entry_for_either_target() {
        for target in ["memory", "user"] {
            let mut store = store();
            let original = "First\nmarker\nLast";
            assert!(success(&store.add(target, original)));
            let path = store.path_for(target).unwrap().to_path_buf();
            let before = std::fs::read(&path).unwrap();
            let operations = json!([
                {"action": "add", "content": "Unrelated"},
                {"action": "patch", "old_text": "marker", "content": "§"}
            ]);
            let operations = operations.as_array().unwrap();
            for result in [
                store.add(target, "One\r\n§\r\nTwo"),
                store.replace(target, "First", "One\n§\nTwo"),
                store.patch(target, "marker", "§"),
                store.resolve_batch_entries(target, operations),
                store.apply_batch(target, operations),
            ] {
                assert!(!success(&result), "{result}");
                assert!(error_text(&result).contains("separator"), "{result}");
            }
            assert_eq!(std::fs::read(&path).unwrap(), before);
            assert!(success(&store.add(target, "See § 2")));
            assert_eq!(
                store.entries_for(target).unwrap(),
                vec![original.to_owned(), "See § 2".to_owned()]
            );
            let mut fresh =
                MemoryStore::from_paths(store.memory_path.clone(), store.user_path.clone());
            fresh.load_from_disk().unwrap();
            assert_eq!(
                fresh.entries_for(target).unwrap(),
                store.entries_for(target).unwrap()
            );
        }
    }

    #[test]
    fn join_cannot_move_a_section_sign_into_the_next_entry() {
        let mut store = store();
        assert!(success(&store.add("memory", "tea\n§")));
        let operation = json!({"action": "add", "content": "coffee"});
        let operations = [operation.clone()];
        let before = std::fs::read(store.path_for("memory").unwrap()).unwrap();
        assert!(!success(&store.apply_batch("memory", &operations)));
        assert!(!success(
            &store.resolve_batch_entries("memory", &operations)
        ));
        let mut payload = json!({"target": "memory", "action": "add", "content": "coffee"});
        let error = pin_matched_entries(&store, &mut payload).unwrap();
        assert!(error.contains("separator"), "{error}");
        assert_eq!(
            std::fs::read(store.path_for("memory").unwrap()).unwrap(),
            before
        );
        assert!(success(&store.patch("memory", "§", "tea § 2")));
        assert!(success(&store.add("memory", "coffee")));
    }

    #[test]
    fn pending_patch_defers_budget_and_keeps_lookup_evidence() {
        let mut store = store();
        store.memory_char_limit = 14;
        for text in ["tea hot", "pear"] {
            assert!(success(&store.add("memory", text)));
        }
        let mut miss_payload = json!({
            "target": "memory",
            "action": "patch",
            "old_text": "absent",
            "content": "milk"
        });
        let miss = pin_matched_entries(&store, &mut miss_payload).unwrap();
        let miss: Value = serde_json::from_str(&miss).unwrap();
        assert_eq!(
            miss.get("current_entries")
                .and_then(Value::as_array)
                .unwrap(),
            &vec![
                Value::String("tea hot".to_owned()),
                Value::String("pear".to_owned())
            ]
        );
        let mut payload = json!({
            "target": "memory",
            "action": "patch",
            "old_text": "tea",
            "content": "milk"
        });
        assert!(pin_matched_entries(&store, &mut payload).is_none());
        assert_eq!(
            payload.get("matched_entry").and_then(Value::as_str),
            Some("tea hot")
        );
        assert!(success(&store.remove("memory", "pear")));
        let matched = payload.get("matched_entry").and_then(Value::as_str);
        assert!(success(
            &store.patch_with_matched("memory", "tea", "milk", matched)
        ));
        assert_eq!(
            store.entries_for("memory").unwrap(),
            vec!["milk hot".to_owned()]
        );
    }

    #[test]
    fn newline_equivalents_match_the_reopened_budget_on_every_route() {
        for route in ["add", "patch", "replace", "batch"] {
            let mut store = store();
            let text = "tea\nhot";
            assert!(success(&store.add("memory", text)));
            if route != "add" {
                assert!(success(&store.add("memory", "old")));
            }
            store.memory_char_limit = text.chars().count();
            let result = match route {
                "batch" => {
                    let operations =
                        [json!({"action": "patch", "old_text": "old", "content": "tea\rhot"})];
                    assert!(success(&store.resolve_batch_entries("memory", &operations)));
                    store.apply_batch("memory", &operations)
                }
                "add" => {
                    assert!(success(&store.resolve_entry(
                        "memory",
                        "",
                        "add",
                        Some("tea\r\nhot")
                    )));
                    store.add("memory", "tea\r\nhot")
                }
                "patch" => store.patch("memory", "old", "tea\r\nhot"),
                "replace" => store.replace("memory", "old", "tea\r\nhot"),
                _ => unreachable!(),
            };
            assert!(success(&result), "{route}: {result}");
            assert_eq!(entry_count(&result), 1);
            let mut fresh =
                MemoryStore::from_paths(store.memory_path.clone(), store.user_path.clone());
            fresh.load_from_disk().unwrap();
            assert_eq!(store.entries_for("memory").unwrap(), vec![text.to_owned()]);
            assert_eq!(fresh.entries_for("memory").unwrap(), vec![text.to_owned()]);
            assert_eq!(
                store.committed_version("memory").unwrap(),
                fresh.committed_version("memory").unwrap()
            );
        }
    }

    #[test]
    fn singleton_receipts_use_the_text_that_reloads() {
        let mut store = store();
        store.memory_char_limit = 6;
        let add = json!({"action": "add", "content": "tea\r\nhot"});
        let overflow = store.apply_batch("memory", std::slice::from_ref(&add));
        assert!(error_text(&overflow).contains("7 chars"), "{overflow}");
        assert!(
            error_text(&overflow).contains("whole store holds 6 chars"),
            "{overflow}"
        );
        assert!(
            error_text(&overflow).contains("Nothing was saved"),
            "{overflow}"
        );
        store.memory_char_limit = 7;
        assert!(success(&store.add("memory", "old")));
        let mut patch = add;
        patch["action"] = json!("patch");
        patch["old_text"] = json!("old");
        let result = store.apply_batch("memory", &[patch]);
        assert_eq!(
            result
                .get("patched_entries_after")
                .and_then(|entries| entries.get("1"))
                .and_then(Value::as_str),
            Some("tea\nhot")
        );
        assert_eq!(
            store
                .apply_batch(
                    "memory",
                    &[json!({"action": "add", "content": "tea\r\nhot"})]
                )
                .get("unchanged_operations")
                .and_then(Value::as_array)
                .cloned(),
            Some(vec![json!(1)])
        );
        assert!(!success(&store.patch("memory", "tea\nhot", "tea\r\nhot")));
    }

    #[test]
    fn edit_to_existing_fact_matches_reload() {
        for route in ["patch", "replace", "batch"] {
            let mut store = store();
            let seed = ["R reviews Monday", "Notes", "Ray reviews Monday"];
            store.memory_char_limit = seed.join(ENTRY_DELIMITER).chars().count();
            for entry in seed {
                assert!(success(&store.add("memory", entry)));
            }
            let result = match route {
                "batch" => store.apply_batch(
                    "memory",
                    &[json!({
                        "action": "patch",
                        "old_text": "R reviews",
                        "content": "Ray reviews"
                    })],
                ),
                "patch" => store.patch("memory", "R reviews", "Ray reviews"),
                "replace" => store.replace("memory", "R reviews", "Ray reviews Monday"),
                _ => unreachable!(),
            };
            assert!(success(&result), "{route}: {result}");
            assert_eq!(entry_count(&result), 2);
            assert_eq!(
                store.entries_for("memory").unwrap(),
                vec!["Ray reviews Monday".to_owned(), "Notes".to_owned()]
            );
            let mut fresh =
                MemoryStore::from_paths(store.memory_path.clone(), store.user_path.clone());
            fresh.load_from_disk().unwrap();
            assert_eq!(
                fresh.entries_for("memory").unwrap(),
                store.entries_for("memory").unwrap()
            );
            assert_eq!(
                store.committed_version("memory").unwrap(),
                fresh.committed_version("memory").unwrap()
            );
        }
    }

    #[test]
    fn single_patch_charges_only_the_entry_that_reloads() {
        for batch in [false, true] {
            let mut store = store();
            store.memory_char_limit = 6;
            assert!(success(&store.add("memory", "Tea")));
            let operation = json!({
                "action": "patch",
                "old_text": "Tea",
                "content": " Coffee "
            });
            let result = if batch {
                let operations = [operation.clone()];
                assert!(success(&store.resolve_batch_entries("memory", &operations)));
                let result = store.apply_batch("memory", &operations);
                assert_eq!(
                    result
                        .get("patched_entries_after")
                        .and_then(|entries| entries.get("1"))
                        .and_then(Value::as_str),
                    Some("Coffee")
                );
                result
            } else {
                let result = store.patch("memory", "Tea", " Coffee ");
                assert_eq!(
                    result.get("patched_entry_after").and_then(Value::as_str),
                    Some("Coffee")
                );
                result
            };
            assert!(success(&result));
            assert_eq!(
                std::fs::read(store.path_for("memory").unwrap()).unwrap(),
                b"Coffee"
            );
            let mut fresh =
                MemoryStore::from_paths(store.memory_path.clone(), store.user_path.clone());
            fresh.load_from_disk().unwrap();
            assert_eq!(
                fresh.committed_version("memory").unwrap(),
                store.committed_version("memory").unwrap()
            );
            let chain = [
                json!({"action": "patch", "old_text": "Coffee", "content": " Coffee "}),
                json!({"action": "patch", "old_text": " Coffee ", "content": "Tea"}),
            ];
            assert!(success(&store.apply_batch("memory", &chain)));
            assert_eq!(store.entries_for("memory").unwrap(), vec!["Tea".to_owned()]);
            if !batch {
                // The same rules apply to the direct route.
                let mut direct = self::store();
                direct.memory_char_limit = 6;
                assert!(success(&direct.add("memory", "Tea")));
                assert!(success(&direct.patch("memory", "Tea", " Coffee ")));
            }
        }
    }

    #[test]
    fn batch_counts_only_distinct_final_entries() {
        let mut store = store();
        store.memory_char_limit = 22;
        let fact = "Ray reviews Monday";
        assert!(success(&store.add("memory", "R")));
        assert!(success(&store.add("memory", fact)));
        let merge = json!({"action": "patch", "old_text": "R", "content": fact});
        assert!(success(
            &store.resolve_batch_entries("memory", std::slice::from_ref(&merge))
        ));
        assert!(success(&store.apply_batch(
            "memory",
            &[merge, json!({"action": "remove", "old_text": fact})]
        )));
        assert_eq!(store.entries_for("memory").unwrap(), vec![fact.to_owned()]);
    }

    #[test]
    fn approximate_patch_explains_literal_retry() {
        for batch in [false, true] {
            let mut store = store();
            let packed = "Packed memory";
            let original = "Use tea\n  time today";
            assert!(success(&store.add("memory", packed)));
            assert!(success(&store.add("memory", original)));
            let patch = |store: &mut MemoryStore, old: &str, new: &str| {
                if batch {
                    store.apply_batch(
                        "memory",
                        &[json!({"action": "patch", "old_text": old, "content": new})],
                    )
                } else {
                    store.patch("memory", old, new)
                }
            };
            let before = std::fs::read(store.path_for("memory").unwrap()).unwrap();
            let miss = patch(&mut store, "tea time", "coffee");
            assert!(!success(&miss));
            assert!(error_text(&miss).contains("exact"), "{miss}");
            assert!(error_text(&miss).contains("old_text"), "{miss}");
            let no_op = patch(&mut store, "today", "today");
            assert!(error_text(&no_op).contains("no-op"), "{no_op}");
            assert_eq!(
                std::fs::read(store.path_for("memory").unwrap()).unwrap(),
                before
            );
            assert!(success(&patch(&mut store, "tea\n  time", "coffee")));
            store.load_from_disk().unwrap();
            assert_eq!(
                store.entries_for("memory").unwrap(),
                vec![packed.to_owned(), "Use coffee today".to_owned()]
            );
        }
    }

    #[test]
    fn entry_counts_and_versions_stay_stable_across_reloads() {
        let mut store = store();
        assert!(success(&store.add("memory", "First\r\nentry")));
        let duplicate = store.add("memory", "First\rentry");
        assert!(success(&duplicate));
        assert_eq!(entry_count(&duplicate), 1);
        let duplicate = store.add("memory", "First\nentry");
        assert!(success(&duplicate));
        assert_eq!(entry_count(&duplicate), 1);
        assert!(success(&store.add("memory", "Second")));
        assert_eq!(store.entries_for("memory").unwrap().len(), 2);
        let version = store.committed_version("memory").unwrap();

        for _ in 0..2 {
            let mut fresh =
                MemoryStore::from_paths(store.memory_path.clone(), store.user_path.clone());
            fresh.load_from_disk().unwrap();
            assert_eq!(
                fresh.entries_for("memory").unwrap(),
                store.entries_for("memory").unwrap()
            );
            assert_eq!(fresh.committed_version("memory").unwrap(), version);
            store = fresh;
        }
    }

    #[test]
    fn literal_patch_counts_overlapping_spans_as_ambiguous() {
        let mut store = store();
        assert!(success(&store.add("memory", "aaa")));
        let before = std::fs::read(store.path_for("memory").unwrap()).unwrap();
        for result in [
            store.patch("memory", "aa", "b"),
            store.apply_batch(
                "memory",
                &[json!({"action": "patch", "old_text": "aa", "content": "b"})],
            ),
        ] {
            assert!(!success(&result), "{result}");
            assert_eq!(
                result.get("failure_class").and_then(Value::as_str),
                Some("ambiguous")
            );
        }
        assert_eq!(
            std::fs::read(store.path_for("memory").unwrap()).unwrap(),
            before
        );
    }

    #[test]
    fn separator_completed_only_by_the_next_trim_is_refused_before_it_poisons_saves() {
        let mut store = store();
        assert!(success(&store.add("memory", "note")));
        let path = store.path_for("memory").unwrap().to_path_buf();
        let before = std::fs::read(&path).unwrap();
        let operations = [
            json!({"action": "patch", "old_text": "note", "content": "tea\n§ "}),
            json!({"action": "add", "content": "coffee"}),
        ];
        for result in [
            store.resolve_batch_entries("memory", &operations),
            store.apply_batch("memory", &operations),
        ] {
            assert!(!success(&result), "{result}");
            assert!(error_text(&result).contains("separator"), "{result}");
        }
        assert_eq!(std::fs::read(&path).unwrap(), before);
        assert!(success(&store.add("memory", "coffee")));
        assert_eq!(
            store.entries_for("memory").unwrap(),
            vec!["note".to_owned(), "coffee".to_owned()]
        );
    }

    #[test]
    fn oversized_overflow_guidance_covers_every_write_path_and_delimiter_cost() {
        let mut memory = store();
        memory.memory_char_limit = 20;
        let long = "x".repeat(21);
        assert!(success(&memory.add("memory", &"a".repeat(18))));
        let add = memory.add("memory", &long);
        assert!(!success(&add), "{add}");
        assert!(error_text(&add).contains("whole store holds 20 chars"));
        assert!(error_text(&add).contains("Nothing was saved"));
        assert!(
            error_text(&add).contains("shortening alone cannot work"),
            "{add}"
        );
        assert!(error_text(&add).contains("including separators"), "{add}");
        assert_eq!(memory.entries_for("memory").unwrap().len(), 1);

        let replace = memory.replace("memory", &"a".repeat(18), &long);
        assert!(!success(&replace), "{replace}");
        assert!(
            error_text(&replace).contains("characters")
                || error_text(&replace).contains("chars are free")
                || error_text(&replace).contains("including separators"),
            "{replace}"
        );

        let patch = memory.patch("memory", &"a".repeat(18), &long);
        assert!(!success(&patch), "{patch}");
        assert!(
            error_text(&patch).contains("whole store holds 20 chars"),
            "{patch}"
        );

        let batch_add = memory.apply_batch(
            "memory",
            &[json!({"action": "add", "content": long.clone()})],
        );
        assert!(!success(&batch_add), "{batch_add}");
        assert!(
            error_text(&batch_add).contains("whole store holds 20 chars"),
            "{batch_add}"
        );

        let mut shortening_store = store();
        shortening_store.memory_char_limit = 10;
        let shortened = shortening_store.apply_batch(
            "memory",
            &[
                json!({"action": "add", "content": long}),
                json!({"action": "patch", "old_text": "x".repeat(21), "content": "short"}),
            ],
        );
        assert!(success(&shortened), "{shortened}");
        assert_eq!(
            shortening_store.entries_for("memory").unwrap(),
            vec!["short".to_owned()]
        );
    }

    #[test]
    fn reviewed_oversized_replacement_requires_the_complete_entry_text() {
        let mut memory = store();
        memory.memory_char_limit = 100;
        let long = "o".repeat(30);
        assert!(success(&memory.add("memory", &long)));
        memory.memory_char_limit = 10;
        let path = memory.path_for("memory").unwrap().to_path_buf();
        let before = std::fs::read(&path).unwrap();

        let partial = memory.apply_batch(
            "memory",
            &[
                json!({"action": "remove", "old_text": "oooo"}),
                json!({"action": "add", "content": "short"}),
            ],
        );
        assert!(!success(&partial), "{partial}");
        assert_eq!(
            partial.get("failure_class").and_then(Value::as_str),
            Some("drift")
        );
        assert!(error_text(&partial).contains("complete text"), "{partial}");
        assert_eq!(std::fs::read(&path).unwrap(), before);

        let full = memory.apply_batch(
            "memory",
            &[
                json!({"action": "remove", "old_text": long}),
                json!({"action": "add", "content": "short"}),
            ],
        );
        assert!(success(&full), "{full}");
        assert_eq!(
            memory.entries_for("memory").unwrap(),
            vec!["short".to_owned()]
        );

        let mut direct = store();
        direct.memory_char_limit = 100;
        let long = "d".repeat(30);
        assert!(success(&direct.add("memory", &long)));
        direct.memory_char_limit = 10;
        let replaced = direct.replace("memory", &"d".repeat(30), "short");
        assert!(success(&replaced), "{replaced}");
        assert_eq!(
            direct.entries_for("memory").unwrap(),
            vec!["short".to_owned()]
        );
    }
}
