//! Revocation-aware configuration catalogs and unambiguous skill selection.
//!
//! Ordinary discovery hides revoked skills before resolving names. Configuration
//! surfaces instead retain their notices, but no picker may offer them as usable
//! skills. Paths returned by the catalog select exact rows for management while
//! name-only operations reject every ambiguous spelling accepted by lookup.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use hermes_core::{HermesError, HermesResult};
use serde::{Deserialize, Serialize};

use crate::listing::{EnvironmentGates, EnvironmentVerdicts};
use crate::registry::configuration_folder_key;
use crate::revoked::InstalledRevocations;
use crate::{SkillManager, SkillRecord, SkillSource};

/// One row shown by a revocation-aware configuration catalog.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillConfigEntry {
    /// Discovered skill metadata and its backing `SKILL.md` path.
    pub record: SkillRecord,
    /// Verified real user-home record with the same folder identity.
    #[serde(skip)]
    pub managed_record: Option<SkillRecord>,
    /// Name used when this row is selected or loaded.
    pub load_name: String,
    /// Full load refusal when the install is revoked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revoked: Option<String>,
    /// Whether the skill passes its platform, environment, and application gates.
    pub visible: bool,
    /// Directory-qualified lookup spelling below the user's managed skills root.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relative_path: Option<String>,
}

impl SkillConfigEntry {
    /// Directory containing this row's `SKILL.md`.
    #[must_use]
    pub fn folder(&self) -> Option<&Path> {
        self.record.path.parent()
    }

    /// Real-folder identity used to distinguish rows that reuse one name.
    #[must_use]
    pub fn folder_key(&self) -> Option<String> {
        self.folder().map(configuration_folder_key)
    }

    /// Whether one name matches any spelling accepted by skill lookup.
    #[must_use]
    pub fn matches_name(&self, name: &str, local_root: Option<&Path>) -> bool {
        self.name_forms(local_root).contains(name)
    }

    fn name_forms(&self, local_root: Option<&Path>) -> BTreeSet<String> {
        let mut names = BTreeSet::from([self.load_name.clone(), self.record.name.clone()]);
        if let Some(folder) = self.folder() {
            if let Some(leaf) = folder.file_name() {
                let leaf = leaf.to_string_lossy();
                names.insert(leaf.clone().into_owned());
                if let Some(parent) = folder.parent().and_then(Path::file_name) {
                    names.insert(format!("{}/{}", parent.to_string_lossy(), leaf));
                }
            }
            if let Some(root) = local_root {
                let resolved_folder = folder
                    .canonicalize()
                    .unwrap_or_else(|_| folder.to_path_buf());
                let resolved_root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
                if let Ok(relative) = resolved_folder.strip_prefix(resolved_root) {
                    names.insert(slash_path(relative));
                }
            }
        }
        if let Some(relative) = &self.relative_path {
            names.insert(relative.clone());
        }
        names
    }
}

/// Revocation-aware rows after duplicate roots and shadowed names are resolved.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SkillConfigCatalog {
    entries: Vec<SkillConfigEntry>,
}

impl SkillConfigCatalog {
    /// Build a catalog from already-resolved rows.
    #[must_use]
    pub fn from_entries(entries: Vec<SkillConfigEntry>) -> Self {
        Self { entries }
    }

    /// Every configuration row in deterministic name and path order.
    #[must_use]
    pub fn entries(&self) -> &[SkillConfigEntry] {
        &self.entries
    }

    /// Rows that may appear in an individual or category picker.
    ///
    /// Revoked rows are notices only, regardless of their environment verdict.
    #[must_use]
    pub fn picker_rows(&self) -> Vec<&SkillConfigEntry> {
        self.entries
            .iter()
            .filter(|entry| entry.visible && entry.revoked.is_none())
            .collect()
    }

    /// Distinct full revocation notices, printed outside every picker.
    #[must_use]
    pub fn revocation_notices(&self) -> Vec<&str> {
        self.entries
            .iter()
            .filter_map(|entry| entry.revoked.as_deref())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    /// Merge an individual picker selection into the existing disabled set.
    ///
    /// Names not represented by a selectable row are retained verbatim. Only
    /// visible rows contribute to enabled/disabled counts and selection edits.
    #[must_use]
    pub fn merge_disabled_selection(
        &self,
        disabled: &BTreeSet<String>,
        selected: &BTreeSet<String>,
    ) -> BTreeSet<String> {
        let picker = self.picker_rows();
        let visible: BTreeSet<&str> = picker
            .iter()
            .map(|entry| entry.load_name.as_str())
            .collect();
        let mut merged: BTreeSet<String> = disabled
            .iter()
            .filter(|name| !visible.contains(name.as_str()))
            .cloned()
            .collect();
        merged.extend(
            visible
                .into_iter()
                .filter(|name| !selected.contains(*name))
                .map(str::to_owned),
        );
        merged
    }

    /// Enabled and disabled counts among selectable rows only.
    #[must_use]
    pub fn selection_counts(&self, disabled: &BTreeSet<String>) -> (usize, usize) {
        let disabled_count = self
            .picker_rows()
            .into_iter()
            .filter(|entry| disabled.contains(&entry.load_name))
            .count();
        (
            self.picker_rows().len().saturating_sub(disabled_count),
            disabled_count,
        )
    }

    /// Find the catalog row for a directory path.
    ///
    /// The exact stored spelling wins. A non-symlink path may otherwise name
    /// the same real folder through a different spelling: on Windows an 8.3
    /// short name, a `\\?\` verbatim prefix, different case, or mixed path
    /// separators; on Unix a hard link. Those paths match by
    /// `configuration_folder_key`, which canonicalizes the target before
    /// deriving the folder identity. Symlinks do not take that broader route:
    /// they keep the stricter discovery-key rule below, so a link can select
    /// only the row whose leaf name and real folder matched during discovery.
    #[must_use]
    pub fn find_by_path(&self, path: &Path) -> Option<&SkillConfigEntry> {
        if let Some(exact) = self
            .entries
            .iter()
            .find(|entry| entry.folder() == Some(path))
        {
            return Some(exact);
        }
        let is_symlink =
            std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_symlink());
        if is_symlink {
            let leaf = path.file_name()?.to_string_lossy();
            let key = configuration_folder_key(path);
            return self.entries.iter().find(|entry| {
                entry.load_name == leaf.as_ref()
                    && entry.folder_key().as_deref() == Some(key.as_str())
            });
        }
        let canonical = path.canonicalize().ok()?;
        let key = configuration_folder_key(&canonical);
        self.entries
            .iter()
            .find(|entry| entry.folder_key().as_deref() == Some(key.as_str()))
    }

    /// Reject a name-only operation when multiple real folders match any
    /// declared, directory, load-name, or relative-path spelling.
    pub fn reject_ambiguous(
        &self,
        name: &str,
        local_root: Option<&Path>,
    ) -> Result<(), SkillLookupError> {
        let folders: BTreeSet<String> = self
            .entries
            .iter()
            .filter(|entry| entry.matches_name(name, local_root))
            .filter_map(SkillConfigEntry::folder_key)
            .collect();
        if folders.len() > 1 {
            return Err(SkillLookupError::Ambiguous {
                name: name.to_owned(),
            });
        }
        Ok(())
    }

    /// Verified managed record selected by a name-only request.
    ///
    /// Alias rows share their real folder's managed record, so two spellings of
    /// the same install still count as one target. Unmanaged rows never
    /// participate, and more than one managed folder is ambiguous.
    #[must_use]
    pub fn unambiguous_managed_record(
        &self,
        name: &str,
        local_root: Option<&Path>,
    ) -> Option<SkillRecord> {
        let mut records: BTreeMap<String, SkillRecord> = BTreeMap::new();
        for entry in &self.entries {
            if !entry.visible || entry.revoked.is_some() {
                continue;
            }
            if !entry.matches_name(name, local_root) {
                continue;
            }
            let Some(managed) = &entry.managed_record else {
                continue;
            };
            let Some(folder) = managed.path.parent() else {
                continue;
            };
            records
                .entry(configuration_folder_key(folder))
                .or_insert_with(|| managed.clone());
        }
        if records.len() == 1 {
            records.into_values().next()
        } else {
            None
        }
    }

    /// Resolve a management target, preferably by the exact catalog path.
    ///
    /// Any path-selected row is writable only when its real folder is also a
    /// managed user skill. Read-only roots and outside-root links are rejected.
    /// Without a path, every accepted name form participates in ambiguity checks.
    /// A name that directory-first lookup cannot find still resolves through one
    /// clean catalog alias whose verified managed record is unique.
    pub fn resolve_managed_skill(
        &self,
        manager: &SkillManager,
        name: &str,
        path: Option<&str>,
        local_root: Option<&Path>,
    ) -> Result<PathBuf, SkillLookupError> {
        if let Some(path) = path {
            let entry =
                self.find_by_path(Path::new(path))
                    .ok_or_else(|| SkillLookupError::Missing {
                        name: name.to_owned(),
                    })?;
            let folder = entry.folder().ok_or_else(|| SkillLookupError::Missing {
                name: name.to_owned(),
            })?;
            let record = manager
                .managed_record_at(folder)
                .map_err(|error| match error {
                    HermesError::NotFound(_) => SkillLookupError::Missing {
                        name: name.to_owned(),
                    },
                    error => SkillLookupError::Discovery(error),
                })?;
            return record.path.parent().map(Path::to_path_buf).ok_or_else(|| {
                SkillLookupError::Missing {
                    name: name.to_owned(),
                }
            });
        }
        self.reject_ambiguous(name, local_root)?;
        if let Some(found) = manager.find(name).map_err(SkillLookupError::Discovery)? {
            return found.path.parent().map(Path::to_path_buf).ok_or_else(|| {
                SkillLookupError::Missing {
                    name: name.to_owned(),
                }
            });
        }
        let resolved = self
            .unambiguous_managed_record(name, local_root)
            .ok_or_else(|| SkillLookupError::Missing {
                name: name.to_owned(),
            })?;
        let folder = resolved
            .path
            .parent()
            .ok_or_else(|| SkillLookupError::Missing {
                name: name.to_owned(),
            })?;
        let record = manager
            .managed_record_at(folder)
            .map_err(|error| match error {
                HermesError::NotFound(_) => SkillLookupError::Missing {
                    name: name.to_owned(),
                },
                error => SkillLookupError::Discovery(error),
            })?;
        record
            .path
            .parent()
            .map(Path::to_path_buf)
            .ok_or_else(|| SkillLookupError::Missing {
                name: name.to_owned(),
            })
    }
}

/// Failure to select one safe management target by name or exact path.
#[derive(Debug, thiserror::Error)]
pub enum SkillLookupError {
    /// More than one real folder accepts the requested spelling.
    #[error("Multiple skills share the name '{name}'; specify 'path' to select one.")]
    Ambiguous {
        /// Ambiguous requested name.
        name: String,
    },
    /// No catalog row or managed linked folder matches the request.
    #[error("Skill '{name}' not found.")]
    Missing {
        /// Requested skill name.
        name: String,
    },
    /// Discovery failed before selection could be completed.
    #[error("{0}")]
    Discovery(#[from] HermesError),
}

impl SkillManager {
    /// Discover configuration rows, including environment-hidden revoked rows
    /// when `include_hidden_revoked` is true. Environment-hidden clean skills
    /// stay omitted. Same-precedence duplicate names remain distinct by path;
    /// lower-precedence clean copies are shadowed normally.
    ///
    /// # Errors
    ///
    /// Returns any discovery error reported by a configured root.
    #[allow(clippy::too_many_lines)]
    pub fn configuration_catalog(
        &self,
        gates: &mut EnvironmentGates,
        include_hidden_revoked: bool,
    ) -> HermesResult<SkillConfigCatalog> {
        let records = self.discover_configuration_records()?;
        let managed_records = Self::managed_record_index(&records);
        let revocations = self.home_root().map(InstalledRevocations::new);
        let mut answers = EnvironmentVerdicts::default();
        let mut prepared = Vec::new();
        let mut highest: BTreeMap<String, u8> = BTreeMap::new();
        for record in &records {
            let revoked = revocations.as_ref().and_then(|installed| {
                installed.notice(&record.path).or_else(|| {
                    record
                        .path
                        .parent()
                        .and_then(|directory| installed.hash_refusal(directory))
                })
            });
            let managed_record = record.path.parent().and_then(|folder| {
                managed_records
                    .get(&configuration_folder_key(folder))
                    .cloned()
            });
            let offer_gates = self
                .skill_offer_gates(record)
                .map_or_else(|_| crate::SkillOfferGates::default(), |(gates, _)| gates);
            let visible = gates.matches_offer(&offer_gates, &mut answers);
            if revoked.is_none() && !visible {
                continue;
            }
            if revoked.is_none() {
                highest
                    .entry(record.name.clone())
                    .and_modify(|precedence| {
                        *precedence = (*precedence).max(record.source.precedence());
                    })
                    .or_insert_with(|| record.source.precedence());
            }
            let linked_alias = record.path.parent().is_some_and(|folder| {
                std::fs::symlink_metadata(folder)
                    .is_ok_and(|metadata| metadata.file_type().is_symlink())
            });
            let load_name = if revoked.is_some() || linked_alias {
                record.path.parent().and_then(Path::file_name).map_or_else(
                    || record.name.clone(),
                    |name| name.to_string_lossy().into_owned(),
                )
            } else {
                record.name.clone()
            };
            let relative_path = record
                .path
                .parent()
                .and_then(|folder| folder.strip_prefix(self.skills_root()).ok())
                .map(slash_path)
                .filter(|path| !path.is_empty());
            prepared.push(SkillConfigEntry {
                record: record.clone(),
                managed_record,
                load_name,
                revoked,
                visible,
                relative_path,
            });
        }
        let mut deduplicated: BTreeMap<(String, String), SkillConfigEntry> = BTreeMap::new();
        for entry in prepared {
            let project_alias = entry.record.source == SkillSource::Project
                && entry.folder().is_some_and(|folder| {
                    std::fs::symlink_metadata(folder)
                        .is_ok_and(|metadata| metadata.file_type().is_symlink())
                });
            if !include_hidden_revoked && entry.revoked.is_some() && !entry.visible {
                continue;
            }
            if !project_alias
                && entry.revoked.is_none()
                && highest
                    .get(&entry.record.name)
                    .is_some_and(|precedence| entry.record.source.precedence() != *precedence)
            {
                continue;
            }
            let Some(key) = entry
                .folder_key()
                .map(|folder| (entry.load_name.clone(), folder))
            else {
                continue;
            };
            let replace = project_alias
                || deduplicated.get(&key).is_none_or(|current| {
                    entry.record.source.precedence() > current.record.source.precedence()
                        || (entry.record.source.precedence() == current.record.source.precedence()
                            && entry.record.path < current.record.path)
                });
            if replace {
                deduplicated.insert(key, entry);
            }
        }
        let mut entries: Vec<SkillConfigEntry> = deduplicated.into_values().collect();
        entries.sort_by(|left, right| {
            left.load_name
                .cmp(&right.load_name)
                .then_with(|| left.record.path.cmp(&right.record.path))
        });
        Ok(SkillConfigCatalog::from_entries(entries))
    }
}

impl SkillManager {
    /// Directory names carrying the upstream `.usage.json` `locked` flag.
    /// Listing damage reads as an empty set instead of breaking the dashboard.
    #[must_use]
    pub fn locked_skill_names(&self) -> BTreeSet<String> {
        read_usage_records(self.skills_root())
            .unwrap_or_default()
            .into_iter()
            .filter(|(_, record)| {
                record
                    .get("locked")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false)
            })
            .map(|(name, _)| name)
            .collect()
    }

    /// Set the upstream-compatible lock flag for one resolved directory name.
    ///
    /// # Errors
    ///
    /// Returns a validation error for an invalid directory name or damaged
    /// sidecar, and an I/O or security error when the update cannot be saved.
    pub fn set_skill_locked(&self, directory_name: &str, locked: bool) -> HermesResult<()> {
        validate_usage_key(directory_name)?;
        let _write_guard = self.write_lock();
        // The usage ledger serializes its bumps through this same sidecar
        // lock, so a lock-flag update and a concurrent view/use bump can
        // never overwrite each other with a stale read.
        let _usage_lock =
            crate::ledger::acquire_lock_in_dir(self.skills_root(), ".usage.json.lock", "usage")?;
        let mut records = read_usage_records(self.skills_root())?;
        ensure_usage_insert_allowed(&records, directory_name)?;
        let record = records
            .entry(directory_name.to_owned())
            .or_insert_with(|| serde_json::json!({}));
        let object = record.as_object_mut().ok_or_else(|| {
            HermesError::Validation("skill usage record must be an object".to_owned())
        })?;
        object.insert("locked".to_owned(), serde_json::Value::Bool(locked));
        write_usage_records(self.skills_root(), &records)
    }

    /// Set the lock flag for the verified real user-home record owning `path`.
    ///
    /// # Errors
    ///
    /// Returns not-found for read-only roots, outside links, and unmanaged
    /// paths, or any validation and I/O error from the sidecar update.
    pub fn set_skill_locked_at(&self, path: &Path, locked: bool) -> HermesResult<String> {
        let record = self.managed_record_at(path)?;
        let key = record
            .path
            .parent()
            .and_then(Path::file_name)
            .map(|name| name.to_string_lossy().into_owned())
            .ok_or_else(|| HermesError::NotFound(format!("skill path '{}'", path.display())))?;
        self.set_skill_locked(&key, locked)?;
        Ok(key)
    }
}

/// Maximum serialized size of the usage sidecar, including its final newline.
pub(crate) const MAX_USAGE_BYTES: u64 = 1024 * 1024;

/// Maximum number of distinct usage records accepted for insertion.
pub(crate) const MAX_USAGE_RECORDS: usize = 4_096;

const MAX_USAGE_KEY_BYTES: usize = 255;

/// Validate one bounded usage-sidecar key: a single visible directory name.
pub(crate) fn validate_usage_key(name: &str) -> HermesResult<()> {
    if name.is_empty()
        || name.len() > MAX_USAGE_KEY_BYTES
        || name == "."
        || name == ".."
        || name.contains(['/', '\\'])
    {
        return Err(HermesError::Validation(format!(
            "skill usage key must be one directory name of at most {MAX_USAGE_KEY_BYTES} bytes"
        )));
    }
    if name
        .chars()
        .any(|ch| ch == '\0' || ch.is_control() || crate::frontmatter::is_dangerous_invisible(ch))
    {
        return Err(HermesError::Validation(
            "skill usage key must not contain control or invisible formatting characters"
                .to_owned(),
        ));
    }
    Ok(())
}

pub(crate) fn ensure_usage_insert_allowed(
    records: &BTreeMap<String, serde_json::Value>,
    key: &str,
) -> HermesResult<()> {
    if !records.contains_key(key) && records.len() >= MAX_USAGE_RECORDS {
        return Err(HermesError::Validation(format!(
            "skill usage sidecar exceeds the {MAX_USAGE_RECORDS}-record limit"
        )));
    }
    Ok(())
}

pub(crate) fn read_usage_records(
    skills_root: &Path,
) -> HermesResult<BTreeMap<String, serde_json::Value>> {
    use std::io::Read as _;

    let path = skills_root.join(".usage.json");
    let Some((file, metadata)) = hermes_core::open_regular_nofollow(&path, "skill usage", false)?
    else {
        return Ok(BTreeMap::new());
    };
    if metadata.len() > MAX_USAGE_BYTES {
        return Err(HermesError::Validation(
            "skill usage sidecar exceeds the size limit".to_owned(),
        ));
    }
    let mut bytes = Vec::new();
    file.take(MAX_USAGE_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_USAGE_BYTES {
        return Err(HermesError::Validation(
            "skill usage sidecar exceeds the size limit".to_owned(),
        ));
    }
    let bytes = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&bytes);
    if bytes.iter().all(u8::is_ascii_whitespace) {
        return Ok(BTreeMap::new());
    }
    let value: serde_json::Value = serde_json::from_slice(bytes)?;
    let object = value.as_object().ok_or_else(|| {
        HermesError::Validation("skill usage sidecar must contain an object".to_owned())
    })?;
    Ok(object
        .iter()
        .filter(|(_, record)| record.is_object())
        .map(|(name, record)| (name.clone(), record.clone()))
        .collect())
}

pub(crate) fn write_usage_records(
    skills_root: &Path,
    records: &BTreeMap<String, serde_json::Value>,
) -> HermesResult<()> {
    let mut payload = serde_json::to_vec_pretty(records)?;
    payload.push(b'\n');
    if u64::try_from(payload.len()).unwrap_or(u64::MAX) > MAX_USAGE_BYTES {
        return Err(HermesError::Validation(format!(
            "skill usage sidecar exceeds the {MAX_USAGE_BYTES}-byte limit"
        )));
    }
    crate::ledger::write_private_atomic(skills_root, &skills_root.join(".usage.json"), &payload)
}

fn slash_path(path: &Path) -> String {
    path.components()
        .map(|component| component.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}
