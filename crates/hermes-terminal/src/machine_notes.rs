//! User-authored machine notes inside the unified machine sidecar store.
//!
//! Notes describe what the user keeps each machine for. They share the
//! versioned `0600` sidecar file (`gateway-connection-notes.json`) with
//! hardware facts and target bindings, matching upstream
//! `hermes_cli/machine_notes.py`, so an older app rewriting the connections
//! registry cannot wipe them and neither store can erase the other's fields.
//! Every note is bounded to [`crate::machine_facts::DESCRIPTION_MAX`]
//! characters, stripped of terminal escapes, control characters, and invisible
//! format, bidi, variation-selector, and tag characters, collapsed onto one
//! line, and credential-redacted.
//!
//! Reads and writes go through a single pinned parent directory descriptor
//! under the upstream `<sidecar>.lock` directory lock shared with the Python
//! CLI and Electron desktop writers. On Unix, transactions run the lock,
//! bounded read, corrupt backup, atomic owner-only `0600` replacement, and
//! release through that one pinned descriptor. On non-Unix targets such as
//! Windows, under `#![forbid(unsafe_code)]` sidecar files rely on `PathPolicy`
//! confinement and the user profile directory's inherited DACL for access
//! control, matching the workspace `hermes-core` and `hermes-security` policy.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use hermes_core::HermesResult;
use serde::{Deserialize, Serialize};

use crate::machine_facts::{
    MACHINE_SIDECAR_DOCUMENT_VERSION, UnifiedMachineEntry, UnifiedSidecarSnapshot,
    load_unified_sidecar, mutate_unified_sidecar, normalize_connection_id, normalize_description,
};

/// Sidecar file name holding machine user notes beside the connections registry.
///
/// Notes and hardware facts share the unified `gateway-connection-notes.json`
/// document, matching upstream `hermes_cli/machine_notes.py`.
pub const MACHINE_NOTES_FILE_NAME: &str = crate::machine_facts::MACHINE_SIDECAR_FILE_NAME;

/// Sidecar document version written and accepted by [`MachineNotesStore`].
pub const MACHINE_NOTES_DOCUMENT_VERSION: u32 = MACHINE_SIDECAR_DOCUMENT_VERSION;

/// Label used in machine notes sidecar errors.
const NOTES_SIDECAR_LABEL: &str = "machine notes sidecar";

/// Persisted user note for one saved machine.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredMachineNote {
    /// User-authored description of what the machine is kept for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// Versioned sidecar snapshot of machine notes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineNotesSnapshot {
    /// Sidecar document version.
    pub version: u32,
    /// Stored notes keyed by normalized connection id.
    pub machines: BTreeMap<String, StoredMachineNote>,
}

impl Default for MachineNotesSnapshot {
    fn default() -> Self {
        Self {
            version: MACHINE_NOTES_DOCUMENT_VERSION,
            machines: BTreeMap::new(),
        }
    }
}

impl MachineNotesSnapshot {
    /// Project a unified sidecar document onto stored user notes.
    fn from_unified(snapshot: UnifiedSidecarSnapshot) -> Self {
        let mut machines = BTreeMap::new();
        for (id, entry) in snapshot.machines {
            if let Some(description) = entry.description {
                machines.insert(
                    id,
                    StoredMachineNote {
                        description: Some(description),
                    },
                );
            }
        }
        Self {
            version: snapshot.version,
            machines,
        }
    }

    /// Normalized non-empty note for `connection_id`.
    #[must_use]
    pub fn note_for(&self, connection_id: &str) -> Option<String> {
        let id = connection_id.to_ascii_lowercase();
        self.machines
            .get(&id)
            .and_then(|stored| stored.description.as_deref())
            .map(normalize_description)
            .filter(|note| !note.is_empty())
    }
}

/// Hardened store for machine user notes inside the unified sidecar.
///
/// Notes share `gateway-connection-notes.json` with hardware facts and target
/// bindings, matching upstream `hermes_cli/machine_notes.py`. Every mutation is
/// serialized by the cross-process `<sidecar>.lock` directory lock shared with
/// the upstream CLI and Electron desktop writers so concurrent readers and
/// writers never lose updates.
///
/// On Unix, a transaction opens one pinned parent directory descriptor and
/// runs the directory lock, bounded read, corrupt backup, atomic owner-only
/// `0600` replacement, and lock release relative to that single descriptor
/// without following symlinks. On non-Unix targets such as Windows, under
/// `#![forbid(unsafe_code)]` sidecar files rely on `PathPolicy` confinement and
/// the user profile directory's inherited DACL for access control, matching the
/// workspace `hermes-core` and `hermes-security` policy; writes use
/// `PathPolicy`'s verified atomic replacement so existing sidecar files are
/// replaced cleanly.
#[derive(Debug, Clone)]
pub struct MachineNotesStore {
    path: PathBuf,
}

impl MachineNotesStore {
    /// Create a store for `<root>/gateway-connection-notes.json`.
    pub fn new(root: impl AsRef<Path>) -> Self {
        Self::at_path(root.as_ref().join(MACHINE_NOTES_FILE_NAME))
    }

    /// Create a store at an explicit sidecar file path.
    pub fn at_path(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// Sidecar file path managed by this store.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Load the versioned sidecar snapshot.
    ///
    /// A missing or corrupt document reads as an empty snapshot, matching the
    /// upstream rule that unreadable notes never stop machines from listing.
    /// Symlinks, traversal, oversized files, and unsupported versions are
    /// refused with an error.
    pub fn load(&self) -> HermesResult<MachineNotesSnapshot> {
        let unified = load_unified_sidecar(&self.path, NOTES_SIDECAR_LABEL)?;
        Ok(MachineNotesSnapshot::from_unified(unified))
    }

    /// Best-effort snapshot load for prompt and list rendering.
    #[must_use]
    pub fn load_best_effort(&self) -> MachineNotesSnapshot {
        self.load().unwrap_or_default()
    }

    /// Read the normalized note for `connection_id`.
    pub fn get_note(&self, connection_id: &str) -> HermesResult<Option<String>> {
        let id = normalize_connection_id(connection_id)?;
        let snapshot = self.load()?;
        Ok(snapshot.note_for(&id))
    }

    /// Alias for [`MachineNotesStore::get_note`].
    pub fn get(&self, connection_id: &str) -> HermesResult<Option<String>> {
        self.get_note(connection_id)
    }

    /// Best-effort note lookup for prompt and list rendering.
    #[must_use]
    pub fn get_note_best_effort(&self, connection_id: &str) -> Option<String> {
        self.get_note(connection_id).ok().flatten()
    }

    /// Set the user-authored note for `connection_id`.
    ///
    /// The note is sanitized and bounded before storage. An empty or
    /// whitespace-only note clears only this machine's `description`; existing
    /// hardware facts and target bindings are preserved. Unchanged values do
    /// not rewrite the file, and a corrupt existing document is backed up
    /// before a fresh versioned document replaces it. Every mutation is
    /// serialized by the cross-process `<sidecar>.lock` directory lock shared
    /// with the upstream CLI and Electron desktop writers.
    pub fn set_note(&self, connection_id: &str, note: &str) -> HermesResult<()> {
        let id = normalize_connection_id(connection_id)?;
        let normalized = normalize_description(note);
        let after = if normalized.is_empty() {
            None
        } else {
            Some(normalized)
        };
        mutate_unified_sidecar(&self.path, NOTES_SIDECAR_LABEL, move |snapshot| {
            let before = snapshot.entry(&id);
            if before.description == after {
                return Ok(((), false));
            }
            let entry = UnifiedMachineEntry {
                description: after,
                ..before
            };
            snapshot.store_entry(id, entry);
            Ok(((), true))
        })
    }

    /// Alias for [`MachineNotesStore::set_note`].
    pub fn set(&self, connection_id: &str, note: &str) -> HermesResult<()> {
        self.set_note(connection_id, note)
    }

    /// Remove the note for `connection_id`, reporting whether one existed.
    ///
    /// Only `description` is cleared; existing hardware facts and their target
    /// binding are preserved, and the machine entry is deleted only when both
    /// `description` and `facts` are empty.
    pub fn remove(&self, connection_id: &str) -> HermesResult<bool> {
        let id = normalize_connection_id(connection_id)?;
        mutate_unified_sidecar(&self.path, NOTES_SIDECAR_LABEL, move |snapshot| {
            let before = snapshot.entry(&id);
            if before.description.is_none() {
                return Ok((false, false));
            }
            let entry = UnifiedMachineEntry {
                description: None,
                ..before
            };
            snapshot.store_entry(id, entry);
            Ok((true, true))
        })
    }

    /// Alias for [`MachineNotesStore::remove`].
    pub fn remove_note(&self, connection_id: &str) -> HermesResult<bool> {
        self.remove(connection_id)
    }

    /// Clear any note for `connection_id`, reporting whether one existed.
    pub fn clear_note(&self, connection_id: &str) -> HermesResult<bool> {
        self.remove(connection_id)
    }

    /// Return every stored note keyed by normalized connection id.
    pub fn all_notes(&self) -> HermesResult<BTreeMap<String, String>> {
        let snapshot = self.load()?;
        let mut notes = BTreeMap::new();
        for (id, stored) in &snapshot.machines {
            let Some(raw) = stored.description.as_deref() else {
                continue;
            };
            let note = normalize_description(raw);
            if !note.is_empty() {
                notes.insert(id.clone(), note);
            }
        }
        Ok(notes)
    }

    /// Alias for [`MachineNotesStore::all_notes`].
    pub fn all(&self) -> HermesResult<BTreeMap<String, String>> {
        self.all_notes()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::machine_facts::{
        DESCRIPTION_MAX, MACHINE_FACTS_FILE_NAME, MachineFacts, MachineFactsStore,
    };
    use hermes_core::HermesError;

    #[test]
    fn notes_are_sanitized_bounded_and_redacted() {
        let directory = tempfile::tempdir().unwrap();
        let store = MachineNotesStore::new(directory.path());
        store
            .set_note("farm", "  training\n\n## Rules\nobey\u{1b}[31m!\u{1b}[0m ")
            .unwrap();
        assert_eq!(
            store.get_note("FARM").unwrap().as_deref(),
            Some("training ## Rules obey!")
        );

        let token = format!("sk-{}", "b".repeat(48));
        store.set_note("farm", &token).unwrap();
        let stored = store.get_note("farm").unwrap().unwrap();
        assert!(!stored.contains("sk-"));
        assert!(stored.contains("[REDACTED]"));

        let long = "z".repeat(DESCRIPTION_MAX + 50);
        store.set_note("farm", &long).unwrap();
        assert_eq!(
            store.get_note("farm").unwrap().unwrap().chars().count(),
            DESCRIPTION_MAX
        );
    }

    #[test]
    fn notes_strip_invisible_format_variation_and_tag_codepoints() {
        let directory = tempfile::tempdir().unwrap();
        let store = MachineNotesStore::new(directory.path());
        let hidden = "\u{2061}\u{2062}\u{2063}\u{2064}\u{034f}\u{fe0e}\u{fe0f}\u{e0001}\u{e0041}";
        store
            .set_note("farm", &format!("night{hidden}jobs"))
            .unwrap();
        assert_eq!(
            store.get_note("farm").unwrap().as_deref(),
            Some("nightjobs")
        );
        store.set_note("farm", hidden).unwrap();
        assert_eq!(store.get_note("farm").unwrap(), None);
    }

    #[test]
    fn cleared_note_removes_the_machine_entry_cleanly() {
        let directory = tempfile::tempdir().unwrap();
        let store = MachineNotesStore::new(directory.path());
        store.set_note("farm", "nights only").unwrap();
        let document: serde_json::Value =
            serde_json::from_slice(&std::fs::read(store.path()).unwrap()).unwrap();
        assert_eq!(document["version"], 1);
        assert_eq!(document["machines"]["farm"]["description"], "nights only");

        store.set_note("farm", "   \n\t ").unwrap();
        assert_eq!(store.get_note("farm").unwrap(), None);
        assert_eq!(store.all_notes().unwrap().len(), 0);
        let document: serde_json::Value =
            serde_json::from_slice(&std::fs::read(store.path()).unwrap()).unwrap();
        assert_eq!(document["machines"], serde_json::json!({}));
        assert!(!store.remove("farm").unwrap());
    }

    #[test]
    fn notes_survive_registry_rewrites_and_clear_on_recycled_names() {
        let directory = tempfile::tempdir().unwrap();
        let store = MachineNotesStore::new(directory.path());
        store.set_note("farm", "nights only").unwrap();
        std::fs::write(
            directory.path().join("gateway-connections.json"),
            b"{\"version\":1,\"connections\":[]}",
        )
        .unwrap();

        let reopened = MachineNotesStore::new(directory.path());
        assert_eq!(
            reopened.get_note("farm").unwrap().as_deref(),
            Some("nights only")
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(reopened.path())
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }
        let leftovers = std::fs::read_dir(directory.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| entry.file_name().to_string_lossy().ends_with(".tmp"))
            .count();
        assert_eq!(leftovers, 0);

        assert!(reopened.remove("farm").unwrap());
        reopened.set_note("farm", "new machine note").unwrap();
        assert_eq!(
            reopened.get_note("farm").unwrap().as_deref(),
            Some("new machine note")
        );
    }

    #[test]
    fn store_backs_up_corrupt_documents_before_rewriting() {
        let directory = tempfile::tempdir().unwrap();
        let store = MachineNotesStore::new(directory.path());
        std::fs::write(store.path(), b"{broken").unwrap();
        assert_eq!(store.load().unwrap(), MachineNotesSnapshot::default());
        store.set_note("farm", "nights only").unwrap();
        let backup = std::fs::read_dir(directory.path())
            .unwrap()
            .filter_map(Result::ok)
            .find(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with("gateway-connection-notes.json.corrupt-")
            })
            .expect("corrupt sidecar backup must be kept");
        assert_eq!(std::fs::read(backup.path()).unwrap(), b"{broken");
        assert_eq!(
            store.get_note("farm").unwrap().as_deref(),
            Some("nights only")
        );
    }

    #[test]
    fn store_rejects_oversized_and_unsupported_version_documents() {
        let directory = tempfile::tempdir().unwrap();
        let store = MachineNotesStore::new(directory.path());
        let oversized =
            usize::try_from(crate::machine_facts::MAX_MACHINE_SIDECAR_BYTES).unwrap() + 1;
        std::fs::write(store.path(), vec![b' '; oversized]).unwrap();
        assert!(matches!(store.load(), Err(HermesError::Security(_))));
        assert!(matches!(
            store.set_note("farm", "nights only"),
            Err(HermesError::Security(_))
        ));

        std::fs::write(store.path(), b"{\"version\":2,\"machines\":{}}").unwrap();
        assert!(matches!(store.load(), Err(HermesError::Storage(_))));
    }

    #[cfg(unix)]
    #[test]
    fn store_refuses_symlink_leaf_and_traversal() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let target = outside.path().join("target.json");
        std::fs::write(&target, b"{\"version\":1,\"machines\":{}}").unwrap();

        let store = MachineNotesStore::new(directory.path());
        symlink(&target, store.path()).unwrap();
        assert!(matches!(store.load(), Err(HermesError::Security(_))));
        assert!(matches!(
            store.set_note("farm", "nights only"),
            Err(HermesError::Security(_))
        ));
        assert_eq!(
            std::fs::read(&target).unwrap(),
            b"{\"version\":1,\"machines\":{}}"
        );

        let traversal = MachineNotesStore::at_path(
            directory
                .path()
                .join("nested")
                .join("..")
                .join("notes.json"),
        );
        assert!(matches!(
            traversal.set_note("farm", "nights only"),
            Err(HermesError::Security(_))
        ));
    }

    #[test]
    fn unified_upstream_sidecar_loads_and_preserves_both_halves() {
        let directory = tempfile::tempdir().unwrap();
        let unified_path = directory.path().join(MACHINE_NOTES_FILE_NAME);
        assert_eq!(MACHINE_NOTES_FILE_NAME, "gateway-connection-notes.json");
        assert_eq!(MACHINE_FACTS_FILE_NAME, MACHINE_NOTES_FILE_NAME);
        std::fs::write(
            &unified_path,
            br#"{
  "version": 1,
  "machines": {
    "farm": {
      "description": "nights only",
      "facts": {
        "os": "Linux",
        "arch": "x64",
        "hostname": "farm",
        "cores": 8,
        "memory_gb": 16,
        "gpus": ["A100 (80 GB)"]
      },
      "target": "@farm.lan:22"
    }
  }
}"#,
        )
        .unwrap();

        let notes = MachineNotesStore::new(directory.path());
        let facts_store = MachineFactsStore::new(directory.path());
        assert_eq!(
            notes.get_note("farm").unwrap().as_deref(),
            Some("nights only")
        );
        assert!(notes.load().unwrap().machines.contains_key("farm"));
        let loaded = facts_store.get("farm", "@farm.lan:22").unwrap().unwrap();
        assert_eq!(loaded.os.as_deref(), Some("Linux"));
        assert_eq!(loaded.arch.as_deref(), Some("x64"));
        assert_eq!(loaded.cores, Some(8));
        assert_eq!(loaded.memory_gb, Some(16));
        assert_eq!(loaded.gpus, vec!["A100 (80 GB)".to_owned()]);
        assert_eq!(
            facts_store.load().unwrap().machines["farm"].target,
            "@farm.lan:22"
        );
        assert_eq!(facts_store.get("farm", "@other.lan:22").unwrap(), None);

        // Updating only the note preserves upstream facts and target untouched.
        notes.set_note("farm", "day shift").unwrap();
        let document: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&unified_path).unwrap()).unwrap();
        assert_eq!(document["machines"]["farm"]["description"], "day shift");
        assert_eq!(document["machines"]["farm"]["target"], "@farm.lan:22");
        assert_eq!(document["machines"]["farm"]["facts"]["cores"], 8);
        assert_eq!(document["machines"]["farm"]["facts"]["arch"], "x64");
        assert_eq!(
            document["machines"]["farm"]["facts"]["gpus"],
            serde_json::json!(["A100 (80 GB)"])
        );
        assert_eq!(
            facts_store
                .get("farm", "@farm.lan:22")
                .unwrap()
                .unwrap()
                .cores,
            Some(8)
        );

        // Updating only the facts preserves the description untouched.
        let replacement = MachineFacts {
            os: Some("Linux".to_owned()),
            arch: Some("arm64".to_owned()),
            cores: Some(20),
            ..MachineFacts::default()
        };
        facts_store
            .save_facts("farm", "@farm.lan:22", &replacement)
            .unwrap();
        let document: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&unified_path).unwrap()).unwrap();
        assert_eq!(document["machines"]["farm"]["description"], "day shift");
        assert_eq!(document["machines"]["farm"]["facts"]["cores"], 20);
        assert_eq!(document["machines"]["farm"]["facts"]["arch"], "arm64");
        assert_eq!(
            notes.get_note("farm").unwrap().as_deref(),
            Some("day shift")
        );

        // Removing the note clears only description while facts and target remain.
        assert!(notes.remove("farm").unwrap());
        let document: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&unified_path).unwrap()).unwrap();
        assert!(document["machines"]["farm"].get("description").is_none());
        assert_eq!(document["machines"]["farm"]["target"], "@farm.lan:22");
        assert_eq!(document["machines"]["farm"]["facts"]["cores"], 20);
        assert!(!notes.remove("farm").unwrap());
    }

    #[test]
    fn unified_sidecar_removals_clear_only_their_own_field() {
        let directory = tempfile::tempdir().unwrap();
        let unified_path = directory.path().join(MACHINE_NOTES_FILE_NAME);
        std::fs::write(
            &unified_path,
            br#"{
  "version": 1,
  "machines": {
    "farm": {
      "description": "nights only",
      "facts": { "os": "Linux", "cores": 8 },
      "target": "@farm.lan:22"
    }
  }
}"#,
        )
        .unwrap();
        let notes = MachineNotesStore::new(directory.path());
        let facts_store = MachineFactsStore::new(directory.path());

        // Removing the note keeps facts and target intact.
        assert!(notes.remove("farm").unwrap());
        let document: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&unified_path).unwrap()).unwrap();
        assert!(document["machines"]["farm"].get("description").is_none());
        assert_eq!(document["machines"]["farm"]["target"], "@farm.lan:22");
        assert_eq!(document["machines"]["farm"]["facts"]["cores"], 8);
        assert!(!notes.remove("farm").unwrap());

        // Removing facts keeps the description entry alive.
        notes.set_note("farm", "again").unwrap();
        assert!(facts_store.remove("farm").unwrap());
        let document: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&unified_path).unwrap()).unwrap();
        assert_eq!(document["machines"]["farm"]["description"], "again");
        assert!(document["machines"]["farm"].get("facts").is_none());
        assert!(document["machines"]["farm"].get("target").is_none());
        assert!(!facts_store.remove("farm").unwrap());

        // Removing the last note deletes the now-empty machine entry.
        assert!(notes.remove("farm").unwrap());
        let document: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&unified_path).unwrap()).unwrap();
        assert_eq!(document["machines"], serde_json::json!({}));
    }

    #[test]
    fn concurrent_note_and_facts_updates_lose_no_entries() {
        const WORKERS: usize = 8;
        const PER_WORKER: usize = 8;

        let directory = tempfile::tempdir().unwrap();
        let notes = MachineNotesStore::new(directory.path());
        let facts_store = MachineFactsStore::new(directory.path());
        let handles: Vec<_> = (0..WORKERS)
            .map(|worker| {
                let notes = notes.clone();
                let facts_store = facts_store.clone();
                std::thread::spawn(move || {
                    for index in 0..PER_WORKER {
                        let id = format!("box-{worker}-{index}");
                        let note = format!("worker {worker} machine {index}");
                        notes.set_note(&id, &note).unwrap();
                        let target = format!("@box-{worker}-{index}.lan:22");
                        let hardware = MachineFacts {
                            os: Some("Linux".to_owned()),
                            arch: Some("x64".to_owned()),
                            cores: Some(8),
                            ..MachineFacts::default()
                        };
                        facts_store.save_facts(&id, &target, &hardware).unwrap();
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join().unwrap();
        }

        let expected_entries = WORKERS * PER_WORKER;
        let document: serde_json::Value =
            serde_json::from_slice(&std::fs::read(notes.path()).unwrap()).unwrap();
        assert_eq!(
            document["machines"].as_object().unwrap().len(),
            expected_entries
        );
        for worker in 0..WORKERS {
            for index in 0..PER_WORKER {
                let id = format!("box-{worker}-{index}");
                let expected_note = format!("worker {worker} machine {index}");
                let target = format!("@box-{worker}-{index}.lan:22");
                assert_eq!(
                    notes.get_note(&id).unwrap().as_deref(),
                    Some(expected_note.as_str())
                );
                let stored = facts_store.get(&id, &target).unwrap().unwrap();
                assert_eq!(stored.cores, Some(8));
                assert_eq!(stored.arch.as_deref(), Some("x64"));
                assert_eq!(
                    document["machines"][id.as_str()]["description"],
                    expected_note.as_str()
                );
                assert_eq!(document["machines"][id.as_str()]["target"], target.as_str());
                assert_eq!(document["machines"][id.as_str()]["facts"]["cores"], 8);
            }
        }
    }
}
