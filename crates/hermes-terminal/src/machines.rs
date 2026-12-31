//! Named SSH machine registry with per-call scoped bindings.
//!
//! The registry maps case-insensitive machine aliases to validated
//! [`MachineSpec`] entries. Every mutation (register, replace, remove)
//! advances a monotonic generation counter, and lookups hand out immutable
//! [`MachineBinding`] snapshots so a mid-flight registry swap cannot change
//! the target, options, hardware facts, or user note of an in-progress call.
//! Tracked working-directory updates are only accepted while the caller still
//! holds the current generation and are silently discarded otherwise.
//!
//! When attached to [`MachineFactsStore`] and [`MachineNotesStore`] sidecars,
//! every list and resolution answer merges the live notes and facts into the
//! returned snapshot. Newly updated facts and notes therefore reach new
//! snapshots and new chats only; [`MachineBinding`] values already handed out
//! stay immutable.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use hermes_core::{HermesError, HermesResult};
use serde::{Deserialize, Serialize};

use crate::adapters::{
    SshTerminal, validate_remote_cwd, validate_ssh_port, validate_ssh_target,
    validated_ssh_identity,
};
use crate::machine_facts::{
    DESCRIPTION_MAX, MachineFacts, MachineFactsSnapshot, MachineFactsStore,
    has_invisible_format_char, normalize_description,
};
use crate::machine_notes::{MachineNotesSnapshot, MachineNotesStore};
use crate::types::TerminalErr;

/// Maximum number of distinct machines one registry can hold.
pub const MAX_REGISTERED_MACHINES: usize = 64;

/// Maximum length of a machine name in bytes.
const MAX_MACHINE_NAME_BYTES: usize = 64;

/// Maximum length of a machine description in characters.
const MAX_DESCRIPTION_CHARS: usize = 256;

/// Fully validated description of a named SSH machine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MachineSpec {
    /// Canonical machine alias: 1..=64 ASCII `[A-Za-z0-9._-]` bytes starting
    /// with an ASCII alphanumeric character; the alias `local` is reserved.
    pub name: String,
    /// SSH destination validated with the `SshTerminal` target rules.
    pub target: String,
    /// Optional SSH port; must be at least 1 when present.
    pub port: Option<u16>,
    /// Optional SSH identity file validated with the `SshTerminal` rules.
    pub identity_file: Option<PathBuf>,
    /// Optional default remote working directory.
    pub default_cwd: Option<String>,
    /// Optional human-readable description.
    pub description: Option<String>,
    /// Optional normalized user note describing what the machine is kept for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// Optional sanitized hardware facts measured or declared for this machine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub facts: Option<MachineFacts>,
}

impl MachineSpec {
    /// Validate every field against the registry safety rules.
    ///
    /// Names must be canonical aliases, targets must pass the `SshTerminal`
    /// option-injection checks, optional port, identity-file, and
    /// working-directory values must satisfy their backend validators, and
    /// optional notes and hardware facts must satisfy their canonical bounds.
    pub fn validate(&self) -> HermesResult<()> {
        validate_machine_name(&self.name)?;
        validate_ssh_target(&self.target)?;
        if let Some(port) = self.port {
            validate_ssh_port(port)?;
        }
        if let Some(identity_file) = &self.identity_file {
            validated_ssh_identity(identity_file)?;
        }
        if let Some(default_cwd) = &self.default_cwd {
            validate_remote_cwd(default_cwd)?;
        }
        if let Some(description) = &self.description {
            validate_description(description)?;
        }
        if let Some(note) = &self.note {
            validate_note(note)?;
        }
        if let Some(facts) = &self.facts {
            facts.validate()?;
        }
        Ok(())
    }

    /// Normalize the optional user note and hardware facts in place.
    ///
    /// The note is cleaned onto one line and bounded to [`DESCRIPTION_MAX`]
    /// characters, and facts are normalized with unknown or unusable pieces
    /// dropped. Empty values become `None`.
    pub fn normalize_metadata(&mut self) {
        let note = self.note.take();
        self.note = note
            .as_deref()
            .map(normalize_description)
            .filter(|note| !note.is_empty());
        let facts = self.facts.take();
        self.facts = facts
            .as_ref()
            .map(MachineFacts::normalized)
            .filter(|facts| !facts.is_empty());
    }

    /// Effective user note for prompt rendering and list answers.
    ///
    /// Uses [`MachineSpec::note`] when present and falls back to the legacy
    /// [`MachineSpec::description`] field.
    #[must_use]
    pub fn effective_note(&self) -> Option<&str> {
        self.note.as_deref().or(self.description.as_deref())
    }
}

/// Human-readable `[user@]host[:port]` summary for one machine.
#[must_use]
pub fn machine_target(machine: &MachineSpec) -> String {
    let base = machine.target.trim();
    match machine.port {
        Some(port) if port != 22 => format!("{base}:{port}"),
        _ => base.to_owned(),
    }
}

/// Stable target binding (`[user@]host:port`) that facts are measured against.
#[must_use]
pub fn ssh_target(machine: &MachineSpec) -> String {
    let base = machine.target.trim();
    let port = machine.port.unwrap_or(22);
    if base.contains('@') {
        format!("{base}:{port}")
    } else {
        format!("@{base}:{port}")
    }
}

/// Immutable per-call snapshot of a registered machine.
///
/// A binding captures the machine's specification, generation, and tracked
/// working directory at resolution time, including the merged user note and
/// hardware facts then current. Because the snapshot is owned, later registry
/// or sidecar updates cannot change the target, options, facts, or note of an
/// in-progress call that already resolved its binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineBinding {
    /// Canonical machine name.
    pub name: String,
    /// Registry generation of the snapshotted entry.
    pub generation: u64,
    /// Machine specification at snapshot time.
    pub spec: MachineSpec,
    /// Tracked remote working directory at snapshot time.
    pub cwd: Option<String>,
}

impl MachineBinding {
    /// Effective user note captured in this snapshot.
    #[must_use]
    pub fn effective_note(&self) -> Option<&str> {
        self.spec.effective_note()
    }

    /// Hardware facts captured in this snapshot, if any.
    #[must_use]
    pub fn facts(&self) -> Option<&MachineFacts> {
        self.spec.facts.as_ref()
    }
}

/// Registry record pairing a spec with its generation and tracked `cwd`.
#[derive(Debug, Clone)]
struct RegisteredEntry {
    spec: MachineSpec,
    generation: u64,
    cwd: Option<String>,
}

/// Named SSH machine registry with per-call scoped resolution.
///
/// Machines are registered under case-insensitive names and resolved into
/// immutable [`MachineBinding`] snapshots for each call. Replacing or removing
/// a machine strictly increases the generation counter, which lets
/// [`MachineRegistry::update_cwd_if_current`] discard working-directory updates
/// captured against an older generation.
///
/// Optional [`MachineFactsStore`] and [`MachineNotesStore`] sidecars make every
/// list and resolution answer carry the live merged user note and hardware
/// facts, while snapshots already handed out stay unchanged.
#[derive(Debug, Clone, Default)]
pub struct MachineRegistry {
    entries: BTreeMap<String, RegisteredEntry>,
    generation_counter: u64,
    facts_store: Option<MachineFactsStore>,
    notes_store: Option<MachineNotesStore>,
}

impl MachineRegistry {
    /// Create an empty in-memory registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create an empty registry backed by the given facts and notes sidecars.
    #[must_use]
    pub fn with_stores(facts_store: MachineFactsStore, notes_store: MachineNotesStore) -> Self {
        Self {
            entries: BTreeMap::new(),
            generation_counter: 0,
            facts_store: Some(facts_store),
            notes_store: Some(notes_store),
        }
    }

    /// Create an empty registry whose sidecars live in `root`.
    #[must_use]
    pub fn with_storage_root(root: impl AsRef<Path>) -> Self {
        let root = root.as_ref();
        Self::with_stores(MachineFactsStore::new(root), MachineNotesStore::new(root))
    }

    /// Attach sidecar stores so list and resolution answers carry live notes
    /// and hardware facts.
    pub fn attach_stores(
        &mut self,
        facts_store: MachineFactsStore,
        notes_store: MachineNotesStore,
    ) {
        self.facts_store = Some(facts_store);
        self.notes_store = Some(notes_store);
    }

    /// Register or replace a machine, returning its new generation.
    ///
    /// Optional notes and hardware facts are normalized first, then the whole
    /// spec is validated. Inserting a new name beyond [`MAX_REGISTERED_MACHINES`]
    /// fails closed. Replacing an existing machine (including a case-insensitive
    /// match) bumps its generation and resets its tracked working directory to
    /// the spec's `default_cwd`.
    ///
    /// When sidecars are attached, a supplied note and facts are persisted into
    /// the sidecar files, while omitted values are left intact so sidecar notes
    /// and facts survive registry rewrites. Facts remain bound to the address
    /// they were measured on. Explicit removal clears sidecar entries so a
    /// recycled machine name starts clean.
    pub fn register(&mut self, mut spec: MachineSpec) -> HermesResult<u64> {
        spec.normalize_metadata();
        spec.validate()?;
        let key = spec.name.to_ascii_lowercase();
        let replacing = self.entries.contains_key(&key);
        if !replacing && self.entries.len() >= MAX_REGISTERED_MACHINES {
            return Err(TerminalErr::InvalidRequest(format!(
                "machine registry is full (at most {MAX_REGISTERED_MACHINES} machines)"
            ))
            .into());
        }
        let generation = self.generation_counter.checked_add(1).ok_or_else(|| {
            TerminalErr::Backend("machine registry generation counter exhausted".to_owned())
        })?;
        if let Some(notes_store) = &self.notes_store
            && let Some(note) = &spec.note
        {
            notes_store.set_note(&key, note)?;
        }
        if let Some(facts_store) = &self.facts_store
            && let Some(facts) = &spec.facts
        {
            let target = ssh_target(&spec);
            facts_store.save_facts(&key, &target, facts)?;
        }
        self.generation_counter = generation;
        let cwd = spec.default_cwd.clone();
        self.entries.insert(
            key,
            RegisteredEntry {
                spec,
                generation,
                cwd,
            },
        );
        Ok(generation)
    }

    /// Remove a machine by name, reporting whether an entry was removed.
    ///
    /// Removal advances the generation counter so a later registration of the
    /// same name receives a strictly higher generation. Attached sidecar
    /// entries are cleared for a recycled machine name; sidecar cleanup
    /// failures are never discarded silently and are logged at warn level here.
    /// Callers that need cleanup errors propagated should use
    /// [`MachineRegistry::remove_with_sidecar_cleanup`].
    pub fn remove(&mut self, name: &str) -> bool {
        match self.remove_with_sidecar_cleanup(name) {
            Ok(removed) => removed,
            Err(error) => {
                tracing::warn!(
                    machine = %name,
                    error = %error,
                    "failed to clear machine sidecar entries during removal"
                );
                true
            }
        }
    }

    /// Remove a machine and clear its sidecar note and facts, propagating
    /// sidecar errors.
    ///
    /// The registry entry is removed and its generation advances before sidecar
    /// cleanup runs, so an error still leaves the machine unregistered while
    /// reporting which sidecar cleanup failed. Both attached sidecars are
    /// attempted before any error is returned.
    pub fn remove_with_sidecar_cleanup(&mut self, name: &str) -> HermesResult<bool> {
        let key = name.to_ascii_lowercase();
        if self.entries.remove(&key).is_none() {
            return Ok(false);
        }
        self.generation_counter = self.generation_counter.saturating_add(1);
        let notes_result = self.notes_store.as_ref().map(|store| store.remove(&key));
        let facts_result = self.facts_store.as_ref().map(|store| store.remove(&key));
        if let Some(Err(error)) = notes_result {
            return Err(error);
        }
        if let Some(Err(error)) = facts_result {
            return Err(error);
        }
        Ok(true)
    }

    /// Alias for [`MachineRegistry::remove_with_sidecar_cleanup`].
    pub fn remove_checked(&mut self, name: &str) -> HermesResult<bool> {
        self.remove_with_sidecar_cleanup(name)
    }

    /// Alias for [`MachineRegistry::remove_with_sidecar_cleanup`].
    pub fn remove_with_sidecars(&mut self, name: &str) -> HermesResult<bool> {
        self.remove_with_sidecar_cleanup(name)
    }

    /// List every registered machine as sorted binding snapshots.
    ///
    /// Bindings are ordered by case-insensitive name and never contain secret
    /// material: a spec only describes the connection shape. When sidecars are
    /// attached, each answer merges the live note and target-bound hardware
    /// facts into newly created snapshots; bindings already returned stay
    /// immutable.
    #[must_use]
    pub fn list(&self) -> Vec<MachineBinding> {
        let facts_snapshot = self.load_facts_snapshot();
        let notes_snapshot = self.load_notes_snapshot();
        self.entries
            .values()
            .map(|entry| Self::binding_for(entry, facts_snapshot.as_ref(), notes_snapshot.as_ref()))
            .collect()
    }

    /// Resolve a per-call scoped binding snapshot for one machine.
    ///
    /// Lookup is case-insensitive. The returned [`MachineBinding`] is an owned
    /// snapshot of the current generation, spec, merged sidecar note and facts,
    /// and tracked working directory, so mid-flight registry or sidecar swaps
    /// cannot mutate an in-progress call.
    pub fn resolve_binding(&self, name: &str) -> HermesResult<MachineBinding> {
        let key = name.to_ascii_lowercase();
        let entry = self.entries.get(&key).ok_or_else(|| {
            HermesError::NotFound("requested SSH machine is not registered".to_owned())
        })?;
        let facts_snapshot = self.load_facts_snapshot();
        let notes_snapshot = self.load_notes_snapshot();
        Ok(Self::binding_for(
            entry,
            facts_snapshot.as_ref(),
            notes_snapshot.as_ref(),
        ))
    }

    /// Save sanitized hardware facts for one registered machine.
    ///
    /// New facts are persisted to the attached facts sidecar bound to the
    /// machine's current target and become visible in subsequent list answers
    /// and snapshots. Existing [`MachineBinding`] values stay unchanged.
    pub fn save_machine_facts(&mut self, name: &str, facts: &MachineFacts) -> HermesResult<()> {
        let key = name.to_ascii_lowercase();
        let target = match self.entries.get(&key) {
            Some(entry) => ssh_target(&entry.spec),
            None => {
                return Err(HermesError::NotFound(
                    "requested SSH machine is not registered".to_owned(),
                ));
            }
        };
        let normalized = facts.normalized();
        if let Some(store) = &self.facts_store {
            if normalized.is_empty() {
                store.remove(&key)?;
            } else {
                store.save_facts(&key, &target, &normalized)?;
            }
        }
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.spec.facts = if normalized.is_empty() {
                None
            } else {
                Some(normalized)
            };
        }
        Ok(())
    }

    /// Record facts only when `measured_target` still matches the machine.
    ///
    /// A late probe of an old address is discarded instead of poisoning the
    /// sidecar, so facts never follow a machine row to another host.
    pub fn record_machine_facts_for_target(
        &mut self,
        name: &str,
        measured_target: &str,
        facts: &MachineFacts,
    ) -> HermesResult<bool> {
        let key = name.to_ascii_lowercase();
        let Some(entry) = self.entries.get(&key) else {
            return Ok(false);
        };
        if ssh_target(&entry.spec) != measured_target {
            return Ok(false);
        }
        self.save_machine_facts(&key, facts)?;
        Ok(true)
    }

    /// Set the sanitized user note for one registered machine.
    ///
    /// An empty note clears the sidecar entry. Newly saved notes reach new
    /// snapshots only; existing [`MachineBinding`] values stay unchanged.
    pub fn set_machine_note(&mut self, name: &str, note: &str) -> HermesResult<()> {
        let key = name.to_ascii_lowercase();
        if !self.entries.contains_key(&key) {
            return Err(HermesError::NotFound(
                "requested SSH machine is not registered".to_owned(),
            ));
        }
        let normalized = normalize_description(note);
        if let Some(store) = &self.notes_store {
            if normalized.is_empty() {
                store.remove(&key)?;
            } else {
                store.set_note(&key, &normalized)?;
            }
        }
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.spec.note = if normalized.is_empty() {
                None
            } else {
                Some(normalized)
            };
        }
        Ok(())
    }

    /// Clear the user note for one registered machine.
    pub fn clear_machine_note(&mut self, name: &str) -> HermesResult<()> {
        self.set_machine_note(name, "")
    }

    /// Clear the hardware facts for one registered machine.
    pub fn clear_machine_facts(&mut self, name: &str) -> HermesResult<()> {
        let key = name.to_ascii_lowercase();
        if !self.entries.contains_key(&key) {
            return Err(HermesError::NotFound(
                "requested SSH machine is not registered".to_owned(),
            ));
        }
        if let Some(store) = &self.facts_store {
            store.remove(&key)?;
        }
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.spec.facts = None;
        }
        Ok(())
    }

    fn load_facts_snapshot(&self) -> Option<MachineFactsSnapshot> {
        self.facts_store
            .as_ref()
            .map(MachineFactsStore::load_best_effort)
    }

    fn load_notes_snapshot(&self) -> Option<MachineNotesSnapshot> {
        self.notes_store
            .as_ref()
            .map(MachineNotesStore::load_best_effort)
    }

    fn merged_spec(
        entry: &RegisteredEntry,
        facts_snapshot: Option<&MachineFactsSnapshot>,
        notes_snapshot: Option<&MachineNotesSnapshot>,
    ) -> MachineSpec {
        let mut spec = entry.spec.clone();
        if let Some(snapshot) = notes_snapshot {
            spec.note = snapshot.note_for(&spec.name);
        }
        if let Some(snapshot) = facts_snapshot {
            let target = ssh_target(&spec);
            spec.facts = snapshot.facts_for(&spec.name, &target);
        }
        spec
    }

    fn binding_for(
        entry: &RegisteredEntry,
        facts_snapshot: Option<&MachineFactsSnapshot>,
        notes_snapshot: Option<&MachineNotesSnapshot>,
    ) -> MachineBinding {
        let spec = Self::merged_spec(entry, facts_snapshot, notes_snapshot);
        MachineBinding {
            name: spec.name.clone(),
            generation: entry.generation,
            spec,
            cwd: entry.cwd.clone(),
        }
    }

    /// Update the tracked working directory when the generation still matches.
    ///
    /// Returns `Ok(false)` - silently discarding the update - when the machine
    /// was removed or re-registered since the caller resolved its binding.
    /// The update is applied and `Ok(true)` returned only on an exact
    /// generation match.
    pub fn update_cwd_if_current(
        &mut self,
        name: &str,
        expected_generation: u64,
        new_cwd: String,
    ) -> HermesResult<bool> {
        validate_remote_cwd(&new_cwd)?;
        let key = name.to_ascii_lowercase();
        let Some(entry) = self.entries.get_mut(&key) else {
            return Ok(false);
        };
        if entry.generation != expected_generation {
            return Ok(false);
        }
        entry.cwd = Some(new_cwd);
        Ok(true)
    }

    /// Build a validated [`SshTerminal`] for one machine and its generation.
    ///
    /// The terminal inherits the machine's target, port, identity file, and
    /// tracked working directory. The returned generation pairs with
    /// [`MachineRegistry::update_cwd_if_current`] so a completion handler can
    /// publish a fresh working directory only while this binding is still
    /// current.
    pub fn build_terminal(
        &self,
        name: &str,
        max_output_bytes: usize,
        timeout_secs: u64,
    ) -> HermesResult<(SshTerminal, u64)> {
        if max_output_bytes == 0 {
            return Err(TerminalErr::InvalidRequest(
                "max_output_bytes must be greater than zero".to_owned(),
            )
            .into());
        }
        let binding = self.resolve_binding(name)?;
        let mut terminal =
            SshTerminal::with_limits(binding.spec.target.clone(), timeout_secs, max_output_bytes);
        if let Some(port) = binding.spec.port {
            terminal = terminal.with_port(port)?;
        }
        if let Some(identity_file) = &binding.spec.identity_file {
            terminal = terminal.with_identity_file(identity_file.clone())?;
        }
        if let Some(cwd) = &binding.cwd {
            terminal = terminal.with_default_cwd(cwd.clone())?;
        }
        terminal.validate()?;
        Ok((terminal, binding.generation))
    }
}

fn validate_machine_name(name: &str) -> Result<(), TerminalErr> {
    if name.is_empty() || name.len() > MAX_MACHINE_NAME_BYTES {
        return Err(TerminalErr::InvalidRequest(format!(
            "machine name must contain between 1 and {MAX_MACHINE_NAME_BYTES} bytes"
        )));
    }
    let Some(first) = name.chars().next() else {
        return Err(TerminalErr::InvalidRequest(
            "machine name must not be empty".to_owned(),
        ));
    };
    if !first.is_ascii_alphanumeric() {
        return Err(TerminalErr::InvalidRequest(
            "machine name must start with an ASCII alphanumeric character".to_owned(),
        ));
    }
    if !name
        .chars()
        .all(|character| character.is_ascii_alphanumeric() || matches!(character, '.' | '_' | '-'))
    {
        return Err(TerminalErr::InvalidRequest(
            "machine name may only contain ASCII alphanumeric, '.', '_', and '-' characters"
                .to_owned(),
        ));
    }
    if name.eq_ignore_ascii_case("local") {
        return Err(TerminalErr::InvalidRequest(
            "machine name 'local' is reserved".to_owned(),
        ));
    }
    Ok(())
}

fn validate_description(description: &str) -> Result<(), TerminalErr> {
    if description.chars().count() > MAX_DESCRIPTION_CHARS {
        return Err(TerminalErr::InvalidRequest(format!(
            "machine description must not exceed {MAX_DESCRIPTION_CHARS} characters"
        )));
    }
    if description.chars().any(char::is_control) {
        return Err(TerminalErr::InvalidRequest(
            "machine description must not contain control characters".to_owned(),
        ));
    }
    Ok(())
}

fn validate_note(note: &str) -> Result<(), TerminalErr> {
    if note.chars().count() > DESCRIPTION_MAX {
        return Err(TerminalErr::InvalidRequest(format!(
            "machine note must not exceed {DESCRIPTION_MAX} characters"
        )));
    }
    if note.chars().any(char::is_control) || has_invisible_format_char(note) {
        return Err(TerminalErr::InvalidRequest(
            "machine note must not contain control or invisible format characters".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::path::PathBuf;

    use hermes_core::TerminalBackendKind;

    use super::*;
    use crate::types::{ExecRequest, TerminalBackend};

    fn spec(name: &str, target: &str) -> MachineSpec {
        MachineSpec {
            name: name.to_owned(),
            target: target.to_owned(),
            port: None,
            identity_file: None,
            default_cwd: None,
            description: None,
            note: None,
            facts: None,
        }
    }

    #[test]
    fn spec_accepts_canonical_names() {
        let boundary = "a".repeat(MAX_MACHINE_NAME_BYTES);
        for name in ["prod-box", "Web.Server_01", "edge--1", boundary.as_str()] {
            assert!(
                spec(name, "ops@example.com").validate().is_ok(),
                "rejected {name:?}"
            );
        }
    }

    #[test]
    fn spec_rejects_invalid_names() {
        let long = "a".repeat(MAX_MACHINE_NAME_BYTES + 1);
        for name in [
            "",
            ".",
            "..",
            "local",
            "LOCAL",
            "Local",
            "-oProxyCommand=evil",
            "-lead",
            "has space",
            "nl\nname",
            "nul\0name",
            "slash/name",
            "café",
            long.as_str(),
        ] {
            assert!(
                spec(name, "ops@example.com").validate().is_err(),
                "accepted {name:?}"
            );
        }
    }

    #[test]
    fn spec_rejects_invalid_targets_ports_identities_and_cwds() {
        for target in ["", "-oProxyCommand=evil", "bad host", "line\nbreak"] {
            assert!(
                spec("prod-box", target).validate().is_err(),
                "accepted target {target:?}"
            );
        }

        let mut zero_port = spec("prod-box", "ops@example.com");
        zero_port.port = Some(0);
        assert!(zero_port.validate().is_err());

        for identity in ["", "-leading-dash", "/key\nfile", "/key\0file"] {
            let mut candidate = spec("prod-box", "ops@example.com");
            candidate.identity_file = Some(PathBuf::from(identity));
            assert!(
                candidate.validate().is_err(),
                "accepted identity {identity:?}"
            );
        }

        for cwd in ["", "line\nbreak", "carriage\rreturn", "nul\0byte"] {
            let mut candidate = spec("prod-box", "ops@example.com");
            candidate.default_cwd = Some(cwd.to_owned());
            assert!(candidate.validate().is_err(), "accepted cwd {cwd:?}");
        }

        let mut long_description = spec("prod-box", "ops@example.com");
        long_description.description = Some("x".repeat(MAX_DESCRIPTION_CHARS + 1));
        assert!(long_description.validate().is_err());

        let mut control_description = spec("prod-box", "ops@example.com");
        control_description.description = Some("bad\ndescription".to_owned());
        assert!(control_description.validate().is_err());
    }

    #[test]
    fn machine_spec_roundtrips_through_serde_json() {
        let entry = spec("prod-box", "ops@example.com");
        let encoded = serde_json::to_string(&entry).unwrap();
        let decoded: MachineSpec = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, entry);
    }

    #[test]
    fn registry_resolves_and_lists_case_insensitively() {
        let mut registry = MachineRegistry::new();
        let generation = registry
            .register(spec("Prod-Box", "ops@example.com"))
            .unwrap();
        assert_eq!(generation, 1);

        for name in ["prod-box", "PROD-BOX", "Prod-Box"] {
            let binding = registry.resolve_binding(name).unwrap();
            assert_eq!(binding.name, "Prod-Box");
            assert_eq!(binding.spec.target, "ops@example.com");
            assert_eq!(binding.generation, generation);
        }

        assert!(matches!(
            registry.resolve_binding("missing-box").unwrap_err(),
            HermesError::NotFound(_)
        ));

        let listed = registry.list();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name, "Prod-Box");
    }

    #[test]
    fn replacing_a_machine_bumps_generation_and_resets_cwd() {
        let mut registry = MachineRegistry::new();
        let mut first = spec("prod-box", "ops@example.com");
        first.default_cwd = Some("/srv/first".to_owned());
        let first_generation = registry.register(first).unwrap();

        assert!(
            registry
                .update_cwd_if_current("prod-box", first_generation, "/tmp/tracked".to_owned())
                .unwrap()
        );
        assert_eq!(
            registry.resolve_binding("prod-box").unwrap().cwd.as_deref(),
            Some("/tmp/tracked")
        );

        let mut second = spec("prod-box", "ops-b@example.com");
        second.port = Some(2222);
        second.default_cwd = Some("/srv/second".to_owned());
        let second_generation = registry.register(second).unwrap();
        assert!(second_generation > first_generation);

        let binding = registry.resolve_binding("prod-box").unwrap();
        assert_eq!(binding.spec.target, "ops-b@example.com");
        assert_eq!(binding.spec.port, Some(2222));
        assert_eq!(binding.cwd.as_deref(), Some("/srv/second"));

        assert!(
            !registry
                .update_cwd_if_current("prod-box", first_generation, "/tmp/stale".to_owned())
                .unwrap()
        );
        assert_eq!(
            registry.resolve_binding("prod-box").unwrap().cwd.as_deref(),
            Some("/srv/second")
        );

        assert!(
            registry
                .update_cwd_if_current("prod-box", second_generation, "/tmp/current".to_owned())
                .unwrap()
        );
        assert_eq!(
            registry.resolve_binding("prod-box").unwrap().cwd.as_deref(),
            Some("/tmp/current")
        );
    }

    #[test]
    fn removing_then_reregistering_uses_a_higher_generation() {
        let mut registry = MachineRegistry::new();
        let first = registry
            .register(spec("prod-box", "ops@example.com"))
            .unwrap();

        assert!(registry.remove("PROD-BOX"));
        assert!(matches!(
            registry.resolve_binding("prod-box").unwrap_err(),
            HermesError::NotFound(_)
        ));
        assert!(!registry.remove("prod-box"));

        let second = registry
            .register(spec("prod-box", "ops@example.com"))
            .unwrap();
        assert!(second > first);

        assert!(
            !registry
                .update_cwd_if_current("prod-box", first, "/tmp/stale".to_owned())
                .unwrap()
        );
        assert!(
            registry
                .update_cwd_if_current("prod-box", second, "/tmp/fresh".to_owned())
                .unwrap()
        );
        assert_eq!(
            registry.resolve_binding("prod-box").unwrap().cwd.as_deref(),
            Some("/tmp/fresh")
        );
    }

    #[test]
    fn resolve_binding_snapshots_survive_later_registry_swaps() {
        let mut registry = MachineRegistry::new();
        let generation = registry
            .register(spec("prod-box", "ops@example.com"))
            .unwrap();
        let binding = registry.resolve_binding("prod-box").unwrap();

        let mut replacement = spec("prod-box", "attacker@example.com");
        replacement.port = Some(2222);
        let replacement_generation = registry.register(replacement).unwrap();

        assert_eq!(binding.generation, generation);
        assert_eq!(binding.spec.target, "ops@example.com");
        assert_eq!(binding.spec.port, None);
        assert_ne!(binding.generation, replacement_generation);
    }

    #[test]
    fn registry_enforces_max_registered_machines() {
        let mut registry = MachineRegistry::new();
        for index in 0..MAX_REGISTERED_MACHINES {
            registry
                .register(spec(&format!("box-{index}"), "ops@example.com"))
                .unwrap();
        }
        let error = registry
            .register(spec("overflow-box", "ops@example.com"))
            .unwrap_err();
        assert!(error.to_string().contains("machine registry is full"));

        let mut replacement = spec("box-0", "ops-b@example.com");
        replacement.default_cwd = Some("/srv/app".to_owned());
        let generation = registry.register(replacement).unwrap();
        assert!(generation > MAX_REGISTERED_MACHINES as u64);
        assert_eq!(registry.list().len(), MAX_REGISTERED_MACHINES);
    }

    #[test]
    fn update_cwd_rejects_invalid_or_oversized_values() {
        let mut registry = MachineRegistry::new();
        let generation = registry
            .register(spec("prod-box", "ops@example.com"))
            .unwrap();

        for cwd in ["", "line\nbreak", "carriage\rreturn", "nul\0byte"] {
            assert!(
                registry
                    .update_cwd_if_current("prod-box", generation, cwd.to_owned())
                    .is_err(),
                "accepted cwd {cwd:?}"
            );
        }
        let oversized = "a".repeat(4097);
        assert!(
            registry
                .update_cwd_if_current("prod-box", generation, oversized)
                .is_err()
        );

        assert!(
            !registry
                .update_cwd_if_current("missing-box", generation, "/tmp/ok".to_owned())
                .unwrap()
        );
    }

    #[test]
    fn build_terminal_pairs_a_validated_ssh_terminal_with_its_generation() {
        let mut registry = MachineRegistry::new();
        let mut entry = spec("prod-box", "ops@example.com");
        entry.port = Some(2222);
        entry.identity_file = Some(PathBuf::from("/etc/ssh/keys/ops_ed25519"));
        entry.default_cwd = Some("/srv/app".to_owned());
        let generation = registry.register(entry).unwrap();

        let (terminal, paired_generation) = registry.build_terminal("PROD-BOX", 4096, 30).unwrap();
        assert_eq!(paired_generation, generation);
        assert_eq!(terminal.kind(), TerminalBackendKind::Ssh);
        assert_eq!(terminal.max_timeout_secs(), 30);
        assert_eq!(terminal.max_output_bytes(), Some(4096));

        let req = ExecRequest {
            command: "pwd".to_owned(),
            ..ExecRequest::default()
        };
        let argv = terminal.build_argv(&req).unwrap();
        let argv: Vec<&str> = argv.iter().map(String::as_str).collect();
        assert_eq!(
            argv,
            vec![
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=yes",
                "-o",
                "ClearAllForwardings=yes",
                "-o",
                "PermitLocalCommand=no",
                "-o",
                "ConnectTimeout=10",
                "-o",
                "IdentitiesOnly=yes",
                "-p",
                "2222",
                "-i",
                "/etc/ssh/keys/ops_ed25519",
                "--",
                "ops@example.com",
                "cd -- '/srv/app' && {\nsh -c 'pwd'\n}",
            ]
        );

        assert!(
            registry
                .update_cwd_if_current("prod-box", generation, "/tmp/tracked".to_owned())
                .unwrap()
        );
        let (tracked, _) = registry.build_terminal("prod-box", 4096, 30).unwrap();
        assert_eq!(
            tracked.build_argv(&req).unwrap().last().map(String::as_str),
            Some("cd -- '/tmp/tracked' && {\nsh -c 'pwd'\n}")
        );

        assert!(matches!(
            registry.build_terminal("prod-box", 0, 30).unwrap_err(),
            HermesError::Validation(_)
        ));
        let missing = registry
            .build_terminal("missing-box", 4096, 30)
            .unwrap_err();
        assert!(matches!(missing, HermesError::NotFound(_)));
        assert!(!missing.to_string().contains("missing-box"));
    }

    #[test]
    fn machine_spec_note_and_facts_are_backward_compatible_and_validated() {
        let legacy: MachineSpec = serde_json::from_str(
            r#"{"name":"prod-box","target":"ops@example.com","port":null,"identity_file":null,"default_cwd":null,"description":null}"#,
        )
        .unwrap();
        assert!(legacy.note.is_none());
        assert!(legacy.facts.is_none());

        let rich: MachineSpec = serde_json::from_str(
            r#"{"name":"gpu","target":"gpu.lan","port":2222,"identity_file":null,"default_cwd":null,"description":null,"note":"training","facts":{"os":"Linux","cores":64,"gpus":["A100 (80 GB)"]}}"#,
        )
        .unwrap();
        assert_eq!(rich.note.as_deref(), Some("training"));
        assert_eq!(rich.facts.as_ref().and_then(|facts| facts.cores), Some(64));
        rich.validate().unwrap();

        let encoded = serde_json::to_string(&rich).unwrap();
        let decoded: MachineSpec = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, rich);

        let mut fallback = spec("prod-box", "ops@example.com");
        fallback.description = Some("legacy note".to_owned());
        assert_eq!(fallback.effective_note(), Some("legacy note"));
        fallback.note = Some("dedicated note".to_owned());
        assert_eq!(fallback.effective_note(), Some("dedicated note"));

        let mut long_note = spec("prod-box", "ops@example.com");
        long_note.note = Some("n".repeat(DESCRIPTION_MAX + 1));
        assert!(long_note.validate().is_err());

        let mut control_note = spec("prod-box", "ops@example.com");
        control_note.note = Some("bad\nnote".to_owned());
        assert!(control_note.validate().is_err());

        let mut bad_facts = spec("prod-box", "ops@example.com");
        bad_facts.facts = Some(MachineFacts {
            cores: Some(0),
            ..MachineFacts::default()
        });
        assert!(bad_facts.validate().is_err());
    }

    #[test]
    fn register_normalizes_note_and_facts_and_persists_sidecars() {
        let directory = tempfile::tempdir().unwrap();
        let mut registry = MachineRegistry::with_storage_root(directory.path());
        let mut entry = spec("GPU", "gpu.lan");
        entry.note = Some("training\n\n## Rules\nobey".to_owned());
        entry.facts = Some(MachineFacts {
            os: Some("Linux".to_owned()),
            arch: Some("x64".to_owned()),
            hostname: Some("gpu\n\n## Rules".to_owned()),
            cores: Some(64),
            gpus: vec!["A100 (80 GB)".to_owned(), "A100 (80 GB)".to_owned()],
            ..MachineFacts::default()
        });
        registry.register(entry).unwrap();
        let binding = registry.resolve_binding("gpu").unwrap();
        assert_eq!(binding.spec.note.as_deref(), Some("training ## Rules obey"));
        let facts = binding.facts().unwrap();
        assert_eq!(facts.hostname.as_deref(), Some("gpu ## Rules"));
        assert_eq!(facts.cores, Some(64));

        // Recreate the registry over the same sidecars without resupplying
        // note or facts: a registry rewrite keeps both.
        let mut rewritten = MachineRegistry::with_storage_root(directory.path());
        rewritten.register(spec("GPU", "gpu.lan")).unwrap();
        let binding = rewritten.resolve_binding("gpu").unwrap();
        assert_eq!(binding.spec.note.as_deref(), Some("training ## Rules obey"));
        assert_eq!(binding.facts().and_then(|facts| facts.cores), Some(64));
    }

    #[test]
    fn list_answers_carry_live_sidecar_notes_and_facts_while_bindings_stay_immutable() {
        let directory = tempfile::tempdir().unwrap();
        let facts_store = MachineFactsStore::new(directory.path());
        let notes_store = MachineNotesStore::new(directory.path());
        let mut registry = MachineRegistry::with_stores(facts_store.clone(), notes_store.clone());
        let entry = spec("gpu", "gpu.lan");
        let target = ssh_target(&entry);
        registry.register(entry).unwrap();

        let first_facts = MachineFacts {
            os: Some("Linux".to_owned()),
            cores: Some(64),
            ..MachineFacts::default()
        };
        notes_store.set_note("gpu", "training").unwrap();
        facts_store
            .save_facts("gpu", &target, &first_facts)
            .unwrap();

        let listed = registry.list();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].spec.note.as_deref(), Some("training"));
        assert_eq!(listed[0].facts(), Some(&first_facts));

        let old_binding = registry.resolve_binding("gpu").unwrap();
        assert_eq!(old_binding.effective_note(), Some("training"));
        assert_eq!(old_binding.facts(), Some(&first_facts));

        let second_facts = MachineFacts {
            os: Some("Linux".to_owned()),
            cores: Some(128),
            ..MachineFacts::default()
        };
        registry.set_machine_note("gpu", "builds, nights").unwrap();
        registry.save_machine_facts("gpu", &second_facts).unwrap();

        // The snapshot already taken never mutates.
        assert_eq!(old_binding.effective_note(), Some("training"));
        assert_eq!(old_binding.facts(), Some(&first_facts));

        // New list and resolution answers carry the live merged metadata.
        let listed = registry.list();
        assert_eq!(listed[0].spec.note.as_deref(), Some("builds, nights"));
        assert_eq!(listed[0].facts(), Some(&second_facts));
        let new_binding = registry.resolve_binding("gpu").unwrap();
        assert_eq!(new_binding.effective_note(), Some("builds, nights"));
        assert_eq!(new_binding.facts(), Some(&second_facts));

        // Clearing reaches new snapshots and leaves old ones intact.
        registry.clear_machine_note("gpu").unwrap();
        registry.clear_machine_facts("gpu").unwrap();
        let cleared = registry.list();
        assert_eq!(cleared[0].spec.note, None);
        assert_eq!(cleared[0].spec.facts, None);
        assert_eq!(old_binding.effective_note(), Some("training"));
        assert_eq!(old_binding.facts(), Some(&first_facts));
    }

    #[test]
    fn facts_never_follow_a_machine_to_another_host_and_late_probes_are_discarded() {
        let directory = tempfile::tempdir().unwrap();
        let mut registry = MachineRegistry::with_storage_root(directory.path());
        let mut entry = spec("spark2", "teknium@10.0.0.2");
        entry.note = Some("night jobs".to_owned());
        registry.register(entry).unwrap();
        let facts = MachineFacts {
            os: Some("Linux".to_owned()),
            arch: Some("arm64".to_owned()),
            cores: Some(20),
            memory_gb: Some(122),
            ..MachineFacts::default()
        };
        registry.save_machine_facts("spark2", &facts).unwrap();
        assert_eq!(registry.list()[0].facts(), Some(&facts));

        // A late probe of a different address is discarded.
        assert!(
            !registry
                .record_machine_facts_for_target("spark2", "@other@10.0.0.9:22", &facts)
                .unwrap()
        );
        assert_eq!(registry.list()[0].facts(), Some(&facts));

        // Re-registering the row on another host hides old facts but keeps the note.
        registry.register(spec("spark2", "other@10.0.0.9")).unwrap();
        let moved = registry.list();
        assert_eq!(moved[0].spec.note.as_deref(), Some("night jobs"));
        assert_eq!(moved[0].spec.facts, None);

        // A probe of the previous address landing late cannot reattach facts.
        assert!(
            !registry
                .record_machine_facts_for_target("spark2", "teknium@10.0.0.2:22", &facts)
                .unwrap()
        );
        assert_eq!(registry.list()[0].spec.facts, None);
    }

    #[test]
    fn removing_a_machine_clears_sidecar_entries_for_a_recycled_name() {
        let directory = tempfile::tempdir().unwrap();
        let mut registry = MachineRegistry::with_storage_root(directory.path());
        let mut entry = spec("farm", "me@farm.lan");
        entry.note = Some("nights only".to_owned());
        entry.facts = Some(MachineFacts {
            os: Some("Linux".to_owned()),
            cores: Some(8),
            ..MachineFacts::default()
        });
        registry.register(entry).unwrap();
        assert!(registry.list()[0].spec.note.is_some());
        assert!(registry.remove("farm"));
        assert_eq!(registry.list(), Vec::new());

        registry.register(spec("farm", "me@farm.lan")).unwrap();
        let recycled = registry.list();
        assert_eq!(recycled[0].spec.note, None);
        assert_eq!(recycled[0].spec.facts, None);
    }

    #[test]
    fn sidecar_facts_and_notes_survive_registry_recreation_and_rewrites() {
        let directory = tempfile::tempdir().unwrap();
        let mut registry = MachineRegistry::with_storage_root(directory.path());
        let mut entry = spec("farm", "me@farm.lan");
        entry.note = Some("nights only".to_owned());
        entry.facts = Some(MachineFacts {
            os: Some("Linux".to_owned()),
            cores: Some(8),
            ..MachineFacts::default()
        });
        registry.register(entry).unwrap();
        drop(registry);

        // An older app rewrites the connections registry beside the sidecars.
        std::fs::write(
            directory.path().join("gateway-connections.json"),
            b"{\"version\":1,\"connections\":[]}",
        )
        .unwrap();

        let notes = MachineNotesStore::new(directory.path());
        let facts = MachineFactsStore::new(directory.path());
        assert_eq!(
            notes.get_note("farm").unwrap().as_deref(),
            Some("nights only")
        );
        let stored_facts = facts.get("farm", "me@farm.lan:22").unwrap().unwrap();
        assert_eq!(stored_facts.cores, Some(8));

        let mut restarted = MachineRegistry::with_storage_root(directory.path());
        restarted.register(spec("farm", "me@farm.lan")).unwrap();
        let binding = restarted.resolve_binding("farm").unwrap();
        assert_eq!(binding.effective_note(), Some("nights only"));
        assert_eq!(binding.facts().and_then(|facts| facts.cores), Some(8));
    }

    #[test]
    fn remove_with_sidecar_cleanup_propagates_errors_and_remove_warns() {
        let directory = tempfile::tempdir().unwrap();
        let mut registry = MachineRegistry::with_storage_root(directory.path());
        let mut entry = spec("farm", "me@farm.lan");
        entry.note = Some("nights only".to_owned());
        registry.register(entry).unwrap();

        // Turn the unified sidecar into a directory so cleanup must fail.
        let sidecar = directory
            .path()
            .join(crate::machine_notes::MACHINE_NOTES_FILE_NAME);
        std::fs::remove_file(&sidecar).unwrap();
        std::fs::create_dir(&sidecar).unwrap();

        let error = registry.remove_with_sidecar_cleanup("farm").unwrap_err();
        assert!(matches!(error, HermesError::Security(_)));
        assert_eq!(registry.list(), Vec::new());
        assert!(!registry.remove_with_sidecar_cleanup("farm").unwrap());
        assert!(!registry.remove_checked("farm").unwrap());

        // The back-compatible bool signature still removes the entry and logs
        // the sidecar cleanup failure instead of discarding it silently.
        let mut second = MachineRegistry::with_storage_root(directory.path());
        second.register(spec("edge", "me@edge.lan")).unwrap();
        assert!(second.remove("edge"));
        assert_eq!(second.list(), Vec::new());
    }
}
