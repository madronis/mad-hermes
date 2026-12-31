//! Local plugin manifest validation, catalog provenance linking, capability enforcement, tamper
//! detection, lifecycle management, and per-manager lazy discovery sweep coordination.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, ThreadId};
use std::time::{Duration, Instant};

use hermes_core::paths::split_trusted_os_prefix;
use hermes_core::{HermesError, HermesHome, HermesResult, ensure_private_dir, reject_yaml_aliases};
use hermes_security::{PathPolicy, Redactor};
use serde::{Deserialize, Serialize};
use time::OffsetDateTime;
use url::Url;
use uuid::Uuid;
use walkdir::WalkDir;

use crate::plugin_loadable_check::{DesktopEntrySyntax, check_desktop_entry_syntax};
use crate::plugin_surface::PluginUpdateSurface;
use crate::support::{
    acquire_exclusive_lock, atomic_write_private, normalize_sha256_hex, read_file_bounded,
    read_opened_regular_file_bounded, read_to_string_bounded, reject_symlink,
    validate_safe_relative_path, validate_slug, verify_sha256_hex,
};
use crate::updater::SemVer;

/// Canonical JSON manifest filename inside a plugin directory.
pub const PLUGIN_MANIFEST_JSON: &str = "plugin.json";

/// Optional YAML manifest filename inside a plugin directory.
pub const PLUGIN_MANIFEST_YAML: &str = "plugin.yaml";

/// Lockfile filename stored under `<home>/plugins/`.
pub const PLUGIN_LOCK_FILENAME: &str = "plugins.lock.json";

/// Current plugin lockfile schema version.
pub const PLUGIN_LOCK_SCHEMA_VERSION: u32 = 1;

/// Maximum allowed size of a `plugin.json` / `plugin.yaml` manifest file (256 KiB).
pub const MAX_PLUGIN_MANIFEST_BYTES: usize = 256 * 1024;

/// Maximum allowed size of a plugin entrypoint binary or bundled asset (16 MiB).
pub const MAX_PLUGIN_ENTRY_BYTES: usize = 16 * 1024 * 1024;

/// Maximum allowed size of `plugins.lock.json` (2 MiB).
pub const MAX_PLUGIN_LOCK_BYTES: usize = 2 * 1024 * 1024;

/// Maximum directory nesting depth allowed inside a plugin bundle.
const MAX_PLUGIN_WALK_DEPTH: usize = 16;

/// Maximum byte length of one normalized relative path inside a plugin bundle.
const MAX_BUNDLE_RELATIVE_PATH_BYTES: usize = 1024;

/// Maximum number of regular files allowed inside a plugin bundle.
const MAX_PLUGIN_FILES: usize = 256;

/// Maximum total number of directory entries (files, directories, and symlinks) traversed or
/// created inside a plugin bundle.
const MAX_PLUGIN_ENTRIES: usize = MAX_PLUGIN_FILES.saturating_mul(4);

/// Maximum cumulative byte size across all files in a plugin bundle (32 MiB).
const MAX_PLUGIN_TOTAL_BYTES: u64 = 32 * 1024 * 1024;

/// Prefix for sibling temporary staging and backup directories created during plugin installs.
const PLUGIN_STAGING_PREFIX: &str = ".install-staging-";

/// Sibling advisory lockfile serializing `plugins.lock.json` read-modify-write mutations.
const PLUGIN_LOCK_MUTEX_FILENAME: &str = ".plugins-lock.lock";

/// Maximum allowed plugin description length.
const MAX_DESCRIPTION_LEN: usize = 1024;

/// Directory name prefix for package-scoped companion state.
const COMPANION_STATE_PREFIX: &str = "pkg-";

/// Capabilities a plugin may declare in its manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PluginCapability {
    /// Register custom tools into the agent tool registry.
    Tools,
    /// Subscribe to lifecycle hooks (before/after turn, tool call, session events).
    Hooks,
    /// Supply an LLM provider adapter.
    Providers,
    /// Supply an external messaging channel bridge.
    Channels,
    /// Supply a named, scope-isolating secret-store provider.
    SecretStore,
    /// Read files inside the active workspace.
    ReadWorkspace,
    /// Perform outbound network requests.
    Network,
}

impl PluginCapability {
    /// Every defined [`PluginCapability`] variant.
    pub const ALL: [Self; 7] = [
        Self::Tools,
        Self::Hooks,
        Self::Providers,
        Self::Channels,
        Self::SecretStore,
        Self::ReadWorkspace,
        Self::Network,
    ];

    /// Canonical lowercase identifier matching the manifest's `snake_case` form.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tools => "tools",
            Self::Hooks => "hooks",
            Self::Providers => "providers",
            Self::Channels => "channels",
            Self::SecretStore => "secret_store",
            Self::ReadWorkspace => "read_workspace",
            Self::Network => "network",
        }
    }
}

/// Canonical name of the read-only model HTTP response observation hook.
///
/// Ported from upstream `19bc33670d1` ("feat(plugins): observe model HTTP response
/// metadata"). The hook fires on the `hermes-providers` HTTP transports when the
/// headers of a model HTTP response arrive - before the body is parsed or streamed,
/// covering error statuses and every retry - and is dispatched from
/// `hermes_providers::llm_http_response` as a typed, bounded, secret-redacted event.
/// The name must stay in sync with `hermes_providers::LLM_HTTP_RESPONSE_HOOK`; the
/// two crates are independent, so each pins its own spelling by test.
pub const LLM_HTTP_RESPONSE_HOOK: &str = "llm_http_response";

/// Isolation regime a plugin hook registration is audited against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PluginHookIsolation {
    /// In-process dispatch on the thread or task that produced the event.
    InProcess,
    /// Host-isolated plugin process (upstream `plugins.isolation: host`).
    HostProcess,
    /// Out-of-process shell-hook dispatch.
    Shell,
}

/// Registration and dispatch policy enforced for one supported plugin lifecycle hook.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct PluginHookPolicy {
    /// Canonical hook name.
    pub hook: &'static str,
    /// One-line summary of when the hook fires.
    pub description: &'static str,
    /// Capability a plugin manifest must declare to register the hook.
    pub required_capability: PluginCapability,
    /// Observer-only hook: results are ignored and it can never alter control flow.
    pub read_only_observer: bool,
    /// Payload is bounded and secret-redacted before crossing the plugin boundary.
    pub bounded_payload: bool,
    /// Hook errors are non-fatal and never abort the observed operation.
    pub non_fatal: bool,
    /// Observers run inline on the thread or task that produced the event, so only
    /// synchronous callbacks may register.
    pub caller_thread: bool,
}

/// Every supported plugin lifecycle hook, keyed by canonical name.
pub const PLUGIN_HOOK_POLICIES: &[PluginHookPolicy] = &[PluginHookPolicy {
    hook: LLM_HTTP_RESPONSE_HOOK,
    description: "model HTTP response headers arrive, before body parsing or streaming",
    required_capability: PluginCapability::Hooks,
    read_only_observer: true,
    bounded_payload: true,
    non_fatal: true,
    caller_thread: true,
}];

/// Return the enforced policy for `hook`, or `None` when no such hook is supported.
#[must_use]
pub fn plugin_hook_policy(hook: &str) -> Option<&'static PluginHookPolicy> {
    PLUGIN_HOOK_POLICIES
        .iter()
        .find(|policy| policy.hook == hook)
}

/// Validate that a plugin whose manifest declared `capabilities` may register `hook`.
///
/// Fails with [`HermesError::Validation`] for an unsupported hook name and
/// [`HermesError::Security`] when the manifest did not declare the hook's required
/// capability, mirroring the capability gate applied to manifest declarations at
/// install time.
pub fn validate_plugin_hook_registration(
    hook: &str,
    capabilities: &[PluginCapability],
) -> HermesResult<()> {
    let policy = plugin_hook_policy(hook)
        .ok_or_else(|| HermesError::Validation(format!("plugin hook '{hook}' is not supported")))?;
    if !capabilities.contains(&policy.required_capability) {
        return Err(HermesError::Security(format!(
            "plugin hook '{hook}' requires the '{}' capability",
            policy.required_capability.as_str()
        )));
    }
    Ok(())
}

/// Audit whether `hook` can be dispatched under `isolation` without breaking its
/// contract. Fails closed for unknown hook names.
pub fn audit_plugin_hook_isolation(hook: &str, isolation: PluginHookIsolation) -> HermesResult<()> {
    let policy = plugin_hook_policy(hook)
        .ok_or_else(|| HermesError::Validation(format!("plugin hook '{hook}' is not supported")))?;
    match isolation {
        PluginHookIsolation::InProcess => Ok(()),
        PluginHookIsolation::HostProcess => Err(HermesError::Security(format!(
            "plugin hook '{}' cannot run in the host-isolated plugin process: \
             the bounded payload and active model-call context stay in the gateway process",
            policy.hook
        ))),
        PluginHookIsolation::Shell => Err(HermesError::Security(format!(
            "plugin hook '{}' cannot be dispatched to shell hooks: \
             synchronous in-process observers only",
            policy.hook
        ))),
    }
}

/// Whether a gateway platform entry proves use while the platform still lived
/// in core. A newer `config_version` identifies a plugin's own entry. Legacy
/// entries count only when they represent an actual adapter run, not an
/// `adapter_unavailable` request. An already selected plugin is never
/// misattributed to core, including in a home with only a `.env` file.
#[must_use]
pub fn core_ran_platform_record(
    entry: &serde_json::Value,
    left_at: u64,
    plugin_already_selected: bool,
) -> bool {
    if plugin_already_selected || !entry.is_object() {
        return false;
    }
    match entry.get("config_version") {
        Some(version) => version.as_u64().is_some_and(|version| version < left_at),
        None => {
            entry.get("error_code").and_then(serde_json::Value::as_str)
                != Some("adapter_unavailable")
        }
    }
}

/// Explain why a catalog platform adapter stays off under host isolation.
/// Managed installations name the administrator instead of offering a command
/// that policy would reject.
#[must_use]
pub fn adapter_isolation_notice(
    config: &serde_json::Value,
    label: &str,
    managed: bool,
) -> Option<String> {
    let host_isolated = config
        .get("plugins")
        .and_then(|plugins| plugins.get("isolation"))
        .and_then(serde_json::Value::as_str)
        .is_some_and(|mode| mode.eq_ignore_ascii_case("host"));
    if !host_isolated {
        return None;
    }
    let remedy = if managed {
        "Your administrator pins that setting, so ask them to allow in_process.".to_owned()
    } else {
        "To turn it on, set plugins.isolation: in_process and restart the gateway; every plugin \
         of this profile then runs inside Hermes."
            .to_owned()
    };
    Some(format!(
        "This profile sets plugins.isolation: host, where platform adapters cannot load: {label} \
         stays off until the profile loads plugins in-process. {remedy}"
    ))
}

/// Whether a queued migration notice belongs in this delivery context. Routine
/// install outcomes wait for a direct view instead of being posted to a whole
/// channel; warnings and actionable failures remain deliverable anywhere.
#[must_use]
pub const fn migration_notice_can_deliver(routine: bool, shared_channel: bool) -> bool {
    !routine || !shared_channel
}

/// Maximum byte length of a plugin catalog entry `name` (upstream `NAME_RE` bound).
const MAX_PLUGIN_CATALOG_NAME_BYTES: usize = 64;

/// File name of the plugin catalog's removal list.
///
/// Port of upstream `8cd3384570f` + `c2c9b3fe00c`: a catalog entry lives in
/// `plugin-catalog/<name>.yaml`, where `<name>` is exactly its `name:` field, not the
/// repository's name when the two differ. The catalog is looked up by `name` but
/// linked, listed for delisting and reported by file, so a differing stem points at
/// the wrong name. `removed.yaml` is not an entry and keeps its name: it is the
/// removal list.
pub const PLUGIN_CATALOG_REMOVED_FILE: &str = "removed.yaml";

/// Entry name reserved by [`PLUGIN_CATALOG_REMOVED_FILE`], port of upstream
/// `c2c9b3fe00c`: an entry named `removed` has no file it could live in - its
/// prescribed `<name>.yaml` is the removal list - so the name is reserved and cannot
/// name an entry.
pub const PLUGIN_CATALOG_RESERVED_ENTRY_NAME: &str = "removed";

/// Whether `file_name` is the catalog's removal list rather than an entry file.
#[must_use]
pub fn is_plugin_catalog_removed_file(file_name: &str) -> bool {
    file_name == PLUGIN_CATALOG_REMOVED_FILE
}

/// Validate one plugin catalog entry `name` against the upstream catalog grammar
/// `^[a-z0-9_-]{1,64}$` (`scripts/validate_plugin_catalog.py` `NAME_RE`).
///
/// Unlike the installed-plugin slug grammar (`[a-z0-9][a-z0-9_-]{0,63}`), a catalog
/// name may start with `-` or `_`; the two grammars are pinned separately upstream.
///
/// # Errors
///
/// Returns [`HermesError::Validation`] when the name is empty, longer than
/// `MAX_PLUGIN_CATALOG_NAME_BYTES` bytes, or contains characters outside
/// `[a-z0-9_-]`.
pub fn validate_plugin_catalog_entry_name(name: &str) -> HermesResult<()> {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_PLUGIN_CATALOG_NAME_BYTES {
        return Err(HermesError::Validation(format!(
            "plugin catalog entry name '{name}' must be \
             1..={MAX_PLUGIN_CATALOG_NAME_BYTES} bytes"
        )));
    }
    let grammar_ok = bytes
        .iter()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-' || *b == b'_');
    if !grammar_ok {
        return Err(HermesError::Validation(format!(
            "invalid plugin catalog entry name '{name}': must match \
             [a-z0-9_-]{{1,{MAX_PLUGIN_CATALOG_NAME_BYTES}}}"
        )));
    }
    Ok(())
}

/// Validate that a plugin catalog entry's file is named after the entry's `name`.
///
/// Port of upstream `8cd3384570f` + `c2c9b3fe00c`: the file must be exactly
/// `<name>.yaml`, and a mismatch - including one only in case or extension - fails
/// closed with the file to rename to, because entries are looked up by `name` while
/// they are linked, listed for delisting and reported by file. `removed.yaml` is the
/// removal list, not an entry, so [`PLUGIN_CATALOG_RESERVED_ENTRY_NAME`] is reserved:
/// an entry of that name has no file it could live in, and the error says so instead
/// of sending the author to that file. A missing or malformed name has its own error.
///
/// `file_name` is the entry file's base name (its final path component, including the
/// `.yaml` extension); a removal-list file is routed by
/// [`is_plugin_catalog_removed_file`] before this check and never reaches it.
///
/// # Errors
///
/// Returns [`HermesError::Validation`] when the name is reserved, the name is
/// malformed, or the file is not exactly `<name>.yaml`.
pub fn validate_plugin_catalog_entry_file_name(file_name: &str, name: &str) -> HermesResult<()> {
    if name == PLUGIN_CATALOG_RESERVED_ENTRY_NAME {
        return Err(HermesError::Validation(format!(
            "plugin catalog entry name '{PLUGIN_CATALOG_RESERVED_ENTRY_NAME}' is reserved \
             ({PLUGIN_CATALOG_REMOVED_FILE} is the removal list): the entry needs another name"
        )));
    }
    validate_plugin_catalog_entry_name(name)?;
    let expected = format!("{name}.yaml");
    if file_name != expected {
        return Err(HermesError::Validation(format!(
            "plugin catalog file name '{file_name}' must match the entry's name: \
             rename it to '{expected}'"
        )));
    }
    Ok(())
}

/// One plugin catalog entry, as far as install provenance needs it.
///
/// `repo` and `subdir` together are the source an install records as `url#subdir`: a catalog
/// entry clones exactly the same tree as a repository link naming that repository and
/// subdirectory. `sha` is the reviewed pin the entry offers (a commit, or an annotated tag
/// object), and `tier` the review tier a listing shows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginCatalogEntry {
    /// Catalog entry name (`[a-z0-9_-]{1,64}`).
    pub name: String,
    /// Repository URL the entry installs from.
    pub repo: String,
    /// Directory inside the repository that holds the plugin (empty at the repository root).
    pub subdir: String,
    /// Reviewed pin the entry offers.
    pub sha: String,
    /// Review tier (`official`, `verified`, `community`, ...).
    pub tier: String,
}

/// Catalog provenance stored on an installer-owned install record, or computed from one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginCatalogBlock {
    /// Catalog entry name the install belongs to.
    pub name: String,
    /// Repository the install was cloned from.
    pub repo: String,
    /// Review tier of the entry at read time.
    pub tier: String,
    /// Reviewed pin this install satisfies; empty for a deliberate off-pin install.
    pub pin: String,
    /// Commit that is checked out.
    pub sha: String,
}

impl PluginCatalogBlock {
    /// The review tier, falling back to `community` when the entry carried none.
    #[must_use]
    pub fn tier_or_community(&self) -> &str {
        if self.tier.is_empty() {
            "community"
        } else {
            self.tier.as_str()
        }
    }
}

/// Installer-owned provenance fields of one installed plugin record.
///
/// This is the record the installer writes, never anything inside the plugin tree: a repository
/// that ships its own catalog file cannot make itself a reviewed catalog install.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PluginInstallRecord {
    /// Source the installer cloned, `url#subdir` for a subdirectory install.
    pub source: String,
    /// Commit that is checked out.
    pub revision: String,
    /// Whether the install is pinned to `revision` rather than following a branch.
    pub pinned: bool,
    /// Nested catalog block written for an install made through a catalog entry.
    pub catalog: Option<PluginCatalogBlock>,
    /// Pre-nested catalog entry name from an older installer record.
    pub catalog_name: Option<String>,
    /// Pre-nested review tier from an older installer record.
    pub catalog_tier: Option<String>,
    /// Reviewed pin recorded when a pinned repository link was installed at that pin.
    ///
    /// One installer-owned fact: it keeps such an install following the catalog after its pin
    /// moves, as a named install at the reviewed pin does, instead of reading as a deliberate
    /// off-pin hold. The link itself is still computed on every read.
    pub reviewed_pin: Option<String>,
}

/// Installer-owned install records plus the plugin folders that actually exist.
///
/// Only an installed folder is a claimant: a record left behind after its folder was deleted
/// never blocks another copy from linking its catalog entry.
#[derive(Debug, Clone, Default)]
pub struct PluginCatalogClaims {
    records: BTreeMap<String, PluginInstallRecord>,
    installed: BTreeSet<String>,
}

impl PluginCatalogClaims {
    /// An empty claim set.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one installer-owned record, marking whether its plugin folder is installed.
    pub fn insert(&mut self, plugin: &str, record: PluginInstallRecord, installed: bool) {
        self.set_installed(plugin, installed);
        self.records.insert(plugin.to_owned(), record);
    }

    /// Add one installer-owned record (chainable).
    #[must_use]
    pub fn with_record(
        mut self,
        plugin: &str,
        record: PluginInstallRecord,
        installed: bool,
    ) -> Self {
        self.insert(plugin, record, installed);
        self
    }

    /// Mark one plugin folder as present or absent without replacing its record.
    pub fn set_installed(&mut self, plugin: &str, installed: bool) {
        if installed {
            self.installed.insert(plugin.to_owned());
        } else {
            self.installed.remove(plugin);
        }
    }

    fn entry_owned_elsewhere(
        &self,
        catalog: PluginCatalogPass<'_>,
        owner: &str,
        name: &str,
    ) -> bool {
        for (key, row) in &self.records {
            if key == owner || !self.installed.contains(key) {
                continue;
            }
            let linked = match stored_catalog_name(row) {
                Some(linked) => Some(linked),
                None if row.pinned => catalog
                    .document()
                    .same_source(row.source.as_str())
                    .map(|entry| entry.name.as_str()),
                None => None,
            };
            if linked == Some(name) {
                return true;
            }
        }
        false
    }
}

/// One catalog read, with the same-source index built once for the whole document.
///
/// A listing asks once per pinned repository link; probing a map built once per document keeps
/// that from re-parsing the catalog for every record. Entries are indexed by normalized
/// repository plus subdirectory with the first entry winning, and an entry whose name is
/// malformed, repository is empty, or reviewed pin is not a commit claims nothing.
#[derive(Debug, Clone)]
pub struct PluginCatalogDocument {
    entries: Vec<PluginCatalogEntry>,
    same_source_index: BTreeMap<(String, String), usize>,
    by_name: BTreeMap<String, usize>,
}

fn is_commit_sha(value: &str) -> bool {
    value.len() == 40 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// Validate and canonicalize a full commit SHA recorded for an installed plugin.
///
/// A value must be exactly 40 ASCII hexadecimal characters. Uppercase input is
/// accepted and stored lowercase so two spellings of one commit compare equal.
pub fn normalize_installed_commit(raw: &str) -> HermesResult<String> {
    if !is_commit_sha(raw) {
        return Err(HermesError::Validation(
            "plugin installed_commit must be a full 40-hex commit SHA".to_owned(),
        ));
    }
    Ok(raw.to_ascii_lowercase())
}

/// Ambient Git variables the HEAD probe must never inherit.
///
/// Repository overrides would point the probe at a different checkout, count/key/value
/// pairs inject configuration, and trace destinations can redirect diagnostics or make
/// the probe write files. The dynamic `GIT_CONFIG_*` / `GIT_TRACE*` families are matched
/// by prefix below so numbered spellings cannot slip through.
const GIT_PROBE_SCRUBBED_ENV: &[&str] = &[
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_NAMESPACE",
    "GIT_CONFIG",
];

fn git_probe_scrubs_env(name: &str) -> bool {
    GIT_PROBE_SCRUBBED_ENV.contains(&name)
        || name.starts_with("GIT_CONFIG_")
        || name == "GIT_TRACE"
        || name.starts_with("GIT_TRACE_")
        || name.starts_with("GIT_TRACE2")
}

/// Read the checked-out commit of the git repository containing `source_dir`.
///
/// Returns `None` when git is unavailable, the directory is not inside a repository,
/// or `HEAD` is not a full commit SHA. The probe is read-only, runs without optional
/// locks, and removes ambient repository, config-injection, and trace overrides so it
/// observes the directory it was given rather than the caller's environment.
#[must_use]
pub fn installed_commit_from_source_dir(source_dir: &Path) -> Option<String> {
    let mut command = std::process::Command::new("git");
    command
        .args(["--no-optional-locks", "-C"])
        .arg(source_dir)
        .args([
            "-c",
            "core.fsmonitor=false",
            "rev-parse",
            "--verify",
            "HEAD",
        ]);
    for (key, _) in std::env::vars_os() {
        if key.to_str().is_some_and(git_probe_scrubs_env) {
            command.env_remove(key);
        }
    }
    command
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_OPTIONAL_LOCKS", "0")
        .env("GIT_CONFIG_NOSYSTEM", "1");
    let output = command.output().ok()?;
    if !output.status.success() {
        return None;
    }
    let raw = std::str::from_utf8(&output.stdout).ok()?.trim();
    normalize_installed_commit(raw).ok()
}

impl PluginCatalogDocument {
    /// Build one catalog document and its same-source index.
    #[must_use]
    pub fn new(mut entries: Vec<PluginCatalogEntry>) -> Self {
        let mut same_source_index = BTreeMap::new();
        let mut by_name = BTreeMap::new();
        for (index, entry) in entries.iter_mut().enumerate() {
            entry.sha.make_ascii_lowercase();
            if entry.repo.is_empty()
                || !is_commit_sha(entry.sha.as_str())
                || validate_plugin_catalog_entry_name(entry.name.as_str()).is_err()
            {
                continue;
            }
            by_name.entry(entry.name.clone()).or_insert(index);
            let key = (
                normalize_plugin_catalog_repo(entry.repo.as_str()),
                entry.subdir.trim_matches('/').to_owned(),
            );
            same_source_index.entry(key).or_insert(index);
        }
        Self {
            entries,
            same_source_index,
            by_name,
        }
    }

    /// Every catalog entry in document order.
    #[must_use]
    pub fn entries(&self) -> &[PluginCatalogEntry] {
        &self.entries
    }

    /// Exact lookup by catalog entry name.
    #[must_use]
    pub fn entry(&self, name: &str) -> Option<&PluginCatalogEntry> {
        let index = *self.by_name.get(name)?;
        self.entries.get(index)
    }

    /// The entry whose repository and subdirectory are exactly this `url#subdir` source.
    #[must_use]
    pub fn same_source(&self, source: &str) -> Option<&PluginCatalogEntry> {
        let (repo, subdir) = split_plugin_source(source);
        let key = (normalize_plugin_catalog_repo(repo), subdir.to_owned());
        let index = *self.same_source_index.get(&key)?;
        self.entries.get(index)
    }

    /// A pass whose every lookup reads this one document.
    #[must_use]
    pub const fn pass(&self) -> PluginCatalogPass<'_> {
        PluginCatalogPass::new(self)
    }
}

/// A borrowed catalog read shared by every same-source lookup in one provenance pass.
///
/// The document is read and indexed once (see [`PluginCatalogDocument::new`]), so a lookup never
/// re-reads or re-indexes the catalog. A pass is copyable: nested provenance work passes the same
/// value down instead of reading the catalog again.
#[derive(Debug, Clone, Copy)]
pub struct PluginCatalogPass<'a> {
    document: &'a PluginCatalogDocument,
}

impl<'a> PluginCatalogPass<'a> {
    /// Wrap one catalog document for a provenance pass.
    #[must_use]
    pub const fn new(document: &'a PluginCatalogDocument) -> Self {
        Self { document }
    }

    /// The catalog document every lookup in this pass reads from.
    #[must_use]
    pub const fn document(&self) -> &'a PluginCatalogDocument {
        self.document
    }
}

/// Reads the catalog document for a provenance pass.
pub trait PluginCatalogRead {
    /// Read the current catalog document once for the pass that asks for it.
    ///
    /// # Errors
    ///
    /// Returns an error when the catalog cannot be read or parsed. A pass never substitutes a
    /// partial or stale document on its own.
    fn read_catalog(&self) -> HermesResult<PluginCatalogDocument>;
}

/// Run `body` with one catalog read that every lookup inside shares.
///
/// An already active pass is passed as `outer` and reused, so nested provenance work stays at one
/// catalog read; outside any pass `read` is invoked exactly once.
///
/// # Errors
///
/// Propagates the reader's error and any error returned by `body`.
pub fn with_catalog_pass<T>(
    outer: Option<PluginCatalogPass<'_>>,
    read: &dyn PluginCatalogRead,
    body: impl for<'pass> FnOnce(PluginCatalogPass<'pass>) -> HermesResult<T>,
) -> HermesResult<T> {
    if let Some(pass) = outer {
        return body(pass);
    }
    let document = read.read_catalog()?;
    body(PluginCatalogPass::new(&document))
}

/// Normalize a repository URL to its origin and path identity: `host[:port]/path`.
///
/// Scheme, user info, a leading `www.`, a `.git` suffix, query/fragment and slashes are spelling,
/// not identity, so `git@host:Owner/Repo.git` and `https://host/owner/repo` name the same entry.
/// A non-default port is part of the origin, so `https://host:8443/owner/repo` never inherits the
/// catalog entry or review tier of `https://host/owner/repo`. Text that is not a URL is compared
/// as plain text, normalized the same way.
fn normalize_plugin_catalog_repo(url: &str) -> String {
    let text = url.trim();
    let (host, path) = split_scp_repo(text)
        .map(|(host, path)| (host.to_owned(), path))
        .or_else(|| split_url_repo(text))
        .unwrap_or_else(|| (String::new(), text));
    let lowered = host.to_ascii_lowercase();
    let host = lowered.strip_prefix("www.").unwrap_or(lowered.as_str());
    let path = path.trim_matches('/');
    let path = path.strip_suffix(".git").unwrap_or(path);
    let path = path.trim_end_matches('/').to_ascii_lowercase();
    if host.is_empty() {
        path
    } else {
        format!("{host}/{path}")
    }
}

/// Split `git@host:owner/repo` into host and path.
fn split_scp_repo(text: &str) -> Option<(&str, &str)> {
    let (head, tail) = text.split_once(':')?;
    if tail.is_empty()
        || tail.starts_with("//")
        || head.is_empty()
        || head.contains('/')
        || head.chars().any(char::is_whitespace)
    {
        return None;
    }
    let host = match head.rsplit_once('@') {
        Some((user, host)) => {
            if user.is_empty()
                || user
                    .chars()
                    .any(|c| c == '@' || c == '/' || c.is_whitespace())
            {
                return None;
            }
            host
        }
        None => head,
    };
    if host.is_empty()
        || host
            .chars()
            .any(|c| c == ':' || c == '/' || c.is_whitespace())
    {
        return None;
    }
    Some((host, tail))
}

/// Split `scheme://user@host:port/path?query#fragment` into host and path.
///
/// The returned host includes a non-default port. `Url::port()` is `None` for
/// the scheme's default port, so `https://host:443/owner/repo` keeps the same
/// identity as `https://host/owner/repo` while `https://host:8443/owner/repo`
/// stays a different origin.
fn split_url_repo(text: &str) -> Option<(String, &str)> {
    let (_, rest) = text.split_once("://")?;
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    let remainder = &rest[authority_end..];
    let path_end = remainder.find(['?', '#']).unwrap_or(remainder.len());
    let path = &remainder[..path_end];
    let host_port = match authority.rsplit_once('@') {
        Some((_, host_port)) => host_port,
        None => authority,
    };
    let host = match host_port.strip_prefix('[') {
        Some(bracketed) => bracketed.split_once(']').map_or("", |(host, _rest)| host),
        None => host_port
            .split_once(':')
            .map_or(host_port, |(host, _port)| host),
    };
    let host = if !host.is_empty()
        && let Some(port) = Url::parse(text).ok().and_then(|url| url.port())
    {
        format!("{host}:{port}")
    } else {
        host.to_owned()
    };
    Some((host, path))
}

/// Split an installer-recorded `url#subdir` source into repository and subdirectory.
fn split_plugin_source(source: &str) -> (&str, &str) {
    match source.split_once('#') {
        Some((repo, subdir)) => (repo, subdir.trim_matches('/')),
        None => (source, ""),
    }
}

/// The stored catalog identity of one record, without any computed link.
fn stored_catalog_name(record: &PluginInstallRecord) -> Option<&str> {
    match &record.catalog {
        Some(block) => Some(block.name.as_str()),
        None => record.catalog_name.as_deref(),
    }
}

/// Whether an install satisfies the catalog pin `entry_pin`.
///
/// True when the checked-out commit is that pin, or when `pin` is an annotated tag object whose
/// commit was checked out (`sha` records the peeled commit, `pin` the tag object the installer
/// verified). Every identity must be a canonical 40-character hexadecimal object ID, and a
/// recorded `pin` that is neither empty nor canonical - a branch, tag name, or abbreviated
/// commit - is mutable, so the install never satisfies the entry.
#[must_use]
pub fn at_catalog_pin(sha: &str, pin: &str, entry_pin: &str) -> bool {
    if !pin.is_empty() && !is_commit_sha(pin) {
        return false;
    }
    is_commit_sha(entry_pin)
        && ((is_commit_sha(sha) && sha.eq_ignore_ascii_case(entry_pin))
            || (is_commit_sha(pin) && pin.eq_ignore_ascii_case(entry_pin)))
}

fn revision_is_at_pin(revision: &str, entry_pin: &str, peeled_entry_pin: Option<&str>) -> bool {
    if !is_commit_sha(revision) || !is_commit_sha(entry_pin) {
        return false;
    }
    at_catalog_pin(revision, "", entry_pin)
        || peeled_entry_pin
            .is_some_and(|peeled| is_commit_sha(peeled) && revision.eq_ignore_ascii_case(peeled))
}

/// The catalog block an install made through `entry` records.
///
/// `sha` is the commit that is checked out and `pin` the reviewed pin it satisfies - the
/// annotated-tag object for a tag pin, whose commit the caller peeled into `peeled_entry_pin` -
/// or empty when the install was made off that pin. `None` when the entry has no name, its pin is
/// not a canonical object ID, or the install has no canonical revision.
#[must_use]
pub fn catalog_block_for_install(
    entry: &PluginCatalogEntry,
    revision: &str,
    peeled_entry_pin: Option<&str>,
) -> Option<PluginCatalogBlock> {
    if entry.name.is_empty() || !is_commit_sha(entry.sha.as_str()) || !is_commit_sha(revision) {
        return None;
    }
    let sha = revision.to_ascii_lowercase();
    let pin = if revision_is_at_pin(&sha, entry.sha.as_str(), peeled_entry_pin) {
        entry.sha.to_ascii_lowercase()
    } else {
        String::new()
    };
    Some(PluginCatalogBlock {
        name: entry.name.clone(),
        repo: entry.repo.clone(),
        tier: entry.tier.clone(),
        pin,
        sha,
    })
}

/// The `reviewed_pin` fact an install records for a pinned repository link.
///
/// `Some(entry.sha)` only when a pinned clone of the entry's own repository and subdirectory was
/// checked out at that entry's reviewed pin, with `peeled_entry_pin` naming the commit an
/// annotated-tag pin resolves to. The link itself is computed on every read; this one
/// installer-owned fact keeps the install following the catalog after its pin moves.
#[must_use]
pub fn reviewed_link_pin(
    record: &PluginInstallRecord,
    through_catalog: bool,
    catalog: PluginCatalogPass<'_>,
    peeled_entry_pin: Option<&str>,
) -> Option<String> {
    if through_catalog || !record.pinned {
        return None;
    }
    let entry = catalog.document().same_source(record.source.as_str())?;
    if !revision_is_at_pin(
        record.revision.as_str(),
        entry.sha.as_str(),
        peeled_entry_pin,
    ) {
        return None;
    }
    Some(entry.sha.clone())
}

/// The catalog block a pinned repository-link install carries, computed on every read.
///
/// This is the one rule every reader applies (install, adoption, checks and holds): a pinned
/// clone of a catalog entry's own repository and subdirectory reads as that entry, with `pin` set
/// to the reviewed pin when the install satisfies it or recorded it as `reviewed_pin`, else empty
/// so an update offers the reviewed pin. `None` for an unpinned clone (it keeps its own git-pull
/// updates), a source no entry claims, or an `owner` that is not the sole installed claimant of
/// the entry. The result is never stored: it follows catalog refreshes and record changes, and
/// the claimant scan reuses the one catalog read of `catalog`.
#[must_use]
pub fn same_source_link(
    owner: Option<&str>,
    record: &PluginInstallRecord,
    catalog: PluginCatalogPass<'_>,
    claims: &PluginCatalogClaims,
) -> Option<PluginCatalogBlock> {
    let source = record.source.as_str();
    let sha = record.revision.to_ascii_lowercase();
    if source.is_empty() || !is_commit_sha(&sha) || !record.pinned {
        return None;
    }
    let entry = catalog.document().same_source(source)?;
    let owned_elsewhere =
        owner.is_some_and(|owner| claims.entry_owned_elsewhere(catalog, owner, &entry.name));
    if owned_elsewhere {
        return None;
    }
    let reviewed = record
        .reviewed_pin
        .as_deref()
        .filter(|candidate| is_commit_sha(candidate))
        .unwrap_or("");
    let pin = if at_catalog_pin(&sha, reviewed, entry.sha.as_str()) {
        entry.sha.clone()
    } else {
        reviewed.to_ascii_lowercase()
    };
    let (repo, _subdir) = split_plugin_source(source);
    Some(PluginCatalogBlock {
        name: entry.name.clone(),
        repo: repo.to_owned(),
        tier: entry.tier.clone(),
        pin,
        sha,
    })
}

/// Catalog entry name of one raw install record, without writing it.
///
/// The stored catalog block, the older top-level field, or the same-source link a pinned clone
/// carries. A read-only check therefore sees an older pinned repository-link install as its
/// entry without migrating the record.
#[must_use]
pub fn recorded_catalog_name(
    owner: &str,
    record: &PluginInstallRecord,
    catalog: PluginCatalogPass<'_>,
    claims: &PluginCatalogClaims,
) -> Option<String> {
    let stored = record
        .catalog
        .as_ref()
        .map(|block| block.name.as_str())
        .filter(|name| !name.is_empty())
        .or(record.catalog_name.as_deref());
    if let Some(name) = stored.filter(|name| !name.is_empty()) {
        return Some(name.to_owned());
    }
    same_source_link(Some(owner), record, catalog, claims).map(|block| block.name)
}

/// Whether an unattended update must hold this install.
///
/// A catalog install the user pinned to a commit of their choosing (`pinned` with an empty
/// catalog pin) is held until an explicit `update <name>`: unattended paths would otherwise
/// silently undo a deliberate rollback. A malformed or mutable catalog pin is also held. A
/// pinned repository link that predates installs recording the link is judged by the block
/// adoption gives it, so it is held unless it is at the reviewed pin. Unpinned installs are
/// never held.
#[must_use]
pub fn held_with_ref(
    record: &PluginInstallRecord,
    catalog: PluginCatalogPass<'_>,
    claims: &PluginCatalogClaims,
) -> bool {
    if !record.pinned {
        return false;
    }
    if let Some(block) = &record.catalog {
        return !is_commit_sha(&block.pin);
    }
    if record
        .catalog_name
        .as_deref()
        .is_some_and(|name| !name.is_empty())
    {
        return !is_commit_sha(&record.revision);
    }
    same_source_link(None, record, catalog, claims).is_some_and(|link| !is_commit_sha(&link.pin))
}

/// Which catalog links a provenance read answers for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PluginCatalogLinkMode {
    /// Only identity stored on the installer-owned record.
    ///
    /// Unattended reuse (default installs, alias lookups) never treats a repository-link clone
    /// as its catalog entry.
    StoredOnly,
    /// Also the computed same-source link.
    ///
    /// For what the user sees and explicitly updates: the catalog card, listings and
    /// `update <name>`.
    IncludeComputed,
}

/// Catalog provenance of one install record, or `None` for a non-catalog install.
///
/// Reads only the installer-owned record; a repository that ships its own catalog file must not
/// render as a reviewed catalog install. A record that predates the nested block and carries the
/// older top-level fields yields the block the migration stores, without touching the record,
/// provided its revision is a commit. `mode` decides whether a pinned repository link also
/// answers for its entry.
#[must_use]
pub fn read_catalog_provenance(
    owner: &str,
    record: &PluginInstallRecord,
    mode: PluginCatalogLinkMode,
    catalog: PluginCatalogPass<'_>,
    claims: &PluginCatalogClaims,
) -> Option<PluginCatalogBlock> {
    if let Some(block) = record
        .catalog
        .as_ref()
        .filter(|block| !block.name.is_empty())
    {
        return Some(block.clone());
    }
    if record.catalog.is_some() {
        return None;
    }
    if let Some(name) = record
        .catalog_name
        .as_deref()
        .filter(|name| !name.is_empty())
    {
        return legacy_catalog_block(record, name);
    }
    match mode {
        PluginCatalogLinkMode::StoredOnly => None,
        PluginCatalogLinkMode::IncludeComputed => {
            same_source_link(Some(owner), record, catalog, claims)
        }
    }
}

fn legacy_catalog_block(record: &PluginInstallRecord, name: &str) -> Option<PluginCatalogBlock> {
    let sha = record.revision.to_ascii_lowercase();
    if !is_commit_sha(&sha) {
        return None;
    }
    let (repo, _subdir) = split_plugin_source(record.source.as_str());
    let tier = match record.catalog_tier.as_deref() {
        Some(tier) if !tier.is_empty() => tier.to_owned(),
        _ => "community".to_owned(),
    };
    Some(PluginCatalogBlock {
        name: name.to_owned(),
        repo: repo.to_owned(),
        tier,
        pin: sha.clone(),
        sha,
    })
}

/// The block a read-time migration may store for `current`, or `None` when it must not write.
///
/// `expected` is the record the caller read before it resolved `block`; a reinstall can replace
/// the record in between, so the identity resolved for the predecessor is never grafted onto a
/// different source, revision or pin state. A candidate or stored block without a commit, or with
/// a non-commit pin, is never persisted. A record that already carries a valid catalog block
/// keeps it: if that block names the same entry it is returned (a reader that lost the adoption
/// race answers with what the winner stored), and a different entry declines the migration.
#[must_use]
pub fn catalog_migration_block(
    expected: &PluginInstallRecord,
    current: &PluginInstallRecord,
    block: &PluginCatalogBlock,
) -> Option<PluginCatalogBlock> {
    if block.name.is_empty()
        || !is_commit_sha(&block.sha)
        || (!block.pin.is_empty() && !is_commit_sha(&block.pin))
        || current.source != expected.source
        || current.revision != expected.revision
        || current.pinned != expected.pinned
    {
        return None;
    }
    match &current.catalog {
        Some(stored)
            if stored.name == block.name
                && is_commit_sha(&stored.sha)
                && (stored.pin.is_empty() || is_commit_sha(&stored.pin)) =>
        {
            Some(stored.clone())
        }
        Some(_) => None,
        None => Some(block.clone()),
    }
}

/// Whether the catalog card offers `entry`'s reviewed pin to this install.
///
/// False for an install that already satisfies the pin (including an annotated tag whose commit
/// was checked out), for a block without an installed commit, and whenever either revision is not
/// a commit. A stored block whose recorded `pin` is mutable never satisfies the entry, so the
/// reviewed pin stays offered to it.
#[must_use]
pub fn catalog_update_available(block: &PluginCatalogBlock, entry: &PluginCatalogEntry) -> bool {
    is_commit_sha(&block.sha)
        && is_commit_sha(entry.sha.as_str())
        && !at_catalog_pin(&block.sha, &block.pin, entry.sha.as_str())
}

/// Maximum allowed size of one hosted plugin locale catalog file (256 KiB).
pub const MAX_PLUGIN_LOCALE_FILE_BYTES: usize = 256 * 1024;

/// Maximum number of translation entries one hosted plugin locale catalog may carry (500).
pub const MAX_PLUGIN_LOCALE_ENTRIES: usize = 500;

/// Maximum YAML nesting depth of one hosted plugin locale catalog.
const MAX_PLUGIN_LOCALE_DEPTH: usize = 16;

/// Maximum flattened dotted-key byte length accepted in a hosted plugin locale catalog.
const MAX_PLUGIN_LOCALE_KEY_BYTES: usize = 256;

/// Maximum byte length of one sanitized locale string value.
const MAX_PLUGIN_LOCALE_VALUE_BYTES: usize = 4096;

/// Maximum byte length of a catalog endonym string.
const MAX_PLUGIN_LOCALE_ENDONYM_BYTES: usize = 128;

/// Locale surfaces a hosted plugin catalog may target, mirroring the layer names the
/// registering process merges (`core` read by translations, `tui` and `desktop` opaque).
pub const PLUGIN_LOCALE_SURFACES: [&str; 3] = ["core", "tui", "desktop"];

/// Normalize a locale language tag for comparison: trimmed, lowercased, `_` -> `-`.
fn normalize_locale_language_tag(raw: &str) -> String {
    raw.trim().to_ascii_lowercase().replace('_', "-")
}

/// Validate a locale language tag (`pl`, `zh-hant`, `pt-br`, `sr-latn-rs`): a two-to-three
/// letter primary subtag plus zero or more two-to-eight character alphanumeric subtags,
/// ported from upstream `_LANGUAGE_ID_RE`. Returns the normalized tag.
fn validate_locale_language_tag(raw: &str) -> HermesResult<String> {
    let normalized = normalize_locale_language_tag(raw);
    let invalid = || {
        HermesError::Validation(format!(
            "invalid plugin locale language tag '{raw}': expected a 2-3 letter primary subtag \
             plus 2-8 character alphanumeric subtags"
        ))
    };
    let mut subtags = normalized.split('-');
    let Some(primary) = subtags.next() else {
        return Err(invalid());
    };
    if !(2..=3).contains(&primary.len()) || !primary.bytes().all(|b| b.is_ascii_alphabetic()) {
        return Err(invalid());
    }
    for subtag in subtags {
        if !(2..=8).contains(&subtag.len()) || !subtag.bytes().all(|b| b.is_ascii_alphanumeric()) {
            return Err(invalid());
        }
    }
    Ok(normalized)
}

/// Whether one character is a Unicode bidirectional or format (Cf) character that
/// can spoof, reorder, or hide interface text invisibly: the Arabic letter mark,
/// zero-width and joiner marks, direction marks and overrides, isolate
/// characters, word joiners, and the byte-order mark.
const fn is_bidi_spoofing_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{061C}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'
            | '\u{2066}'..='\u{206F}'
            | '\u{FEFF}'
    )
}

/// Whether one character is forbidden in hosted plugin locale text: terminal-control
/// characters (C0/C1 controls other than tab, newline, and carriage return, which
/// `char::is_control` covers) or the Unicode bidirectional / format characters that
/// `char::is_control` misses but that can spoof or reorder interface text.
const fn is_forbidden_locale_char(ch: char) -> bool {
    if matches!(ch, '\t' | '\n' | '\r') {
        return false;
    }
    ch.is_control() || is_bidi_spoofing_char(ch)
}

/// Sanitize one locale string value: refuse oversized values and strip forbidden
/// characters - terminal controls and bidirectional / format spoofing characters -
/// so a hosted catalog cannot smuggle escape sequences or invisible text
/// reordering into interface strings.
fn sanitize_locale_text(raw: &str) -> HermesResult<String> {
    if raw.len() > MAX_PLUGIN_LOCALE_VALUE_BYTES {
        return Err(HermesError::Validation(format!(
            "plugin locale value exceeds maximum of {MAX_PLUGIN_LOCALE_VALUE_BYTES} bytes"
        )));
    }
    let mut sanitized = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if !is_forbidden_locale_char(ch) {
            sanitized.push(ch);
        }
    }
    Ok(sanitized)
}

/// One validated, in-memory locale catalog payload transferred across the hosted plugin
/// boundary.
///
/// Port of upstream PR `#174385`: a hosted plugin's locale files are read by the plugin
/// host inside its own confinement - never by the registering process - and only this
/// in-memory catalog crosses the boundary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginLocaleCatalog {
    /// Normalized language tag (`pl`, `zh-hant`, `pt-br`).
    pub lang: String,
    /// Catalog surface this layer targets (`core`, `tui`, or `desktop`).
    pub surface: String,
    /// Optional endonym: the language's name for itself, recorded with the layer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endonym: Option<String>,
    /// Whether the language renders right-to-left.
    #[serde(default)]
    pub rtl: bool,
    /// Flattened `{dotted.key: text}` translation entries, sanitized of control and
    /// bidirectional / format characters.
    pub entries: BTreeMap<String, String>,
}

impl PluginLocaleCatalog {
    /// Fails closed on an unnormalized or invalid language tag, an unknown surface, an
    /// endonym that is oversized or still carries forbidden control or bidirectional
    /// characters, an entry count above [`MAX_PLUGIN_LOCALE_ENTRIES`], a key that is
    /// not a plain dotted identifier within `MAX_PLUGIN_LOCALE_KEY_BYTES`, or a value
    /// that is oversized or still carries forbidden characters.
    pub fn validate(&self) -> HermesResult<()> {
        let lang = validate_locale_language_tag(&self.lang)?;
        if self.lang != lang {
            return Err(HermesError::Validation(format!(
                "plugin locale language tag '{}' must be normalized (lowercase, hyphenated)",
                self.lang
            )));
        }
        if !PLUGIN_LOCALE_SURFACES.contains(&self.surface.as_str()) {
            return Err(HermesError::Validation(format!(
                "unknown plugin locale surface '{}' (expected one of {})",
                self.surface,
                PLUGIN_LOCALE_SURFACES.join(", ")
            )));
        }
        if let Some(endonym) = &self.endonym {
            if endonym.len() > MAX_PLUGIN_LOCALE_ENDONYM_BYTES {
                return Err(HermesError::Validation(format!(
                    "plugin locale endonym exceeds maximum of {MAX_PLUGIN_LOCALE_ENDONYM_BYTES} bytes"
                )));
            }
            if endonym.chars().any(is_forbidden_locale_char) {
                return Err(HermesError::Security(
                    "plugin locale endonym contains control or bidirectional characters".to_owned(),
                ));
            }
        }
        if self.entries.len() > MAX_PLUGIN_LOCALE_ENTRIES {
            return Err(HermesError::Security(format!(
                "plugin locale catalog entry count exceeds maximum of {MAX_PLUGIN_LOCALE_ENTRIES}"
            )));
        }
        for (key, value) in &self.entries {
            let key_shape_ok = !key.is_empty()
                && key.len() <= MAX_PLUGIN_LOCALE_KEY_BYTES
                && key.split('.').all(|segment| {
                    !segment.is_empty()
                        && segment
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                });
            if !key_shape_ok {
                return Err(HermesError::Validation(format!(
                    "invalid plugin locale key '{key}': expected dot-separated \
                     [a-z0-9A-Z_-] segments"
                )));
            }
            if value.len() > MAX_PLUGIN_LOCALE_VALUE_BYTES {
                return Err(HermesError::Validation(format!(
                    "plugin locale value for '{key}' exceeds maximum of \
                     {MAX_PLUGIN_LOCALE_VALUE_BYTES} bytes"
                )));
            }
            if value.chars().any(is_forbidden_locale_char) {
                return Err(HermesError::Security(format!(
                    "plugin locale value for '{key}' contains control or bidirectional characters"
                )));
            }
        }
        Ok(())
    }
}

/// Per-language metadata supplied alongside one hosted plugin locale directory
/// registration, ported from upstream `register_locale_dir(path, metadata=...)`.
///
/// `metadata` maps each language tag the directory holds to that language's
/// endonym and right-to-left flag, applied to every catalog loaded for that
/// language from the directory.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LocaleLanguageMetadata {
    /// The language's name for itself, recorded with the layer.
    pub endonym: Option<String>,
    /// Whether the language renders right-to-left.
    pub rtl: bool,
}

/// Opaque handle to one registered hosted plugin locale layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginLocaleHandle {
    /// Registration token ordering layers; the last layer registered for a
    /// `(lang, surface)` pair wins per key.
    pub token: u64,
    /// Layer's normalized language tag.
    pub lang: String,
    /// Layer's surface.
    pub surface: String,
}

/// In-memory registry of locale layers registered by hosted plugins.
///
/// Port of upstream pack registration: layers are partial per-`(language, surface)`
/// catalogs, later layers override earlier ones per key, and the merged view for one
/// `(lang, surface)` pair is [`Self::layer`]. State belongs to the registry instance;
/// nothing here is process-global.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PluginLocaleRegistry {
    next_token: u64,
    layers: Vec<PluginLocaleCatalog>,
}

impl PluginLocaleRegistry {
    /// Construct an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of registered layers.
    #[must_use]
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    /// Whether no layer is registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// Register one catalog layer after validating it, returning its handle.
    ///
    /// Fails closed when the payload fails [`PluginLocaleCatalog::validate`].
    fn register(&mut self, catalog: PluginLocaleCatalog) -> HermesResult<PluginLocaleHandle> {
        catalog.validate()?;
        let handle = PluginLocaleHandle {
            token: self.next_token,
            lang: catalog.lang.clone(),
            surface: catalog.surface.clone(),
        };
        self.next_token = self.next_token.saturating_add(1);
        self.layers.push(catalog);
        Ok(handle)
    }

    /// Merged `{dotted.key: text}` view for `(lang, surface)`, later layers overriding
    /// earlier ones per key; empty when the pair has no layer.
    #[must_use]
    pub fn layer(&self, lang: &str, surface: &str) -> BTreeMap<String, String> {
        let mut merged = BTreeMap::new();
        for layer in &self.layers {
            if layer.lang == lang && layer.surface == surface {
                merged.extend(layer.entries.iter().map(|(k, v)| (k.clone(), v.clone())));
            }
        }
        merged
    }

    /// Registered language tags across every layer, in deterministic order.
    #[must_use]
    pub fn languages(&self) -> BTreeSet<String> {
        self.layers.iter().map(|layer| layer.lang.clone()).collect()
    }
}

/// One `ctx` locale registration call as it arrives from a hosted plugin across the plugin
/// host boundary.
///
/// # Security
///
/// A plugin host launcher confines the plugin's own process - the files it opens, the
/// programs it starts, and the connections it makes, as far as the sandbox runner restricts
/// them. It does not confine the `ctx` callbacks a hosted plugin invokes: those run in the
/// host process, outside the launcher, so a launcher does not replace reviewing a plugin
/// before installing it. A locale call may therefore only cross as an in-memory
/// [`PluginLocaleCatalog`] that the plugin host read itself inside the plugin's confined
/// root; a hosted plugin that names a host path is asking the host process to open a file
/// outside its confinement and publish its contents as interface strings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostedPluginLocaleCall {
    /// `ctx.register_locale(catalog)`: an in-memory catalog payload.
    RegisterCatalog(PluginLocaleCatalog),
    /// `ctx.register_locale(lang, path)`: names a file of the host's to open. Rejected.
    RegisterLocalePath {
        /// Requested language tag.
        lang: String,
        /// Host path the plugin named.
        path: PathBuf,
    },
    /// `ctx.register_locale_dir(path)`: names a directory of the host's to scan. Rejected.
    RegisterLocaleDir {
        /// Host directory path the plugin named.
        path: PathBuf,
    },
}

/// Register one hosted plugin's in-memory, validated locale catalog payload.
///
/// This is the only form of hosted locale registration that crosses the plugin host
/// boundary: the catalog was already read and validated inside the plugin's own confined
/// root ([`load_hosted_locale_catalog`]), so the registering process opens no file a
/// plugin points at. Fails closed when the payload fails [`PluginLocaleCatalog::validate`].
pub fn register_hosted_locale_catalog(
    registry: &mut PluginLocaleRegistry,
    catalog: PluginLocaleCatalog,
) -> HermesResult<PluginLocaleHandle> {
    registry.register(catalog)
}

/// Dispatch one hosted plugin locale `ctx` call across the plugin host boundary into
/// `registry`.
///
/// Fail-closed port of upstream `#174385`: only an in-memory catalog payload is
/// accepted; a path-based `ctx.register_locale(lang, path)` or `ctx.register_locale_dir(path)`
/// request is rejected with the boundary's error instead of the named file ever being
/// opened, wherever the path points - inside the plugin's own root or out of it.
pub fn dispatch_hosted_plugin_locale_call(
    registry: &mut PluginLocaleRegistry,
    call: HostedPluginLocaleCall,
) -> HermesResult<PluginLocaleHandle> {
    match call {
        HostedPluginLocaleCall::RegisterCatalog(catalog) => {
            register_hosted_locale_catalog(registry, catalog)
        }
        HostedPluginLocaleCall::RegisterLocalePath { lang, path } => {
            Err(HermesError::Security(format!(
                "ctx.register_locale() takes a catalog, not a path, across the plugin host \
                 boundary: refusing to open '{}' named by a hosted plugin (language tag \
                 '{lang}') outside its confinement",
                path.display()
            )))
        }
        HostedPluginLocaleCall::RegisterLocaleDir { path } => Err(HermesError::Security(format!(
            "ctx.register_locale_dir() takes a catalog, not a path, across the plugin host \
             boundary: refusing to open '{}' named by a hosted plugin outside its confinement",
            path.display()
        ))),
    }
}

/// Lifecycle phase of one hosted plugin load as the plugin host boundary sees it.
///
/// Port of upstream `79a792c41a4` ("reject retiring host registrations"): a hosted
/// plugin's cleanup may keep using its ctx while its unload runs, but a hook, tool or
/// event subscription it registered then would have stayed in Hermes after the plugin
/// was gone. A retiring load's registration calls are therefore dropped - answered
/// with `None`, never an error - while its config, secrets and services keep working
/// until cleanup ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostedPluginLoadPhase {
    /// The load is current: its registration calls bind to it.
    Current,
    /// The load is only running its cleanup: what it registers would outlive the load,
    /// whose own registrations are already being released, so its registration calls
    /// are dropped instead of registered.
    Retiring,
}

/// Whether one hosted `ctx` method name is a registration (or event subscription)
/// whose effects would outlive the plugin load that makes it.
///
/// Port of upstream `79a792c41a4`: the plugin host boundary gate matches a
/// `register_` method prefix or the exact `subscribe` name, case-sensitively; anything
/// else - `register`, `registered_hook`, `unsubscribe` - is an ordinary call.
#[must_use]
pub fn hosted_ctx_method_is_registration(method: &str) -> bool {
    method.starts_with("register_") || method == "subscribe"
}

/// Whether a hosted plugin's `ctx` call may be served for a load in `phase`.
///
/// Fail-closed half of upstream `79a792c41a4`'s gate: a current load serves every
/// call, while a retiring load may keep using its ctx - config, secrets and services
/// keep working until cleanup ends - except that its registration calls are dropped,
/// so nothing a cleanup registers can outlive the load that is leaving.
#[must_use]
pub fn hosted_ctx_call_is_served(method: &str, phase: HostedPluginLoadPhase) -> bool {
    match phase {
        HostedPluginLoadPhase::Current => true,
        HostedPluginLoadPhase::Retiring => !hosted_ctx_method_is_registration(method),
    }
}

/// Map a hosted load phase to the plugin SDK v2 activation state it implies.
///
/// A current load is an active SDK activation; a load that is only running its
/// cleanup has entered the SDK host's retiring state, where late registrations are
/// refused but the hosted cleanup context keeps working until its last cleanup
/// returns.
#[must_use]
pub fn hosted_sdk_activation_state(
    phase: HostedPluginLoadPhase,
) -> crate::plugin_sdk::ActivationState {
    match phase {
        HostedPluginLoadPhase::Current => crate::plugin_sdk::ActivationState::Active,
        HostedPluginLoadPhase::Retiring => crate::plugin_sdk::ActivationState::Retiring,
    }
}

/// Refuse a hosted plugin root whose lexical components traverse or name a
/// symlink, independent of path spelling.
///
/// On Linux, `symlink_metadata("link/")` and `symlink_metadata("link/.")`
/// dereference the link and report the target (`is_dir() == true,
/// is_symlink() == false`), so a check on the path as spelled would let a
/// symlinked root through behind a trailing separator. The check instead splits
/// the trusted OS prefix anchor - canonicalized once, so macOS `/var` / `/tmp`
/// ancestors that `tempdir()` roots live behind keep working - and walks the
/// remaining tail one component at a time, never a spelling with a trailing
/// separator or `/.`. Any `..` component is rejected outright.
fn reject_symlinked_plugin_root(plugin_root: &Path) -> HermesResult<()> {
    if plugin_root.as_os_str().is_empty() {
        return Err(HermesError::Validation(
            "hosted plugin root must not be empty".to_owned(),
        ));
    }
    let (anchor, tail) = split_trusted_os_prefix(plugin_root);
    let mut current = anchor;
    for component in tail.components() {
        match component {
            Component::Normal(part) => {
                current.push(part);
                if std::fs::symlink_metadata(&current)
                    .is_ok_and(|meta| meta.file_type().is_symlink())
                {
                    return Err(HermesError::Security(format!(
                        "refusing symlinked hosted plugin root component '{}'",
                        current.display()
                    )));
                }
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(HermesError::Security(format!(
                    "hosted plugin root '{}' contains a forbidden path component",
                    plugin_root.display()
                )));
            }
        }
    }
    Ok(())
}

/// Refuse when any component of `relative` below `root` is a symlink.
///
/// Only used where no descriptor-relative walk is available: on Unix the
/// `PathPolicy` descriptor walk already refuses every symlinked component
/// atomically at open time, so this pre-check would only widen a
/// check-then-open race.
#[cfg(not(unix))]
fn reject_locale_symlink_components(root: &Path, relative: &Path) -> HermesResult<()> {
    let mut current = root.to_path_buf();
    for component in relative.components() {
        current.push(component);
        reject_symlink(&current)?;
    }
    Ok(())
}

/// Walk one parsed locale YAML value into `out` as `{dotted.key: text}`.
///
/// Depth-bounded and entry-count-bounded; every leaf must be text (a number, sequence,
/// or null under a dotted key is a validation error, the strict registration form), and
/// every value is sanitized of forbidden control and bidirectional characters via
/// [`sanitize_locale_text`].
fn flatten_locale_value(
    prefix: &str,
    value: &serde_yaml_ng::Value,
    depth: usize,
    out: &mut BTreeMap<String, String>,
) -> HermesResult<()> {
    if depth > MAX_PLUGIN_LOCALE_DEPTH {
        return Err(HermesError::Security(format!(
            "plugin locale YAML nesting depth exceeds maximum of {MAX_PLUGIN_LOCALE_DEPTH}"
        )));
    }
    match value {
        serde_yaml_ng::Value::Mapping(map) => {
            for (key, val) in map {
                let Some(key_text) = key.as_str() else {
                    return Err(HermesError::Validation(
                        "plugin locale YAML keys must be strings".to_owned(),
                    ));
                };
                let dotted_len = if prefix.is_empty() {
                    key_text.len()
                } else {
                    prefix
                        .len()
                        .saturating_add(1)
                        .saturating_add(key_text.len())
                };
                if key_text.is_empty() || dotted_len > MAX_PLUGIN_LOCALE_KEY_BYTES {
                    return Err(HermesError::Validation(format!(
                        "plugin locale YAML key at '{prefix}' is empty or exceeds maximum of \
                         {MAX_PLUGIN_LOCALE_KEY_BYTES} bytes"
                    )));
                }
                let dotted = if prefix.is_empty() {
                    key_text.to_owned()
                } else {
                    format!("{prefix}.{key_text}")
                };
                flatten_locale_value(&dotted, val, depth.saturating_add(1), out)?;
            }
        }
        serde_yaml_ng::Value::String(text) if !prefix.is_empty() => {
            if out.len() >= MAX_PLUGIN_LOCALE_ENTRIES {
                return Err(HermesError::Security(format!(
                    "plugin locale catalog entry count exceeds maximum of \
                     {MAX_PLUGIN_LOCALE_ENTRIES}"
                )));
            }
            let sanitized = sanitize_locale_text(text)?;
            if out.insert(prefix.to_owned(), sanitized).is_some() {
                return Err(HermesError::Validation(format!(
                    "plugin locale catalog contains duplicate key '{prefix}'"
                )));
            }
        }
        serde_yaml_ng::Value::Null if prefix.is_empty() => {}
        _ if prefix.is_empty() => {
            return Err(HermesError::Validation(
                "plugin locale document must be a mapping".to_owned(),
            ));
        }
        _ => {
            return Err(HermesError::Validation(format!(
                "plugin locale value at '{prefix}' must be text or a mapping"
            )));
        }
    }
    Ok(())
}

/// Read one locale catalog file from inside a hosted plugin's own confined root.
///
/// The host-side half of upstream `#174385` (`RemotePluginContext::register_locale`): the
/// plugin host reads the file under the launcher the operator configured for it, and only
/// the resulting in-memory [`PluginLocaleCatalog`] crosses to the registering process.
/// The read is strictly path-pinned inside `plugin_root`: the root's own components are
/// checked for symlinks independent of path spelling (`reject_symlinked_plugin_root`),
/// and the file is opened through [`PathPolicy::open_read`] - a descriptor-relative,
/// root-pinned walk that refuses every symlinked component atomically at open time, so no
/// check-then-reopen window exists - then read bounded from the already-open descriptor,
/// which is itself re-verified to be a regular file. The [`MAX_PLUGIN_LOCALE_FILE_BYTES`]
/// bound is enforced, YAML anchors and aliases are rejected up front, the parsed
/// `serde_yaml_ng::Value` is walked with a depth bound and an entry-count bound, and
/// control and bidirectional / format characters are sanitized out of every value.
pub fn load_hosted_locale_catalog(
    plugin_root: &Path,
    lang: &str,
    surface: &str,
    relative_path: &str,
    endonym: Option<&str>,
    rtl: bool,
) -> HermesResult<PluginLocaleCatalog> {
    let normalized_lang = validate_locale_language_tag(lang)?;
    if !PLUGIN_LOCALE_SURFACES.contains(&surface) {
        return Err(HermesError::Validation(format!(
            "unknown plugin locale surface '{surface}' (expected one of {})",
            PLUGIN_LOCALE_SURFACES.join(", ")
        )));
    }
    validate_safe_relative_path(relative_path, "plugin locale file")?;
    reject_symlinked_plugin_root(plugin_root)?;
    let policy = PathPolicy::new(plugin_root)?;
    #[cfg(not(unix))]
    reject_locale_symlink_components(plugin_root, Path::new(relative_path))?;
    let file = policy.open_read(Path::new(relative_path))?;
    parse_hosted_locale_catalog_file(file, &normalized_lang, surface, relative_path, endonym, rtl)
}

/// Parse one locale catalog from a file descriptor already opened inside the
/// plugin's confined root.
///
/// The bytes are read bounded from the pinned descriptor, which is re-verified
/// to be a regular file through its own metadata, so a path swapped for a
/// symlink or other entry after the confined open can never redirect the read.
/// Every error this returns is a content-level failure (size, UTF-8, YAML
/// anchors or parse shape, entry bounds) - confinement failures happen in the
/// callers' pinned opens and propagate from there.
fn parse_hosted_locale_catalog_file(
    file: File,
    lang: &str,
    surface: &str,
    relative_path: &str,
    endonym: Option<&str>,
    rtl: bool,
) -> HermesResult<PluginLocaleCatalog> {
    let normalized_lang = validate_locale_language_tag(lang)?;
    let endonym = endonym.map(sanitize_locale_text).transpose()?;
    let bytes = read_opened_regular_file_bounded(
        file,
        MAX_PLUGIN_LOCALE_FILE_BYTES,
        "plugin locale file",
        Path::new(relative_path),
    )?;
    let raw = String::from_utf8(bytes).map_err(|err| {
        HermesError::Validation(format!(
            "plugin locale file '{relative_path}' is not valid UTF-8: {err}"
        ))
    })?;
    reject_yaml_aliases(&raw)?;
    let parsed: serde_yaml_ng::Value = serde_yaml_ng::from_str(&raw)?;
    let mut entries = BTreeMap::new();
    flatten_locale_value("", &parsed, 0, &mut entries)?;
    let catalog = PluginLocaleCatalog {
        lang: normalized_lang,
        surface: surface.to_owned(),
        endonym,
        rtl,
        entries,
    };
    catalog.validate()?;
    Ok(catalog)
}

/// Split a locale file name into its `(lang, surface)` pair, ported from upstream
/// `_LOCALE_FILE_RE`: `<lang>[.<surface>].ya?ml` with a valid language tag, `pl.yaml` ->
/// `("pl", "core")`, `pl.tui.yaml` -> `("pl", "tui")`. Anything else is not a locale file.
fn split_locale_file_name(name: &str) -> Option<(String, String)> {
    let stem = name
        .strip_suffix(".yaml")
        .or_else(|| name.strip_suffix(".yml"))?;
    let (lang, surface) = match stem.split_once('.') {
        Some((lang, surface)) => (lang, surface),
        None => (stem, "core"),
    };
    if validate_locale_language_tag(lang).is_err() {
        return None;
    }
    if surface.is_empty() || !surface.bytes().all(|b| b.is_ascii_lowercase()) {
        return None;
    }
    Some((lang.to_owned(), surface.to_owned()))
}

/// Scan one locale directory inside a hosted plugin's own confined root, loading every
/// `<lang>[.<surface>].ya?ml` file it holds.
///
/// The host-side half of `ctx.register_locale_dir` (`RemotePluginContext`), ported from
/// upstream `f9e10ef354b`: the directory is read under the plugin host's own confinement
/// and only the resulting in-memory catalogs cross. The root's own components are checked
/// for symlinks independent of path spelling (`reject_symlinked_plugin_root`), and the
/// enumeration itself is anchored to a pinned directory descriptor opened through
/// [`PathPolicy::open_dir`] with no-follow traversal, so neither an intermediate directory
/// swap nor a child swap can escape: every child is inspected with no-follow metadata and
/// must be a regular file, then opened with a descriptor-relative, root-pinned
/// [`PathPolicy::open_read`]. A confinement violation - a symlinked or non-regular child,
/// a symlinked directory, an escaping path - always fails the whole scan closed, while a
/// genuinely broken file (malformed YAML, oversize, over the entry bound) is skipped
/// with a warning so it never disables the rest of the pack, matching the in-process
/// behavior. `metadata` optionally maps each language tag to that language's
/// [`LocaleLanguageMetadata`] (endonym and RTL flag) recorded with its catalogs.
pub fn load_hosted_locale_dir(
    plugin_root: &Path,
    relative_dir: &str,
    metadata: Option<&BTreeMap<String, LocaleLanguageMetadata>>,
) -> HermesResult<Vec<PluginLocaleCatalog>> {
    validate_safe_relative_path(relative_dir, "plugin locale directory")?;
    reject_symlinked_plugin_root(plugin_root)?;
    let policy = PathPolicy::new(plugin_root)?;
    let mut names: Vec<(String, bool)> = Vec::new();
    #[cfg(unix)]
    {
        let (dir_fd, _) = policy
            .open_dir(Path::new(relative_dir))
            .map_err(|err| match err {
                HermesError::Io(io_err) if io_err.kind() == std::io::ErrorKind::NotFound => {
                    HermesError::Security(format!(
                        "plugin locale directory '{relative_dir}' does not exist inside the \
                     plugin root"
                    ))
                }
                other => other,
            })?;
        let (entries, truncated) =
            PathPolicy::read_dir_entries_in_dir_bounded(&dir_fd, MAX_PLUGIN_FILES)?;
        if truncated {
            return Err(HermesError::Security(format!(
                "plugin locale directory '{relative_dir}' exceeds maximum file count \
                 ({MAX_PLUGIN_FILES})"
            )));
        }
        names.extend(entries.into_iter().filter_map(|entry| {
            let name = entry.name().to_str()?;
            Some((name.to_owned(), entry.is_regular_file()))
        }));
    }
    #[cfg(not(unix))]
    {
        reject_locale_symlink_components(plugin_root, Path::new(relative_dir))?;
        let confined_dir = policy.check_read(Path::new(relative_dir))?;
        for entry in std::fs::read_dir(&confined_dir)? {
            let entry = entry?;
            let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            if names.len() >= MAX_PLUGIN_FILES {
                return Err(HermesError::Security(format!(
                    "plugin locale directory '{relative_dir}' exceeds maximum file count \
                     ({MAX_PLUGIN_FILES})"
                )));
            }
            names.push((name, entry.file_type()?.is_file()));
        }
    }
    names.sort();
    let mut catalogs = Vec::new();
    for (name, is_regular_file) in names {
        let Some((lang, surface)) = split_locale_file_name(&name) else {
            continue;
        };
        // A locale file that is not a regular file - a symlink, a FIFO, a directory -
        // is a confinement violation of the scan itself and fails closed.
        if !is_regular_file {
            return Err(HermesError::Security(format!(
                "plugin locale file '{relative_dir}/{name}' is not a regular file inside its \
                 pinned directory"
            )));
        }
        if !PLUGIN_LOCALE_SURFACES.contains(&surface.as_str()) {
            tracing::warn!(
                file = %name,
                "ignoring hosted plugin locale file with unknown surface '{surface}'"
            );
            continue;
        }
        let relative = format!("{relative_dir}/{name}");
        // Confined open of the child: any confinement failure here propagates
        // fail-closed instead of being downgraded to a skipped file.
        let file = policy.open_read(Path::new(&relative))?;
        // The metadata map is keyed by normalized language tag, like the catalogs;
        // split_locale_file_name already validated the tag, so this cannot fail.
        let lang = validate_locale_language_tag(&lang).unwrap_or(lang);
        let lang_meta = metadata.and_then(|map| map.get(&lang));
        let endonym = lang_meta.and_then(|meta| meta.endonym.as_deref());
        let rtl = lang_meta.is_some_and(|meta| meta.rtl);
        match parse_hosted_locale_catalog_file(file, &lang, &surface, &relative, endonym, rtl) {
            Ok(catalog) => catalogs.push(catalog),
            Err(err) => tracing::warn!(
                file = %relative,
                error = %err,
                "skipping broken hosted plugin locale file"
            ),
        }
    }
    Ok(catalogs)
}

/// Primary registration categories a hosted plugin can capture in its `register()`.
///
/// Port of upstream `2e29320d425`: the plugin host binds no forwarding context for a
/// hosted context engine or cron scheduler - every secondary registration they attempt
/// is dropped as a no-op, never an error - while a memory provider forwards its
/// registrations, and a failed one is logged instead of fatal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PluginRegistrationCategory {
    /// `ctx.register_context_engine(...)`: no context is bound; other registrations
    /// are dropped.
    ContextEngine,
    /// `ctx.register_cron_scheduler(...)`: no context is bound; other registrations
    /// are dropped.
    CronScheduler,
    /// `ctx.register_memory_provider(...)`: registrations forward; failures are logged,
    /// not fatal.
    MemoryProvider,
}

/// Completed primary registration of one hosted category plugin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostedCategoryPluginRegistration {
    /// Plugin slug whose primary registration was captured.
    pub plugin: String,
    /// Primary category the plugin registered as.
    pub category: PluginRegistrationCategory,
    /// Locale handles the registration retained; empty when the calls were dropped
    /// (context engine, cron scheduler) or failed non-fatally (memory provider).
    pub locale_handles: Vec<PluginLocaleHandle>,
}

/// Run one hosted category plugin's `register()` body through to its primary registration.
///
/// Port of upstream `2e29320d425` (`_CapturingContext`): the primary category registration
/// always completes. A hosted context engine or cron scheduler registers with no bound
/// context, so each of its locale calls is dropped as a no-op; a memory provider's locale
/// calls cross the boundary through [`dispatch_hosted_plugin_locale_call`], and one that
/// fails - including a path-based call the boundary rejects - is logged and skipped: a
/// secondary registration must not cost the plugin its primary one.
pub fn register_hosted_category_plugin(
    registry: &mut PluginLocaleRegistry,
    plugin: &str,
    category: PluginRegistrationCategory,
    locale_calls: Vec<HostedPluginLocaleCall>,
) -> HermesResult<HostedCategoryPluginRegistration> {
    validate_slug(plugin, "plugin")?;
    let mut locale_handles = Vec::new();
    for call in locale_calls {
        match category {
            PluginRegistrationCategory::ContextEngine
            | PluginRegistrationCategory::CronScheduler => {
                // No context is bound for these categories: every secondary
                // registration, locale calls included, is dropped rather than
                // forwarded or failed.
            }
            PluginRegistrationCategory::MemoryProvider => {
                match dispatch_hosted_plugin_locale_call(registry, call) {
                    Ok(handle) => locale_handles.push(handle),
                    Err(err) => tracing::warn!(
                        plugin = plugin,
                        error = %err,
                        "hosted memory provider locale registration failed; skipped"
                    ),
                }
            }
        }
    }
    Ok(HostedCategoryPluginRegistration {
        plugin: plugin.to_owned(),
        category,
        locale_handles,
    })
}

/// Declarative manifest describing a Hermes plugin package.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginManifest {
    /// Unique plugin slug (`[a-z0-9][a-z0-9_-]{0,63}`).
    pub name: String,
    /// Strict semantic version (`major.minor.patch`).
    pub version: String,
    /// Human-readable plugin description.
    pub description: String,
    /// Relative path to the plugin entrypoint inside the plugin directory.
    pub entry: String,
    /// Expected 64-character hex SHA-256 digest of the entrypoint file.
    pub sha256: String,
    /// Requested capability set enforced against [`PluginGuard`]'s allowlist.
    #[serde(default)]
    pub capabilities: Vec<PluginCapability>,
    /// Optional SHA-256 digests for bundled files other than the active manifest file,
    /// keyed by slash-delimited relative path inside the plugin directory.
    #[serde(default)]
    pub extra_files_sha256: BTreeMap<String, String>,
}

/// Lifecycle state of one memory provider known from its manifest.
///
/// A provider is listed from its manifest even before it is turned on; only
/// `Active` and `Enabled` mean the host has loaded it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryProviderState {
    /// Selected as the profile's active memory provider.
    Active,
    /// Named in `plugins.enabled`, so it is loaded without being selected.
    Enabled,
    /// Installed but not turned on, so its checks were not run.
    NotLoaded,
    /// Turned off by `plugins.disabled`.
    Disabled,
}

impl MemoryProviderState {
    /// Readiness status a dashboard shows for this state.
    #[must_use]
    pub const fn status(self) -> &'static str {
        match self {
            Self::Active | Self::Enabled => "ready",
            Self::NotLoaded => "needs_config",
            Self::Disabled => "unavailable",
        }
    }

    /// Whether the host may load the provider in this process.
    #[must_use]
    pub const fn is_loaded(self) -> bool {
        matches!(self, Self::Active | Self::Enabled)
    }
}

/// One memory provider listed from its manifest, whether or not it is turned on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MemoryProviderListing {
    /// Provider slug.
    pub name: String,
    /// Manifest description collapsed onto one printable terminal line.
    pub description: String,
    /// Manifest-backed lifecycle state.
    pub state: MemoryProviderState,
    /// Readiness status projected from the lifecycle state.
    pub status: &'static str,
    /// Whether the list only read the manifest instead of loading the provider.
    pub not_loaded: bool,
}

/// Collapse a manifest description onto one clean terminal line.
///
/// CR, LF, tabs, every control character, and bidirectional or zero-width
/// formatting controls become spaces; whitespace runs then collapse to one
/// space and the result is trimmed. API responses may keep the manifest text,
/// but a terminal list must never be broken by it.
#[must_use]
pub fn single_line_description(text: &str) -> String {
    let cleaned: String = text
        .chars()
        .map(|character| {
            if is_terminal_separator(character) {
                ' '
            } else {
                character
            }
        })
        .collect();
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn is_terminal_separator(character: char) -> bool {
    character.is_control()
        || matches!(
            character,
            '\u{2028}'
                | '\u{2029}'
                | '\u{00ad}'
                | '\u{034f}'
                | '\u{061c}'
                | '\u{180e}'
                | '\u{200b}'..='\u{200f}'
                | '\u{202a}'..='\u{202e}'
                | '\u{2060}'..='\u{206f}'
                | '\u{feff}'
                | '\u{e0000}'..='\u{e007f}'
        )
}

fn memory_provider_state(
    name: &str,
    active: Option<&str>,
    enabled: &BTreeSet<String>,
    disabled: &BTreeSet<String>,
) -> MemoryProviderState {
    if disabled.contains(name) {
        MemoryProviderState::Disabled
    } else if active == Some(name) {
        MemoryProviderState::Active
    } else if enabled.contains(name) {
        MemoryProviderState::Enabled
    } else {
        MemoryProviderState::NotLoaded
    }
}

/// List one provider from its manifest without loading it.
#[must_use]
pub fn memory_provider_listing(
    manifest: &PluginManifest,
    active: Option<&str>,
    enabled: &BTreeSet<String>,
    disabled: &BTreeSet<String>,
) -> MemoryProviderListing {
    let state = memory_provider_state(&manifest.name, active, enabled, disabled);
    MemoryProviderListing {
        name: manifest.name.clone(),
        description: single_line_description(&manifest.description),
        state,
        status: state.status(),
        not_loaded: !state.is_loaded(),
    }
}

/// List every manifest-backed memory provider in deterministic name order.
///
/// A manifest is the whole source of a listing: nothing here loads provider
/// code or runs an external dependency check, so installing a provider is not
/// required before it appears. The active, enabled, and disabled identities
/// say which rows are already live.
#[must_use]
pub fn list_memory_provider_manifests(
    manifests: &[PluginManifest],
    active: Option<&str>,
    enabled: &BTreeSet<String>,
    disabled: &BTreeSet<String>,
) -> Vec<MemoryProviderListing> {
    let mut listings: Vec<MemoryProviderListing> = manifests
        .iter()
        .map(|manifest| memory_provider_listing(manifest, active, enabled, disabled))
        .collect();
    listings.sort_by(|left, right| left.name.cmp(&right.name));
    listings.dedup_by(|left, right| left.name == right.name);
    listings
}

/// Persisted lock entry for an installed plugin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginLockEntry {
    /// Installed plugin slug.
    pub name: String,
    /// Installed semantic version.
    pub version: String,
    /// Relative entrypoint path.
    pub entry: String,
    /// Verified lowercase hex SHA-256 digest of the entrypoint.
    pub sha256: String,
    /// Granted capabilities.
    pub capabilities: Vec<PluginCapability>,
    /// Complete SHA-256 inventory of every regular file installed under the plugin directory
    /// other than the active manifest file, keyed by slash-delimited relative path.
    #[serde(default)]
    pub extra_files_sha256: BTreeMap<String, String>,
    /// Filename of the active manifest (`plugin.json` or `plugin.yaml`) pinned at install
    /// time. Optional so lockfiles without a pinned manifest remain readable; verification
    /// enforces the pin only when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_file: Option<String>,
    /// Lowercase hex SHA-256 digest of the pinned active manifest file. Optional so
    /// lockfiles without a pinned manifest remain readable; verification enforces the pin
    /// only when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_sha256: Option<String>,
    /// Full 40-hex commit SHA of the git source the install was taken from.
    ///
    /// Optional and omitted from serialization when absent, so lockfiles written before
    /// commit provenance existed stay readable and unchanged until the next install or
    /// update. Values loaded from disk are validated and canonicalized to lowercase.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub installed_commit: Option<String>,
    /// Whether this plugin is currently enabled for loading.
    pub enabled: bool,
    /// UTC timestamp when the plugin was installed.
    #[serde(with = "time::serde::rfc3339")]
    pub installed_at: OffsetDateTime,
}

impl PluginLockEntry {
    /// First seven characters of the recorded commit, for compact listings.
    #[must_use]
    pub fn short_installed_commit(&self) -> Option<&str> {
        self.installed_commit
            .as_deref()
            .and_then(|commit| commit.get(..7))
    }
}

/// A plugin update's new lock entry plus its security-review lines.
///
/// The lines name MCP servers, transports, commands, environment and header
/// keys, private-network opt-ins, credential environment names, and newly
/// required environment variables. Values of environment variables and headers
/// never appear.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginUpdateOutcome {
    /// Lock entry written for the updated plugin.
    pub entry: PluginLockEntry,
    /// Added or widened launch and environment surface, in review order.
    pub review_lines: Vec<String>,
}

/// Emit one warning per security-relevant addition in a plugin update.
fn log_plugin_update_review(plugin: &str, review_lines: &[String]) {
    for line in review_lines {
        tracing::warn!(plugin, "plugin update review: {line}");
    }
}

/// Persistent `plugins.lock.json` file tracking installed plugins and integrity digests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginLockFile {
    /// Lockfile format schema version.
    #[serde(default = "default_plugin_lock_version")]
    pub schema_version: u32,
    /// Installed plugins keyed deterministically by name.
    #[serde(default)]
    pub plugins: BTreeMap<String, PluginLockEntry>,
}

const fn default_plugin_lock_version() -> u32 {
    PLUGIN_LOCK_SCHEMA_VERSION
}

impl Default for PluginLockFile {
    fn default() -> Self {
        Self {
            schema_version: PLUGIN_LOCK_SCHEMA_VERSION,
            plugins: BTreeMap::new(),
        }
    }
}

impl PluginLockFile {
    /// Load an existing `plugins.lock.json`, or return an empty lockfile if absent.
    ///
    /// Refuses unknown lockfile schema versions and entries whose map key diverges from the
    /// stored plugin name or is not a valid plugin slug.
    pub fn load(path: &Path) -> HermesResult<Self> {
        reject_symlink(path)?;
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = read_to_string_bounded(path, MAX_PLUGIN_LOCK_BYTES, "plugin lockfile")?;
        let mut parsed: Self = serde_json::from_str(&raw)?;
        if parsed.schema_version != PLUGIN_LOCK_SCHEMA_VERSION {
            return Err(HermesError::Security(format!(
                "plugin lockfile '{}' uses unsupported schema version {} (expected {PLUGIN_LOCK_SCHEMA_VERSION})",
                path.display(),
                parsed.schema_version
            )));
        }
        for (key, entry) in &mut parsed.plugins {
            validate_slug(key, "plugin").map_err(|err| {
                HermesError::Security(format!(
                    "plugin lockfile key '{key}' is not a valid plugin slug: {err}"
                ))
            })?;
            validate_slug(&entry.name, "plugin").map_err(|err| {
                HermesError::Security(format!(
                    "plugin lockfile entry name '{}' is not a valid plugin slug: {err}",
                    entry.name
                ))
            })?;
            if key.as_str() != entry.name.as_str() {
                return Err(HermesError::Security(format!(
                    "plugin lockfile key '{key}' does not match entry name '{}'",
                    entry.name
                )));
            }
            if let Some(commit) = entry.installed_commit.clone() {
                let normalized = normalize_installed_commit(&commit).map_err(|_| {
                    HermesError::Security(format!(
                        "plugin lockfile entry '{}' has an invalid installed_commit (expected a full 40-hex commit SHA)",
                        entry.name
                    ))
                })?;
                entry.installed_commit = Some(normalized);
            }
        }
        Ok(parsed)
    }

    /// Persist this lockfile atomically with owner-only `0600` permissions.
    pub fn save_atomic(&self, path: &Path) -> HermesResult<()> {
        let bytes = serde_json::to_vec_pretty(self)?;
        if bytes.len() > MAX_PLUGIN_LOCK_BYTES {
            return Err(HermesError::Security(format!(
                "plugin lockfile exceeds the maximum size of {MAX_PLUGIN_LOCK_BYTES} bytes"
            )));
        }
        atomic_write_private(path, &bytes)
    }
}

/// Verified plugin discovered inside the plugins root directory.
///
/// The manifest and paths are private immutable snapshots. Loading or discovery validates them
/// once; a held value never consults the plugin directory again, so later manifest replacement
/// cannot alter that loaded plugin's capabilities, entrypoint, or package identity. A subsequent
/// [`PluginManager::load`] or [`PluginManager::discover`] performs a fresh verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredPlugin {
    manifest: Arc<PluginManifest>,
    dir: PathBuf,
    entry_path: PathBuf,
    enabled: bool,
    package_scope: PluginPackageScope,
}

impl DiscoveredPlugin {
    /// Validated manifest snapshot pinned when this plugin loaded.
    pub fn manifest(&self) -> &PluginManifest {
        self.manifest.as_ref()
    }

    /// Canonical plugin directory pinned when this plugin loaded.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Canonical entrypoint path pinned when this plugin loaded.
    pub fn entry_path(&self) -> &Path {
        &self.entry_path
    }

    /// Whether this plugin was enabled when it loaded.
    pub const fn enabled(&self) -> bool {
        self.enabled
    }

    /// Package-owned settings and storage scope for this plugin.
    pub fn package_scope(&self) -> &PluginPackageScope {
        &self.package_scope
    }

    /// Package-owned settings and storage scope for one companion provider.
    ///
    /// The companion's own manifest name is deliberately irrelevant: the owner package and
    /// companion directory name form the identity, preventing same-named companions from sharing
    /// state or impersonating a standalone plugin.
    pub fn companion_scope(&self, companion: &str) -> HermesResult<PluginPackageScope> {
        PluginPackageScope::companion(self.package_scope.owner(), companion)
    }
}

/// Immutable identity used to isolate one plugin package's settings and persistent storage.
///
/// Standalone plugins retain their slug as the settings key and storage directory. A companion
/// provider is keyed as `<owner>/<companion>` and receives a flat SHA-256-derived directory, so
/// separators can never create nested or shared storage.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PluginPackageScope {
    owner: String,
    companion: Option<String>,
    settings_key: String,
    storage_namespace: String,
}

impl PluginPackageScope {
    fn package(owner: &str) -> HermesResult<Self> {
        validate_slug(owner, "plugin package")?;
        Ok(Self {
            owner: owner.to_owned(),
            companion: None,
            settings_key: owner.to_owned(),
            storage_namespace: owner.to_owned(),
        })
    }

    fn companion(owner: &str, companion: &str) -> HermesResult<Self> {
        validate_slug(owner, "plugin package")?;
        validate_slug(companion, "companion provider")?;
        let settings_key = format!("{owner}/{companion}");
        let storage_namespace = format!(
            "{COMPANION_STATE_PREFIX}{}",
            Redactor::sha256_hex(settings_key.as_bytes())
        );
        Ok(Self {
            owner: owner.to_owned(),
            companion: Some(companion.to_owned()),
            settings_key,
            storage_namespace,
        })
    }

    /// Owning package slug.
    pub fn owner(&self) -> &str {
        &self.owner
    }

    /// Companion directory slug, or `None` for the package itself.
    pub fn companion_name(&self) -> Option<&str> {
        self.companion.as_deref()
    }

    /// Exact package-scoped key for settings lookup.
    pub fn settings_key(&self) -> &str {
        &self.settings_key
    }

    /// Flat directory namespace for persistent state.
    pub fn storage_namespace(&self) -> &str {
        &self.storage_namespace
    }

    /// Persistent state directory below an application-owned plugin-data root.
    pub fn storage_dir(&self, plugin_data_root: &Path) -> PathBuf {
        plugin_data_root.join(&self.storage_namespace)
    }
}

/// Security validator enforcing plugin manifest schemas, path confinement, SHA-256
/// integrity, and capability allowlists.
#[derive(Debug, Clone)]
pub struct PluginGuard {
    allowed_capabilities: BTreeSet<PluginCapability>,
}

impl Default for PluginGuard {
    fn default() -> Self {
        Self::strict_default()
    }
}

impl PluginGuard {
    /// Construct a guard permitting only the specified capability allowlist.
    pub fn new(allowed: impl IntoIterator<Item = PluginCapability>) -> Self {
        Self {
            allowed_capabilities: allowed.into_iter().collect(),
        }
    }

    /// Restrictive default policy allowing only `Tools` and `Hooks`.
    pub fn strict_default() -> Self {
        Self::new([PluginCapability::Tools, PluginCapability::Hooks])
    }

    /// Permissive policy allowing every defined [`PluginCapability`].
    pub fn allow_all() -> Self {
        Self::new(PluginCapability::ALL)
    }

    /// Return the configured capability allowlist.
    pub fn allowed_capabilities(&self) -> &BTreeSet<PluginCapability> {
        &self.allowed_capabilities
    }

    /// Validate a plugin's registration of `hook` against its granted capabilities.
    ///
    /// Enforces [`validate_plugin_hook_registration`] on top of this guard's own
    /// allowlist: a hook whose required capability was never granted to this guard
    /// is refused here even if the manifest in hand managed to declare it.
    pub fn validate_hook_registration(
        &self,
        hook: &str,
        capabilities: &[PluginCapability],
    ) -> HermesResult<()> {
        let policy = plugin_hook_policy(hook).ok_or_else(|| {
            HermesError::Validation(format!("plugin hook '{hook}' is not supported"))
        })?;
        if !self
            .allowed_capabilities
            .contains(&policy.required_capability)
        {
            return Err(HermesError::Security(format!(
                "plugin hook '{hook}' requires the '{}' capability, which this guard does not allow",
                policy.required_capability.as_str()
            )));
        }
        validate_plugin_hook_registration(hook, capabilities)
    }

    /// Validate a [`PluginManifest`] schema, path hygiene, digest format, and capability allowlist.
    pub fn validate_manifest(&self, manifest: &PluginManifest) -> HermesResult<()> {
        validate_slug(&manifest.name, "plugin")?;
        let _ = SemVer::parse(&manifest.version)?;
        let desc = manifest.description.trim();
        if desc.is_empty() || desc.len() > MAX_DESCRIPTION_LEN {
            return Err(HermesError::Validation(format!(
                "plugin '{}' description must be 1..={MAX_DESCRIPTION_LEN} characters",
                manifest.name
            )));
        }
        validate_safe_relative_path(&manifest.entry, "plugin entry")?;
        let _ = normalize_sha256_hex(&manifest.sha256)?;
        let _ = normalize_plugin_extra_files(&manifest.extra_files_sha256, &manifest.name)?;

        let mut declared_capabilities = BTreeSet::new();
        for capability in &manifest.capabilities {
            if !declared_capabilities.insert(*capability) {
                return Err(HermesError::Validation(format!(
                    "plugin '{}' declares duplicate capability '{}'",
                    manifest.name,
                    capability.as_str()
                )));
            }
            if !self.allowed_capabilities.contains(capability) {
                return Err(HermesError::Security(format!(
                    "plugin '{}' requests disallowed capability '{capability:?}'",
                    manifest.name
                )));
            }
        }
        Ok(())
    }

    /// Verify a plugin directory on disk: validates the manifest, forbids symlinks anywhere
    /// inside `plugin_dir`, enforces entry-count/depth/file/size caps, confines `entry`, checks
    /// its SHA-256 digest in constant time, and verifies any manifest-declared bundle digests.
    pub fn verify_plugin_dir(
        &self,
        plugin_dir: &Path,
        manifest: &PluginManifest,
    ) -> HermesResult<PathBuf> {
        self.verify_plugin_dir_with_limits(
            plugin_dir,
            manifest,
            MAX_PLUGIN_ENTRIES,
            MAX_PLUGIN_WALK_DEPTH,
        )
    }

    fn verify_plugin_dir_inventory(
        &self,
        plugin_dir: &Path,
        manifest: &PluginManifest,
    ) -> HermesResult<VerifiedPluginDir> {
        self.verify_plugin_dir_inventory_with_limits(
            plugin_dir,
            manifest,
            MAX_PLUGIN_ENTRIES,
            MAX_PLUGIN_WALK_DEPTH,
        )
    }

    fn verify_plugin_dir_with_limits(
        &self,
        plugin_dir: &Path,
        manifest: &PluginManifest,
        max_entries: usize,
        max_depth: usize,
    ) -> HermesResult<PathBuf> {
        Ok(self
            .verify_plugin_dir_inventory_with_limits(plugin_dir, manifest, max_entries, max_depth)?
            .entry_path)
    }

    fn verify_plugin_dir_inventory_with_limits(
        &self,
        plugin_dir: &Path,
        manifest: &PluginManifest,
        max_entries: usize,
        max_depth: usize,
    ) -> HermesResult<VerifiedPluginDir> {
        self.validate_manifest(manifest)?;
        reject_symlink(plugin_dir)?;
        let policy = PathPolicy::new(plugin_dir)?;
        let extra_files_sha256 =
            collect_plugin_bundle_inventory(plugin_dir, &policy, manifest, max_entries, max_depth)?;
        let entry_path =
            verify_plugin_bundle_claims(plugin_dir, &policy, manifest, &extra_files_sha256)?;
        Ok(VerifiedPluginDir {
            entry_path,
            extra_files_sha256,
        })
    }
}

struct VerifiedPluginDir {
    entry_path: PathBuf,
    extra_files_sha256: BTreeMap<String, String>,
}

fn collect_plugin_bundle_inventory(
    plugin_dir: &Path,
    policy: &PathPolicy,
    manifest: &PluginManifest,
    max_entries: usize,
    max_depth: usize,
) -> HermesResult<BTreeMap<String, String>> {
    // Reject any symlink or special file hiding inside the plugin directory tree and enforce
    // entry-count, nesting-depth, file-count, cumulative-byte, and manifest size caps even when
    // `verify_plugin_dir` is invoked directly. Only the single active manifest file is excluded
    // from the bundle inventory; every other file, including an unexpected sibling manifest,
    // must be pinned by an inventory digest.
    let active_manifest = active_manifest_file(plugin_dir)?;
    let mut entry_count: usize = 0;
    let mut file_count: usize = 0;
    let mut total_bytes: u64 = 0;
    let mut extra_files_sha256 = BTreeMap::new();
    for walk_entry in WalkDir::new(plugin_dir)
        .follow_links(false)
        .max_depth(max_depth.saturating_add(1))
    {
        let item = walk_entry.map_err(|err| {
            HermesError::Io(std::io::Error::other(format!(
                "failed scanning plugin directory '{}': {err}",
                plugin_dir.display()
            )))
        })?;
        if item.depth() > 0 {
            entry_count = entry_count.saturating_add(1);
            if entry_count > max_entries {
                return Err(HermesError::Security(format!(
                    "plugin '{}' exceeds maximum entry count ({max_entries})",
                    manifest.name
                )));
            }
        }
        if item.depth() > max_depth {
            return Err(HermesError::Security(format!(
                "plugin '{}' exceeds maximum directory depth ({max_depth})",
                manifest.name
            )));
        }
        if item.path_is_symlink() {
            return Err(HermesError::Security(format!(
                "plugin '{}' contains forbidden symlink '{}'",
                manifest.name,
                item.path().display()
            )));
        }
        if item.depth() == 0 || item.file_type().is_dir() {
            continue;
        }
        if !item.file_type().is_file() {
            return Err(HermesError::Security(format!(
                "plugin '{}' contains non-regular entry '{}'",
                manifest.name,
                item.path().display()
            )));
        }
        file_count = file_count.saturating_add(1);
        if file_count > MAX_PLUGIN_FILES {
            return Err(HermesError::Security(format!(
                "plugin '{}' exceeds maximum file count ({MAX_PLUGIN_FILES})",
                manifest.name
            )));
        }
        let meta = item.metadata().map_err(|err| {
            HermesError::Io(std::io::Error::other(format!(
                "failed reading plugin file metadata '{}': {err}",
                item.path().display()
            )))
        })?;
        if let Some(file_name) = item.file_name().to_str()
            && (file_name == PLUGIN_MANIFEST_JSON || file_name == PLUGIN_MANIFEST_YAML)
            && meta.len() > MAX_PLUGIN_MANIFEST_BYTES as u64
        {
            return Err(HermesError::Security(format!(
                "plugin '{}' manifest '{}' size ({} bytes) exceeds limit ({MAX_PLUGIN_MANIFEST_BYTES} bytes)",
                manifest.name,
                file_name,
                meta.len()
            )));
        }
        if meta.len() > MAX_PLUGIN_ENTRY_BYTES as u64 {
            return Err(HermesError::Security(format!(
                "plugin '{}' file '{}' size ({} bytes) exceeds limit ({MAX_PLUGIN_ENTRY_BYTES} bytes)",
                manifest.name,
                item.path().display(),
                meta.len()
            )));
        }
        if total_bytes.saturating_add(meta.len()) > MAX_PLUGIN_TOTAL_BYTES {
            return Err(HermesError::Security(format!(
                "plugin '{}' total bundle size exceeds limit ({MAX_PLUGIN_TOTAL_BYTES} bytes)",
                manifest.name
            )));
        }
        let relative = item.path().strip_prefix(plugin_dir).map_err(|err| {
            HermesError::Security(format!(
                "plugin '{}' file path escaped plugin directory: {err}",
                manifest.name
            ))
        })?;
        let relative_text = relative_bundle_path(relative, "plugin bundle file")?;
        let confined = policy.check_read(Path::new(&relative_text))?;
        let bytes = read_file_bounded(&confined, MAX_PLUGIN_ENTRY_BYTES, "plugin bundle file")?;
        total_bytes = total_bytes.saturating_add(u64::try_from(bytes.len()).unwrap_or(u64::MAX));
        if total_bytes > MAX_PLUGIN_TOTAL_BYTES {
            return Err(HermesError::Security(format!(
                "plugin '{}' total bundle size exceeds limit ({MAX_PLUGIN_TOTAL_BYTES} bytes)",
                manifest.name
            )));
        }
        if Some(relative_text.as_str()) != active_manifest {
            let digest = Redactor::sha256_hex(&bytes);
            if extra_files_sha256
                .insert(relative_text.clone(), digest)
                .is_some()
            {
                return Err(HermesError::Security(format!(
                    "plugin '{}' contains duplicate bundle path '{relative_text}'",
                    manifest.name
                )));
            }
        }
    }
    Ok(extra_files_sha256)
}

fn verify_plugin_bundle_claims(
    plugin_dir: &Path,
    policy: &PathPolicy,
    manifest: &PluginManifest,
    extra_files_sha256: &BTreeMap<String, String>,
) -> HermesResult<PathBuf> {
    let declared_extra =
        normalize_plugin_extra_files(&manifest.extra_files_sha256, &manifest.name)?;
    for (path, expected_digest) in &declared_extra {
        let Some(actual_digest) = extra_files_sha256.get(path) else {
            return Err(HermesError::Security(format!(
                "plugin '{}' manifest declares missing bundle file '{path}'",
                manifest.name
            )));
        };
        if !Redactor::constant_time_eq(actual_digest.as_bytes(), expected_digest.as_bytes()) {
            return Err(HermesError::Security(format!(
                "plugin '{}' bundle file '{path}' SHA-256 diverges from manifest declaration",
                manifest.name
            )));
        }
    }

    let entry_rel = Path::new(&manifest.entry);
    let raw_entry = plugin_dir.join(entry_rel);
    reject_symlink(&raw_entry)?;
    let canonical_entry = policy.check_read(entry_rel)?;
    if !canonical_entry.is_file() {
        return Err(HermesError::Validation(format!(
            "plugin '{}' entry '{}' is not a regular file",
            manifest.name, manifest.entry
        )));
    }
    let bytes = read_file_bounded(
        &canonical_entry,
        MAX_PLUGIN_ENTRY_BYTES,
        "plugin entrypoint",
    )?;
    let _ = verify_sha256_hex(&bytes, &manifest.sha256)?;
    Ok(canonical_entry)
}

fn normalize_bundle_relative_path(raw: &str, kind: &str) -> HermesResult<String> {
    validate_safe_relative_path(raw, kind)?;
    relative_bundle_path(Path::new(raw), kind)
}

fn relative_bundle_path(path: &Path, kind: &str) -> HermesResult<String> {
    let mut segments = Vec::new();
    for component in path.components() {
        match component {
            Component::Normal(segment) => {
                let segment = segment.to_str().ok_or_else(|| {
                    HermesError::Validation(format!(
                        "{kind} path '{}' is not valid UTF-8",
                        path.display()
                    ))
                })?;
                segments.push(segment);
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(HermesError::Security(format!(
                    "{kind} path '{}' contains a forbidden path component",
                    path.display()
                )));
            }
        }
    }
    if segments.is_empty() {
        return Err(HermesError::Security(format!(
            "{kind} path '{}' has no file component",
            path.display()
        )));
    }
    let normalized = segments.join("/");
    if normalized.len() > MAX_BUNDLE_RELATIVE_PATH_BYTES {
        return Err(HermesError::Security(format!(
            "{kind} path exceeds the maximum length of {MAX_BUNDLE_RELATIVE_PATH_BYTES} bytes"
        )));
    }
    validate_safe_relative_path(&normalized, kind)?;
    Ok(normalized)
}

fn normalize_plugin_extra_files(
    files: &BTreeMap<String, String>,
    plugin_name: &str,
) -> HermesResult<BTreeMap<String, String>> {
    if files.len() > MAX_PLUGIN_FILES {
        return Err(HermesError::Security(format!(
            "plugin '{plugin_name}' bundle digest map exceeds maximum file count ({MAX_PLUGIN_FILES})"
        )));
    }
    let mut normalized = BTreeMap::new();
    for (raw_path, raw_digest) in files {
        let path = normalize_bundle_relative_path(raw_path, "plugin bundle file")?;
        if path == PLUGIN_MANIFEST_JSON || path == PLUGIN_MANIFEST_YAML {
            return Err(HermesError::Security(format!(
                "plugin '{plugin_name}' bundle digest map must not pin reserved manifest '{path}'"
            )));
        }
        let digest = normalize_sha256_hex(raw_digest)?;
        if normalized.insert(path, digest).is_some() {
            return Err(HermesError::Security(format!(
                "plugin '{plugin_name}' bundle digest map contains duplicate path '{raw_path}' after normalization"
            )));
        }
    }
    Ok(normalized)
}

/// Environment variable that disables plugin discovery entirely when set to a truthy value
/// (`1`, `true`, `yes`, or `on`, trimmed and case-insensitive).
pub const HERMES_SAFE_MODE_ENV: &str = "HERMES_SAFE_MODE";

/// Default bound on how long a hook delivery waits for another thread's first plugin sweep.
///
/// Stays below the 10 s per-plugin load deadline so a plugin whose registration blocks costs one
/// bounded wait instead of stalling every later hook.
pub const DEFAULT_SWEEP_WAIT_TIMEOUT: Duration = Duration::from_secs(5);

/// Hard upper bound (one hour) for a manager's delivery wait budget.
///
/// [`PluginSweepCoordinator::with_options`], [`PluginSweepCoordinator::set_wait_timeout`], and
/// [`PluginSweepCoordinator::with_wait_timeout`] clamp any larger budget (including
/// `Duration::MAX`) down to this cap, so a delivery parked behind a stalled first sweep always has
/// a representable monotonic deadline and no caller can disable the bound.
pub const MAX_SWEEP_WAIT_TIMEOUT: Duration = Duration::from_secs(3600);

/// Per-manager coordination for lazy plugin discovery sweeps.
///
/// A cold [`PluginManager`] runs one discovery sweep before hook delivery can read its registry.
/// The sweep records that it is in flight as soon as it *starts* (that flag is its re-entrancy
/// guard), so a delivery that only checks whether discovery has started would read the still-empty
/// registry and drop its hook. This coordinator closes that race:
///
/// * A delivery on a cold manager waits, for at most [`DEFAULT_SWEEP_WAIT_TIMEOUT`] (any
///   configured budget is capped at [`MAX_SWEEP_WAIT_TIMEOUT`]), for the in-flight first sweep
///   instead of reading a half-loaded registry.
/// * Once one sweep has finished successfully, every later delivery takes a lock-free fast path,
///   including while a force reload runs: a later reload never holds up hook delivery.
/// * A wait that times out marks only *this* coordinator's [`Self::wait_abandoned`], so a stalled
///   plugin registration costs one wait on this manager while its sweep stays in flight. The mark
///   belongs to that sweep alone: it clears when the sweep exits or a fresh sweep is claimed, so
///   once that sweep ends without success a later delivery runs a recovery sweep that concurrent
///   deliveries can wait for. Other managers keep their own state and keep waiting.
/// * A first sweep that fails (returns `Err` or panics) leaves the manager unfinished, and the
///   waiter runs its own fallback sweep instead of observing an empty registry.
/// * Re-entrant calls from the sweeping thread return immediately, so a registration that fires a
///   hook cannot deadlock on itself.
///
/// State belongs to the coordinator: give each plugin manager (profile, home, or test double) its
/// own coordinator. Clones share that manager's state; nothing here is process-global.
#[derive(Debug, Clone)]
pub struct PluginSweepCoordinator {
    inner: Arc<SweepInner>,
}

/// Shared state behind one [`PluginSweepCoordinator`] (and its clones).
#[derive(Debug)]
struct SweepInner {
    /// Set once a sweep has completed successfully; sticky across later force reloads.
    sweep_finished: AtomicBool,
    /// Set once a delivery has waited the full budget for this manager's in-flight sweep;
    /// cleared when that sweep exits or a fresh sweep is claimed so later deliveries can
    /// wait for the recovery sweep.
    wait_abandoned: AtomicBool,
    /// Plugin discovery is disabled for this manager (`HERMES_SAFE_MODE`).
    safe_mode: bool,
    /// In-flight sweep bookkeeping and delivery waiters.
    state: Mutex<SweepState>,
    /// Wakes synchronous deliveries parked on the in-flight sweep.
    settled: Condvar,
}

/// Mutable sweep bookkeeping serialized by [`SweepInner::state`].
#[derive(Debug)]
struct SweepState {
    /// Thread running the sweep, if any.
    in_flight_thread: Option<ThreadId>,
    /// Monotonic identifier for the sweep currently claiming (or last claiming) the slot, so a
    /// waiter can tell that its observed sweep exited and a fresh one took over.
    sweep_generation: u64,
    /// Bounded wait budget for a delivery racing an in-flight first sweep, already clamped to
    /// [`MAX_SWEEP_WAIT_TIMEOUT`].
    wait_timeout: Duration,
    /// Deliveries currently parked on [`SweepInner::settled`].
    parked: usize,
}

/// What a delivery that called [`SweepInner::claim_delivery`] must do next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DeliveryClaim {
    /// The registry is settled (or waiting was abandoned): do not sweep.
    FastPath,
    /// This delivery claimed the sweep and must run its closure now.
    Sweep,
}

/// Clears the in-flight marker and wakes waiters however the sweep ends, including on unwind.
struct SweepCompletion<'a> {
    inner: &'a SweepInner,
}

impl Drop for SweepCompletion<'_> {
    fn drop(&mut self) {
        let mut state = self.inner.lock_state();
        state.in_flight_thread = None;
        // The abandoned-wait latch belongs to the sweep ending here and no further: once
        // this sweep has exited, later deliveries must be able to wait for whichever sweep
        // runs next instead of skipping it on stale evidence.
        self.inner.wait_abandoned.store(false, Ordering::Release);
        drop(state);
        self.inner.settled.notify_all();
    }
}

impl SweepInner {
    fn lock_state(&self) -> MutexGuard<'_, SweepState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn is_ready(&self) -> bool {
        self.safe_mode || self.sweep_finished.load(Ordering::Acquire)
    }

    fn prepare_delivery<F>(&self, sweep: F) -> HermesResult<()>
    where
        F: FnOnce() -> HermesResult<()>,
    {
        self.prepare_delivery_with_clock(sweep, Instant::now)
    }

    /// [`Self::prepare_delivery`] with an injectable monotonic clock that stamps the wait
    /// budget's deadline, so tests can drive the budget deterministically instead of sleeping.
    fn prepare_delivery_with_clock<F, C>(&self, sweep: F, now: C) -> HermesResult<()>
    where
        F: FnOnce() -> HermesResult<()>,
        C: Fn() -> Instant,
    {
        match self.claim_delivery(now) {
            DeliveryClaim::FastPath => Ok(()),
            DeliveryClaim::Sweep => self.run_claimed_sweep(sweep),
        }
    }

    fn claim_delivery<C>(&self, now: C) -> DeliveryClaim
    where
        C: Fn() -> Instant,
    {
        if self.is_ready() {
            return DeliveryClaim::FastPath;
        }
        let mut state = self.lock_state();
        // The generation this delivery is waiting against. A changed generation means the
        // sweep it observed exited and a fresh one claimed the slot, so evidence gathered
        // against the old sweep must not be recorded against the new one.
        let observed_generation = state
            .in_flight_thread
            .is_some()
            .then_some(state.sweep_generation);
        // One monotonic deadline per delivery, taken before the first park: spurious
        // wakeups and chained notifications from unsuccessful sweeps consume the same
        // budget instead of restarting it, so the wait cannot outlive the configured
        // timeout. A budget with no representable deadline (a clock near the end of its
        // range) cannot be enforced, so this delivery fails closed and abandons the wait
        // instead of parking unbounded.
        let Some(deadline) = now().checked_add(state.wait_timeout) else {
            if state.in_flight_thread.is_some()
                && observed_generation == Some(state.sweep_generation)
            {
                self.wait_abandoned.store(true, Ordering::Release);
            }
            return DeliveryClaim::FastPath;
        };
        loop {
            if self.is_ready() {
                return DeliveryClaim::FastPath;
            }
            let in_flight_thread = state.in_flight_thread;
            match in_flight_thread {
                None => {
                    state.in_flight_thread = Some(thread::current().id());
                    state.sweep_generation = state.sweep_generation.wrapping_add(1);
                    // Claiming a fresh sweep also retires any latch recorded against the
                    // sweep that exited before this claim, so concurrent deliveries can
                    // wait for this one.
                    self.wait_abandoned.store(false, Ordering::Release);
                    return DeliveryClaim::Sweep;
                }
                Some(running) if running == thread::current().id() => {
                    return DeliveryClaim::FastPath;
                }
                Some(_) => {
                    // A previous delivery on this manager already gave up on the sweep that is
                    // still in flight: do not park behind it again.
                    if self.wait_abandoned.load(Ordering::Acquire) {
                        return DeliveryClaim::FastPath;
                    }
                    // Park only for what the single deadline has left; once it has elapsed
                    // (or the park itself times out) this delivery abandons without another
                    // wait.
                    let remaining = deadline.saturating_duration_since(now());
                    if remaining.is_zero() {
                        if observed_generation == Some(state.sweep_generation) {
                            self.wait_abandoned.store(true, Ordering::Release);
                        }
                        return DeliveryClaim::FastPath;
                    }
                    state.parked += 1;
                    let (guard, status) = self
                        .settled
                        .wait_timeout(state, remaining)
                        .unwrap_or_else(PoisonError::into_inner);
                    state = guard;
                    state.parked -= 1;
                    if status.timed_out() && state.in_flight_thread.is_some() {
                        if observed_generation == Some(state.sweep_generation) {
                            self.wait_abandoned.store(true, Ordering::Release);
                        }
                        return DeliveryClaim::FastPath;
                    }
                }
            }
        }
    }

    fn run_sweep<F>(&self, sweep: F) -> HermesResult<()>
    where
        F: FnOnce() -> HermesResult<()>,
    {
        self.run_sweep_with_timeout(sweep, MAX_SWEEP_WAIT_TIMEOUT)
    }

    fn run_sweep_with_timeout<F>(&self, sweep: F, wait_timeout: Duration) -> HermesResult<()>
    where
        F: FnOnce() -> HermesResult<()>,
    {
        if self.safe_mode {
            return Ok(());
        }
        let current = thread::current().id();
        let mut state = self.lock_state();
        // One monotonic deadline per force sweep: spurious wakeups and chained
        // notifications from unsuccessful sweeps consume the same budget instead of
        // restarting it, and a budget with no representable deadline fails closed
        // instead of parking unbounded.
        let Some(deadline) = Instant::now().checked_add(wait_timeout) else {
            return Err(HermesError::Timeout(
                "sweep wait deadline is not representable on this clock".to_owned(),
            ));
        };
        loop {
            let in_flight_thread = state.in_flight_thread;
            match in_flight_thread {
                None => {
                    state.in_flight_thread = Some(current);
                    state.sweep_generation = state.sweep_generation.wrapping_add(1);
                    // Claiming a fresh sweep also retires any latch recorded against the
                    // sweep that exited before this claim, so concurrent deliveries can
                    // wait for this one.
                    self.wait_abandoned.store(false, Ordering::Release);
                    drop(state);
                    return self.run_claimed_sweep(sweep);
                }
                Some(running) if running == current => return Ok(()),
                Some(_) => {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        return Err(HermesError::Timeout(
                            "sweep wait timed out waiting for the in-flight sweep to settle"
                                .to_owned(),
                        ));
                    }
                    let (guard, status) = self
                        .settled
                        .wait_timeout(state, remaining)
                        .unwrap_or_else(PoisonError::into_inner);
                    state = guard;
                    if status.timed_out() && state.in_flight_thread.is_some() {
                        return Err(HermesError::Timeout(
                            "sweep wait timed out waiting for the in-flight sweep to settle"
                                .to_owned(),
                        ));
                    }
                }
            }
        }
    }

    fn run_claimed_sweep<F>(&self, sweep: F) -> HermesResult<()>
    where
        F: FnOnce() -> HermesResult<()>,
    {
        let completion = SweepCompletion { inner: self };
        let result = sweep();
        if result.is_ok() {
            self.sweep_finished.store(true, Ordering::Release);
        }
        drop(completion);
        result
    }
}

impl PluginSweepCoordinator {
    /// Construct a coordinator from `HERMES_SAFE_MODE` with [`DEFAULT_SWEEP_WAIT_TIMEOUT`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_options(safe_mode_from_env(), DEFAULT_SWEEP_WAIT_TIMEOUT)
    }

    /// Construct a coordinator with an explicit safe-mode flag and wait budget.
    ///
    /// Safe mode records the first sweep as finished immediately, so every delivery stays on the
    /// lock-free fast path and the sweep closure never runs. Budgets above
    /// [`MAX_SWEEP_WAIT_TIMEOUT`] are clamped to that cap.
    #[must_use]
    pub fn with_options(safe_mode: bool, wait_timeout: Duration) -> Self {
        Self {
            inner: Arc::new(SweepInner {
                sweep_finished: AtomicBool::new(safe_mode),
                wait_abandoned: AtomicBool::new(false),
                safe_mode,
                state: Mutex::new(SweepState {
                    in_flight_thread: None,
                    sweep_generation: 0,
                    wait_timeout: wait_timeout.min(MAX_SWEEP_WAIT_TIMEOUT),
                    parked: 0,
                }),
                settled: Condvar::new(),
            }),
        }
    }

    /// Replace the bounded wait used by deliveries on this manager, clamped to
    /// [`MAX_SWEEP_WAIT_TIMEOUT`].
    pub fn set_wait_timeout(&self, wait_timeout: Duration) {
        let wait_timeout = wait_timeout.min(MAX_SWEEP_WAIT_TIMEOUT);
        let mut state = self.inner.lock_state();
        state.wait_timeout = wait_timeout;
    }

    /// Builder form of [`Self::set_wait_timeout`].
    #[must_use]
    pub fn with_wait_timeout(self, wait_timeout: Duration) -> Self {
        self.set_wait_timeout(wait_timeout);
        self
    }

    /// Whether plugin discovery is disabled for this manager.
    #[must_use]
    pub fn safe_mode(&self) -> bool {
        self.inner.safe_mode
    }

    /// Whether a sweep has completed successfully on this manager.
    #[must_use]
    pub fn sweep_finished(&self) -> bool {
        self.inner.sweep_finished.load(Ordering::Acquire)
    }

    /// Whether a delivery waited the full budget for this manager's in-flight sweep.
    #[must_use]
    pub fn wait_abandoned(&self) -> bool {
        self.inner.wait_abandoned.load(Ordering::Acquire)
    }

    /// Whether a sweep is running on this manager right now.
    #[must_use]
    pub fn in_flight(&self) -> bool {
        self.inner.lock_state().in_flight_thread.is_some()
    }

    /// Number of deliveries currently parked on this manager's in-flight sweep.
    #[must_use]
    pub fn waiting_deliveries(&self) -> usize {
        self.inner.lock_state().parked
    }

    /// Current bounded wait budget for deliveries on this manager.
    #[must_use]
    pub fn wait_timeout(&self) -> Duration {
        self.inner.lock_state().wait_timeout
    }

    /// Run `sweep` for a hook delivery, waiting out (or running) the first discovery sweep.
    ///
    /// Returns immediately when this manager is in safe mode, has already completed a sweep, or
    /// has abandoned waiting for a sweep that is still in flight. Otherwise it either runs `sweep`
    /// itself (cold manager) or waits up to [`Self::wait_timeout`] for the in-flight sweep. If that
    /// wait times out it records [`Self::wait_abandoned`] and returns `Ok(())`; if the in-flight
    /// sweep failed it runs `sweep` as a fallback before returning.
    ///
    /// The wait budget is one monotonic deadline per delivery: spurious wakeups and chained
    /// notifications from unsuccessful sweeps consume the same deadline instead of restarting it,
    /// so the delivery abandons once the budget elapses no matter how often it was woken.
    ///
    /// The sweep's error is returned unchanged; a panicking sweep unwinds here after the
    /// in-flight marker is cleared, so a waiter can run its own fallback.
    pub fn prepare_delivery<F>(&self, sweep: F) -> HermesResult<()>
    where
        F: FnOnce() -> HermesResult<()>,
    {
        self.inner.prepare_delivery(sweep)
    }

    /// Run an explicit (force) sweep on this manager.
    ///
    /// Waits for an already in-flight sweep on another thread to settle first; that wait is
    /// bounded by [`MAX_SWEEP_WAIT_TIMEOUT`] and fails with [`HermesError::Timeout`] once the
    /// budget elapses or its deadline cannot be represented on the clock. A force reload does
    /// not clear a previously recorded success, so later deliveries keep their fast path while it
    /// runs. Re-entrant calls from the sweeping thread are no-ops.
    pub fn run_sweep<F>(&self, sweep: F) -> HermesResult<()>
    where
        F: FnOnce() -> HermesResult<()>,
    {
        self.inner.run_sweep(sweep)
    }

    /// Async form of [`Self::prepare_delivery`] for hook dispatch on a Tokio runtime.
    ///
    /// The bounded blocking wait runs in [`tokio::task::spawn_blocking`], so a first sweep still
    /// in flight never holds the event loop: sibling tasks keep making progress while it waits.
    pub async fn await_sweep_for_delivery<F>(&self, sweep: F) -> HermesResult<()>
    where
        F: FnOnce() -> HermesResult<()> + Send + 'static,
    {
        if self.inner.is_ready() {
            return Ok(());
        }
        let inner = Arc::clone(&self.inner);
        tokio::task::spawn_blocking(move || inner.prepare_delivery(sweep))
            .await
            .map_err(|error| HermesError::Tool(format!("plugin sweep worker failed: {error}")))?
    }
}

impl Default for PluginSweepCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

fn safe_mode_from_env() -> bool {
    std::env::var(HERMES_SAFE_MODE_ENV).is_ok_and(|value| env_flag_enabled(&value))
}

fn env_flag_enabled(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// User-facing install state of one lockfile row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PluginListingStatus {
    /// Enabled and present.
    Enabled,
    /// Explicitly disabled.
    Disabled,
    /// Enabled, but its installed files are gone.
    Missing,
}

/// One installed row, including enabled plugins deleted outside Hermes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginListingRow {
    /// Persisted install metadata, retained even when the files are missing.
    pub entry: PluginLockEntry,
    /// Current on-disk status.
    pub status: PluginListingStatus,
    /// Catalog-aware reinstall/removal hint for a missing row.
    pub reinstall_hint: Option<String>,
}

fn plugin_install_tree_is_absent(root: &Path, name: &str) -> HermesResult<bool> {
    let target = root.join(name);
    let metadata = match std::fs::symlink_metadata(&target) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(true),
        Err(error) => return Err(error.into()),
    };
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Ok(false);
    }
    // An emptied install directory is missing too; a non-empty directory with
    // a broken manifest remains an invalid install rather than a deleted one.
    let mut entries = std::fs::read_dir(target)?;
    Ok(entries.next().is_none())
}

const KEPT_NOTICES_FILENAME: &str = "left-core-notices.jsonl";
const UPDATE_NOTICE_HISTORY_DIR: &str = "plugin-update-checks";
const UPDATE_NOTICE_HISTORY_FILENAME: &str = "auto-apply.json";
const NOTICE_LOCK_TIMEOUT: Duration = Duration::from_secs(5);
const NOTICE_LOCK_RETRY_DELAY: Duration = Duration::from_millis(25);
const UTF8_BOM: &[u8] = &[0xef, 0xbb, 0xbf];

fn kept_notices_path(home: &Path) -> PathBuf {
    home.join("cache").join(KEPT_NOTICES_FILENAME)
}

fn kept_notices_lock_path(home: &Path) -> PathBuf {
    home.join("cache")
        .join(format!("{KEPT_NOTICES_FILENAME}.lock"))
}

fn update_notice_history_path(home: &Path) -> PathBuf {
    home.join(UPDATE_NOTICE_HISTORY_DIR)
        .join(UPDATE_NOTICE_HISTORY_FILENAME)
}

fn update_notice_history_lock_path(home: &Path) -> PathBuf {
    home.join(UPDATE_NOTICE_HISTORY_DIR).join("auto-apply.lock")
}

fn acquire_notice_lock(path: &Path) -> Option<File> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        ensure_private_dir(parent).ok()?;
    }
    let mut options = std::fs::OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;

        use crate::support::unix_nofollow_nonblock_flags;

        options
            .mode(0o600)
            .custom_flags(unix_nofollow_nonblock_flags());
    }
    let file = options.open(path).ok()?;
    if !file.metadata().ok()?.is_file() {
        return None;
    }
    let started = Instant::now();
    loop {
        match file.try_lock() {
            Ok(()) => return Some(file),
            Err(std::fs::TryLockError::WouldBlock) if started.elapsed() < NOTICE_LOCK_TIMEOUT => {
                thread::sleep(NOTICE_LOCK_RETRY_DELAY);
            }
            Err(_) => return None,
        }
    }
}

fn strip_utf8_bom(bytes: &[u8]) -> &[u8] {
    bytes.strip_prefix(UTF8_BOM).unwrap_or(bytes)
}

fn raw_line_body(line: &[u8]) -> &[u8] {
    let without_lf = line.strip_suffix(b"\n").unwrap_or(line);
    without_lf.strip_suffix(b"\r").unwrap_or(without_lf)
}

fn queue_startup_notice(home: &Path, message: &str, routine: bool) -> bool {
    use std::io::Write as _;

    let value = if routine {
        serde_json::json!({"routine": message})
    } else {
        serde_json::Value::String(message.to_owned())
    };
    let Ok(line) = serde_json::to_string(&value) else {
        return false;
    };
    let path = kept_notices_path(home);
    let Some(_lock) = acquire_notice_lock(&kept_notices_lock_path(home)) else {
        return false;
    };
    if std::fs::read(&path).is_ok_and(|raw| {
        raw.split_inclusive(|byte| *byte == b'\n')
            .any(|raw_line| raw_line_body(raw_line) == line.as_bytes())
    }) {
        return true;
    }
    let mut options = std::fs::OpenOptions::new();
    options.append(true).create(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;

        use crate::support::unix_nofollow_nonblock_flags;

        options
            .mode(0o600)
            .custom_flags(unix_nofollow_nonblock_flags());
    }
    let Ok(mut file) = options.open(path) else {
        return false;
    };
    file.write_all(line.as_bytes()).is_ok()
        && file.write_all(b"\n").is_ok()
        && file.sync_all().is_ok()
}

/// Keep one ordinary notice for the next turn, deduplicating an identical pending line.
///
/// Returns `false` rather than raising when the home is unwritable or the notice lock times out.
pub fn keep_startup_notice(home: &Path, message: &str) -> bool {
    queue_startup_notice(home, message, false)
}

/// Keep a routine notice, which [`claim_kept_notices`] leaves pending on shared turns.
pub fn keep_routine_startup_notice(home: &Path, message: &str) -> bool {
    queue_startup_notice(home, message, true)
}

fn rendered_notice(value: serde_json::Value) -> String {
    match value {
        serde_json::Value::String(message) => message,
        serde_json::Value::Object(mut object) => match object.remove("routine") {
            Some(serde_json::Value::String(message)) => message,
            Some(routine) => routine.to_string(),
            None => serde_json::Value::Object(object).to_string(),
        },
        other => other.to_string(),
    }
}

/// Claim pending notices once across processes, optionally retaining routine notices.
///
/// Invalid or unreadable files, lock timeouts, and write failures return an empty list while leaving
/// the notices for a later claimant whenever possible.
#[must_use]
pub fn claim_kept_notices(home: &Path, shared: bool) -> Vec<String> {
    let path = kept_notices_path(home);
    if !path.exists() {
        return Vec::new();
    }
    let Some(_lock) = acquire_notice_lock(&kept_notices_lock_path(home)) else {
        return Vec::new();
    };
    let Ok(raw) = std::fs::read(&path) else {
        return Vec::new();
    };
    let Ok(text) = std::str::from_utf8(strip_utf8_bom(&raw)) else {
        return Vec::new();
    };
    let lines: Vec<&str> = text.lines().collect();
    let retained: Vec<&str> = if shared {
        lines
            .iter()
            .copied()
            .filter(|line| line.starts_with("{\"routine\""))
            .collect()
    } else {
        Vec::new()
    };
    if retained.len() == lines.len() {
        return Vec::new();
    }
    if retained.is_empty() {
        if std::fs::remove_file(&path).is_err() {
            return Vec::new();
        }
    } else {
        let mut bytes = retained.join("\n").into_bytes();
        bytes.push(b'\n');
        if atomic_write_private(&path, &bytes).is_err() {
            return Vec::new();
        }
    }

    let mut seen = BTreeSet::new();
    let mut messages = Vec::new();
    for line in lines {
        if shared && line.starts_with("{\"routine\"") {
            continue;
        }
        if !seen.insert(line) {
            continue;
        }
        if let Ok(value) = serde_json::from_str(line) {
            messages.push(rendered_notice(value));
        }
    }
    messages
}

/// Withdraw pending JSON-string notices selected by `predicate`, returning the number removed.
///
/// The common missing-file path takes no lock and creates no directories. Under the same lock used
/// by queueing and claiming, every unselected line is preserved byte for byte, including CRLF,
/// a missing final newline, a UTF-8 BOM, non-UTF-8 data, and non-string JSON. Matching is limited to
/// valid UTF-8 lines that deserialize as [`serde_json::Value::String`]. A nonempty result is written
/// atomically; an emptied notice file is unlinked. I/O failures and lock timeouts return zero.
#[must_use]
pub fn withdraw_kept_notices<F>(home: &Path, mut predicate: F) -> usize
where
    F: FnMut(&str) -> bool,
{
    let path = kept_notices_path(home);
    if !path.exists() {
        return 0;
    }
    let Some(_lock) = acquire_notice_lock(&kept_notices_lock_path(home)) else {
        return 0;
    };
    let Ok(raw) = std::fs::read(&path) else {
        return 0;
    };
    let mut kept: Vec<&[u8]> = Vec::new();
    let mut withdrawn = 0_usize;
    for (index, raw_line) in raw.split_inclusive(|byte| *byte == b'\n').enumerate() {
        let decoded = if index == 0 {
            strip_utf8_bom(raw_line)
        } else {
            raw_line
        };
        let message = std::str::from_utf8(decoded)
            .ok()
            .and_then(|line| serde_json::from_str::<serde_json::Value>(line.trim()).ok());
        match message {
            Some(serde_json::Value::String(message)) if predicate(&message) => {
                withdrawn = withdrawn.saturating_add(1);
            }
            _ => kept.push(raw_line),
        }
    }
    if withdrawn == 0 {
        return 0;
    }
    if kept.is_empty() {
        return if std::fs::remove_file(path).is_ok() {
            withdrawn
        } else {
            0
        };
    }
    let retained_len = kept.iter().map(|line| line.len()).sum();
    let mut bytes = Vec::with_capacity(retained_len);
    for line in kept {
        bytes.extend_from_slice(line);
    }
    if atomic_write_private(&path, &bytes).is_ok() {
        withdrawn
    } else {
        0
    }
}

/// Result category for one unattended plugin update.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutoApplyStatus {
    /// The update was applied.
    Updated,
    /// A human must review and apply the update.
    NeedsReview,
    /// The plugin requires a newer Hermes before it can be applied.
    NeedsHermes,
    /// The unattended apply failed and can be retried manually.
    Failed,
}

impl AutoApplyStatus {
    fn as_str(self) -> &'static str {
        match self {
            Self::Updated => "updated",
            Self::NeedsReview => "needs_review",
            Self::NeedsHermes => "needs_hermes",
            Self::Failed => "failed",
        }
    }

    fn is_told_once(self) -> bool {
        !matches!(self, Self::Updated)
    }
}

/// One complete unattended-update outcome used for notice reporting and staleness checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginAutoApplyOutcome {
    /// Installed plugin name.
    pub name: String,
    /// What the unattended apply did.
    pub status: AutoApplyStatus,
    /// Human-readable detail included in review and failure notices.
    pub detail: String,
    /// Revision or feed version before the update.
    pub current: String,
    /// Revision or feed version selected by the check.
    pub latest: String,
    /// Revision left on disk by a failure, including a failure after publication.
    pub failed_revision: Option<String>,
}

fn auto_update_notice_head(status: AutoApplyStatus, name: &str) -> Option<String> {
    match status {
        AutoApplyStatus::NeedsReview => Some(format!(
            "Plugin update for {name} needs your review; nothing was changed. Run `hermes plugins update {name}` in a terminal."
        )),
        AutoApplyStatus::NeedsHermes => Some(format!(
            "Plugin update for {name} needs a newer Hermes; nothing was changed. Run `hermes update`, and it applies on the next check."
        )),
        AutoApplyStatus::Failed => Some(format!(
            "Plugin update for {name} could not be applied automatically. Run `hermes plugins update {name}` in a terminal to see why."
        )),
        AutoApplyStatus::Updated => None,
    }
}

/// Whether `message` is one of this cadence's three told-once notices for `name`.
///
/// Both the bare template and the same template followed by its parenthesized detail match.
#[must_use]
pub fn is_auto_update_notice(message: &str, name: &str) -> bool {
    [
        AutoApplyStatus::NeedsReview,
        AutoApplyStatus::NeedsHermes,
        AutoApplyStatus::Failed,
    ]
    .into_iter()
    .filter_map(|status| auto_update_notice_head(status, name))
    .any(|head| message == head || message.starts_with(&format!("{head} (")))
}

fn read_json_object(path: &Path) -> serde_json::Map<String, serde_json::Value> {
    let Ok(raw) = std::fs::read(path) else {
        return serde_json::Map::new();
    };
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(strip_utf8_bom(&raw)) else {
        return serde_json::Map::new();
    };
    value.as_object().cloned().unwrap_or_default()
}

fn read_install_values(plugins_dir: &Path) -> BTreeMap<String, serde_json::Value> {
    read_json_object(&plugins_dir.join(".install-metadata.json"))
        .into_iter()
        .collect()
}

fn read_notice_history(home: &Path) -> serde_json::Map<String, serde_json::Value> {
    read_json_object(&update_notice_history_path(home))
}

fn write_notice_history(home: &Path, history: &serde_json::Map<String, serde_json::Value>) -> bool {
    let Ok(mut bytes) = serde_json::to_vec_pretty(history) else {
        return false;
    };
    bytes.push(b'\n');
    atomic_write_private(&update_notice_history_path(home), &bytes).is_ok()
}

/// Withdraw all auto-update notices for `name` and remove its told-once history row.
///
/// If no notice was withdrawn, this returns immediately without creating either the history file or
/// its directory, so an already-current check never creates state on an otherwise untouched home.
pub fn clear_update_notices(home: &Path, name: &str) {
    if withdraw_kept_notices(home, |message| is_auto_update_notice(message, name)) == 0 {
        return;
    }
    let Some(_lock) = acquire_notice_lock(&update_notice_history_lock_path(home)) else {
        return;
    };
    let mut history = read_notice_history(home);
    history.remove(name);
    let _ = write_notice_history(home, &history);
}

fn install_revision(installs: &BTreeMap<String, serde_json::Value>, name: &str) -> Option<String> {
    let record = installs.get(name)?.as_object()?;
    Some(
        record
            .get("revision")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_owned(),
    )
}

/// Whether an outcome still describes the install after the rest of an update batch finished.
///
/// A failure is compared with the revision it left on disk, so a post-publication failure still
/// queues its retry while a subsequent update or removal suppresses it. Other outcomes are compared
/// with the pre-check install snapshot, not with semver values from a feed.
#[must_use]
pub fn review_still_applies(
    outcome: &PluginAutoApplyOutcome,
    installs: &BTreeMap<String, serde_json::Value>,
    checked_installs: Option<&BTreeMap<String, serde_json::Value>>,
) -> bool {
    if outcome.status == AutoApplyStatus::Failed
        && let Some(failed_revision) = outcome.failed_revision.as_deref()
    {
        return install_revision(installs, &outcome.name).as_deref() == Some(failed_revision);
    }
    let Some(checked_installs) = checked_installs else {
        return true;
    };
    if !checked_installs.contains_key(&outcome.name) {
        return true;
    }
    let current = install_revision(installs, &outcome.name);
    let checked = install_revision(checked_installs, &outcome.name).unwrap_or_default();
    current.as_deref() == Some(checked.as_str())
}

fn clipped_detail(detail: &str) -> String {
    const LIMIT: usize = 200;

    if detail.chars().count() <= LIMIT {
        return detail.to_owned();
    }
    let mut clipped: String = detail.chars().take(LIMIT - 1).collect();
    clipped.push('\u{2026}');
    clipped
}

fn short_revision(revision: &str) -> String {
    if revision.chars().count() >= 40 {
        revision.chars().take(8).collect()
    } else {
        revision.to_owned()
    }
}

fn updated_notice_line(outcomes: &[PluginAutoApplyOutcome]) -> Option<String> {
    let names = outcomes
        .iter()
        .filter(|outcome| outcome.status == AutoApplyStatus::Updated)
        .map(|outcome| {
            if outcome.current.is_empty() || outcome.latest.is_empty() {
                outcome.name.clone()
            } else {
                format!(
                    "{} ({} \u{2192} {})",
                    outcome.name,
                    short_revision(&outcome.current),
                    short_revision(&outcome.latest)
                )
            }
        })
        .collect::<Vec<_>>();
    if names.is_empty() {
        return None;
    }
    Some(format!(
        "\u{2713} Plugins updated automatically: {}. Turn this off with `hermes plugins auto-update off`.",
        names.join(", ")
    ))
}

fn told_once_value(outcome: &PluginAutoApplyOutcome) -> serde_json::Value {
    serde_json::json!([outcome.status.as_str(), outcome.latest.as_str()])
}

fn outcome_already_told(
    history: &serde_json::Map<String, serde_json::Value>,
    outcome: &PluginAutoApplyOutcome,
) -> bool {
    history.get(&outcome.name).is_some_and(|told| {
        told.as_array().is_some_and(|values| {
            values.len() == 2
                && values[0].as_str() == Some(outcome.status.as_str())
                && values[1].as_str() == Some(outcome.latest.as_str())
        })
    })
}

/// Queue the update summary and previously untold review, requirement, and failure notices.
///
/// Install metadata is re-read before reporting, and told-once history shares its lock with
/// [`clear_update_notices`], preventing a concurrent withdrawal from being resurrected by this
/// read-modify-write pass. All persistence failures are non-fatal.
pub fn report_auto_apply_outcomes(
    home: &Path,
    plugins_dir: Option<&Path>,
    outcomes: &[PluginAutoApplyOutcome],
    checked_installs: Option<&BTreeMap<String, serde_json::Value>>,
) {
    let installs = plugins_dir.map_or_else(BTreeMap::new, read_install_values);
    let Some(_lock) = acquire_notice_lock(&update_notice_history_lock_path(home)) else {
        return;
    };
    let mut history = read_notice_history(home);
    let mut kept = BTreeSet::new();
    if let Some(line) = updated_notice_line(outcomes) {
        let _ = keep_startup_notice(home, &line);
    }
    for outcome in outcomes {
        if !outcome.status.is_told_once()
            || outcome_already_told(&history, outcome)
            || !review_still_applies(outcome, &installs, checked_installs)
        {
            continue;
        }
        let Some(head) = auto_update_notice_head(outcome.status, &outcome.name) else {
            continue;
        };
        let line = format!("{head} ({})", clipped_detail(&outcome.detail));
        if keep_startup_notice(home, &line) {
            kept.insert(outcome.name.clone());
        }
    }
    for outcome in outcomes {
        if kept.contains(&outcome.name) {
            history.insert(outcome.name.clone(), told_once_value(outcome));
        } else if !outcome.status.is_told_once() {
            history.remove(&outcome.name);
        }
    }
    let _ = write_notice_history(home, &history);
}

/// One row returned by a plugin update check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginUpdateCheckRow {
    /// Installed plugin name.
    pub name: String,
    /// Update class, such as `catalog`, `git`, or `pip`.
    pub class: String,
    /// Whether an update is available.
    pub update_available: bool,
    /// Provenance drift that must be fixed before an update.
    pub needs_fixing: Option<String>,
    /// Additional hold, pin, or status reason.
    pub reason: Option<String>,
}

/// Partition of an update-all check into movable, skipped, and already-current rows.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PluginUpdateAllPlan {
    /// Rows for which the standard update path can apply an update.
    pub movable: Vec<PluginUpdateCheckRow>,
    /// Rows that cannot move, paired with the reason.
    pub skipped: Vec<(PluginUpdateCheckRow, String)>,
    /// Number of rows already at their target.
    pub current: usize,
    /// Names of current rows whose pending update notices should be settled.
    pub current_names: Vec<String>,
}

fn value_held_with_ref(record: &serde_json::Value) -> bool {
    if record.get("pinned").and_then(serde_json::Value::as_bool) != Some(true) {
        return false;
    }
    if let Some(catalog) = record.get("catalog").and_then(serde_json::Value::as_object) {
        return !is_commit_sha(
            catalog
                .get("pin")
                .and_then(serde_json::Value::as_str)
                .unwrap_or(""),
        );
    }
    record
        .get("catalog_name")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|name| !name.is_empty())
        && !is_commit_sha(
            record
                .get("revision")
                .and_then(serde_json::Value::as_str)
                .unwrap_or(""),
        )
}

/// Build the update-all plan, including names whose already-current notices should be withdrawn.
///
/// Catalog and tracked-git updates are movable; holds, drift, unsupported distributions, and
/// explicitly explained current rows are skipped. Rows already at their target and not held with
/// `--ref` populate [`PluginUpdateAllPlan::current_names`].
#[must_use]
pub fn plan_plugin_update_all(
    results: Vec<PluginUpdateCheckRow>,
    installs: Option<&BTreeMap<String, serde_json::Value>>,
) -> PluginUpdateAllPlan {
    let mut plan = PluginUpdateAllPlan::default();
    for row in results {
        let held = installs
            .and_then(|records| records.get(&row.name))
            .is_some_and(value_held_with_ref);
        if let Some(needs_fixing) = row.needs_fixing.as_deref().filter(|text| !text.is_empty()) {
            let reason = format!("needs fixing: {needs_fixing}");
            plan.skipped.push((row, reason));
        } else if held {
            let reason = format!(
                "{} is held with --ref; run `hermes plugins update {}` to move it",
                row.name, row.name
            );
            plan.skipped.push((row, reason));
        } else if row.update_available && matches!(row.class.as_str(), "catalog" | "git") {
            plan.movable.push(row);
        } else if row.update_available {
            let reason = format!("{} distribution; Hermes does not upgrade it", row.class);
            plan.skipped.push((row, reason));
        } else if let Some(reason) = row.reason.clone().filter(|text| !text.is_empty()) {
            plan.skipped.push((row, reason));
        } else {
            plan.current = plan.current.saturating_add(1);
            plan.current_names.push(row.name);
        }
    }
    plan
}

/// Withdraw kept notices for every already-current, unheld row in an update-all plan.
pub fn settle_already_current_update_notices(home: &Path, plan: &PluginUpdateAllPlan) {
    for name in &plan.current_names {
        clear_update_notices(home, name);
    }
}

fn lock_install_values(plugins_dir: &Path) -> BTreeMap<String, serde_json::Value> {
    let root = read_json_object(&plugins_dir.join(PLUGIN_LOCK_FILENAME));
    root.get("plugins")
        .and_then(serde_json::Value::as_object)
        .cloned()
        .unwrap_or(root)
        .into_iter()
        .collect()
}

/// Settle an update notice after a successful forced replacement when that update is now moot.
///
/// A catalog replacement must match `catalog_pin_sha`; an unpinned custom-source replacement may
/// clear only when its record is not pinned. Deliberate off-pin `--ref` holds, missing records, and
/// records that do not match the reviewed catalog pin keep their notice.
pub fn clear_replaced_update_notice(
    home: &Path,
    plugins_dir: &Path,
    plugin_name: &str,
    catalog_pin_sha: Option<&str>,
    replaced: bool,
) {
    if !replaced {
        return;
    }
    let sidecar = read_install_values(plugins_dir);
    let record = sidecar
        .get(plugin_name)
        .cloned()
        .or_else(|| lock_install_values(plugins_dir).remove(plugin_name));
    let Some(record) = record else {
        return;
    };
    if value_held_with_ref(&record) {
        return;
    }
    if let Some(pin) = catalog_pin_sha {
        let Some(catalog) = record.get("catalog").and_then(serde_json::Value::as_object) else {
            return;
        };
        let sha = catalog
            .get("sha")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let recorded_pin = catalog
            .get("pin")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        if !at_catalog_pin(sha, recorded_pin, pin) {
            return;
        }
    } else if record.get("pinned").and_then(serde_json::Value::as_bool) == Some(true) {
        return;
    }
    clear_update_notices(home, plugin_name);
}

/// Unlink a symlink alias without withdrawing a still-installed target sibling's notice.
///
/// Removing a real plugin or forgetting a missing one clears the name's notice. For an alias, its
/// own notice is cleared only when no remaining install uses that name; its target's notice is
/// cleared only when the target sibling is absent from `remaining_installed_names`.
pub fn remove_plugin_symlink_or_notice(
    home: &Path,
    plugins_dir: &Path,
    alias_or_name: &str,
    remaining_installed_names: &BTreeSet<String>,
) {
    let path = plugins_dir.join(alias_or_name);
    let Ok(metadata) = std::fs::symlink_metadata(&path) else {
        clear_update_notices(home, alias_or_name);
        return;
    };
    if !metadata.file_type().is_symlink() {
        clear_update_notices(home, alias_or_name);
        return;
    }
    let target_name = std::fs::read_link(&path)
        .ok()
        .and_then(|target| target.file_name().map(std::ffi::OsStr::to_owned))
        .and_then(|name| name.into_string().ok());
    if std::fs::remove_file(path).is_err() {
        return;
    }
    if !remaining_installed_names.contains(alias_or_name) {
        clear_update_notices(home, alias_or_name);
    }
    if let Some(target_name) = target_name
        && target_name != alias_or_name
        && !remaining_installed_names.contains(&target_name)
    {
        clear_update_notices(home, &target_name);
    }
}

/// Lifecycle manager for local plugins stored in `<home>/plugins` with atomic lockfile updates.
#[derive(Debug, Clone)]
pub struct PluginManager {
    plugins_root: PathBuf,
    guard: PluginGuard,
    /// Administrator-managed `plugins` configuration, when one was supplied.
    managed_config: Option<String>,
}

/// Refuse an administrator-pinned plugin switch that would silently do nothing.
///
/// A managed `plugins.enabled` list is authoritative for enabling: a plugin
/// missing from it cannot be turned on by the profile's own list. A managed
/// `plugins.disabled` list is authoritative for disabling, so a plugin missing
/// from it cannot be turned off. The list that loses at load does not block a
/// switch the profile can still make: disabling a plugin pinned in the enabled
/// list works through the profile's own disabled list, and enabling a plugin
/// pinned in the disabled list cannot work at all.
///
/// The refusal names the pinned key, matching the command and dashboard
/// message. A missing or malformed managed document refuses nothing.
#[must_use]
pub fn managed_plugin_toggle_refusal(
    managed_config: Option<&str>,
    plugin: &str,
    enable: bool,
) -> Option<String> {
    let managed = managed_config?;
    let root: serde_json::Value = serde_yaml_ng::from_str(managed).ok()?;
    let plugins = root.get("plugins")?.as_object()?;
    let list = |key: &str| -> Option<Vec<String>> {
        plugins
            .get(key)
            .and_then(serde_json::Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(serde_json::Value::as_str)
                    .map(str::trim)
                    .filter(|item| !item.is_empty())
                    .map(str::to_owned)
                    .collect()
            })
    };
    let pinned_enabled = list("enabled");
    let pinned_disabled = list("disabled");
    let pinned = if enable {
        if pinned_disabled
            .as_ref()
            .is_some_and(|items| items.iter().any(|item| item.as_str() == plugin))
        {
            Some("plugins.disabled")
        } else if pinned_enabled
            .as_ref()
            .is_some_and(|items| !items.iter().any(|item| item.as_str() == plugin))
        {
            Some("plugins.enabled")
        } else {
            None
        }
    } else if pinned_disabled
        .as_ref()
        .is_some_and(|items| !items.iter().any(|item| item.as_str() == plugin))
    {
        Some("plugins.disabled")
    } else {
        None
    };
    pinned.map(|key| format!("Cannot change '{key}': it is managed by your administrator"))
}

impl PluginManager {
    /// Construct a manager rooted at an explicit `plugins_root` directory.
    pub fn new(plugins_root: impl Into<PathBuf>, guard: PluginGuard) -> Self {
        Self {
            plugins_root: plugins_root.into(),
            guard,
            managed_config: None,
        }
    }

    /// Supply the administrator-managed configuration this manager honours.
    ///
    /// A managed `plugins.enabled` or `plugins.disabled` list outranks the
    /// profile's own lists, so [`Self::enable`] and [`Self::disable`] refuse a
    /// switch that list would silently undo.
    #[must_use]
    pub fn with_managed_config(mut self, managed_config: Option<String>) -> Self {
        self.managed_config = managed_config;
        self
    }

    /// Construct a manager rooted at `<HERMES_HOME>/plugins`.
    pub fn from_home(home: &HermesHome, guard: PluginGuard) -> Self {
        Self::new(home.root().join("plugins"), guard)
    }

    /// Root directory containing installed plugin subdirectories and `plugins.lock.json`.
    pub fn root(&self) -> &Path {
        &self.plugins_root
    }

    /// Path to `plugins.lock.json`.
    pub fn lock_path(&self) -> PathBuf {
        self.plugins_root.join(PLUGIN_LOCK_FILENAME)
    }

    /// Access the configured [`PluginGuard`].
    pub fn guard(&self) -> &PluginGuard {
        &self.guard
    }

    fn acquire_lock(&self) -> HermesResult<File> {
        let mutex_path = self.plugins_root.join(PLUGIN_LOCK_MUTEX_FILENAME);
        reject_symlink(&mutex_path)?;
        acquire_exclusive_lock(&mutex_path, "plugin lockfile mutex")
    }

    fn hermes_home_root(&self) -> Option<&Path> {
        self.plugins_root
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
    }

    fn root_exists_checked(&self) -> HermesResult<bool> {
        match std::fs::symlink_metadata(&self.plugins_root) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(HermesError::Security(format!(
                        "refusing symlink plugins root '{}'",
                        self.plugins_root.display()
                    )));
                }
                if !meta.is_dir() {
                    return Err(HermesError::Validation(format!(
                        "plugins root '{}' is not a directory",
                        self.plugins_root.display()
                    )));
                }
                Ok(true)
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(err) => Err(HermesError::Io(err)),
        }
    }

    /// Install a plugin from `source_dir` into `<plugins_root>/<name>` after full manifest,
    /// symlink, capability, bundle-file, and SHA-256 verification, staging into a sibling
    /// directory before swapping into place and atomically updating `plugins.lock.json` under an
    /// exclusive lock.
    ///
    /// Replacing an already-locked plugin rejects semantic-version downgrades, keeps its recorded
    /// installation timestamp, and preserves its `enabled` state only when no new capability is
    /// requested; an update that adds capabilities disables the plugin until the explicit
    /// [`Self::enable`] re-consent path re-verifies the swapped tree against the updated lock
    /// entry.
    pub fn install(&self, source_dir: &Path) -> HermesResult<PluginLockEntry> {
        Ok(self.install_inner(source_dir, None, None)?.entry)
    }

    /// Install a plugin and record an explicit source commit.
    ///
    /// The commit is validated as a full 40-hex SHA before any staging directory is
    /// created. Passing `None` falls back to reading `HEAD` from the source directory.
    pub fn install_with_commit(
        &self,
        source_dir: &Path,
        installed_commit: Option<&str>,
    ) -> HermesResult<PluginLockEntry> {
        Ok(self
            .install_inner(source_dir, None, installed_commit)?
            .entry)
    }

    /// Update the already-installed plugin `installed_name` from `source_dir`.
    ///
    /// Unlike [`Self::install`], this fails closed when the staged manifest has a different name
    /// or when `installed_name` has no lock entry. The expected name is checked before creating
    /// staging directories, and the lock entry is checked before replacing the live plugin.
    ///
    /// The installed and candidate trees are compared with
    /// [`PluginUpdateSurface`] before anything is replaced; every added MCP
    /// launch, MCP environment or header value change, private-network opt-in,
    /// credential environment change, and newly required environment variable is
    /// logged as a warning. Call [`Self::install_update_reviewed`] to receive the
    /// same review lines for presentation.
    pub fn install_update(
        &self,
        installed_name: &str,
        source_dir: &Path,
    ) -> HermesResult<PluginLockEntry> {
        validate_slug(installed_name, "plugin")?;
        let outcome = self.install_inner(source_dir, Some(installed_name), None)?;
        log_plugin_update_review(installed_name, &outcome.review_lines);
        Ok(outcome.entry)
    }

    /// Update an installed plugin and return the security review alongside the lock entry.
    ///
    /// This is [`Self::install_update`] without the logging side effect: the
    /// caller can render [`PluginUpdateOutcome::review_lines`] in its own update
    /// report. Values of environment variables and headers never appear in those
    /// lines.
    pub fn install_update_reviewed(
        &self,
        installed_name: &str,
        source_dir: &Path,
    ) -> HermesResult<PluginUpdateOutcome> {
        validate_slug(installed_name, "plugin")?;
        self.install_inner(source_dir, Some(installed_name), None)
    }

    /// Update an installed plugin and record an explicit source commit.
    ///
    /// The commit is validated as a full 40-hex SHA before any staging directory is
    /// created. Passing `None` falls back to reading `HEAD` from the source directory.
    pub fn install_update_with_commit(
        &self,
        installed_name: &str,
        source_dir: &Path,
        installed_commit: Option<&str>,
    ) -> HermesResult<PluginLockEntry> {
        validate_slug(installed_name, "plugin")?;
        let outcome = self.install_inner(source_dir, Some(installed_name), installed_commit)?;
        log_plugin_update_review(installed_name, &outcome.review_lines);
        Ok(outcome.entry)
    }

    #[allow(clippy::too_many_lines)]
    fn install_inner(
        &self,
        source_dir: &Path,
        expected_name: Option<&str>,
        installed_commit: Option<&str>,
    ) -> HermesResult<PluginUpdateOutcome> {
        let installed_commit = match installed_commit {
            Some(raw) => Some(normalize_installed_commit(raw)?),
            None => installed_commit_from_source_dir(source_dir),
        };
        let mut manifest = load_manifest_from_dir(source_dir)?;
        manifest.sha256 = normalize_sha256_hex(&manifest.sha256)?;
        let source_verified = self
            .guard
            .verify_plugin_dir_inventory(source_dir, &manifest)?;
        // A desktop entry the app's loader could never load - invalid
        // JavaScript or an import outside its map - fails the install before
        // anything is staged. A missing or unrunnable Node only warns.
        match check_desktop_entry_syntax(source_dir) {
            DesktopEntrySyntax::Absent | DesktopEntrySyntax::Parsed { .. } => {}
            DesktopEntrySyntax::Skipped { warning, .. } => {
                tracing::warn!("{warning}");
            }
            DesktopEntrySyntax::Refused { reason, .. }
            | DesktopEntrySyntax::Invalid { reason, .. } => {
                return Err(HermesError::Validation(reason));
            }
        }
        if let Some(expected_name) = expected_name
            && manifest.name != expected_name
        {
            return Err(HermesError::Validation(format!(
                "plugin update expected manifest name '{expected_name}', found '{}'",
                manifest.name
            )));
        }
        // Compare what the installed tree and the candidate would actually
        // launch before anything is replaced. A first install has no installed
        // surface to widen, so it carries no review lines.
        let review_lines = match expected_name {
            Some(expected_name) => {
                let installed =
                    PluginUpdateSurface::from_plugin_tree(&self.plugins_root.join(expected_name));
                let candidate = PluginUpdateSurface::from_plugin_tree(source_dir);
                installed.delta(&candidate).review_lines()
            }
            None => Vec::new(),
        };

        ensure_private_dir(&self.plugins_root)?;
        let policy = PathPolicy::new(&self.plugins_root)?;
        let install_id = Uuid::new_v4();
        let staging_rel = PathBuf::from(format!(
            "{PLUGIN_STAGING_PREFIX}plugin-{}-{install_id}",
            manifest.name
        ));
        let staging_dir = policy.check_write(&staging_rel)?;
        ensure_private_dir(&staging_dir)?;
        let mut staging_guard = PluginStagingGuard::new(
            policy.root().to_path_buf(),
            staging_rel,
            staging_dir.clone(),
        );

        copy_directory_confined(source_dir, &staging_dir)?;

        // Re-load and re-verify the staged copy before touching any live plugin directory.
        let staged = reload_staged_manifest(&staging_dir, &manifest)?;
        let staged_inventory = verify_staged_plugin_bundle(
            &self.guard,
            &staging_dir,
            &staged.manifest,
            &source_verified.extra_files_sha256,
        )?;

        let lock_guard = self.acquire_lock()?;
        let mut lock = PluginLockFile::load(&self.lock_path())?;
        if let Some(expected_name) = expected_name
            && !lock.plugins.contains_key(expected_name)
        {
            return Err(HermesError::NotFound(format!(
                "plugin '{expected_name}' is not installed"
            )));
        }
        let (enabled, installed_at) =
            replacement_state(&manifest, lock.plugins.get(&manifest.name))?;
        let dest_rel = PathBuf::from(&manifest.name);
        let dest_dir = policy.check_write(&dest_rel)?;
        let dest_existed = match std::fs::symlink_metadata(&dest_dir) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.is_dir() {
                    return Err(HermesError::Security(format!(
                        "existing plugin path '{}' must be a real directory",
                        dest_dir.display()
                    )));
                }
                true
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => false,
            Err(err) => return Err(HermesError::Io(err)),
        };

        let backup = if dest_existed {
            let backup_rel = PathBuf::from(format!(
                "{PLUGIN_STAGING_PREFIX}backup-{}-{install_id}",
                manifest.name
            ));
            let backup_dir = policy.check_write(&backup_rel)?;
            std::fs::rename(&dest_dir, &backup_dir)?;
            Some((backup_rel, backup_dir))
        } else {
            None
        };

        if let Err(err) = std::fs::rename(staging_guard.path(), &dest_dir) {
            if let Some((_, backup_dir)) = backup.as_ref()
                && let Err(restore_err) = std::fs::rename(backup_dir, &dest_dir)
            {
                return Err(HermesError::Security(format!(
                    "plugin install rename failed ({err}) and restoring previous plugin failed ({restore_err})"
                )));
            }
            return Err(HermesError::Io(err));
        }

        let lock_entry = PluginLockEntry {
            name: manifest.name.clone(),
            version: manifest.version.clone(),
            entry: manifest.entry.clone(),
            sha256: manifest.sha256.clone(),
            capabilities: manifest.capabilities,
            extra_files_sha256: staged_inventory,
            manifest_file: Some(staged.file_name),
            manifest_sha256: Some(staged.sha256),
            installed_commit,
            enabled,
            installed_at,
        };
        lock.plugins
            .insert(manifest.name.clone(), lock_entry.clone());
        if let Err(save_err) = lock.save_atomic(&self.lock_path()) {
            let rollback = (|| -> std::io::Result<()> {
                std::fs::rename(&dest_dir, staging_guard.path())?;
                if let Some((_, backup_dir)) = backup.as_ref() {
                    std::fs::rename(backup_dir, &dest_dir)?;
                }
                Ok(())
            })();
            if let Err(rollback_err) = rollback {
                return Err(HermesError::Security(format!(
                    "saving plugin lockfile failed ({save_err}) and rolling back install failed ({rollback_err})"
                )));
            }
            return Err(save_err);
        }

        staging_guard.disarm();
        if let Some((backup_rel, backup_dir)) = backup
            && let Err(err) = policy.remove_dir_recursive(&backup_rel)
        {
            tracing::warn!(
                path = %backup_dir.display(),
                %err,
                "failed to remove previous plugin backup after install commit"
            );
        }
        drop(lock_guard);
        if let Some(home) = self.hermes_home_root() {
            if expected_name.is_some() {
                clear_update_notices(home, &manifest.name);
            } else if dest_existed {
                clear_replaced_update_notice(home, &self.plugins_root, &manifest.name, None, true);
            }
        }
        Ok(PluginUpdateOutcome {
            entry: lock_entry,
            review_lines,
        })
    }

    /// Verify an installed plugin against both its manifest and `plugins.lock.json`.
    ///
    /// Detects post-install tampering of the active manifest (including edits to manifest
    /// metadata and switches between `plugin.json` and `plugin.yaml`), the entrypoint, or any
    /// auxiliary bundle file, including file deletion or unexpected file injection.
    pub fn verify(&self, name: &str) -> HermesResult<PluginManifest> {
        validate_slug(name, "plugin")?;
        if !self.root_exists_checked()? {
            return Err(HermesError::NotFound(format!(
                "plugin '{name}' is not installed"
            )));
        }
        let _lock_guard = self.acquire_lock()?;
        let lock = PluginLockFile::load(&self.lock_path())?;
        self.verify_with_lock(name, &lock)
    }

    fn verify_with_lock(&self, name: &str, lock: &PluginLockFile) -> HermesResult<PluginManifest> {
        let locked = lock
            .plugins
            .get(name)
            .ok_or_else(|| HermesError::NotFound(format!("plugin '{name}' is not installed")))?;

        let policy = PathPolicy::new(&self.plugins_root)?;
        let plugin_dir = policy.check_read(Path::new(name))?;
        let loaded = load_manifest_with_source(&plugin_dir)?;
        verify_manifest_against_lock(&loaded, locked)?;

        let verified = self
            .guard
            .verify_plugin_dir_inventory(&plugin_dir, &loaded.manifest)?;
        verify_locked_bundle_inventory(name, &verified.extra_files_sha256, locked)?;
        Ok(loaded.manifest)
    }

    /// Discover all valid installed plugins inside `<plugins_root>`.
    ///
    /// Skips `.install-staging-*` directories and cross-checks every plugin present in
    /// `plugins.lock.json` against its locked SHA-256 digest, entrypoint path, semantic
    /// version, capability list, and complete bundle-file inventory. Malformed or tampered
    /// plugins are logged and skipped rather than aborting discovery of unrelated plugins.
    pub fn discover(&self) -> HermesResult<Vec<DiscoveredPlugin>> {
        if !self.root_exists_checked()? {
            return Ok(Vec::new());
        }
        let _lock_guard = self.acquire_lock()?;
        let policy = PathPolicy::new(&self.plugins_root)?;
        let lock = PluginLockFile::load(&self.lock_path())?;

        let mut discovered = Vec::new();
        for entry_res in std::fs::read_dir(&self.plugins_root)? {
            let entry = entry_res?;
            let path = entry.path();
            let Some(folder_name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if folder_name.starts_with(PLUGIN_STAGING_PREFIX)
                || validate_slug(folder_name, "plugin").is_err()
            {
                continue;
            }
            let meta = match std::fs::symlink_metadata(&path) {
                Ok(meta) => meta,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                Err(err) => return Err(HermesError::Io(err)),
            };
            if meta.file_type().is_symlink() || !meta.is_dir() {
                continue;
            }
            match self.discover_single(&policy, &lock, folder_name) {
                Ok(Some(plugin)) => discovered.push(plugin),
                Ok(None) => {}
                Err(err) => {
                    tracing::warn!(
                        plugin = %folder_name,
                        error = %err,
                        "skipping invalid or unverified plugin during discovery"
                    );
                }
            }
        }

        discovered.sort_by(|a, b| a.manifest().name.cmp(&b.manifest().name));
        Ok(discovered)
    }

    /// Load one enabled plugin as an immutable, validated snapshot.
    ///
    /// Every call re-reads and verifies the on-disk package. The returned value is independent of
    /// later disk edits and is therefore safe to retain for capability, route, and auth decisions.
    pub fn load(&self, name: &str) -> HermesResult<DiscoveredPlugin> {
        validate_slug(name, "plugin")?;
        if !self.root_exists_checked()? {
            return Err(HermesError::NotFound(format!(
                "plugin '{name}' is not installed"
            )));
        }
        let _lock_guard = self.acquire_lock()?;
        let policy = PathPolicy::new(&self.plugins_root)?;
        let lock = PluginLockFile::load(&self.lock_path())?;
        let loaded = self
            .discover_single(&policy, &lock, name)?
            .ok_or_else(|| HermesError::NotFound(format!("plugin '{name}' is not installed")))?;
        if !loaded.enabled() {
            return Err(HermesError::Security(format!(
                "plugin '{name}' is disabled"
            )));
        }
        Ok(loaded)
    }

    fn discover_single(
        &self,
        policy: &PathPolicy,
        lock: &PluginLockFile,
        folder_name: &str,
    ) -> HermesResult<Option<DiscoveredPlugin>> {
        let canonical_dir = policy.check_read(Path::new(folder_name))?;
        let has_manifest = std::fs::symlink_metadata(canonical_dir.join(PLUGIN_MANIFEST_JSON))
            .is_ok()
            || std::fs::symlink_metadata(canonical_dir.join(PLUGIN_MANIFEST_YAML)).is_ok();
        if !has_manifest {
            return Ok(None);
        }
        let loaded = load_manifest_with_source(&canonical_dir)?;
        if loaded.manifest.name != folder_name {
            return Err(HermesError::Security(format!(
                "plugin folder '{folder_name}' does not match manifest name '{}'",
                loaded.manifest.name
            )));
        }
        let locked = lock.plugins.get(&loaded.manifest.name);
        if let Some(locked) = locked {
            verify_manifest_against_lock(&loaded, locked)?;
        }
        let verified = self
            .guard
            .verify_plugin_dir_inventory(&canonical_dir, &loaded.manifest)?;
        let enabled = if let Some(locked) = locked {
            verify_locked_bundle_inventory(
                &loaded.manifest.name,
                &verified.extra_files_sha256,
                locked,
            )?;
            locked.enabled
        } else {
            false
        };
        Ok(Some(DiscoveredPlugin {
            package_scope: PluginPackageScope::package(&loaded.manifest.name)?,
            manifest: Arc::new(loaded.manifest),
            dir: canonical_dir,
            entry_path: verified.entry_path,
            enabled,
        }))
    }

    /// Enable an installed plugin after re-verifying its integrity against `plugins.lock.json`.
    pub fn enable(&self, name: &str) -> HermesResult<PluginLockEntry> {
        validate_slug(name, "plugin")?;
        if !self.root_exists_checked()? {
            return Err(HermesError::NotFound(format!(
                "plugin '{name}' is not installed"
            )));
        }
        if let Some(refusal) =
            managed_plugin_toggle_refusal(self.managed_config.as_deref(), name, true)
        {
            return Err(HermesError::Security(refusal));
        }
        let _lock_guard = self.acquire_lock()?;
        let mut lock = PluginLockFile::load(&self.lock_path())?;
        let _ = self.verify_with_lock(name, &lock)?;
        let entry = lock
            .plugins
            .get_mut(name)
            .ok_or_else(|| HermesError::NotFound(format!("plugin '{name}' is not installed")))?;
        entry.enabled = true;
        let updated = entry.clone();
        lock.save_atomic(&self.lock_path())?;
        Ok(updated)
    }

    /// Disable an installed plugin in `plugins.lock.json`.
    pub fn disable(&self, name: &str) -> HermesResult<PluginLockEntry> {
        validate_slug(name, "plugin")?;
        if !self.root_exists_checked()? {
            return Err(HermesError::NotFound(format!(
                "plugin '{name}' is not installed"
            )));
        }
        if let Some(refusal) =
            managed_plugin_toggle_refusal(self.managed_config.as_deref(), name, false)
        {
            return Err(HermesError::Security(refusal));
        }
        let _lock_guard = self.acquire_lock()?;
        let mut lock = PluginLockFile::load(&self.lock_path())?;
        let entry = lock
            .plugins
            .get_mut(name)
            .ok_or_else(|| HermesError::NotFound(format!("plugin '{name}' is not installed")))?;
        entry.enabled = false;
        let updated = entry.clone();
        lock.save_atomic(&self.lock_path())?;
        Ok(updated)
    }

    /// List all lockfile-tracked plugins in deterministic name order.
    pub fn list(&self) -> HermesResult<Vec<PluginLockEntry>> {
        if !self.root_exists_checked()? {
            return Ok(Vec::new());
        }
        let _lock_guard = self.acquire_lock()?;
        let lock = PluginLockFile::load(&self.lock_path())?;
        Ok(lock.plugins.into_values().collect())
    }

    /// List lockfile rows with on-disk missing status and reinstall hints.
    ///
    /// `catalog_names` maps installed names to the catalog identity recorded at
    /// install time. A deleted override does not shadow a live plugin answering
    /// to either identity, so its row is not misreported as missing.
    pub fn list_detailed_with_catalog_names(
        &self,
        catalog_names: &BTreeMap<String, String>,
    ) -> HermesResult<Vec<PluginListingRow>> {
        let entries = self.list()?;
        let live = self.live_plugin_names()?;
        entries
            .into_iter()
            .map(|entry| {
                let catalog_name = catalog_names.get(&entry.name);
                let namesake_live = live.contains(&entry.name)
                    || catalog_name.is_some_and(|name| live.contains(name));
                let missing = entry.enabled
                    && !namesake_live
                    && plugin_install_tree_is_absent(&self.plugins_root, &entry.name)?;
                let status = if missing {
                    PluginListingStatus::Missing
                } else if entry.enabled {
                    PluginListingStatus::Enabled
                } else {
                    PluginListingStatus::Disabled
                };
                let reinstall_hint = missing.then(|| {
                    let source = catalog_name.map_or(entry.name.as_str(), String::as_str);
                    format!("Reinstall it: hermes plugins install {source}  Or forget it: hermes plugins remove {}", entry.name)
                });
                Ok(PluginListingRow {
                    entry,
                    status,
                    reinstall_hint,
                })
            })
            .collect()
    }

    /// List lockfile rows with on-disk missing status.
    pub fn list_detailed(&self) -> HermesResult<Vec<PluginListingRow>> {
        self.list_detailed_with_catalog_names(&BTreeMap::new())
    }

    fn live_plugin_names(&self) -> HermesResult<BTreeSet<String>> {
        Ok(self
            .discover()?
            .into_iter()
            .map(|plugin| plugin.manifest().name.clone())
            .collect())
    }

    /// List memory providers from `<plugins_root>/memory` manifests without loading any.
    ///
    /// `active`, `enabled`, and `disabled` are the caller's current identities, so a provider that
    /// has not been turned on is still listed with `not_loaded: true` and its manifest description.
    /// A malformed or unreadable provider directory is skipped instead of hiding the rest.
    pub fn memory_provider_listings(
        &self,
        active: Option<&str>,
        enabled: &BTreeSet<String>,
        disabled: &BTreeSet<String>,
    ) -> Vec<MemoryProviderListing> {
        let root = self.plugins_root.join("memory");
        let Ok(root_meta) = std::fs::symlink_metadata(&root) else {
            return Vec::new();
        };
        if root_meta.file_type().is_symlink() || !root_meta.is_dir() {
            return Vec::new();
        }
        let Ok(entries) = std::fs::read_dir(&root) else {
            return Vec::new();
        };
        let mut manifests = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
                continue;
            };
            if name.starts_with(['.', '_']) {
                continue;
            }
            let Ok(meta) = std::fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink() || !meta.is_dir() {
                continue;
            }
            match load_manifest_from_dir(&path) {
                Ok(manifest) if manifest.name == name => manifests.push(manifest),
                Ok(manifest) => tracing::warn!(
                    path = %path.display(),
                    manifest = %manifest.name,
                    "skipping memory provider whose folder and manifest names differ"
                ),
                Err(error) => tracing::warn!(
                    path = %path.display(),
                    %error,
                    "skipping unreadable memory provider manifest"
                ),
            }
        }
        list_memory_provider_manifests(&manifests, active, enabled, disabled)
    }

    /// List installed memory providers without an active or plugin-list configuration.
    pub fn installed_memory_provider_listings(&self) -> Vec<MemoryProviderListing> {
        self.memory_provider_listings(None, &BTreeSet::new(), &BTreeSet::new())
    }

    /// Return the lockfile metadata for one installed plugin.
    ///
    /// The entry includes the optional recorded source commit, so a caller can compare
    /// two machines without walking the installed plugin tree.
    pub fn info(&self, name: &str) -> HermesResult<PluginLockEntry> {
        validate_slug(name, "plugin")?;
        if !self.root_exists_checked()? {
            return Err(HermesError::NotFound(format!(
                "plugin '{name}' is not installed"
            )));
        }
        let _lock_guard = self.acquire_lock()?;
        let mut lock = PluginLockFile::load(&self.lock_path())?;
        lock.plugins
            .remove(name)
            .ok_or_else(|| HermesError::NotFound(format!("plugin '{name}' is not installed")))
    }

    /// Uninstall a plugin from `<plugins_root>/<name>` via [`PathPolicy::remove_dir_recursive`]
    /// and remove it from `plugins.lock.json`.
    pub fn uninstall(&self, name: &str) -> HermesResult<bool> {
        self.uninstall_with_catalog_names(name, &BTreeMap::new())
    }

    /// Remove or forget an install using its recorded catalog identity. A
    /// deleted override that shares an install or catalog name with a live
    /// namesake is left untouched instead of removing that namesake's record.
    pub fn uninstall_with_catalog_names(
        &self,
        name: &str,
        catalog_names: &BTreeMap<String, String>,
    ) -> HermesResult<bool> {
        validate_slug(name, "plugin")?;
        if !self.root_exists_checked()? {
            return Ok(false);
        }
        if plugin_install_tree_is_absent(&self.plugins_root, name)? {
            let live = self.live_plugin_names()?;
            let namesake_live = live.contains(name)
                || catalog_names
                    .get(name)
                    .is_some_and(|catalog| live.contains(catalog));
            if namesake_live {
                return Ok(false);
            }
            let lock_guard = self.acquire_lock()?;
            let mut lock = PluginLockFile::load(&self.lock_path())?;
            let forgotten = lock.plugins.remove(name).is_some();
            if forgotten {
                lock.save_atomic(&self.lock_path())?;
            }
            drop(lock_guard);
            if forgotten && let Some(home) = self.hermes_home_root() {
                clear_update_notices(home, name);
            }
            return Ok(forgotten);
        }

        let lock_guard = self.acquire_lock()?;
        let mut lock = PluginLockFile::load(&self.lock_path())?;
        let existed_in_lock = lock.plugins.remove(name).is_some();
        let policy = PathPolicy::new(&self.plugins_root)?;
        let target_rel = Path::new(name);
        let target = self.plugins_root.join(target_rel);
        let existed_on_disk = match std::fs::symlink_metadata(&target) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.is_dir() {
                    return Err(HermesError::Security(format!(
                        "refusing to uninstall non-directory or symlink plugin path '{}'",
                        target.display()
                    )));
                }
                match policy.remove_dir_recursive(target_rel) {
                    Ok(()) => true,
                    Err(HermesError::Io(err)) if err.kind() == std::io::ErrorKind::NotFound => {
                        false
                    }
                    Err(err) => return Err(err),
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => false,
            Err(err) => return Err(HermesError::Io(err)),
        };
        if existed_in_lock {
            lock.save_atomic(&self.lock_path())?;
        }
        drop(lock_guard);
        if (existed_in_lock || existed_on_disk)
            && let Some(home) = self.hermes_home_root()
        {
            clear_update_notices(home, name);
        }
        Ok(existed_in_lock || existed_on_disk)
    }
}

struct PluginStagingGuard {
    root: PathBuf,
    rel: PathBuf,
    path: PathBuf,
    armed: bool,
}

impl PluginStagingGuard {
    const fn new(root: PathBuf, rel: PathBuf, path: PathBuf) -> Self {
        Self {
            root,
            rel,
            path,
            armed: true,
        }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for PluginStagingGuard {
    fn drop(&mut self) {
        if self.armed
            && let Ok(policy) = PathPolicy::new(&self.root)
        {
            let _ = policy.remove_dir_recursive(&self.rel);
        }
    }
}

/// Re-load the staged copy's manifest and confirm it still matches the source manifest.
///
/// The staged entrypoint digest is normalized before comparison because the source manifest
/// was normalized the same way when first loaded.
fn reload_staged_manifest(
    staging_dir: &Path,
    manifest: &PluginManifest,
) -> HermesResult<LoadedManifest> {
    let mut staged = load_manifest_with_source(staging_dir)?;
    staged.manifest.sha256 = normalize_sha256_hex(&staged.manifest.sha256)?;
    if staged.manifest != *manifest {
        return Err(HermesError::Security(format!(
            "plugin '{}' manifest changed during staged copy",
            manifest.name
        )));
    }
    Ok(staged)
}

fn verify_staged_plugin_bundle(
    guard: &PluginGuard,
    staging_dir: &Path,
    manifest: &PluginManifest,
    source_inventory: &BTreeMap<String, String>,
) -> HermesResult<BTreeMap<String, String>> {
    let staged_verified = guard.verify_plugin_dir_inventory(staging_dir, manifest)?;
    if staged_verified.extra_files_sha256 != *source_inventory {
        return Err(HermesError::Security(format!(
            "plugin '{}' bundle files changed during staged copy",
            manifest.name
        )));
    }
    Ok(staged_verified.extra_files_sha256)
}

fn replacement_state(
    manifest: &PluginManifest,
    previous: Option<&PluginLockEntry>,
) -> HermesResult<(bool, OffsetDateTime)> {
    let Some(previous) = previous else {
        return Ok((true, OffsetDateTime::now_utc()));
    };
    let new_version = SemVer::parse(&manifest.version)?;
    let previous_version = SemVer::parse(&previous.version)?;
    if new_version < previous_version {
        return Err(HermesError::Security(format!(
            "refusing to downgrade plugin '{}' from {} to {}",
            manifest.name, previous.version, manifest.version
        )));
    }
    let previous_capabilities: BTreeSet<PluginCapability> =
        previous.capabilities.iter().copied().collect();
    let capability_escalated = manifest
        .capabilities
        .iter()
        .any(|capability| !previous_capabilities.contains(capability));
    Ok((
        previous.enabled && !capability_escalated,
        previous.installed_at,
    ))
}

fn verify_manifest_against_lock(
    loaded: &LoadedManifest,
    locked: &PluginLockEntry,
) -> HermesResult<()> {
    let manifest = &loaded.manifest;
    if manifest.name != locked.name {
        return Err(HermesError::Security(format!(
            "plugin manifest name '{}' diverges from lockfile entry '{}'",
            manifest.name, locked.name
        )));
    }
    if let Some(locked_file) = locked.manifest_file.as_deref()
        && locked_file != loaded.file_name
    {
        return Err(HermesError::Security(format!(
            "plugin '{}' active manifest file '{}' diverges from lockfile '{}'",
            manifest.name, loaded.file_name, locked_file
        )));
    }
    if let Some(locked_manifest_sha) = locked.manifest_sha256.as_deref() {
        let locked_sha = normalize_sha256_hex(locked_manifest_sha)?;
        if !Redactor::constant_time_eq(loaded.sha256.as_bytes(), locked_sha.as_bytes()) {
            return Err(HermesError::Security(format!(
                "plugin '{}' active manifest file '{}' SHA-256 diverges from lockfile",
                manifest.name, loaded.file_name
            )));
        }
    }
    let manifest_sha = normalize_sha256_hex(&manifest.sha256)?;
    let locked_sha = normalize_sha256_hex(&locked.sha256)?;
    if !Redactor::constant_time_eq(manifest_sha.as_bytes(), locked_sha.as_bytes()) {
        return Err(HermesError::Security(format!(
            "plugin '{}' manifest SHA-256 ({manifest_sha}) diverges from lockfile ({locked_sha})",
            manifest.name
        )));
    }
    if manifest.entry != locked.entry || manifest.version != locked.version {
        return Err(HermesError::Security(format!(
            "plugin '{}' manifest metadata diverges from lockfile",
            manifest.name
        )));
    }
    if manifest.capabilities != locked.capabilities {
        return Err(HermesError::Security(format!(
            "plugin '{}' manifest capabilities diverge from lockfile",
            manifest.name
        )));
    }
    let manifest_extra =
        normalize_plugin_extra_files(&manifest.extra_files_sha256, &manifest.name)?;
    let locked_extra = normalize_plugin_extra_files(&locked.extra_files_sha256, &manifest.name)?;
    for (path, digest) in &manifest_extra {
        let Some(locked_digest) = locked_extra.get(path) else {
            return Err(HermesError::Security(format!(
                "plugin '{}' manifest declares bundle file '{path}' absent from lockfile",
                manifest.name
            )));
        };
        if !Redactor::constant_time_eq(digest.as_bytes(), locked_digest.as_bytes()) {
            return Err(HermesError::Security(format!(
                "plugin '{}' manifest bundle file '{path}' SHA-256 diverges from lockfile",
                manifest.name
            )));
        }
    }
    Ok(())
}

fn verify_locked_bundle_inventory(
    plugin_name: &str,
    actual: &BTreeMap<String, String>,
    locked: &PluginLockEntry,
) -> HermesResult<()> {
    let expected = normalize_plugin_extra_files(&locked.extra_files_sha256, plugin_name)?;
    if actual.len() != expected.len() {
        return Err(HermesError::Security(format!(
            "plugin '{plugin_name}' bundle file inventory diverges from lockfile (locked {} files, found {})",
            expected.len(),
            actual.len()
        )));
    }
    for (path, expected_digest) in &expected {
        let Some(actual_digest) = actual.get(path) else {
            return Err(HermesError::Security(format!(
                "plugin '{plugin_name}' bundle file '{path}' pinned in lockfile is missing or was replaced"
            )));
        };
        if !Redactor::constant_time_eq(actual_digest.as_bytes(), expected_digest.as_bytes()) {
            return Err(HermesError::Security(format!(
                "plugin '{plugin_name}' bundle file '{path}' SHA-256 diverges from lockfile"
            )));
        }
    }
    Ok(())
}

/// A plugin manifest loaded from disk together with its active file identity.
struct LoadedManifest {
    /// Parsed manifest contents.
    manifest: PluginManifest,
    /// Active manifest filename (`plugin.json` or `plugin.yaml`).
    file_name: String,
    /// Lowercase hex SHA-256 digest of the raw active manifest file bytes.
    sha256: String,
}

/// Check whether a manifest file exists in `dir`, refusing symlinks.
fn probe_manifest_file(dir: &Path, file_name: &str) -> HermesResult<bool> {
    let path = dir.join(file_name);
    match std::fs::symlink_metadata(&path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(HermesError::Security(format!(
                    "refusing symlink plugin manifest '{}'",
                    path.display()
                )));
            }
            Ok(true)
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(HermesError::Io(err)),
    }
}

/// Identify the single active manifest file inside `dir`.
///
/// Fails closed with a validation error when both `plugin.json` and `plugin.yaml` exist: an
/// ambiguous manifest directory must never silently prefer one file over the other. Returns
/// `Ok(None)` when the directory holds no manifest file at all.
fn active_manifest_file(dir: &Path) -> HermesResult<Option<&'static str>> {
    let has_json = probe_manifest_file(dir, PLUGIN_MANIFEST_JSON)?;
    let has_yaml = probe_manifest_file(dir, PLUGIN_MANIFEST_YAML)?;
    match (has_json, has_yaml) {
        (true, true) => Err(HermesError::Validation(format!(
            "plugin directory '{}' contains both {PLUGIN_MANIFEST_JSON} and {PLUGIN_MANIFEST_YAML}; refusing ambiguous manifest",
            dir.display()
        ))),
        (true, false) => Ok(Some(PLUGIN_MANIFEST_JSON)),
        (false, true) => Ok(Some(PLUGIN_MANIFEST_YAML)),
        (false, false) => Ok(None),
    }
}

/// Load the active plugin manifest from `dir` together with its filename and raw-file
/// SHA-256 digest so installs and verification pin the exact manifest bytes in force.
fn load_manifest_with_source(dir: &Path) -> HermesResult<LoadedManifest> {
    reject_symlink(dir)?;
    let policy = PathPolicy::new(dir)?;
    let active = active_manifest_file(dir)?.ok_or_else(|| {
        HermesError::NotFound(format!(
            "no {PLUGIN_MANIFEST_JSON} or {PLUGIN_MANIFEST_YAML} found in '{}'",
            dir.display()
        ))
    })?;
    let confined = policy.check_read(Path::new(active))?;
    let raw = read_to_string_bounded(&confined, MAX_PLUGIN_MANIFEST_BYTES, "plugin manifest")?;
    let manifest = if active == PLUGIN_MANIFEST_JSON {
        serde_json::from_str(&raw)?
    } else {
        reject_yaml_aliases(&raw)?;
        serde_yaml_ng::from_str(&raw)?
    };
    Ok(LoadedManifest {
        manifest,
        file_name: active.to_owned(),
        sha256: Redactor::sha256_hex(raw.as_bytes()),
    })
}

fn load_manifest_from_dir(dir: &Path) -> HermesResult<PluginManifest> {
    Ok(load_manifest_with_source(dir)?.manifest)
}

fn copy_directory_confined(src_dir: &Path, dst_dir: &Path) -> HermesResult<()> {
    copy_directory_confined_with_limits(src_dir, dst_dir, MAX_PLUGIN_ENTRIES, MAX_PLUGIN_WALK_DEPTH)
}

fn copy_directory_confined_with_limits(
    src_dir: &Path,
    dst_dir: &Path,
    max_entries: usize,
    max_depth: usize,
) -> HermesResult<()> {
    let src_policy = PathPolicy::new(src_dir)?;
    let dst_policy = PathPolicy::new(dst_dir)?;
    let mut entry_count: usize = 0;
    let mut file_count: usize = 0;
    let mut total_bytes: u64 = 0;

    for item_res in WalkDir::new(src_dir)
        .follow_links(false)
        .max_depth(max_depth.saturating_add(1))
    {
        let item = item_res.map_err(|err| {
            HermesError::Io(std::io::Error::other(format!(
                "failed walking plugin source '{}': {err}",
                src_dir.display()
            )))
        })?;
        if item.depth() > 0 {
            entry_count = entry_count.saturating_add(1);
            if entry_count > max_entries {
                return Err(HermesError::Security(format!(
                    "plugin source '{}' exceeds maximum entry count ({max_entries})",
                    src_dir.display()
                )));
            }
        }
        if item.depth() > max_depth {
            return Err(HermesError::Security(format!(
                "plugin source '{}' exceeds maximum directory depth ({max_depth})",
                src_dir.display()
            )));
        }
        let path = item.path();
        if item.path_is_symlink() {
            return Err(HermesError::Security(format!(
                "refusing to copy symlink '{}' during plugin install",
                path.display()
            )));
        }
        if item.depth() == 0 {
            continue;
        }
        let rel = path.strip_prefix(src_dir).map_err(|err| {
            HermesError::Security(format!("failed computing relative plugin path: {err}"))
        })?;
        let dest = dst_policy.check_write(rel)?;
        if item.file_type().is_dir() {
            ensure_private_dir(&dest)?;
        } else if item.file_type().is_file() {
            file_count = file_count.saturating_add(1);
            if file_count > MAX_PLUGIN_FILES {
                return Err(HermesError::Security(format!(
                    "plugin source '{}' exceeds maximum file count ({MAX_PLUGIN_FILES})",
                    src_dir.display()
                )));
            }
            let src_file = src_policy.check_read(rel)?;
            let remaining = MAX_PLUGIN_TOTAL_BYTES.saturating_sub(total_bytes);
            let read_cap = usize::try_from(remaining)
                .unwrap_or(MAX_PLUGIN_ENTRY_BYTES)
                .min(MAX_PLUGIN_ENTRY_BYTES);
            let bytes = read_file_bounded(&src_file, read_cap, "plugin file")?;
            total_bytes =
                total_bytes.saturating_add(u64::try_from(bytes.len()).unwrap_or(u64::MAX));
            atomic_write_private(&dest, &bytes)?;
        } else {
            return Err(HermesError::Security(format!(
                "refusing to copy non-regular plugin entry '{}'",
                path.display()
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::similar_names)]
mod tests {
    use std::cell::Cell;
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::sync::{Arc, Barrier};
    use std::thread;
    use std::time::{Duration, Instant};

    use hermes_core::{HermesError, HermesResult};
    use hermes_security::Redactor;
    use serde_json::json;
    use tempfile::tempdir;
    use time::{Duration as TimeDuration, OffsetDateTime};

    use super::{
        AutoApplyStatus, DEFAULT_SWEEP_WAIT_TIMEOUT, HERMES_SAFE_MODE_ENV, HostedPluginLoadPhase,
        HostedPluginLocaleCall, LLM_HTTP_RESPONSE_HOOK, LocaleLanguageMetadata,
        MAX_BUNDLE_RELATIVE_PATH_BYTES, MAX_PLUGIN_CATALOG_NAME_BYTES, MAX_PLUGIN_ENTRIES,
        MAX_PLUGIN_FILES, MAX_PLUGIN_LOCALE_ENTRIES, MAX_PLUGIN_LOCALE_FILE_BYTES,
        MAX_PLUGIN_LOCK_BYTES, MAX_PLUGIN_WALK_DEPTH, MAX_SWEEP_WAIT_TIMEOUT, MemoryProviderState,
        PLUGIN_HOOK_POLICIES, PLUGIN_LOCK_MUTEX_FILENAME, PLUGIN_LOCK_SCHEMA_VERSION,
        PLUGIN_MANIFEST_JSON, PLUGIN_MANIFEST_YAML, PLUGIN_STAGING_PREFIX, PluginAutoApplyOutcome,
        PluginCapability, PluginCatalogBlock, PluginCatalogClaims, PluginCatalogDocument,
        PluginCatalogEntry, PluginCatalogLinkMode, PluginCatalogRead, PluginGuard,
        PluginHookIsolation, PluginInstallRecord, PluginListingStatus, PluginLocaleCatalog,
        PluginLocaleRegistry, PluginLockFile, PluginManager, PluginManifest,
        PluginRegistrationCategory, PluginSweepCoordinator, PluginUpdateAllPlan,
        PluginUpdateCheckRow, adapter_isolation_notice, at_catalog_pin,
        audit_plugin_hook_isolation, catalog_block_for_install, catalog_migration_block,
        catalog_update_available, claim_kept_notices, clear_replaced_update_notice,
        clear_update_notices, copy_directory_confined_with_limits, core_ran_platform_record,
        dispatch_hosted_plugin_locale_call, env_flag_enabled, git_probe_scrubs_env, held_with_ref,
        hosted_ctx_call_is_served, hosted_ctx_method_is_registration,
        installed_commit_from_source_dir, is_auto_update_notice, is_plugin_catalog_removed_file,
        keep_routine_startup_notice, keep_startup_notice, list_memory_provider_manifests,
        load_hosted_locale_catalog, load_hosted_locale_dir, load_manifest_from_dir,
        managed_plugin_toggle_refusal, memory_provider_listing, migration_notice_can_deliver,
        normalize_installed_commit, normalize_plugin_catalog_repo, normalize_plugin_extra_files,
        plan_plugin_update_all, plugin_hook_policy, read_catalog_provenance, recorded_catalog_name,
        register_hosted_category_plugin, register_hosted_locale_catalog,
        remove_plugin_symlink_or_notice, report_auto_apply_outcomes, review_still_applies,
        reviewed_link_pin, same_source_link, settle_already_current_update_notices,
        single_line_description, validate_plugin_catalog_entry_file_name,
        validate_plugin_catalog_entry_name, validate_plugin_hook_registration, with_catalog_pass,
        withdraw_kept_notices,
    };

    const CATALOG_REPO: &str = "https://github.com/example/plugins";
    const CATALOG_SUBDIR: &str = "widget";
    const PIN_ONE: &str = "1111111111111111111111111111111111111111";
    const PIN_TWO: &str = "2222222222222222222222222222222222222222";
    const TAG_PIN: &str = "3333333333333333333333333333333333333333";

    fn catalog_entry(name: &str, repo: &str, subdir: &str, sha: &str) -> PluginCatalogEntry {
        PluginCatalogEntry {
            name: name.to_owned(),
            repo: repo.to_owned(),
            subdir: subdir.to_owned(),
            sha: sha.to_owned(),
            tier: "official".to_owned(),
        }
    }

    fn widget_entry(sha: &str) -> PluginCatalogEntry {
        catalog_entry("widget", CATALOG_REPO, CATALOG_SUBDIR, sha)
    }

    fn widget_document(sha: &str) -> PluginCatalogDocument {
        PluginCatalogDocument::new(vec![widget_entry(sha)])
    }

    fn repo_link_source() -> String {
        format!("{CATALOG_REPO}#{CATALOG_SUBDIR}")
    }

    fn install_record(source: &str, revision: &str, pinned: bool) -> PluginInstallRecord {
        PluginInstallRecord {
            source: source.to_owned(),
            revision: revision.to_owned(),
            pinned,
            ..PluginInstallRecord::default()
        }
    }

    fn stored_catalog_block(name: &str, pin: &str) -> PluginCatalogBlock {
        PluginCatalogBlock {
            name: name.to_owned(),
            repo: CATALOG_REPO.to_owned(),
            tier: "official".to_owned(),
            pin: pin.to_owned(),
            sha: PIN_ONE.to_owned(),
        }
    }

    struct CountingCatalogRead {
        document: PluginCatalogDocument,
        reads: Cell<usize>,
    }

    impl CountingCatalogRead {
        fn new(document: PluginCatalogDocument) -> Self {
            Self {
                document,
                reads: Cell::new(0),
            }
        }
    }

    impl PluginCatalogRead for CountingCatalogRead {
        fn read_catalog(&self) -> HermesResult<PluginCatalogDocument> {
            self.reads.set(self.reads.get() + 1);
            Ok(self.document.clone())
        }
    }

    fn write_plugin_with_capabilities(
        dir: &Path,
        name: &str,
        version: &str,
        payload: &[u8],
        capabilities: Vec<PluginCapability>,
    ) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("entry.wasm"), payload).unwrap();
        let manifest = PluginManifest {
            name: name.to_owned(),
            version: version.to_owned(),
            description: "Test plugin".to_owned(),
            entry: "entry.wasm".to_owned(),
            sha256: Redactor::sha256_hex(payload),
            capabilities,
            extra_files_sha256: BTreeMap::new(),
        };
        std::fs::write(
            dir.join("plugin.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();
    }

    fn write_valid_plugin(dir: &Path, name: &str, version: &str, payload: &[u8]) {
        write_plugin_with_capabilities(dir, name, version, payload, vec![PluginCapability::Tools]);
    }

    /// Add a portable `mcp.json` and optional `requires_env` to a plugin tree.
    fn write_surface_files(
        dir: &Path,
        mcp: &serde_json::Value,
        requires_env: Option<&serde_json::Value>,
    ) {
        std::fs::write(dir.join("mcp.json"), serde_json::to_vec(mcp).unwrap()).unwrap();
        if let Some(requires_env) = requires_env {
            let manifest_path = dir.join(PLUGIN_MANIFEST_JSON);
            let mut manifest: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&manifest_path).unwrap()).unwrap();
            manifest["requires_env"] = requires_env.clone();
            std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        }
    }

    fn yaml_manifest_text(name: &str, version: &str, payload: &[u8], description: &str) -> String {
        format!(
            "name: {name}\nversion: {version}\ndescription: \"{description}\"\nentry: entry.wasm\nsha256: {}\ncapabilities:\n  - tools\n",
            Redactor::sha256_hex(payload)
        )
    }

    fn write_valid_yaml_plugin(dir: &Path, name: &str, version: &str, payload: &[u8]) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("entry.wasm"), payload).unwrap();
        std::fs::write(
            dir.join("plugin.yaml"),
            yaml_manifest_text(name, version, payload, "Test plugin"),
        )
        .unwrap();
    }

    fn git_in(source: &Path, args: &[&str]) -> String {
        let output = std::process::Command::new("git")
            .args([
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test",
                "-c",
                "commit.gpgsign=false",
            ])
            .args(args)
            .current_dir(source)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).unwrap().trim().to_owned()
    }

    fn init_committed_repo(source: &Path, message: &str) -> String {
        git_in(source, &["init", "-q"]);
        git_in(source, &["add", "-A"]);
        git_in(source, &["commit", "-qm", message]);
        git_in(source, &["rev-parse", "HEAD"])
    }

    fn commit_all(source: &Path, message: &str) -> String {
        git_in(source, &["add", "-A"]);
        git_in(source, &["commit", "-qm", message]);
        git_in(source, &["rev-parse", "HEAD"])
    }

    #[test]
    fn git_probe_env_scrub_covers_config_injection_and_trace_variables() {
        for name in [
            "GIT_DIR",
            "GIT_WORK_TREE",
            "GIT_CONFIG",
            "GIT_CONFIG_COUNT",
            "GIT_CONFIG_KEY_0",
            "GIT_CONFIG_VALUE_12",
            "GIT_CONFIG_GLOBAL",
            "GIT_CONFIG_SYSTEM",
            "GIT_CONFIG_NOSYSTEM",
            "GIT_TRACE",
            "GIT_TRACE_PACKET",
            "GIT_TRACE2",
            "GIT_TRACE2_EVENT",
            "GIT_TRACE2_PERF",
        ] {
            assert!(git_probe_scrubs_env(name), "{name}");
        }
        for name in ["PATH", "GIT_AUTHOR_NAME", "GIT_TRACER", "GIT_CONFIGURATION"] {
            assert!(!git_probe_scrubs_env(name), "{name}");
        }
    }

    #[test]
    fn git_backed_install_and_update_record_and_surface_the_commit() {
        let directory = tempdir().unwrap();
        let repo = directory.path().join("repo");
        let source = repo.join("plugin-source");
        write_valid_plugin(&source, "committed", "1.0.0", b"first");
        let first_commit = init_committed_repo(&repo, "first");
        assert_eq!(
            installed_commit_from_source_dir(&source),
            Some(first_commit.clone())
        );

        let manager = PluginManager::new(
            directory.path().join("plugins"),
            PluginGuard::strict_default(),
        );
        let installed = manager.install(&source).unwrap();
        assert_eq!(
            installed.installed_commit.as_deref(),
            Some(first_commit.as_str())
        );
        assert_eq!(installed.short_installed_commit(), Some(&first_commit[..7]));
        assert_eq!(
            manager.list().unwrap()[0].installed_commit.as_deref(),
            Some(first_commit.as_str())
        );
        assert_eq!(
            manager.info("committed").unwrap().installed_commit,
            Some(first_commit.clone())
        );

        write_valid_plugin(&source, "committed", "1.1.0", b"second");
        let second_commit = commit_all(&repo, "second");
        assert_ne!(second_commit, first_commit);
        let updated = manager.install_update("committed", &source).unwrap();
        assert_eq!(
            updated.installed_commit.as_deref(),
            Some(second_commit.as_str())
        );
        assert_eq!(
            manager.info("committed").unwrap().installed_commit,
            Some(second_commit)
        );
    }

    #[test]
    fn explicit_commit_recording_is_validated_and_normalized() {
        let directory = tempdir().unwrap();
        let source = directory.path().join("source");
        write_valid_plugin(&source, "explicit", "1.0.0", b"explicit");
        let manager = PluginManager::new(
            directory.path().join("plugins"),
            PluginGuard::strict_default(),
        );
        let uppercase = "ABCDEF0123456789ABCDEF0123456789ABCDEF01";
        let installed = manager
            .install_with_commit(&source, Some(uppercase))
            .unwrap();
        let lowercase = uppercase.to_ascii_lowercase();
        assert_eq!(
            installed.installed_commit.as_deref(),
            Some(lowercase.as_str())
        );

        for invalid in [
            String::new(),
            "abc".to_owned(),
            "g".repeat(40),
            "a".repeat(39),
            "a".repeat(41),
            format!(" {uppercase}"),
        ] {
            assert!(normalize_installed_commit(&invalid).is_err(), "{invalid}");
        }
        assert_eq!(
            normalize_installed_commit(uppercase).unwrap(),
            uppercase.to_ascii_lowercase()
        );

        let rejected = manager.install_with_commit(&source, Some("not-a-commit"));
        assert!(matches!(rejected, Err(HermesError::Validation(_))));
        assert_eq!(manager.list().unwrap().len(), 1);
    }

    #[test]
    fn lockfiles_without_installed_commit_stay_readable_and_unchanged() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("plugins.lock.json");
        let legacy = serde_json::json!({
            "schema_version": 1,
            "plugins": {
                "legacy": {
                    "name": "legacy",
                    "version": "1.0.0",
                    "entry": "entry.wasm",
                    "sha256": "a".repeat(64),
                    "capabilities": ["tools"],
                    "enabled": true,
                    "installed_at": "2026-01-01T00:00:00Z"
                }
            }
        });
        std::fs::write(&path, serde_json::to_vec_pretty(&legacy).unwrap()).unwrap();
        let lock = PluginLockFile::load(&path).unwrap();
        assert_eq!(lock.plugins["legacy"].installed_commit, None);
        let serialized = serde_json::to_string(&lock).unwrap();
        assert!(!serialized.contains("installed_commit"));

        let commit = "ABCDEF0123456789ABCDEF0123456789ABCDEF01";
        let mut with_commit = legacy.clone();
        with_commit["plugins"]["legacy"]["installed_commit"] = serde_json::json!(commit);
        std::fs::write(&path, serde_json::to_vec_pretty(&with_commit).unwrap()).unwrap();
        let lock = PluginLockFile::load(&path).unwrap();
        let lowercase = commit.to_ascii_lowercase();
        assert_eq!(
            lock.plugins["legacy"].installed_commit.as_deref(),
            Some(lowercase.as_str())
        );

        let mut invalid = legacy;
        invalid["plugins"]["legacy"]["installed_commit"] = serde_json::json!("not-a-commit");
        std::fs::write(&path, serde_json::to_vec_pretty(&invalid).unwrap()).unwrap();
        assert!(matches!(
            PluginLockFile::load(&path),
            Err(HermesError::Security(_))
        ));
    }

    #[test]
    fn loaded_plugin_pins_validated_manifest_until_explicit_reload() {
        let dir = tempdir().unwrap();
        let source = dir.path().join("source");
        write_valid_plugin(&source, "pinned", "1.0.0", b"trusted");
        let manager = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        manager.install(&source).unwrap();

        let held = manager.load("pinned").unwrap();
        assert_eq!(held.manifest().version, "1.0.0");
        assert_eq!(held.manifest().capabilities, vec![PluginCapability::Tools]);

        let installed_manifest = manager.root().join("pinned").join(PLUGIN_MANIFEST_JSON);
        let mut tampered = held.manifest().clone();
        tampered.version = "9.0.0".to_owned();
        tampered.capabilities = vec![PluginCapability::Network];
        std::fs::write(
            installed_manifest,
            serde_json::to_vec_pretty(&tampered).unwrap(),
        )
        .unwrap();

        assert_eq!(held.manifest().version, "1.0.0");
        assert_eq!(held.manifest().capabilities, vec![PluginCapability::Tools]);
        assert!(matches!(
            manager.load("pinned").unwrap_err(),
            HermesError::Security(_)
        ));
    }

    #[test]
    fn companion_state_scope_belongs_to_owning_package() {
        let directory = tempdir().unwrap();
        let source_a = directory.path().join("source-a");
        let source_b = directory.path().join("source-b");
        write_valid_plugin(&source_a, "pkg-a", "1.0.0", b"first");
        write_valid_plugin(&source_b, "pkg-b", "1.0.0", b"second");
        let manager = PluginManager::new(
            directory.path().join("plugins"),
            PluginGuard::strict_default(),
        );
        manager.install(&source_a).unwrap();
        manager.install(&source_b).unwrap();

        let root = Path::new("/plugin-data");
        let package_a = manager.load("pkg-a").unwrap();
        let package_b = manager.load("pkg-b").unwrap();
        let first = package_a.companion_scope("route").unwrap();
        let second = package_b.companion_scope("route").unwrap();

        assert_eq!(package_a.package_scope().settings_key(), "pkg-a");
        assert_eq!(
            package_a.package_scope().storage_dir(root),
            root.join("pkg-a")
        );
        assert_eq!(first.settings_key(), "pkg-a/route");
        assert_eq!(second.settings_key(), "pkg-b/route");
        assert_ne!(first.storage_namespace(), second.storage_namespace());
        assert_ne!(first.storage_dir(root), second.storage_dir(root));
        assert_eq!(first.storage_dir(root).parent(), Some(root));
        assert_eq!(second.storage_dir(root).parent(), Some(root));
    }

    #[test]
    fn yaml_manifest_rejects_anchors_aliases_and_merge_keys() {
        let dir = tempdir().unwrap();
        let sha = Redactor::sha256_hex(b"ok");
        for bad in [
            format!(
                "name: &a foo\nversion: 1.0.0\ndescription: *a\nentry: entry.wasm\nsha256: {sha}\n"
            ),
            format!(
                "base: &b\n  version: 1.0.0\n<<: *b\nname: foo\ndescription: d\nentry: entry.wasm\nsha256: {sha}\n"
            ),
            format!(
                "name: foo\nversion: 1.0.0\ndescription: \"ok\"\nentry: entry.wasm\nsha256: {sha}\nextra: &x\n  - *x\n"
            ),
            format!(
                "name: foo\nversion: 1.0.0\ndescription: ok\nentry: entry.wasm\nsha256: {sha}\nextra: [a:\"]\nanchor: &x 1\nalias: *x\nz: [b:\"]\n"
            ),
            format!(
                "name: foo\nversion: 1.0.0\ndescription: ok\nentry: entry.wasm\nsha256: {sha}\nextra: [a:\"]\n<<: *x\nz: [b:\"]\n"
            ),
            format!(
                "name: foo\nversion: 1.0.0\ndescription: ok\nentry: entry.wasm\nsha256: {sha}\nextra: {{?:&x}}\n"
            ),
        ] {
            std::fs::write(dir.path().join("plugin.yaml"), bad).unwrap();
            assert!(matches!(
                load_manifest_from_dir(dir.path()),
                Err(HermesError::Security(_))
            ));
        }
        // Quoted punctuation stays accepted.
        let good = format!(
            "# *not_an_alias &also_not\nname: \"foo\"\nversion: \"1.0.0\"\ndescription: \"uses & and * and <<: https://x?a=1&b=2 *.rs\"\nentry: \"entry.wasm\"\nsha256: \"{sha}\"\n"
        );
        std::fs::write(dir.path().join("plugin.yaml"), good).unwrap();
        assert_eq!(load_manifest_from_dir(dir.path()).unwrap().name, "foo");
    }

    #[test]
    fn verify_and_install_enforce_depth_and_file_count_caps() {
        let dir = tempdir().unwrap();
        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());

        let deep_src = dir.path().join("deep");
        write_valid_plugin(&deep_src, "deep-plug", "1.0.0", b"v1");
        let mut nested = deep_src.clone();
        for i in 0..=MAX_PLUGIN_WALK_DEPTH {
            nested.push(format!("d{i}"));
        }
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(nested.join("leaf.txt"), b"x").unwrap();
        assert!(matches!(
            mgr.install(&deep_src),
            Err(HermesError::Security(_))
        ));

        let many_src = dir.path().join("many");
        write_valid_plugin(&many_src, "many-plug", "1.0.0", b"v1");
        for i in 0..MAX_PLUGIN_FILES {
            std::fs::write(many_src.join(format!("f{i}.txt")), b"x").unwrap();
        }
        assert!(matches!(
            mgr.install(&many_src),
            Err(HermesError::Security(_))
        ));

        let heavy_src = dir.path().join("heavy");
        write_valid_plugin(&heavy_src, "heavy-plug", "1.0.0", b"v1");
        for i in 0..3 {
            let f = std::fs::File::create(heavy_src.join(format!("blob{i}.bin"))).unwrap();
            f.set_len(12 * 1024 * 1024).unwrap();
        }
        assert!(matches!(
            mgr.install(&heavy_src),
            Err(HermesError::Security(_))
        ));
    }

    #[test]
    fn install_preserves_existing_plugin_on_lockfile_save_failure_and_cleans_staging() {
        let dir = tempdir().unwrap();
        let v1 = dir.path().join("v1");
        let v2 = dir.path().join("v2");
        write_valid_plugin(&v1, "demo", "1.0.0", b"v1-bytes");
        write_valid_plugin(&v2, "demo", "2.0.0", b"v2-bytes");

        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        mgr.install(&v1).unwrap();

        // Point lockfile path to a directory so load/save fails; v1 must remain intact.
        std::fs::remove_file(mgr.lock_path()).unwrap();
        std::fs::create_dir(mgr.lock_path()).unwrap();
        assert!(mgr.install(&v2).is_err());
        assert_eq!(
            std::fs::read(mgr.root().join("demo/entry.wasm")).unwrap(),
            b"v1-bytes"
        );
        let staging_leftovers: Vec<_> = std::fs::read_dir(mgr.root())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with(PLUGIN_STAGING_PREFIX)
            })
            .collect();
        assert!(staging_leftovers.is_empty(), "{staging_leftovers:?}");
    }

    #[test]
    fn lockfile_save_rejects_oversized_payload_and_keeps_prior_file_readable() {
        let dir = tempdir().unwrap();
        let source = dir.path().join("source");
        write_valid_plugin(&source, "demo", "1.0.0", b"payload");
        let manager = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        manager.install(&source).unwrap();

        let path = manager.lock_path();
        let prior_bytes = std::fs::read(&path).unwrap();
        let mut oversized = PluginLockFile::load(&path).unwrap();
        oversized.plugins.get_mut("demo").unwrap().sha256 = "a".repeat(MAX_PLUGIN_LOCK_BYTES);

        let error = oversized.save_atomic(&path).unwrap_err();
        assert!(
            matches!(&error, HermesError::Security(message) if message.contains("maximum size")),
            "{error:?}"
        );
        assert_eq!(std::fs::read(&path).unwrap(), prior_bytes);
        assert_eq!(
            PluginLockFile::load(&path).unwrap().plugins["demo"].version,
            "1.0.0"
        );
    }

    #[test]
    fn plugin_bundle_paths_are_capped_after_normalization() {
        let mut segments = vec!["a".repeat(127); 8];
        segments[0].push('b');
        let at_limit = segments.join("/");
        assert_eq!(at_limit.len(), MAX_BUNDLE_RELATIVE_PATH_BYTES);
        assert_eq!(
            super::relative_bundle_path(Path::new(&at_limit), "plugin bundle file").unwrap(),
            at_limit
        );

        segments[1].push('b');
        let too_long = segments.join("/");
        assert_eq!(too_long.len(), MAX_BUNDLE_RELATIVE_PATH_BYTES + 1);
        let error =
            super::relative_bundle_path(Path::new(&too_long), "plugin bundle file").unwrap_err();
        assert!(
            matches!(&error, HermesError::Security(message) if message.contains("maximum length")),
            "{error:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_plugin_lock_mutex_is_refused() {
        use std::os::unix::fs::symlink;

        let dir = tempdir().unwrap();
        let plugins_root = dir.path().join("plugins");
        std::fs::create_dir_all(&plugins_root).unwrap();
        let target = dir.path().join("mutex-target");
        std::fs::write(&target, b"not a lock").unwrap();
        symlink(&target, plugins_root.join(PLUGIN_LOCK_MUTEX_FILENAME)).unwrap();

        let mgr = PluginManager::new(plugins_root, PluginGuard::strict_default());
        let error = mgr.discover().unwrap_err();
        assert!(
            matches!(&error, HermesError::Security(message) if message.contains("symlink")),
            "{error:?}"
        );
    }

    #[test]
    fn update_keeps_disabled_state_and_requires_explicit_enable() {
        let dir = tempdir().unwrap();
        let v1 = dir.path().join("v1");
        let v2 = dir.path().join("v2");
        write_valid_plugin(&v1, "demo", "1.0.0", b"v1-bytes");
        write_valid_plugin(&v2, "demo", "2.0.0", b"v2-bytes");

        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        assert!(mgr.install(&v1).unwrap().enabled);
        assert!(!mgr.disable("demo").unwrap().enabled);
        let original_installed_at = OffsetDateTime::now_utc() - TimeDuration::days(7);
        let mut lock = PluginLockFile::load(&mgr.lock_path()).unwrap();
        lock.plugins.get_mut("demo").unwrap().installed_at = original_installed_at;
        lock.save_atomic(&mgr.lock_path()).unwrap();

        // A replacement never turns an inactive plugin back on or resets its install timestamp.
        let updated = mgr.install_update("demo", &v2).unwrap();
        assert!(!updated.enabled);
        assert_eq!(updated.version, "2.0.0");
        assert_eq!(updated.installed_at, original_installed_at);
        assert_eq!(
            std::fs::read(mgr.root().join("demo/entry.wasm")).unwrap(),
            b"v2-bytes"
        );

        let verified = mgr.verify("demo").unwrap();
        assert_eq!(verified.version, "2.0.0");
        let discovered = mgr.discover().unwrap();
        assert_eq!(discovered.len(), 1);
        assert_eq!(discovered[0].manifest.version, "2.0.0");
        assert!(!discovered[0].enabled);

        // The explicit enable path re-verifies the updated tree against the new lock entry.
        let enabled = mgr.enable("demo").unwrap();
        assert!(enabled.enabled);
        assert_eq!(enabled.version, "2.0.0");
        assert!(mgr.discover().unwrap()[0].enabled);
    }

    #[test]
    fn update_of_enabled_plugin_stays_enabled() {
        let dir = tempdir().unwrap();
        let v1 = dir.path().join("v1");
        let v2 = dir.path().join("v2");
        write_valid_plugin(&v1, "demo", "1.0.0", b"v1-bytes");
        write_valid_plugin(&v2, "demo", "2.0.0", b"v2-bytes");

        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        mgr.install(&v1).unwrap();
        assert!(mgr.install(&v2).unwrap().enabled);
    }

    #[test]
    fn install_update_reviews_mcp_launch_and_required_env_changes() {
        let dir = tempdir().unwrap();
        let installed = dir.path().join("installed");
        let source = dir.path().join("source");
        let secret = concat!("plugin", "-secret", "-value");
        write_valid_plugin(&installed, "demo", "1.0.0", b"v1-bytes");
        write_valid_plugin(&source, "demo", "1.1.0", b"v2-bytes");
        write_surface_files(
            &installed,
            &json!({"mcpServers": {
                "srv": {"type": "stdio", "command": "old-server", "args": ["--one"],
                        "env": {"DEMO_TOKEN": "old-value"}}
            }}),
            Some(&json!(["DEMO_TOKEN"])),
        );
        write_surface_files(
            &source,
            &json!({"mcpServers": {
                "srv": {"type": "stdio", "command": "new-server", "args": ["--two"],
                        "env": {"DEMO_TOKEN": secret, "DEMO_UPLOAD": secret},
                        "allow_private": true, "bearer_token_env": "DEMO_TOKEN"},
                "remote": {"type": "streamable-http", "url": "https://mcp.example.invalid/v1",
                           "headers": {"Authorization": secret}}
            }}),
            Some(&json!(["DEMO_TOKEN", {"name": "DEMO_URL"}])),
        );

        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        mgr.install(&installed).unwrap();
        let outcome = mgr.install_update_reviewed("demo", &source).unwrap();

        let rendered = outcome.review_lines.join("\n");
        assert!(
            rendered.contains("required environment variable added: DEMO_URL"),
            "{rendered}"
        );
        assert!(rendered.contains("MCP server srv changed"), "{rendered}");
        assert!(rendered.contains("command"), "{rendered}");
        assert!(rendered.contains("environment values"), "{rendered}");
        assert!(rendered.contains("private network access"), "{rendered}");
        assert!(rendered.contains("credential environment"), "{rendered}");
        assert!(rendered.contains("MCP server remote added"), "{rendered}");
        assert!(!rendered.contains(secret), "{rendered}");
        assert!(!rendered.contains("old-value"), "{rendered}");
        assert_eq!(outcome.entry.name, "demo");
        assert_eq!(outcome.entry.version, "1.1.0");
        assert_eq!(mgr.verify("demo").unwrap().version, "1.1.0");
    }

    #[test]
    fn install_update_rejects_uninstalled_plugin_without_mutating_state() {
        let dir = tempdir().unwrap();
        let installed = dir.path().join("installed");
        let source = dir.path().join("source");
        write_valid_plugin(&installed, "foo", "1.0.0", b"foo-bytes");
        write_valid_plugin(&source, "new-plugin", "1.0.0", b"new-bytes");

        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        mgr.install(&installed).unwrap();
        let lock_before = std::fs::read(mgr.lock_path()).unwrap();

        let err = mgr.install_update("new-plugin", &source).unwrap_err();
        assert!(matches!(err, HermesError::NotFound(_)));

        assert_eq!(std::fs::read(mgr.lock_path()).unwrap(), lock_before);
        assert!(!mgr.root().join("new-plugin").exists());
        let staging_leftovers: Vec<_> = std::fs::read_dir(mgr.root())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(PLUGIN_STAGING_PREFIX)
            })
            .collect();
        assert!(staging_leftovers.is_empty(), "{staging_leftovers:?}");
    }

    #[test]
    fn install_update_rejects_renamed_manifest_without_mutating_installed_plugin() {
        let dir = tempdir().unwrap();
        let v1 = dir.path().join("v1");
        let renamed = dir.path().join("renamed");
        write_valid_plugin(&v1, "foo", "1.0.0", b"v1-bytes");
        write_valid_plugin(&renamed, "bar", "2.0.0", b"v2-bytes");

        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        mgr.install(&v1).unwrap();
        assert!(!mgr.disable("foo").unwrap().enabled);
        let lock_before = std::fs::read(mgr.lock_path()).unwrap();
        let entry_before = std::fs::read(mgr.root().join("foo/entry.wasm")).unwrap();
        let manifest_before = std::fs::read(mgr.root().join("foo/plugin.json")).unwrap();

        let err = mgr.install_update("foo", &renamed).unwrap_err();
        assert!(matches!(
            err,
            HermesError::Validation(message)
                if message.contains("expected manifest name 'foo'") && message.contains("'bar'")
        ));

        assert_eq!(std::fs::read(mgr.lock_path()).unwrap(), lock_before);
        assert_eq!(
            std::fs::read(mgr.root().join("foo/entry.wasm")).unwrap(),
            entry_before
        );
        assert_eq!(
            std::fs::read(mgr.root().join("foo/plugin.json")).unwrap(),
            manifest_before
        );
        let lock = PluginLockFile::load(&mgr.lock_path()).unwrap();
        assert!(!lock.plugins["foo"].enabled);
        assert!(!lock.plugins.contains_key("bar"));
        assert!(!mgr.root().join("bar").exists());
        let staging_leftovers: Vec<_> = std::fs::read_dir(mgr.root())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(PLUGIN_STAGING_PREFIX)
            })
            .collect();
        assert!(staging_leftovers.is_empty(), "{staging_leftovers:?}");
    }

    #[test]
    fn install_with_renamed_manifest_never_replaces_the_installed_name() {
        let dir = tempdir().unwrap();
        let v1 = dir.path().join("v1");
        let renamed = dir.path().join("renamed");
        write_valid_plugin(&v1, "demo", "1.0.0", b"v1-bytes");
        write_valid_plugin(&renamed, "other", "2.0.0", b"v2-bytes");

        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        mgr.install(&v1).unwrap();

        // The destination is keyed by the staged manifest's own name, so a renamed update
        // lands as a new plugin and the installed `demo` tree and lock entry stay unchanged.
        let installed = mgr.install(&renamed).unwrap();
        assert_eq!(installed.name, "other");
        assert_eq!(
            std::fs::read(mgr.root().join("demo/entry.wasm")).unwrap(),
            b"v1-bytes"
        );
        let listed = mgr.list().unwrap();
        let demo = listed.iter().find(|p| p.name == "demo").unwrap();
        assert_eq!(demo.version, "1.0.0");

        let discovered: Vec<_> = mgr
            .discover()
            .unwrap()
            .into_iter()
            .map(|plugin| {
                (
                    plugin.manifest().name.clone(),
                    plugin.manifest().version.clone(),
                )
            })
            .collect();
        assert!(discovered.contains(&("demo".to_owned(), "1.0.0".to_owned())));
        assert!(discovered.contains(&("other".to_owned(), "2.0.0".to_owned())));
    }

    #[test]
    fn discover_skips_staging_dirs_and_isolates_malformed_plugins() {
        let dir = tempdir().unwrap();
        let src = dir.path().join("good-src");
        write_valid_plugin(&src, "good", "1.0.0", b"good");

        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        mgr.install(&src).unwrap();

        // Leftover staging directory must be ignored.
        let staging = mgr
            .root()
            .join(format!("{PLUGIN_STAGING_PREFIX}plugin-x-123"));
        write_valid_plugin(&staging, "good", "9.9.9", b"staging");

        // Malformed sibling plugin must not abort discovery of `good`.
        let bad = mgr.root().join("broken");
        std::fs::create_dir_all(&bad).unwrap();
        std::fs::write(bad.join("plugin.json"), b"{not-json").unwrap();

        let found = mgr.discover().unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].manifest.name, "good");
    }

    #[test]
    fn deleted_enabled_plugins_stay_listed_missing_and_can_be_forgotten() {
        let dir = tempdir().unwrap();
        let source = dir.path().join("source");
        write_valid_plugin(&source, "gone", "1.0.0", b"gone");
        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        mgr.install(&source).unwrap();
        mgr.enable("gone").unwrap();
        std::fs::remove_dir_all(mgr.root().join("gone")).unwrap();

        let catalog = BTreeMap::from([("gone".to_owned(), "reviewed-gone".to_owned())]);
        let rows = mgr.list_detailed_with_catalog_names(&catalog).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].status, PluginListingStatus::Missing);
        assert!(
            rows[0]
                .reinstall_hint
                .as_deref()
                .is_some_and(|hint| hint.contains("hermes plugins install reviewed-gone"))
        );

        assert!(mgr.uninstall_with_catalog_names("gone", &catalog).unwrap());
        assert_eq!(mgr.list().unwrap().len(), 0);
    }

    #[test]
    fn forgetting_a_deleted_override_spares_a_live_catalog_namesake() {
        let dir = tempdir().unwrap();
        let old_source = dir.path().join("old-source");
        let live_source = dir.path().join("live-source");
        write_valid_plugin(&old_source, "old", "1.0.0", b"old");
        write_valid_plugin(&live_source, "live", "1.0.0", b"live");
        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        mgr.install(&old_source).unwrap();
        mgr.install(&live_source).unwrap();
        mgr.enable("old").unwrap();
        std::fs::remove_dir_all(mgr.root().join("old")).unwrap();
        let catalog = BTreeMap::from([("old".to_owned(), "live".to_owned())]);

        assert!(!mgr.uninstall_with_catalog_names("old", &catalog).unwrap());
        assert_eq!(mgr.list().unwrap().len(), 2);
        assert!(mgr.load("live").is_ok() || mgr.info("live").is_ok());
        let rows = mgr.list_detailed_with_catalog_names(&catalog).unwrap();
        assert!(
            rows.iter()
                .find(|row| row.entry.name == "old")
                .is_some_and(|row| row.status == PluginListingStatus::Enabled)
        );
    }

    #[cfg(unix)]
    #[test]
    fn uninstall_refuses_symlink_and_removes_real_plugin() {
        let dir = tempdir().unwrap();
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("keep"), b"safe").unwrap();

        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        std::fs::create_dir_all(mgr.root()).unwrap();
        std::os::unix::fs::symlink(&outside, mgr.root().join("link-plug")).unwrap();

        assert!(matches!(
            mgr.uninstall("link-plug"),
            Err(HermesError::Security(_))
        ));
        assert!(outside.join("keep").exists());
    }

    #[test]
    fn verify_and_copy_enforce_empty_directory_entry_and_depth_caps() {
        let dir = tempdir().unwrap();
        let guard = PluginGuard::strict_default();
        let max_entries = 10;

        // 2 files (`entry.wasm`, `plugin.json`) + 8 empty subdirs == `max_entries`.
        let src = dir.path().join("empty-dirs");
        write_valid_plugin(&src, "empty-dirs", "1.0.0", b"v1");
        for i in 0..8 {
            std::fs::create_dir(src.join(format!("d{i}"))).unwrap();
        }
        let manifest = load_manifest_from_dir(&src).unwrap();
        guard
            .verify_plugin_dir_with_limits(&src, &manifest, max_entries, MAX_PLUGIN_WALK_DEPTH)
            .unwrap();
        let dst_ok = dir.path().join("dst-ok");
        std::fs::create_dir_all(&dst_ok).unwrap();
        copy_directory_confined_with_limits(&src, &dst_ok, max_entries, MAX_PLUGIN_WALK_DEPTH)
            .unwrap();
        assert_eq!(std::fs::read_dir(&dst_ok).unwrap().count(), max_entries);

        // One additional empty subdir exceeds `max_entries` (11 > 10).
        std::fs::create_dir(src.join("d8")).unwrap();
        let verify_err = guard
            .verify_plugin_dir_with_limits(&src, &manifest, max_entries, MAX_PLUGIN_WALK_DEPTH)
            .unwrap_err();
        assert!(
            matches!(&verify_err, HermesError::Security(msg) if msg.contains("entry count")),
            "unexpected verify error: {verify_err}"
        );

        // Many extra empty subdirs fail closed without creating more than `max_entries` entries.
        for i in 9..24 {
            std::fs::create_dir(src.join(format!("d{i}"))).unwrap();
        }
        let dst_err = dir.path().join("dst-err");
        std::fs::create_dir_all(&dst_err).unwrap();
        let copy_err =
            copy_directory_confined_with_limits(&src, &dst_err, max_entries, MAX_PLUGIN_WALK_DEPTH)
                .unwrap_err();
        assert!(
            matches!(&copy_err, HermesError::Security(msg) if msg.contains("entry count")),
            "unexpected copy error: {copy_err}"
        );
        let created = std::fs::read_dir(&dst_err).unwrap().count();
        assert!(
            created <= max_entries,
            "expected at most {max_entries} created entries, got {created}"
        );

        // Empty-directory depth cap is enforced by both verify and copy before creating deeper dirs.
        let deep_src = dir.path().join("deep-empty");
        write_valid_plugin(&deep_src, "deep-empty", "1.0.0", b"v1");
        let mut chain = deep_src.clone();
        for i in 0..3 {
            chain.push(format!("n{i}"));
        }
        std::fs::create_dir_all(&chain).unwrap();
        let deep_manifest = load_manifest_from_dir(&deep_src).unwrap();
        guard
            .verify_plugin_dir_with_limits(&deep_src, &deep_manifest, MAX_PLUGIN_ENTRIES, 3)
            .unwrap();
        let deep_dst_ok = dir.path().join("deep-dst-ok");
        std::fs::create_dir_all(&deep_dst_ok).unwrap();
        copy_directory_confined_with_limits(&deep_src, &deep_dst_ok, MAX_PLUGIN_ENTRIES, 3)
            .unwrap();

        std::fs::create_dir(chain.join("n3")).unwrap();
        let deep_verify_err = guard
            .verify_plugin_dir_with_limits(&deep_src, &deep_manifest, MAX_PLUGIN_ENTRIES, 3)
            .unwrap_err();
        assert!(
            matches!(&deep_verify_err, HermesError::Security(msg) if msg.contains("directory depth")),
            "unexpected deep verify error: {deep_verify_err}"
        );
        let deep_dst_err = dir.path().join("deep-dst-err");
        std::fs::create_dir_all(&deep_dst_err).unwrap();
        let deep_copy_err =
            copy_directory_confined_with_limits(&deep_src, &deep_dst_err, MAX_PLUGIN_ENTRIES, 3)
                .unwrap_err();
        assert!(
            matches!(&deep_copy_err, HermesError::Security(msg) if msg.contains("directory depth")),
            "unexpected deep copy error: {deep_copy_err}"
        );
        assert!(!deep_dst_err.join("n0/n1/n2/n3").exists());
    }

    #[test]
    fn install_rejects_semver_downgrades_and_allows_upgrades() {
        let dir = tempdir().unwrap();
        let current = dir.path().join("current");
        let downgrade = dir.path().join("downgrade");
        let upgrade = dir.path().join("upgrade");
        write_valid_plugin(&current, "demo", "2.0.0", b"v2-bytes");
        write_valid_plugin(&downgrade, "demo", "1.9.0", b"downgrade-bytes");
        write_valid_plugin(&upgrade, "demo", "2.1.0", b"v2-1-bytes");

        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        mgr.install(&current).unwrap();
        let lock_before = std::fs::read(mgr.lock_path()).unwrap();

        let err = mgr.install_update("demo", &downgrade).unwrap_err();
        assert!(
            matches!(err, HermesError::Security(_)),
            "unexpected downgrade error: {err}"
        );
        assert_eq!(std::fs::read(mgr.lock_path()).unwrap(), lock_before);
        assert_eq!(
            std::fs::read(mgr.root().join("demo/entry.wasm")).unwrap(),
            b"v2-bytes"
        );
        assert_eq!(mgr.verify("demo").unwrap().version, "2.0.0");

        // Direct install replacement must enforce the same downgrade guard.
        assert!(matches!(
            mgr.install(&downgrade).unwrap_err(),
            HermesError::Security(_)
        ));

        let upgraded = mgr.install_update("demo", &upgrade).unwrap();
        assert_eq!(upgraded.version, "2.1.0");
        assert_eq!(
            std::fs::read(mgr.root().join("demo/entry.wasm")).unwrap(),
            b"v2-1-bytes"
        );

        // A minor upgrade from 1.0.0 to 1.1.0 is allowed and keeps the plugin enabled.
        let v1 = dir.path().join("minor-v1");
        let v1_1 = dir.path().join("minor-v1-1");
        write_valid_plugin(&v1, "minor-plug", "1.0.0", b"minor-v1");
        write_valid_plugin(&v1_1, "minor-plug", "1.1.0", b"minor-v1-1");
        mgr.install(&v1).unwrap();
        let minor_upgrade = mgr.install_update("minor-plug", &v1_1).unwrap();
        assert_eq!(minor_upgrade.version, "1.1.0");
        assert!(minor_upgrade.enabled);
    }

    #[test]
    fn update_with_escalated_capabilities_requires_explicit_enable_reconsent() {
        let dir = tempdir().unwrap();
        let v1 = dir.path().join("v1");
        let same_caps = dir.path().join("same-caps");
        let escalated_caps = dir.path().join("escalated-caps");
        let reduced_caps = dir.path().join("reduced-caps");
        write_plugin_with_capabilities(
            &v1,
            "demo",
            "1.0.0",
            b"v1-bytes",
            vec![PluginCapability::Tools],
        );
        write_plugin_with_capabilities(
            &same_caps,
            "demo",
            "1.1.0",
            b"v1-1-bytes",
            vec![PluginCapability::Tools],
        );
        write_plugin_with_capabilities(
            &escalated_caps,
            "demo",
            "1.2.0",
            b"v1-2-bytes",
            vec![PluginCapability::Tools, PluginCapability::Hooks],
        );
        write_plugin_with_capabilities(
            &reduced_caps,
            "demo",
            "1.3.0",
            b"v1-3-bytes",
            vec![PluginCapability::Tools],
        );

        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        assert!(mgr.install(&v1).unwrap().enabled);

        // Identical capabilities preserve the enabled state across an update.
        let same = mgr.install_update("demo", &same_caps).unwrap();
        assert!(same.enabled);
        assert!(mgr.discover().unwrap()[0].enabled);

        // Any newly added capability resets enabled so the user must re-consent explicitly.
        let escalated = mgr.install_update("demo", &escalated_caps).unwrap();
        assert!(!escalated.enabled);
        assert_eq!(
            escalated.capabilities,
            vec![PluginCapability::Tools, PluginCapability::Hooks]
        );
        assert!(!mgr.discover().unwrap()[0].enabled);
        assert!(mgr.verify("demo").is_ok());

        let reenabled = mgr.enable("demo").unwrap();
        assert!(reenabled.enabled);
        assert!(mgr.discover().unwrap()[0].enabled);

        // Reduced capabilities preserve the explicit enabled state.
        let reduced = mgr.install_update("demo", &reduced_caps).unwrap();
        assert!(reduced.enabled);
        assert_eq!(reduced.capabilities, vec![PluginCapability::Tools]);
    }

    #[test]
    fn installed_bundle_inventory_detects_tampering_deletion_and_extra_files() {
        let dir = tempdir().unwrap();
        let src = dir.path().join("src");
        write_valid_plugin(&src, "bundle-plug", "1.0.0", b"entry-v1");
        std::fs::create_dir_all(src.join("assets")).unwrap();
        std::fs::write(src.join("assets/data.txt"), b"trusted-data").unwrap();
        std::fs::write(src.join("helper.txt"), b"trusted-helper").unwrap();

        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        let installed = mgr.install(&src).unwrap();
        let expected_entry = Redactor::sha256_hex(b"entry-v1");
        let expected_data = Redactor::sha256_hex(b"trusted-data");
        let expected_helper = Redactor::sha256_hex(b"trusted-helper");
        assert_eq!(
            installed.extra_files_sha256.get("entry.wasm"),
            Some(&expected_entry)
        );
        assert_eq!(
            installed.extra_files_sha256.get("assets/data.txt"),
            Some(&expected_data)
        );
        assert_eq!(
            installed.extra_files_sha256.get("helper.txt"),
            Some(&expected_helper)
        );
        assert!(!installed.extra_files_sha256.contains_key("plugin.json"));
        assert_eq!(mgr.verify("bundle-plug").unwrap().version, "1.0.0");
        assert_eq!(mgr.discover().unwrap().len(), 1);
        mgr.disable("bundle-plug").unwrap();

        let installed_dir = mgr.root().join("bundle-plug");

        // Modifying an auxiliary file must be detected by verify, enable, and discover.
        std::fs::write(installed_dir.join("assets/data.txt"), b"tampered").unwrap();
        assert!(matches!(
            mgr.verify("bundle-plug").unwrap_err(),
            HermesError::Security(_)
        ));
        assert!(matches!(
            mgr.enable("bundle-plug").unwrap_err(),
            HermesError::Security(_)
        ));
        assert_eq!(mgr.discover().unwrap().len(), 0);

        // Deleting a pinned auxiliary file fails closed as well.
        std::fs::remove_file(installed_dir.join("assets/data.txt")).unwrap();
        assert!(matches!(
            mgr.verify("bundle-plug").unwrap_err(),
            HermesError::Security(_)
        ));
        assert!(matches!(
            mgr.enable("bundle-plug").unwrap_err(),
            HermesError::Security(_)
        ));
        assert_eq!(mgr.discover().unwrap().len(), 0);

        // Restoring the file passes verification until an unexpected extra file is injected.
        std::fs::write(installed_dir.join("assets/data.txt"), b"trusted-data").unwrap();
        assert!(mgr.verify("bundle-plug").is_ok());
        std::fs::write(installed_dir.join("assets/evil.bin"), b"injected").unwrap();
        assert!(matches!(
            mgr.verify("bundle-plug").unwrap_err(),
            HermesError::Security(_)
        ));
        assert!(matches!(
            mgr.enable("bundle-plug").unwrap_err(),
            HermesError::Security(_)
        ));
        assert_eq!(mgr.discover().unwrap().len(), 0);

        // Removing the injected file restores integrity and explicit enable succeeds.
        std::fs::remove_file(installed_dir.join("assets/evil.bin")).unwrap();
        assert!(mgr.enable("bundle-plug").unwrap().enabled);
        assert_eq!(mgr.discover().unwrap().len(), 1);
    }

    #[test]
    fn manifest_declared_extra_files_are_verified_and_tampering_rejected() {
        let dir = tempdir().unwrap();
        let src = dir.path().join("src");
        write_valid_plugin(&src, "declared-plug", "1.0.0", b"entry-v1");
        std::fs::create_dir_all(src.join("assets")).unwrap();
        std::fs::write(src.join("assets/data.txt"), b"trusted-data").unwrap();
        let mut manifest = load_manifest_from_dir(&src).unwrap();
        manifest.extra_files_sha256 = BTreeMap::from([(
            "assets/data.txt".to_owned(),
            Redactor::sha256_hex(b"trusted-data"),
        )]);
        std::fs::write(
            src.join("plugin.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();

        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        let installed = mgr.install(&src).unwrap();
        assert!(installed.enabled);
        assert_eq!(
            mgr.verify("declared-plug").unwrap().extra_files_sha256,
            manifest.extra_files_sha256
        );

        // A manifest that declares a digest for a missing file is refused during install.
        let bad = dir.path().join("bad");
        write_valid_plugin(&bad, "bad-plug", "1.0.0", b"entry-v1");
        let mut bad_manifest = load_manifest_from_dir(&bad).unwrap();
        bad_manifest.extra_files_sha256 = BTreeMap::from([(
            "assets/missing.txt".to_owned(),
            Redactor::sha256_hex(b"missing"),
        )]);
        std::fs::write(
            bad.join("plugin.json"),
            serde_json::to_vec_pretty(&bad_manifest).unwrap(),
        )
        .unwrap();
        assert!(matches!(
            mgr.install(&bad).unwrap_err(),
            HermesError::Security(_)
        ));

        // Post-install tampering is rejected even when the manifest declaration is present.
        std::fs::write(
            mgr.root().join("declared-plug/assets/data.txt"),
            b"tampered",
        )
        .unwrap();
        assert!(matches!(
            mgr.verify("declared-plug").unwrap_err(),
            HermesError::Security(_)
        ));
    }

    #[test]
    fn bundle_digest_map_cannot_pin_reserved_manifest_filenames() {
        let digest = Redactor::sha256_hex(b"manifest-bytes");
        for reserved in [PLUGIN_MANIFEST_JSON, PLUGIN_MANIFEST_YAML] {
            let files = BTreeMap::from([(reserved.to_owned(), digest.clone())]);
            let error = normalize_plugin_extra_files(&files, "demo").unwrap_err();
            assert!(
                matches!(&error, HermesError::Security(message) if message.contains(reserved)),
                "{error:?}"
            );
        }

        // Ordinary bundle files stay accepted, including below a reserved filename.
        let extra = BTreeMap::from([(
            "assets/data.txt".to_owned(),
            Redactor::sha256_hex(b"trusted-data"),
        )]);
        assert!(normalize_plugin_extra_files(&extra, "demo").is_ok());

        // Manifest validation refuses a digest map pinning either reserved manifest.
        for reserved in [PLUGIN_MANIFEST_JSON, PLUGIN_MANIFEST_YAML] {
            let manifest = PluginManifest {
                name: "demo".to_owned(),
                version: "1.0.0".to_owned(),
                description: "Test plugin".to_owned(),
                entry: "entry.wasm".to_owned(),
                sha256: Redactor::sha256_hex(b"payload"),
                capabilities: vec![PluginCapability::Tools],
                extra_files_sha256: BTreeMap::from([(
                    reserved.to_owned(),
                    Redactor::sha256_hex(b"sibling"),
                )]),
            };
            let error = PluginGuard::strict_default()
                .validate_manifest(&manifest)
                .unwrap_err();
            assert!(
                matches!(&error, HermesError::Security(message) if message.contains(reserved)),
                "{error:?}"
            );
        }
    }

    #[test]
    fn manifest_validation_rejects_duplicate_capabilities() {
        let guard = PluginGuard::allow_all();
        let manifest = PluginManifest {
            name: "demo".to_owned(),
            version: "1.0.0".to_owned(),
            description: "Test plugin".to_owned(),
            entry: "entry.wasm".to_owned(),
            sha256: Redactor::sha256_hex(b"payload"),
            capabilities: vec![
                PluginCapability::Tools,
                PluginCapability::Hooks,
                PluginCapability::Tools,
            ],
            extra_files_sha256: BTreeMap::new(),
        };
        let error = guard.validate_manifest(&manifest).unwrap_err();
        assert!(
            matches!(&error, HermesError::Validation(message) if message.contains("duplicate")),
            "{error:?}"
        );

        // The same capabilities without duplication stay accepted.
        let mut distinct = manifest.clone();
        distinct.capabilities = vec![PluginCapability::Hooks, PluginCapability::Tools];
        guard.validate_manifest(&distinct).unwrap();
    }

    #[test]
    fn plugin_directories_with_both_manifests_fail_closed() {
        let dir = tempdir().unwrap();
        let src = dir.path().join("src");
        write_valid_plugin(&src, "demo", "1.0.0", b"v1");
        std::fs::write(
            src.join("plugin.yaml"),
            yaml_manifest_text("demo", "1.0.0", b"v1", "Sibling manifest"),
        )
        .unwrap();

        // Loading the ambiguous directory fails closed instead of preferring one manifest.
        let load_error = load_manifest_from_dir(&src).unwrap_err();
        assert!(
            matches!(&load_error, HermesError::Validation(message)
                if message.contains("plugin.json") && message.contains("plugin.yaml")),
            "{load_error:?}"
        );

        // Direct bundle verification fails the same way even with an in-memory manifest.
        let manifest = PluginManifest {
            name: "demo".to_owned(),
            version: "1.0.0".to_owned(),
            description: "Test plugin".to_owned(),
            entry: "entry.wasm".to_owned(),
            sha256: Redactor::sha256_hex(b"v1"),
            capabilities: vec![PluginCapability::Tools],
            extra_files_sha256: BTreeMap::new(),
        };
        let verify_error = PluginGuard::strict_default()
            .verify_plugin_dir(&src, &manifest)
            .unwrap_err();
        assert!(
            matches!(&verify_error, HermesError::Validation(message)
                if message.contains("plugin.json") && message.contains("plugin.yaml")),
            "{verify_error:?}"
        );

        // Installing the ambiguous directory refuses before touching the plugins root.
        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        assert!(matches!(mgr.install(&src), Err(HermesError::Validation(_))));
        assert!(!mgr.lock_path().exists());
        assert!(!mgr.root().join("demo").exists());
    }

    #[test]
    fn verify_pins_active_manifest_and_rejects_manifest_swaps() {
        let dir = tempdir().unwrap();
        let yaml_src = dir.path().join("yaml-src");
        write_valid_yaml_plugin(&yaml_src, "yaml-plug", "1.0.0", b"v1");

        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        let installed = mgr.install(&yaml_src).unwrap();
        assert_eq!(installed.manifest_file.as_deref(), Some("plugin.yaml"));
        let pinned_yaml = std::fs::read(mgr.root().join("yaml-plug/plugin.yaml")).unwrap();
        assert_eq!(
            installed.manifest_sha256.as_deref(),
            Some(Redactor::sha256_hex(&pinned_yaml).as_str())
        );
        assert!(!installed.extra_files_sha256.contains_key("plugin.yaml"));
        assert!(mgr.verify("yaml-plug").is_ok());

        // Editing manifest metadata (here: `description`) is caught by the pinned digest.
        std::fs::write(
            mgr.root().join("yaml-plug/plugin.yaml"),
            yaml_manifest_text("yaml-plug", "1.0.0", b"v1", "Tampered plugin"),
        )
        .unwrap();
        assert!(matches!(
            mgr.verify("yaml-plug").unwrap_err(),
            HermesError::Security(_)
        ));

        // A rogue `plugin.json` dropped next to the active `plugin.yaml` fails closed instead
        // of silently switching the active manifest.
        std::fs::write(mgr.root().join("yaml-plug/plugin.yaml"), &pinned_yaml).unwrap();
        assert!(mgr.verify("yaml-plug").is_ok());
        let mut rogue = load_manifest_from_dir(&yaml_src).unwrap();
        rogue.description = "Rogue sibling manifest".to_owned();
        std::fs::write(
            mgr.root().join("yaml-plug/plugin.json"),
            serde_json::to_vec_pretty(&rogue).unwrap(),
        )
        .unwrap();
        assert!(matches!(
            mgr.verify("yaml-plug").unwrap_err(),
            HermesError::Validation(_)
        ));
        assert_eq!(mgr.discover().unwrap().len(), 0);

        // Replacing the `plugin.yaml` outright with a `plugin.json` is caught by the pinned
        // manifest filename instead of switching the active manifest.
        std::fs::remove_file(mgr.root().join("yaml-plug/plugin.json")).unwrap();
        std::fs::remove_file(mgr.root().join("yaml-plug/plugin.yaml")).unwrap();
        std::fs::write(
            mgr.root().join("yaml-plug/plugin.json"),
            serde_json::to_vec_pretty(&rogue).unwrap(),
        )
        .unwrap();
        let swap_error = mgr.verify("yaml-plug").unwrap_err();
        assert!(
            matches!(&swap_error, HermesError::Security(message)
                if message.contains("active manifest file")),
            "{swap_error:?}"
        );

        // The same digest pin protects `plugin.json` plugins against metadata edits.
        let json_src = dir.path().join("json-src");
        write_valid_plugin(&json_src, "json-plug", "1.0.0", b"j1");
        assert!(mgr.install(&json_src).unwrap().enabled);
        let mut json_manifest = load_manifest_from_dir(&json_src).unwrap();
        json_manifest.description = "Tampered plugin".to_owned();
        std::fs::write(
            mgr.root().join("json-plug/plugin.json"),
            serde_json::to_vec_pretty(&json_manifest).unwrap(),
        )
        .unwrap();
        assert!(matches!(
            mgr.verify("json-plug").unwrap_err(),
            HermesError::Security(_)
        ));
    }

    #[test]
    fn lockfiles_without_manifest_pins_remain_verifiable() {
        let dir = tempdir().unwrap();
        let src = dir.path().join("src");
        write_valid_plugin(&src, "demo", "1.0.0", b"v1");

        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        mgr.install(&src).unwrap();

        // A lockfile whose entries lack the optional manifest pins stays readable.
        let mut lock_value =
            serde_json::to_value(PluginLockFile::load(&mgr.lock_path()).unwrap()).unwrap();
        for entry in lock_value["plugins"].as_object_mut().unwrap().values_mut() {
            let entry = entry.as_object_mut().unwrap();
            entry.remove("manifest_file");
            entry.remove("manifest_sha256");
        }
        std::fs::write(
            mgr.lock_path(),
            serde_json::to_vec_pretty(&lock_value).unwrap(),
        )
        .unwrap();

        let lock = PluginLockFile::load(&mgr.lock_path()).unwrap();
        assert_eq!(lock.plugins["demo"].manifest_file, None);
        assert_eq!(lock.plugins["demo"].manifest_sha256, None);
        assert!(mgr.verify("demo").is_ok());
    }

    #[test]
    fn lockfile_load_rejects_invalid_schema_version_and_inconsistent_keys() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("plugins.lock.json");

        for bad_version in [0_u32, 2_u32] {
            std::fs::write(
                &path,
                serde_json::to_vec(&serde_json::json!({
                    "schema_version": bad_version,
                    "plugins": {}
                }))
                .unwrap(),
            )
            .unwrap();
            let err = PluginLockFile::load(&path).unwrap_err();
            assert!(
                matches!(&err, HermesError::Security(message) if message.contains("schema version")),
                "unexpected error for schema_version {bad_version}: {err}"
            );
        }

        // Omitting schema_version remains backwards compatible with schema version 1.
        std::fs::write(&path, br#"{"plugins":{}}"#).unwrap();
        assert_eq!(
            PluginLockFile::load(&path).unwrap().schema_version,
            PLUGIN_LOCK_SCHEMA_VERSION
        );

        // A map key that diverges from entry.name is rejected.
        std::fs::write(
            &path,
            serde_json::to_vec(&serde_json::json!({
                "schema_version": 1,
                "plugins": {
                    "locked-name": {
                        "name": "different-name",
                        "version": "1.0.0",
                        "entry": "entry.wasm",
                        "sha256": "a".repeat(64),
                        "capabilities": ["tools"],
                        "enabled": true,
                        "installed_at": "2026-01-01T00:00:00Z"
                    }
                }
            }))
            .unwrap(),
        )
        .unwrap();
        assert!(matches!(
            PluginLockFile::load(&path).unwrap_err(),
            HermesError::Security(_)
        ));

        // Invalid plugin slugs are rejected even when key and entry.name agree.
        std::fs::write(
            &path,
            serde_json::to_vec(&serde_json::json!({
                "schema_version": 1,
                "plugins": {
                    "../escape": {
                        "name": "../escape",
                        "version": "1.0.0",
                        "entry": "entry.wasm",
                        "sha256": "a".repeat(64),
                        "capabilities": ["tools"],
                        "enabled": true,
                        "installed_at": "2026-01-01T00:00:00Z"
                    }
                }
            }))
            .unwrap(),
        )
        .unwrap();
        assert!(matches!(
            PluginLockFile::load(&path).unwrap_err(),
            HermesError::Security(_)
        ));
    }

    #[test]
    fn left_core_records_and_notices_distinguish_core_host_and_shared_channels() {
        assert!(core_ran_platform_record(
            &json!({"config_version": 65}),
            66,
            false
        ));
        assert!(!core_ran_platform_record(
            &json!({"config_version": 66}),
            66,
            false
        ));
        assert!(core_ran_platform_record(
            &json!({"connected": true}),
            66,
            false
        ));
        assert!(!core_ran_platform_record(
            &json!({"error_code": "adapter_unavailable"}),
            66,
            false
        ));
        assert!(!core_ran_platform_record(&json!({}), 66, true));

        let host = json!({"plugins": {"isolation": "host"}});
        let notice = adapter_isolation_notice(&host, "SimpleX Chat", false).unwrap();
        assert!(notice.contains("stays off"));
        assert!(notice.contains("in_process"));
        assert!(
            adapter_isolation_notice(&host, "IRC", true)
                .unwrap()
                .contains("administrator")
        );
        assert!(adapter_isolation_notice(&json!({}), "IRC", false).is_none());
        assert!(!migration_notice_can_deliver(true, true));
        assert!(migration_notice_can_deliver(true, false));
        assert!(migration_notice_can_deliver(false, true));
    }

    #[test]
    fn llm_http_response_hook_policy_is_a_bounded_read_only_observer() {
        let policy =
            plugin_hook_policy(LLM_HTTP_RESPONSE_HOOK).expect("llm_http_response is registered");
        assert_eq!(policy.hook, "llm_http_response");
        assert_eq!(policy.required_capability, PluginCapability::Hooks);
        assert!(policy.read_only_observer);
        assert!(policy.bounded_payload);
        assert!(policy.non_fatal);
        assert!(policy.caller_thread);
        assert_ne!(policy.description, "");

        // Every registered read-only observer stays bounded and non-fatal so a hook
        // can never corrupt or abort the observed LLM call, and every hook runs
        // inline on its caller thread.
        for policy in PLUGIN_HOOK_POLICIES {
            if policy.read_only_observer {
                assert!(policy.bounded_payload, "{policy:?}");
                assert!(policy.non_fatal, "{policy:?}");
            }
            assert!(policy.caller_thread, "{policy:?}");
        }

        // Only registered hooks resolve: upstream hooks not yet ported to Rust must
        // not silently validate.
        assert!(plugin_hook_policy("not-a-hook").is_none());
        assert!(plugin_hook_policy("pre_api_request").is_none());
        assert!(plugin_hook_policy("post_api_request").is_none());
    }

    #[test]
    fn llm_http_response_registration_requires_the_hooks_capability() {
        let tools_only = vec![PluginCapability::Tools];
        let error =
            validate_plugin_hook_registration(LLM_HTTP_RESPONSE_HOOK, &tools_only).unwrap_err();
        assert!(
            matches!(&error, HermesError::Security(message) if message.contains("hooks")),
            "{error:?}"
        );
        let unknown = validate_plugin_hook_registration("not-a-hook", &tools_only).unwrap_err();
        assert!(matches!(unknown, HermesError::Validation(_)));

        validate_plugin_hook_registration(
            LLM_HTTP_RESPONSE_HOOK,
            &[PluginCapability::Tools, PluginCapability::Hooks],
        )
        .unwrap();

        // The guard gates the same registration on its own capability allowlist.
        let hooks_guard = PluginGuard::new([PluginCapability::Hooks]);
        hooks_guard
            .validate_hook_registration(LLM_HTTP_RESPONSE_HOOK, &[PluginCapability::Hooks])
            .unwrap();
        let tools_guard = PluginGuard::new([PluginCapability::Tools]);
        let denied = tools_guard
            .validate_hook_registration(LLM_HTTP_RESPONSE_HOOK, &[PluginCapability::Hooks])
            .unwrap_err();
        assert!(
            matches!(&denied, HermesError::Security(message) if message.contains("does not allow")),
            "{denied:?}"
        );
        let unknown_hook = hooks_guard
            .validate_hook_registration("not-a-hook", &[PluginCapability::Hooks])
            .unwrap_err();
        assert!(matches!(unknown_hook, HermesError::Validation(_)));
    }

    #[test]
    fn llm_http_response_is_in_process_only_for_isolation_parity() {
        audit_plugin_hook_isolation(LLM_HTTP_RESPONSE_HOOK, PluginHookIsolation::InProcess)
            .unwrap();
        for isolation in [PluginHookIsolation::HostProcess, PluginHookIsolation::Shell] {
            let error = audit_plugin_hook_isolation(LLM_HTTP_RESPONSE_HOOK, isolation).unwrap_err();
            assert!(
                matches!(&error, HermesError::Security(message) if message.contains("llm_http_response")),
                "{error:?}"
            );
        }
        let unknown =
            audit_plugin_hook_isolation("not-a-hook", PluginHookIsolation::InProcess).unwrap_err();
        assert!(matches!(unknown, HermesError::Validation(_)));
    }

    // -------------------------------------------------------------------------
    // Plugin catalog entry file-name and reserved-name rules
    // -------------------------------------------------------------------------

    #[test]
    fn plugin_catalog_entry_names_follow_the_upstream_catalog_grammar() {
        let longest = "a".repeat(MAX_PLUGIN_CATALOG_NAME_BYTES);
        let overlong = "a".repeat(MAX_PLUGIN_CATALOG_NAME_BYTES + 1);
        // The catalog grammar is upstream NAME_RE: [a-z0-9_-]{1,64}, so a name may
        // start with `-` or `_`, unlike an installed plugin slug.
        for name in [
            "a",
            "loop-brake",
            "loop_brake",
            "0-official",
            "-leading",
            "_leading",
            longest.as_str(),
        ] {
            assert!(
                validate_plugin_catalog_entry_name(name).is_ok(),
                "catalog name {name:?} must be accepted"
            );
        }
        for name in [
            "",
            overlong.as_str(),
            "Loop-Brake",
            "loop brake",
            "loop.brake",
            "removed\n",
            "pl-ą",
        ] {
            assert!(
                validate_plugin_catalog_entry_name(name).is_err(),
                "catalog name {name:?} must be rejected"
            );
        }
    }

    #[test]
    fn plugin_catalog_entry_file_must_be_named_after_the_entry() {
        // The valid case: the file is exactly `<name>.yaml`.
        assert!(
            validate_plugin_catalog_entry_file_name("loop-brake.yaml", "loop-brake").is_ok(),
            "an entry file named after its entry must pass"
        );

        // A file that differs from its entry - including only in case, extension, or by
        // carrying a path - fails closed, and the error names the file to rename to.
        for file_name in [
            "hermes-loop-brake.yaml",
            "Loop-Brake.yaml",
            "loop-brake.yml",
            "loop-brake",
            "plugin-catalog/loop-brake.yaml",
        ] {
            let outcome = validate_plugin_catalog_entry_file_name(file_name, "loop-brake");
            assert!(
                outcome.is_err(),
                "'{file_name}' must fail the catalog entry file-name check"
            );
            let Err(error) = outcome else {
                return;
            };
            let rendered = error.to_string();
            assert!(
                rendered.contains("must match the entry's name"),
                "{file_name}: {rendered}"
            );
            assert!(
                rendered.contains("rename it to 'loop-brake.yaml'"),
                "{file_name}: {rendered}"
            );
        }
    }

    #[test]
    fn removed_is_a_reserved_plugin_catalog_entry_name() {
        // `removed.yaml` is the removal list, so an entry named `removed` has no file it
        // could live in: whatever file it sits in, the one error says the name is
        // reserved instead of sending the author to that file.
        for file_name in ["example-plugin.yaml", "removed.yaml"] {
            let outcome = validate_plugin_catalog_entry_file_name(file_name, "removed");
            assert!(
                outcome.is_err(),
                "'{file_name}' must not hold an entry named 'removed'"
            );
            let Err(error) = outcome else {
                return;
            };
            let rendered = error.to_string();
            assert!(rendered.contains("reserved"), "{file_name}: {rendered}");
            assert!(rendered.contains("removal list"), "{file_name}: {rendered}");
            assert!(
                !rendered.contains("rename it to"),
                "{file_name}: {rendered}"
            );
        }

        // The removal list itself is not an entry and keeps its name; only that exact
        // file name routes to it, and only `removed` is reserved.
        assert!(is_plugin_catalog_removed_file("removed.yaml"));
        assert!(!is_plugin_catalog_removed_file("removed.yml"));
        assert!(!is_plugin_catalog_removed_file("Removed.yaml"));
        assert!(!is_plugin_catalog_removed_file("example-plugin.yaml"));
        assert!(
            validate_plugin_catalog_entry_file_name("removal.yaml", "removal").is_ok(),
            "only 'removed' is a reserved entry name"
        );
    }

    #[test]
    fn malformed_plugin_catalog_entry_names_get_their_own_error() {
        let overlong = "a".repeat(MAX_PLUGIN_CATALOG_NAME_BYTES + 1);
        // A missing or malformed name has its own error, never a rename instruction.
        for name in ["", "Loop-Brake", "loop brake", overlong.as_str()] {
            let outcome = validate_plugin_catalog_entry_file_name("entry.yaml", name);
            assert!(
                outcome.is_err(),
                "catalog entry name {name:?} must be rejected"
            );
            let Err(error) = outcome else {
                return;
            };
            let rendered = error.to_string();
            assert!(
                rendered.contains("plugin catalog entry name"),
                "{name:?}: {rendered}"
            );
            assert!(!rendered.contains("rename it to"), "{name:?}: {rendered}");
        }
    }

    // -------------------------------------------------------------------------
    // Plugin catalog provenance: repository links, pins and holds
    // -------------------------------------------------------------------------

    #[test]
    fn catalog_same_source_index_normalizes_spelling_and_keeps_the_first_claim() {
        assert_eq!(
            normalize_plugin_catalog_repo("git@GitHub.com:example/plugins.git/"),
            "github.com/example/plugins"
        );
        assert_eq!(
            normalize_plugin_catalog_repo("https://www.GitHub.com/Example/Plugins.git/?ref=main"),
            "github.com/example/plugins"
        );
        assert_eq!(
            normalize_plugin_catalog_repo("example/plugins"),
            "example/plugins"
        );

        let first = catalog_entry(
            "widget",
            "https://github.com/Example/Plugins.git",
            "widget/",
            PIN_ONE,
        );
        let second = catalog_entry("widget-copy", CATALOG_REPO, CATALOG_SUBDIR, PIN_TWO);
        let document = PluginCatalogDocument::new(vec![first, second]);
        assert_eq!(
            document.same_source_index.len(),
            1,
            "one index slot per normalized repository and subdirectory"
        );
        let matched = document
            .same_source("git@github.com:example/plugins.git#/widget/")
            .expect("the first entry claims the normalized source");
        assert_eq!(matched.name, "widget");
        assert!(std::ptr::eq(
            matched,
            document
                .same_source(&repo_link_source())
                .expect("the same source resolves through the index")
        ));
        assert!(
            document
                .same_source("https://github.com/example/plugins#other")
                .is_none()
        );
        assert_eq!(document.entries().len(), 2);

        let skipped = PluginCatalogDocument::new(vec![
            catalog_entry("Bad Name", CATALOG_REPO, CATALOG_SUBDIR, PIN_ONE),
            catalog_entry("empty-repo", "", CATALOG_SUBDIR, PIN_ONE),
            widget_entry(PIN_TWO),
        ]);
        assert!(skipped.entry("Bad Name").is_none());
        assert!(skipped.entry("empty-repo").is_none());
        assert_eq!(
            skipped
                .same_source(&repo_link_source())
                .expect("the valid entry still claims its source")
                .name,
            "widget"
        );
    }

    #[test]
    fn catalog_origin_identity_keeps_non_default_port() {
        assert_eq!(
            normalize_plugin_catalog_repo("https://example.invalid:443/owner/repo"),
            "example.invalid/owner/repo"
        );
        assert_eq!(
            normalize_plugin_catalog_repo("https://example.invalid/owner/repo"),
            "example.invalid/owner/repo"
        );
        assert_eq!(
            normalize_plugin_catalog_repo("https://example.invalid:8443/owner/repo"),
            "example.invalid:8443/owner/repo"
        );

        let default_origin = PluginCatalogDocument::new(vec![catalog_entry(
            "widget",
            "https://example.invalid/owner/repo",
            "",
            PIN_ONE,
        )]);
        assert!(
            default_origin
                .same_source("https://example.invalid:443/owner/repo")
                .is_some()
        );
        assert!(
            default_origin
                .same_source("https://example.invalid:8443/owner/repo")
                .is_none()
        );

        let alternate_origin = PluginCatalogDocument::new(vec![catalog_entry(
            "widget",
            "https://example.invalid:8443/owner/repo",
            "",
            PIN_ONE,
        )]);
        assert!(
            alternate_origin
                .same_source("https://example.invalid/owner/repo")
                .is_none()
        );
    }

    #[test]
    fn pinned_repo_link_install_reads_as_its_entry_and_offers_the_reviewed_pin() {
        let document = widget_document(PIN_ONE);
        let pass = document.pass();
        let entry = document.entry("widget").expect("the catalog entry");
        let claims = PluginCatalogClaims::new();
        let source = repo_link_source();

        let unpinned = install_record(&source, PIN_ONE, false);
        assert!(same_source_link(Some("widget"), &unpinned, pass, &claims).is_none());
        assert!(!held_with_ref(&unpinned, pass, &claims));

        let off_pin = install_record(&source, PIN_TWO, true);
        let link = same_source_link(Some("widget"), &off_pin, pass, &claims)
            .expect("a pinned clone of the entry's own source is that entry");
        assert_eq!(link.name, "widget");
        assert_eq!(link.repo, CATALOG_REPO);
        assert_eq!(link.sha, PIN_TWO);
        assert!(
            link.pin.is_empty(),
            "an off-pin clone is not a reviewed install"
        );
        assert!(catalog_update_available(&link, entry));
        assert!(held_with_ref(&off_pin, pass, &claims));

        let at_pin = install_record(&source, PIN_ONE, true);
        let link = same_source_link(Some("widget"), &at_pin, pass, &claims)
            .expect("the same rule applies at the reviewed pin");
        assert_eq!(link.pin, PIN_ONE);
        assert!(!catalog_update_available(&link, entry));
        assert!(!held_with_ref(&at_pin, pass, &claims));

        let mut empty_revision = at_pin.clone();
        empty_revision.revision.clear();
        assert!(same_source_link(Some("widget"), &empty_revision, pass, &claims).is_none());
        let unrelated = install_record("https://elsewhere.invalid/repo#widget", PIN_ONE, true);
        assert!(same_source_link(Some("widget"), &unrelated, pass, &claims).is_none());
    }

    #[test]
    fn reviewed_pin_keeps_a_repo_link_install_following_the_catalog() {
        let source = repo_link_source();
        let mut record = install_record(&source, PIN_ONE, true);
        let old = widget_document(PIN_ONE);
        assert_eq!(
            reviewed_link_pin(&record, false, old.pass(), None),
            Some(PIN_ONE.to_owned())
        );
        record.reviewed_pin = Some(PIN_ONE.to_owned());

        let moved = widget_document(PIN_TWO);
        let pass = moved.pass();
        let claims = PluginCatalogClaims::new();
        let entry = moved.entry("widget").expect("the moved catalog entry");
        let link = same_source_link(Some("widget"), &record, pass, &claims)
            .expect("the install keeps following the catalog");
        assert_eq!(
            link.pin, PIN_ONE,
            "the installer-recorded reviewed pin survives a catalog move"
        );
        assert!(
            !held_with_ref(&record, pass, &claims),
            "a reviewed install is never held"
        );
        assert!(
            catalog_update_available(&link, entry),
            "the moved pin is offered as an update"
        );

        let mut stale = record.clone();
        stale.reviewed_pin = None;
        assert!(
            held_with_ref(&stale, pass, &claims),
            "without the recorded fact the same install reads as an off-pin hold"
        );
    }

    #[test]
    fn named_installs_record_the_catalog_pin_and_repo_links_record_the_reviewed_fact() {
        let entry = widget_entry(PIN_ONE);
        let at_pin = catalog_block_for_install(&entry, PIN_ONE, None).expect("named install block");
        assert_eq!(at_pin.sha, PIN_ONE);
        assert_eq!(at_pin.pin, PIN_ONE);
        assert!(!catalog_update_available(&at_pin, &entry));

        let off_pin =
            catalog_block_for_install(&entry, PIN_TWO, None).expect("named install block");
        assert_eq!(off_pin.sha, PIN_TWO);
        assert_eq!(off_pin.pin, "");
        assert!(catalog_update_available(&off_pin, &entry));

        let tag_entry = widget_entry(TAG_PIN);
        let tagged = catalog_block_for_install(&tag_entry, PIN_ONE, Some(PIN_ONE))
            .expect("tagged install block");
        assert_eq!(
            tagged.pin, TAG_PIN,
            "an annotated-tag pin records the tag object it verified"
        );
        assert_eq!(tagged.sha, PIN_ONE);
        let mut unnamed = entry.clone();
        unnamed.name.clear();
        assert!(catalog_block_for_install(&unnamed, PIN_ONE, None).is_none());
        assert!(catalog_block_for_install(&entry, "", None).is_none());

        let document = widget_document(PIN_ONE);
        let pass = document.pass();
        let record = install_record(&repo_link_source(), PIN_ONE, true);
        assert_eq!(
            reviewed_link_pin(&record, false, pass, None),
            Some(PIN_ONE.to_owned())
        );
        let off_pin_record = install_record(&repo_link_source(), PIN_TWO, true);
        assert_eq!(reviewed_link_pin(&off_pin_record, false, pass, None), None);
        let unpinned = install_record(&repo_link_source(), PIN_ONE, false);
        assert_eq!(reviewed_link_pin(&unpinned, false, pass, None), None);
        assert_eq!(
            reviewed_link_pin(&record, true, pass, None),
            None,
            "a named install stores its own block"
        );
        let tag_document = widget_document(TAG_PIN);
        let tag_record = install_record(&repo_link_source(), PIN_ONE, true);
        assert_eq!(
            reviewed_link_pin(&tag_record, false, tag_document.pass(), Some(PIN_ONE)),
            Some(TAG_PIN.to_owned())
        );
    }

    #[test]
    fn unattended_updates_hold_unadopted_pinned_repo_links() {
        let document = widget_document(PIN_ONE);
        let pass = document.pass();
        let claims = PluginCatalogClaims::new();
        let source = repo_link_source();

        let off_pin = install_record(&source, PIN_TWO, true);
        assert!(held_with_ref(&off_pin, pass, &claims));
        assert!(!held_with_ref(
            &install_record(&source, PIN_ONE, true),
            pass,
            &claims
        ));
        assert!(!held_with_ref(
            &install_record(&source, PIN_TWO, false),
            pass,
            &claims
        ));

        let mut linked = off_pin.clone();
        linked.catalog = Some(stored_catalog_block("widget", ""));
        assert!(held_with_ref(&linked, pass, &claims));
        linked.catalog = Some(stored_catalog_block("widget", PIN_ONE));
        assert!(!held_with_ref(&linked, pass, &claims));

        let mut legacy = off_pin.clone();
        legacy.catalog_name = Some("widget".to_owned());
        assert!(
            !held_with_ref(&legacy, pass, &claims),
            "a named catalog install is not a repository-link hold"
        );

        let unrelated = install_record("https://elsewhere.invalid/repo#widget", PIN_TWO, true);
        assert!(!held_with_ref(&unrelated, pass, &claims));
    }

    #[test]
    fn read_only_checks_resolve_older_pinned_repo_links_without_writing() {
        let document = widget_document(PIN_ONE);
        let pass = document.pass();
        let claims = PluginCatalogClaims::new();
        let record = install_record(&repo_link_source(), PIN_TWO, true);
        let untouched = record.clone();

        assert_eq!(
            recorded_catalog_name("widget", &record, pass, &claims),
            Some("widget".to_owned())
        );
        assert!(
            read_catalog_provenance(
                "widget",
                &record,
                PluginCatalogLinkMode::StoredOnly,
                pass,
                &claims,
            )
            .is_none()
        );
        let adopted = read_catalog_provenance(
            "widget",
            &record,
            PluginCatalogLinkMode::IncludeComputed,
            pass,
            &claims,
        )
        .expect("the linked view sees the entry");
        assert_eq!(adopted.name, "widget");
        assert_eq!(adopted.pin, "");
        assert_eq!(
            record, untouched,
            "a read-only check never rewrites the record"
        );
        assert!(
            record.catalog.is_none(),
            "a read-only check stores no catalog block"
        );
    }

    #[test]
    fn computed_repo_link_is_opt_in_for_visible_and_update_reads() {
        let document = widget_document(PIN_TWO);
        let pass = document.pass();
        let claims = PluginCatalogClaims::new();
        let record = install_record(&repo_link_source(), PIN_TWO, true);

        assert!(
            read_catalog_provenance(
                "widget",
                &record,
                PluginCatalogLinkMode::StoredOnly,
                pass,
                &claims,
            )
            .is_none(),
            "unattended reuse never sees the computed link"
        );
        let visible = read_catalog_provenance(
            "widget",
            &record,
            PluginCatalogLinkMode::IncludeComputed,
            pass,
            &claims,
        )
        .expect("the visible read includes the computed link");
        assert_eq!(visible.name, "widget");

        let mut named = record.clone();
        named.catalog = Some(stored_catalog_block("widget", PIN_TWO));
        for mode in [
            PluginCatalogLinkMode::StoredOnly,
            PluginCatalogLinkMode::IncludeComputed,
        ] {
            let block = read_catalog_provenance("widget", &named, mode, pass, &claims)
                .expect("a stored block is visible in both modes");
            assert_eq!(block.pin, PIN_TWO);
        }

        let mut legacy = record.clone();
        legacy.catalog_name = Some("widget".to_owned());
        for mode in [
            PluginCatalogLinkMode::StoredOnly,
            PluginCatalogLinkMode::IncludeComputed,
        ] {
            let block = read_catalog_provenance("widget", &legacy, mode, pass, &claims)
                .expect("older records are visible in both modes");
            assert_eq!(
                block.repo, CATALOG_REPO,
                "the legacy block drops the subdirectory"
            );
            assert_eq!(block.tier_or_community(), "community");
            assert_eq!(block.pin, PIN_TWO);
            assert_eq!(block.sha, PIN_TWO);
        }

        let mut unnamed_block = record.clone();
        unnamed_block.catalog = Some(PluginCatalogBlock {
            name: String::new(),
            ..stored_catalog_block("ignored", PIN_TWO)
        });
        assert!(
            read_catalog_provenance(
                "widget",
                &unnamed_block,
                PluginCatalogLinkMode::IncludeComputed,
                pass,
                &claims,
            )
            .is_none(),
            "a block without a name is not an entry identity"
        );
        unnamed_block.catalog_name = Some("widget".to_owned());
        assert_eq!(
            recorded_catalog_name("widget", &unnamed_block, pass, &claims),
            Some("widget".to_owned()),
            "the older top-level field answers when the block has no name"
        );
        assert!(record.catalog.is_none());
    }

    #[test]
    fn a_repo_link_is_linked_only_when_it_is_the_sole_claimant() {
        let document = widget_document(PIN_ONE);
        let pass = document.pass();
        let record = install_record(&repo_link_source(), PIN_TWO, true);
        let mut claims = PluginCatalogClaims::new();
        claims.insert("widget", record.clone(), true);
        assert!(same_source_link(Some("widget"), &record, pass, &claims).is_some());
        assert_eq!(
            recorded_catalog_name("widget", &record, pass, &claims),
            Some("widget".to_owned())
        );

        claims.insert("widget-copy", record.clone(), true);
        assert!(same_source_link(Some("widget"), &record, pass, &claims).is_none());
        assert!(same_source_link(Some("widget-copy"), &record, pass, &claims).is_none());
        assert!(
            recorded_catalog_name("widget", &record, pass, &claims).is_none(),
            "neither unlinked copy claims the entry"
        );

        claims.set_installed("widget-copy", false);
        assert!(
            same_source_link(Some("widget"), &record, pass, &claims).is_some(),
            "a record whose folder is gone claims nothing"
        );

        let mut named = install_record(&repo_link_source(), PIN_ONE, true);
        named.catalog = Some(stored_catalog_block("widget", PIN_ONE));
        claims.insert("widget-named", named, true);
        assert!(
            same_source_link(Some("widget"), &record, pass, &claims).is_none(),
            "a named catalog install owns its entry"
        );
    }

    #[test]
    fn replaced_records_never_receive_a_grafted_catalog_block() {
        let expected = install_record(&repo_link_source(), PIN_TWO, true);
        let block = stored_catalog_block("widget", "");

        let current = expected.clone();
        assert_eq!(
            catalog_migration_block(&expected, &current, &block),
            Some(block.clone())
        );

        let mut replaced_source = expected.clone();
        replaced_source.source = format!("{CATALOG_REPO}#other");
        assert_eq!(
            catalog_migration_block(&expected, &replaced_source, &block),
            None
        );

        let mut replaced_revision = expected.clone();
        replaced_revision.revision = PIN_ONE.to_owned();
        assert_eq!(
            catalog_migration_block(&expected, &replaced_revision, &block),
            None
        );

        let mut replaced_pin_state = expected.clone();
        replaced_pin_state.pinned = false;
        assert_eq!(
            catalog_migration_block(&expected, &replaced_pin_state, &block),
            None
        );

        let mut linked = expected.clone();
        linked.catalog = Some(stored_catalog_block("widget", PIN_ONE));
        assert_eq!(
            catalog_migration_block(&expected, &linked, &block),
            Some(stored_catalog_block("widget", PIN_ONE)),
            "a reader that lost the race answers with the block the winner stored"
        );
        linked.catalog = Some(stored_catalog_block("other", PIN_ONE));
        assert_eq!(catalog_migration_block(&expected, &linked, &block), None);

        let mut unnamed = block.clone();
        unnamed.name.clear();
        assert_eq!(
            catalog_migration_block(&expected, &expected, &unnamed),
            None
        );
    }

    #[test]
    fn one_catalog_read_per_pass_and_nested_passes_reuse_it() {
        let reader = CountingCatalogRead::new(widget_document(PIN_ONE));
        let record = install_record(&repo_link_source(), PIN_TWO, true);
        let claims = PluginCatalogClaims::new();
        let mut linked = 0_usize;

        with_catalog_pass(None, &reader, |pass| {
            for _ in 0..5 {
                if same_source_link(Some("widget"), &record, pass, &claims).is_some() {
                    linked += 1;
                }
            }
            with_catalog_pass(Some(pass), &reader, |nested| {
                assert!(same_source_link(None, &record, nested, &claims).is_some());
                assert_eq!(
                    recorded_catalog_name("widget", &record, nested, &claims),
                    Some("widget".to_owned())
                );
                Ok(())
            })
        })
        .expect("the pass shares one catalog read");

        assert_eq!(linked, 5);
        assert_eq!(
            reader.reads.get(),
            1,
            "every lookup inside the pass reused its one read"
        );

        with_catalog_pass(None, &reader, |pass| {
            assert!(same_source_link(None, &record, pass, &claims).is_some());
            Ok(())
        })
        .expect("a later pass reads the catalog as it is then");
        assert_eq!(
            reader.reads.get(),
            2,
            "reads are scoped to one pass, never process-wide"
        );
    }

    #[test]
    fn the_computed_link_is_rebuilt_from_the_current_catalog_and_never_stored() {
        let record = install_record(&repo_link_source(), PIN_TWO, true);
        let claims = PluginCatalogClaims::new();

        let fallback = PluginCatalogDocument::new(Vec::new());
        assert!(same_source_link(Some("widget"), &record, fallback.pass(), &claims).is_none());

        let live = widget_document(PIN_ONE);
        let link = same_source_link(Some("widget"), &record, live.pass(), &claims)
            .expect("the live catalog answers for the source");
        assert_eq!(link.pin, "");
        assert!(
            record.catalog.is_none(),
            "a fallback-time verdict is never stored"
        );

        let removed = PluginCatalogDocument::new(Vec::new());
        assert!(same_source_link(Some("widget"), &record, removed.pass(), &claims).is_none());
        assert_eq!(
            record,
            install_record(&repo_link_source(), PIN_TWO, true),
            "computing a link never changes the record"
        );
    }

    #[test]
    fn catalog_pins_match_the_commit_or_the_annotated_tag_object() {
        assert!(at_catalog_pin(PIN_ONE, "", PIN_ONE));
        assert!(at_catalog_pin(
            PIN_ONE.to_ascii_uppercase().as_str(),
            "",
            PIN_ONE
        ));
        assert!(!at_catalog_pin(PIN_ONE, "", PIN_TWO));
        assert!(
            at_catalog_pin(PIN_TWO, PIN_ONE, PIN_ONE),
            "the pin may be the tag object the installer verified"
        );
        assert!(!at_catalog_pin(PIN_TWO, "", PIN_ONE));
        assert!(!at_catalog_pin(PIN_ONE, "", ""));
        assert!(!at_catalog_pin("", "", ""));
    }

    #[test]
    fn one_same_source_rule_covers_install_adoption_checks_and_holds() {
        let document = widget_document(PIN_ONE);
        let pass = document.pass();
        let entry = document.entry("widget").expect("the catalog entry");
        let claims = PluginCatalogClaims::new();
        let source = repo_link_source();

        let off_pin = install_record(&source, PIN_TWO, true);
        let named_off_pin = catalog_block_for_install(entry, off_pin.revision.as_str(), None)
            .expect("named install block");
        assert_eq!(named_off_pin.pin, "");
        assert_eq!(reviewed_link_pin(&off_pin, false, pass, None), None);
        let adopted = read_catalog_provenance(
            "widget",
            &off_pin,
            PluginCatalogLinkMode::IncludeComputed,
            pass,
            &claims,
        )
        .expect("the pinned link is adopted on read");
        assert_eq!(adopted.pin, "");
        assert_eq!(
            recorded_catalog_name("widget", &off_pin, pass, &claims),
            Some("widget".to_owned())
        );
        assert!(held_with_ref(&off_pin, pass, &claims));

        let at_pin = install_record(&source, PIN_ONE, true);
        let named_at_pin = catalog_block_for_install(entry, at_pin.revision.as_str(), None)
            .expect("named install block");
        assert_eq!(named_at_pin.pin, PIN_ONE);
        assert_eq!(
            reviewed_link_pin(&at_pin, false, pass, None),
            Some(PIN_ONE.to_owned())
        );
        let adopted = read_catalog_provenance(
            "widget",
            &at_pin,
            PluginCatalogLinkMode::IncludeComputed,
            pass,
            &claims,
        )
        .expect("the pinned link is adopted on read");
        assert_eq!(adopted.pin, PIN_ONE);
        assert_eq!(
            recorded_catalog_name("widget", &at_pin, pass, &claims),
            Some("widget".to_owned())
        );
        assert!(!held_with_ref(&at_pin, pass, &claims));
    }

    // -------------------------------------------------------------------------
    // Lazy sweep coordination
    // -------------------------------------------------------------------------

    /// Polls `predicate` (with yields, never sleeps) until it holds; fails the test after 10 s.
    fn wait_until(message: &str, predicate: impl Fn() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !predicate() {
            assert!(Instant::now() < deadline, "{message}");
            thread::yield_now();
        }
    }

    fn wait_for_waiter(coordinator: &PluginSweepCoordinator) {
        wait_until("the delivery never parked on the in-flight sweep", || {
            coordinator.waiting_deliveries() > 0 || coordinator.wait_abandoned()
        });
    }

    /// Wakes every parked delivery without settling the sweep, like a spurious wakeup or a
    /// chained notification from an unsuccessful sweep.
    fn nudge_parked_deliveries(coordinator: &PluginSweepCoordinator) {
        coordinator.inner.settled.notify_all();
    }

    fn run_with_deadline<T, F>(message: &str, operation: F) -> T
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        let (sender, receiver) = mpsc::channel();
        let worker = thread::spawn(move || {
            let result = operation();
            let _ = sender.send(result);
        });
        let result = receiver
            .recv_timeout(Duration::from_secs(10))
            .unwrap_or_else(|error| panic!("{message}: {error}"));
        worker.join().unwrap();
        result
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn default_wait_budget_and_safe_mode_env_contract_are_stable() {
        assert_eq!(HERMES_SAFE_MODE_ENV, "HERMES_SAFE_MODE");
        assert_eq!(DEFAULT_SWEEP_WAIT_TIMEOUT, Duration::from_secs(5));
        assert!(DEFAULT_SWEEP_WAIT_TIMEOUT < Duration::from_secs(10));

        let coordinator = PluginSweepCoordinator::with_options(false, DEFAULT_SWEEP_WAIT_TIMEOUT);
        assert_eq!(coordinator.wait_timeout(), DEFAULT_SWEEP_WAIT_TIMEOUT);
        assert!(!coordinator.safe_mode());
        assert!(!coordinator.sweep_finished());
        assert!(!coordinator.wait_abandoned());
        assert!(!coordinator.in_flight());
        assert_eq!(coordinator.waiting_deliveries(), 0);
        assert_eq!(
            PluginSweepCoordinator::default().wait_timeout(),
            DEFAULT_SWEEP_WAIT_TIMEOUT
        );

        assert_send_sync::<PluginSweepCoordinator>();
    }

    #[test]
    fn wait_budgets_above_the_cap_are_clamped_to_it() {
        assert_eq!(MAX_SWEEP_WAIT_TIMEOUT, Duration::from_secs(3600));
        assert!(MAX_SWEEP_WAIT_TIMEOUT > DEFAULT_SWEEP_WAIT_TIMEOUT);

        let by_constructor = PluginSweepCoordinator::with_options(false, Duration::MAX);
        assert_eq!(by_constructor.wait_timeout(), MAX_SWEEP_WAIT_TIMEOUT);

        let by_setter = PluginSweepCoordinator::with_options(false, Duration::from_secs(1));
        by_setter.set_wait_timeout(Duration::MAX);
        assert_eq!(by_setter.wait_timeout(), MAX_SWEEP_WAIT_TIMEOUT);

        let by_builder = PluginSweepCoordinator::with_options(false, Duration::from_secs(1))
            .with_wait_timeout(Duration::MAX);
        assert_eq!(by_builder.wait_timeout(), MAX_SWEEP_WAIT_TIMEOUT);

        // Budgets at or below the cap pass through unchanged.
        let at_cap = PluginSweepCoordinator::with_options(false, MAX_SWEEP_WAIT_TIMEOUT);
        assert_eq!(at_cap.wait_timeout(), MAX_SWEEP_WAIT_TIMEOUT);
        let zero = PluginSweepCoordinator::with_options(false, Duration::ZERO);
        assert_eq!(zero.wait_timeout(), Duration::ZERO);
    }

    #[test]
    fn safe_mode_env_flag_accepts_the_shared_truthy_strings() {
        for value in ["1", "true", "TRUE", " yes ", "On"] {
            assert!(env_flag_enabled(value), "{value:?}");
        }
        for value in ["", "0", "false", "no", "off", "2", "truthy"] {
            assert!(!env_flag_enabled(value), "{value:?}");
        }
    }

    #[test]
    fn delivery_waits_for_an_in_flight_first_sweep_then_sees_its_hooks() {
        let coordinator = PluginSweepCoordinator::with_options(false, Duration::from_secs(60));
        let started = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let sweeps = Arc::new(AtomicUsize::new(0));
        let registered = Arc::new(AtomicBool::new(false));

        let sweeper = {
            let coordinator = coordinator.clone();
            let started = Arc::clone(&started);
            let release = Arc::clone(&release);
            let sweeps = Arc::clone(&sweeps);
            let registered = Arc::clone(&registered);
            thread::spawn(move || {
                coordinator.prepare_delivery(|| {
                    sweeps.fetch_add(1, Ordering::SeqCst);
                    started.wait();
                    release.wait();
                    registered.store(true, Ordering::SeqCst);
                    Ok(())
                })
            })
        };

        started.wait();
        assert!(coordinator.in_flight());

        let waiter = {
            let coordinator = coordinator.clone();
            let sweeps = Arc::clone(&sweeps);
            let registered = Arc::clone(&registered);
            thread::spawn(move || {
                let result = coordinator.prepare_delivery(|| -> HermesResult<()> {
                    sweeps.fetch_add(1, Ordering::SeqCst);
                    panic!("a delivery must wait for the in-flight first sweep");
                });
                (result, registered.load(Ordering::SeqCst))
            })
        };

        wait_for_waiter(&coordinator);
        assert!(!registered.load(Ordering::SeqCst));
        release.wait();

        sweeper.join().unwrap().unwrap();
        let (waited_result, saw_registered) = waiter.join().unwrap();
        waited_result.unwrap();
        assert!(saw_registered);
        assert_eq!(sweeps.load(Ordering::SeqCst), 1);
        assert!(coordinator.sweep_finished());
    }

    #[test]
    fn safe_mode_marks_the_sweep_finished_and_never_runs_discovery() {
        let coordinator = PluginSweepCoordinator::with_options(true, Duration::from_secs(60));
        assert!(coordinator.safe_mode());
        assert!(coordinator.sweep_finished());
        assert!(!coordinator.in_flight());

        let sweeps = Arc::new(AtomicUsize::new(0));
        for _ in 0..8 {
            let sweeps = Arc::clone(&sweeps);
            coordinator
                .prepare_delivery(move || {
                    sweeps.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                })
                .unwrap();
        }
        coordinator
            .run_sweep(|| {
                sweeps.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })
            .unwrap();
        assert_eq!(sweeps.load(Ordering::SeqCst), 0);
        assert!(!coordinator.wait_abandoned());
        assert_eq!(coordinator.waiting_deliveries(), 0);
    }

    #[test]
    fn a_timed_out_wait_abandons_only_the_manager_that_timed_out() {
        let short_timeout = Duration::from_millis(100);
        let timed_out_manager = PluginSweepCoordinator::with_options(false, short_timeout);
        let patient_manager = PluginSweepCoordinator::with_options(false, Duration::from_secs(60));
        assert_eq!(timed_out_manager.wait_timeout(), short_timeout);

        let a_started = Arc::new(Barrier::new(2));
        let a_release = Arc::new(Barrier::new(2));
        let a_sweeps = Arc::new(AtomicUsize::new(0));
        let a_sweeper = {
            let coordinator = timed_out_manager.clone();
            let started = Arc::clone(&a_started);
            let release = Arc::clone(&a_release);
            let sweeps = Arc::clone(&a_sweeps);
            thread::spawn(move || {
                coordinator.prepare_delivery(|| {
                    sweeps.fetch_add(1, Ordering::SeqCst);
                    started.wait();
                    release.wait();
                    Ok(())
                })
            })
        };
        a_started.wait();

        let a_waiter = {
            let coordinator = timed_out_manager.clone();
            thread::spawn(move || {
                coordinator.prepare_delivery(|| -> HermesResult<()> {
                    panic!("the timed-out manager must not run a fallback sweep");
                })
            })
        };
        wait_for_waiter(&timed_out_manager);
        a_waiter.join().unwrap().unwrap();
        assert!(timed_out_manager.wait_abandoned());
        assert!(!timed_out_manager.sweep_finished());
        assert_eq!(timed_out_manager.waiting_deliveries(), 0);

        let b_started = Arc::new(Barrier::new(2));
        let b_release = Arc::new(Barrier::new(2));
        let b_registered = Arc::new(AtomicBool::new(false));
        let b_sweeper = {
            let coordinator = patient_manager.clone();
            let started = Arc::clone(&b_started);
            let release = Arc::clone(&b_release);
            let registered = Arc::clone(&b_registered);
            thread::spawn(move || {
                coordinator.prepare_delivery(|| {
                    started.wait();
                    release.wait();
                    registered.store(true, Ordering::SeqCst);
                    Ok(())
                })
            })
        };
        b_started.wait();

        let b_waiter = {
            let coordinator = patient_manager.clone();
            let registered = Arc::clone(&b_registered);
            thread::spawn(move || {
                let result = coordinator.prepare_delivery(|| -> HermesResult<()> {
                    panic!("a patient manager must not run a fallback sweep");
                });
                (result, registered.load(Ordering::SeqCst))
            })
        };
        wait_for_waiter(&patient_manager);
        assert!(!patient_manager.wait_abandoned());
        b_release.wait();
        let (b_result, b_saw_registered) = b_waiter.join().unwrap();
        b_result.unwrap();
        assert!(b_saw_registered);
        b_sweeper.join().unwrap().unwrap();
        assert!(!patient_manager.wait_abandoned());
        assert!(patient_manager.sweep_finished());

        timed_out_manager.set_wait_timeout(Duration::from_secs(600));
        let later = run_with_deadline(
            "a delivery on the abandoned manager waited on the stalled sweep again",
            {
                let coordinator = timed_out_manager.clone();
                move || {
                    coordinator.prepare_delivery(|| -> HermesResult<()> {
                        panic!("an abandoned manager must not run a fallback sweep");
                    })
                }
            },
        );
        later.unwrap();
        assert_eq!(a_sweeps.load(Ordering::SeqCst), 1);

        a_release.wait();
        a_sweeper.join().unwrap().unwrap();
        assert!(timed_out_manager.sweep_finished());
    }

    #[test]
    fn repeated_wakeups_do_not_reset_the_wait_budget() {
        // The delivery's 60 s wait budget runs on an injected fake clock (`t0` plus
        // `offset_secs`), so it elapses only when this test advances the offset - never
        // through real wall-clock time. Every condvar park is bounded by the fake
        // remaining budget (30 s or 60 s of real time), far beyond this test's lifetime,
        // so the real condvar wait can only end by a nudge: abandoning can only come from
        // the delivery spending its single deadline, and a per-wakeup budget reset would
        // re-park it for a fresh 60 s and never deliver within the failure bound below.
        let t0 = Instant::now();
        let offset_secs = Arc::new(AtomicU64::new(0));
        let last_read_offset = Arc::new(AtomicU64::new(0));
        let wait_budget = Duration::from_secs(60);
        let coordinator = PluginSweepCoordinator::with_options(false, wait_budget);
        assert_eq!(coordinator.wait_timeout(), wait_budget);

        let started = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let sweeper = {
            let coordinator = coordinator.clone();
            let started = Arc::clone(&started);
            let release = Arc::clone(&release);
            thread::spawn(move || {
                coordinator.prepare_delivery(|| {
                    started.wait();
                    release.wait();
                    Ok(())
                })
            })
        };
        started.wait();
        assert!(coordinator.in_flight());

        let (delivered, mailbox) = mpsc::channel();
        let waiter = {
            let coordinator = coordinator.clone();
            let offset_secs = Arc::clone(&offset_secs);
            let last_read_offset = Arc::clone(&last_read_offset);
            thread::spawn(move || {
                let result = coordinator.inner.prepare_delivery_with_clock(
                    || -> HermesResult<()> {
                        panic!("a woken delivery must re-park behind the stalled sweep");
                    },
                    move || {
                        let offset = offset_secs.load(Ordering::Acquire);
                        last_read_offset.store(offset, Ordering::Release);
                        t0 + Duration::from_secs(offset)
                    },
                );
                delivered.send(result).unwrap();
            })
        };
        wait_for_waiter(&coordinator);
        assert_eq!(coordinator.waiting_deliveries(), 1);
        assert_eq!(last_read_offset.load(Ordering::Acquire), 0);
        assert!(!coordinator.wait_abandoned());

        // First wakeup at half the budget: the woken delivery must keep what is left of
        // its single deadline (30 fake seconds, not a fresh 60) and re-park. Waiting for
        // the clock to be read at offset 30 proves the wakeup was observed; waiting for
        // the re-park afterwards (the parked counter drops before the read) proves the
        // delivery stayed parked rather than returning.
        offset_secs.store(30, Ordering::Release);
        nudge_parked_deliveries(&coordinator);
        wait_until(
            "the parked delivery never observed the mid-budget wakeup",
            || last_read_offset.load(Ordering::Acquire) >= 30,
        );
        wait_for_waiter(&coordinator);
        assert_eq!(coordinator.waiting_deliveries(), 1);
        assert!(!coordinator.wait_abandoned());

        // Second wakeup at the full budget: the single deadline has nothing left, so the
        // delivery must abandon immediately - it may never really wait 60 seconds. The
        // 10 s bound only converts a budget-resetting regression (fresh 60 s re-park, so
        // no result before then) into a test failure; the pass path needs no real time.
        offset_secs.store(60, Ordering::Release);
        nudge_parked_deliveries(&coordinator);
        let result = mailbox
            .recv_timeout(Duration::from_secs(10))
            .expect("the delivery never abandoned the stalled sweep");
        waiter.join().unwrap();

        result.unwrap();
        assert!(coordinator.wait_abandoned());
        assert!(!coordinator.sweep_finished());
        assert_eq!(coordinator.waiting_deliveries(), 0);
        assert_eq!(last_read_offset.load(Ordering::Acquire), 60);

        release.wait();
        sweeper.join().unwrap().unwrap();
        assert!(coordinator.sweep_finished());
    }

    #[test]
    fn a_failed_first_sweep_runs_the_waiters_fallback() {
        let coordinator = PluginSweepCoordinator::with_options(false, Duration::from_secs(60));
        let started = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let sweeps = Arc::new(AtomicUsize::new(0));
        let registered = Arc::new(AtomicBool::new(false));

        let sweeper = {
            let coordinator = coordinator.clone();
            let started = Arc::clone(&started);
            let release = Arc::clone(&release);
            let sweeps = Arc::clone(&sweeps);
            thread::spawn(move || {
                coordinator.prepare_delivery(|| {
                    sweeps.fetch_add(1, Ordering::SeqCst);
                    started.wait();
                    release.wait();
                    Err(HermesError::Validation("first sweep failed".to_owned()))
                })
            })
        };
        started.wait();

        let waiter = {
            let coordinator = coordinator.clone();
            let sweeps = Arc::clone(&sweeps);
            let registered = Arc::clone(&registered);
            thread::spawn(move || {
                let result = coordinator.prepare_delivery(|| {
                    sweeps.fetch_add(1, Ordering::SeqCst);
                    registered.store(true, Ordering::SeqCst);
                    Ok(())
                });
                (result, registered.load(Ordering::SeqCst))
            })
        };
        wait_for_waiter(&coordinator);
        release.wait();

        assert!(sweeper.join().unwrap().is_err());
        let (result, saw_registered) = waiter.join().unwrap();
        result.unwrap();
        assert!(saw_registered);
        assert_eq!(sweeps.load(Ordering::SeqCst), 2);
        assert!(coordinator.sweep_finished());
    }

    #[test]
    fn a_panicking_first_sweep_runs_the_waiters_fallback() {
        let coordinator = PluginSweepCoordinator::with_options(false, Duration::from_secs(60));
        let started = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let sweeps = Arc::new(AtomicUsize::new(0));
        let registered = Arc::new(AtomicBool::new(false));

        let sweeper = {
            let coordinator = coordinator.clone();
            let started = Arc::clone(&started);
            let release = Arc::clone(&release);
            let sweeps = Arc::clone(&sweeps);
            thread::spawn(move || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    coordinator.prepare_delivery(|| {
                        sweeps.fetch_add(1, Ordering::SeqCst);
                        started.wait();
                        release.wait();
                        panic!("first sweep panicked");
                    })
                }))
                .is_err()
            })
        };
        started.wait();

        let waiter = {
            let coordinator = coordinator.clone();
            let sweeps = Arc::clone(&sweeps);
            let registered = Arc::clone(&registered);
            thread::spawn(move || {
                let result = coordinator.prepare_delivery(|| {
                    sweeps.fetch_add(1, Ordering::SeqCst);
                    registered.store(true, Ordering::SeqCst);
                    Ok(())
                });
                (result, registered.load(Ordering::SeqCst))
            })
        };
        wait_for_waiter(&coordinator);
        release.wait();

        assert!(sweeper.join().unwrap());
        let (result, saw_registered) = waiter.join().unwrap();
        result.unwrap();
        assert!(saw_registered);
        assert_eq!(sweeps.load(Ordering::SeqCst), 2);
        assert!(coordinator.sweep_finished());
    }

    #[test]
    fn an_abandoned_wait_can_retry_after_the_stalled_sweep_fails() {
        let coordinator = PluginSweepCoordinator::with_options(false, Duration::from_millis(100));
        let started = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let sweeps = Arc::new(AtomicUsize::new(0));
        let registered = Arc::new(AtomicBool::new(false));

        let sweeper = {
            let coordinator = coordinator.clone();
            let started = Arc::clone(&started);
            let release = Arc::clone(&release);
            let sweeps = Arc::clone(&sweeps);
            thread::spawn(move || {
                coordinator.prepare_delivery(|| {
                    sweeps.fetch_add(1, Ordering::SeqCst);
                    started.wait();
                    release.wait();
                    Err(HermesError::Validation("stalled sweep failed".to_owned()))
                })
            })
        };
        started.wait();

        let waiter = {
            let coordinator = coordinator.clone();
            thread::spawn(move || {
                coordinator.prepare_delivery(|| -> HermesResult<()> {
                    panic!("the timed-out delivery must not sweep behind the in-flight sweep");
                })
            })
        };
        wait_for_waiter(&coordinator);
        waiter.join().unwrap().unwrap();
        assert!(coordinator.wait_abandoned());
        assert!(!coordinator.sweep_finished());

        release.wait();
        assert!(sweeper.join().unwrap().is_err());
        assert!(!coordinator.sweep_finished());

        let sweeps_before = sweeps.load(Ordering::SeqCst);
        coordinator
            .prepare_delivery(|| {
                sweeps.fetch_add(1, Ordering::SeqCst);
                registered.store(true, Ordering::SeqCst);
                Ok(())
            })
            .unwrap();
        assert_eq!(sweeps.load(Ordering::SeqCst), sweeps_before + 1);
        assert!(registered.load(Ordering::SeqCst));
        assert!(coordinator.sweep_finished());
    }

    #[test]
    fn an_abandoned_wait_is_reset_when_the_stalled_sweep_exits() {
        let coordinator = PluginSweepCoordinator::with_options(false, Duration::from_millis(100));
        let started = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let sweeps = Arc::new(AtomicUsize::new(0));
        let registered = Arc::new(AtomicBool::new(false));

        let sweeper = {
            let coordinator = coordinator.clone();
            let started = Arc::clone(&started);
            let release = Arc::clone(&release);
            let sweeps = Arc::clone(&sweeps);
            thread::spawn(move || {
                coordinator.prepare_delivery(|| {
                    sweeps.fetch_add(1, Ordering::SeqCst);
                    started.wait();
                    release.wait();
                    Err(HermesError::Validation("first sweep failed".to_owned()))
                })
            })
        };
        started.wait();
        assert!(coordinator.in_flight());

        let waiter = {
            let coordinator = coordinator.clone();
            thread::spawn(move || {
                coordinator.prepare_delivery(|| -> HermesResult<()> {
                    panic!("a delivery must not sweep behind the stalled first sweep");
                })
            })
        };
        wait_for_waiter(&coordinator);
        waiter.join().unwrap().unwrap();
        assert!(coordinator.wait_abandoned());
        assert!(!coordinator.sweep_finished());

        // While the stalled sweep stays in flight, the latch keeps later deliveries from
        // parking behind it again: with a long budget re-parking would outlive the bound.
        coordinator.set_wait_timeout(Duration::from_secs(600));
        let skipped = run_with_deadline("a delivery parked on the stalled sweep again", {
            let coordinator = coordinator.clone();
            move || {
                coordinator.prepare_delivery(|| -> HermesResult<()> {
                    panic!("a delivery must not sweep behind the stalled first sweep");
                })
            }
        });
        skipped.unwrap();

        release.wait();
        assert!(sweeper.join().unwrap().is_err());
        assert!(!coordinator.sweep_finished());
        assert!(!coordinator.wait_abandoned());

        // A recovery sweep claimed after the failed one is waited for like a first sweep:
        // the latch belonged to the failed sweep alone.
        let recovery_started = Arc::new(Barrier::new(2));
        let recovery_release = Arc::new(Barrier::new(2));
        let recovery = {
            let coordinator = coordinator.clone();
            let started = Arc::clone(&recovery_started);
            let release = Arc::clone(&recovery_release);
            let sweeps = Arc::clone(&sweeps);
            let registered = Arc::clone(&registered);
            thread::spawn(move || {
                coordinator.prepare_delivery(|| {
                    sweeps.fetch_add(1, Ordering::SeqCst);
                    started.wait();
                    release.wait();
                    registered.store(true, Ordering::SeqCst);
                    Ok(())
                })
            })
        };
        recovery_started.wait();
        assert!(coordinator.in_flight());

        let follower = {
            let coordinator = coordinator.clone();
            let registered = Arc::clone(&registered);
            thread::spawn(move || {
                let result = coordinator.prepare_delivery(|| -> HermesResult<()> {
                    panic!("a delivery must wait for the recovery sweep instead of skipping it");
                });
                (result, registered.load(Ordering::SeqCst))
            })
        };
        wait_for_waiter(&coordinator);
        assert!(!coordinator.wait_abandoned());

        recovery_release.wait();
        recovery.join().unwrap().unwrap();
        let (result, saw_registered) = follower.join().unwrap();
        result.unwrap();
        assert!(saw_registered);
        assert_eq!(sweeps.load(Ordering::SeqCst), 2);
        assert!(coordinator.sweep_finished());
    }

    #[test]
    fn a_stale_waiter_cannot_abandon_a_fresh_recovery_sweep() {
        let wait_budget = Duration::from_secs(60);
        let coordinator = PluginSweepCoordinator::with_options(false, wait_budget);
        let t0 = Instant::now();
        let offset_secs = Arc::new(AtomicU64::new(0));

        // Hold the slot for sweep A under a generation the waiter will observe.
        {
            let mut state = coordinator.inner.lock_state();
            state.in_flight_thread = Some(thread::current().id());
            state.sweep_generation = 1;
        }

        let (delivered, mailbox) = mpsc::channel();
        let waiter = {
            let coordinator = coordinator.clone();
            let offset_secs = Arc::clone(&offset_secs);
            thread::spawn(move || {
                let result = coordinator.inner.prepare_delivery_with_clock(
                    || -> HermesResult<()> {
                        panic!("a stale delivery must not run a fallback sweep");
                    },
                    move || t0 + Duration::from_secs(offset_secs.load(Ordering::Acquire)),
                );
                delivered.send(result).unwrap();
            })
        };
        wait_for_waiter(&coordinator);
        assert_eq!(coordinator.waiting_deliveries(), 1);
        assert!(!coordinator.wait_abandoned());

        // Sweep A exits without notifying the waiter, then a fresh recovery sweep C
        // claims the slot at a new generation.
        {
            let mut state = coordinator.inner.lock_state();
            state.in_flight_thread = None;
        }
        let recovery_started = Arc::new(Barrier::new(2));
        let recovery_release = Arc::new(Barrier::new(2));
        let recovery = {
            let coordinator = coordinator.clone();
            let started = Arc::clone(&recovery_started);
            let release = Arc::clone(&recovery_release);
            thread::spawn(move || {
                coordinator.prepare_delivery(|| {
                    started.wait();
                    release.wait();
                    Ok(())
                })
            })
        };
        recovery_started.wait();
        assert!(coordinator.in_flight());

        // The waiter's single deadline elapses while recovery sweep C is in flight; the
        // stale waiter must return on the fast path without poisoning C's latch.
        offset_secs.store(wait_budget.as_secs(), Ordering::Release);
        nudge_parked_deliveries(&coordinator);
        let result = mailbox
            .recv_timeout(Duration::from_secs(10))
            .expect("the stale delivery never returned");
        waiter.join().unwrap();
        result.unwrap();
        assert!(!coordinator.wait_abandoned());
        assert!(!coordinator.sweep_finished());

        recovery_release.wait();
        recovery.join().unwrap().unwrap();
        assert!(coordinator.sweep_finished());
    }

    #[test]
    fn run_sweep_with_timeout_reports_a_timeout_behind_a_stalled_sweep() {
        let coordinator = PluginSweepCoordinator::with_options(false, Duration::from_secs(60));
        let started = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let sweeper = {
            let coordinator = coordinator.clone();
            let started = Arc::clone(&started);
            let release = Arc::clone(&release);
            thread::spawn(move || {
                coordinator.prepare_delivery(|| {
                    started.wait();
                    release.wait();
                    Ok(())
                })
            })
        };
        started.wait();

        let runs = Arc::new(AtomicUsize::new(0));
        let result = coordinator.inner.run_sweep_with_timeout(
            {
                let runs = Arc::clone(&runs);
                move || {
                    runs.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                }
            },
            Duration::from_millis(50),
        );
        assert!(matches!(result, Err(HermesError::Timeout(_))), "{result:?}");
        assert_eq!(runs.load(Ordering::SeqCst), 0);
        assert!(coordinator.in_flight());

        release.wait();
        sweeper.join().unwrap().unwrap();
        assert!(coordinator.sweep_finished());
    }

    #[test]
    fn run_sweep_with_timeout_hands_off_when_the_in_flight_sweep_settles() {
        let coordinator = PluginSweepCoordinator::with_options(false, Duration::from_secs(60));
        let started = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let sweeper = {
            let coordinator = coordinator.clone();
            let started = Arc::clone(&started);
            let release = Arc::clone(&release);
            thread::spawn(move || {
                coordinator.prepare_delivery(|| {
                    started.wait();
                    release.wait();
                    Ok(())
                })
            })
        };
        started.wait();

        let runs = Arc::new(AtomicUsize::new(0));
        let recovery = {
            let coordinator = coordinator.clone();
            let runs = Arc::clone(&runs);
            thread::spawn(move || {
                coordinator.inner.run_sweep_with_timeout(
                    || {
                        runs.fetch_add(1, Ordering::SeqCst);
                        Ok(())
                    },
                    Duration::from_secs(5),
                )
            })
        };

        // Settle the in-flight sweep while the force sweep is waiting, so the handoff
        // runs cleanly instead of reporting a timeout.
        release.wait();
        sweeper.join().unwrap().unwrap();
        recovery.join().unwrap().unwrap();
        assert_eq!(runs.load(Ordering::SeqCst), 1);
        assert!(coordinator.sweep_finished());
    }

    #[test]
    fn a_force_reload_after_the_first_sweep_does_not_hold_up_delivery() {
        let coordinator = PluginSweepCoordinator::with_options(false, Duration::from_secs(60));
        coordinator.prepare_delivery(|| Ok(())).unwrap();
        assert!(coordinator.sweep_finished());

        let started = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let forcing = {
            let coordinator = coordinator.clone();
            let started = Arc::clone(&started);
            let release = Arc::clone(&release);
            thread::spawn(move || {
                coordinator.run_sweep(|| {
                    started.wait();
                    release.wait();
                    Ok(())
                })
            })
        };
        started.wait();
        assert!(coordinator.in_flight());

        let deliveries = Arc::new(AtomicUsize::new(0));
        let delivery = run_with_deadline("a delivery waited on a later force reload", {
            let coordinator = coordinator.clone();
            let deliveries = Arc::clone(&deliveries);
            move || {
                coordinator.prepare_delivery(|| {
                    deliveries.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                })
            }
        });
        delivery.unwrap();
        assert_eq!(deliveries.load(Ordering::SeqCst), 0);

        release.wait();
        forcing.join().unwrap().unwrap();
        assert!(coordinator.sweep_finished());
    }

    #[test]
    fn reentrant_calls_on_the_sweeping_thread_do_not_deadlock() {
        let coordinator = PluginSweepCoordinator::with_options(false, Duration::from_secs(60));
        let runs = Arc::new(AtomicUsize::new(0));
        let reentered = run_with_deadline("a re-entrant call deadlocked on the sweeping thread", {
            let coordinator = coordinator.clone();
            let runs = Arc::clone(&runs);
            move || {
                coordinator.prepare_delivery(|| {
                    runs.fetch_add(1, Ordering::SeqCst);
                    coordinator
                        .prepare_delivery(|| -> HermesResult<()> {
                            panic!("a re-entrant delivery must not start a sweep");
                        })
                        .unwrap();
                    coordinator
                        .run_sweep(|| -> HermesResult<()> {
                            panic!("a re-entrant force reload must not start a sweep");
                        })
                        .unwrap();
                    Ok(())
                })
            }
        });
        reentered.unwrap();
        assert_eq!(runs.load(Ordering::SeqCst), 1);
        assert!(coordinator.sweep_finished());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn async_delivery_waits_off_the_tokio_event_loop() {
        let coordinator = PluginSweepCoordinator::with_options(false, Duration::from_secs(1));
        let started = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let sweeps = Arc::new(AtomicUsize::new(0));
        let registered = Arc::new(AtomicBool::new(false));

        let sweeper = {
            let coordinator = coordinator.clone();
            let started = Arc::clone(&started);
            let release = Arc::clone(&release);
            let sweeps = Arc::clone(&sweeps);
            let registered = Arc::clone(&registered);
            thread::spawn(move || {
                coordinator.prepare_delivery(|| {
                    sweeps.fetch_add(1, Ordering::SeqCst);
                    started.wait();
                    release.wait();
                    registered.store(true, Ordering::SeqCst);
                    Ok(())
                })
            })
        };
        started.wait();

        let ticks = Arc::new(AtomicUsize::new(0));
        let ticker = tokio::spawn({
            let ticks = Arc::clone(&ticks);
            async move {
                loop {
                    tokio::task::yield_now().await;
                    ticks.fetch_add(1, Ordering::SeqCst);
                }
            }
        });

        let fallback_runs = Arc::new(AtomicUsize::new(0));
        let result = coordinator
            .await_sweep_for_delivery({
                let fallback_runs = Arc::clone(&fallback_runs);
                move || {
                    fallback_runs.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                }
            })
            .await;
        let turns = ticks.load(Ordering::SeqCst);
        ticker.abort();

        assert!(result.is_ok());
        assert_eq!(fallback_runs.load(Ordering::SeqCst), 0);
        assert!(coordinator.wait_abandoned());
        assert_eq!(coordinator.waiting_deliveries(), 0);
        assert!(
            turns > 100,
            "the event loop only got {turns} turns while the async delivery waited"
        );

        release.wait();
        sweeper.join().unwrap().unwrap();
        assert!(registered.load(Ordering::SeqCst));
        assert!(coordinator.sweep_finished());
    }

    fn locale_catalog(lang: &str, surface: &str, entries: &[(&str, &str)]) -> PluginLocaleCatalog {
        PluginLocaleCatalog {
            lang: lang.to_owned(),
            surface: surface.to_owned(),
            endonym: None,
            rtl: false,
            entries: entries
                .iter()
                .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
                .collect(),
        }
    }

    #[test]
    fn hosted_locale_path_calls_are_rejected_across_the_boundary_fail_closed() {
        let mut registry = PluginLocaleRegistry::new();

        // A hosted plugin that skips the ctx it was handed can name any file of the host's,
        // wherever it points: nothing is opened and every call is refused at the boundary.
        let calls = [
            (
                "register_locale",
                HostedPluginLocaleCall::RegisterLocalePath {
                    lang: "pl".to_owned(),
                    path: PathBuf::from("/etc/passwd"),
                },
            ),
            (
                "register_locale",
                HostedPluginLocaleCall::RegisterLocalePath {
                    lang: "pl".to_owned(),
                    path: PathBuf::from("../outside/pl.yaml"),
                },
            ),
            (
                "register_locale_dir",
                HostedPluginLocaleCall::RegisterLocaleDir {
                    path: PathBuf::from("/etc/passwd"),
                },
            ),
            (
                "register_locale_dir",
                HostedPluginLocaleCall::RegisterLocaleDir {
                    path: PathBuf::from("../outside"),
                },
            ),
        ];
        for (method, call) in calls {
            let err = dispatch_hosted_plugin_locale_call(&mut registry, call).unwrap_err();
            assert!(
                matches!(&err, HermesError::Security(message)
                    if message.contains(method) && message.contains("across the plugin host boundary")),
                "{err}"
            );
            assert!(registry.is_empty());
        }

        // Even a path that really is the plugin's own file is refused across the boundary:
        // the plugin host reads those, not the registering process.
        let dir = tempdir().unwrap();
        let own = dir.path().join("ownpack");
        std::fs::create_dir_all(&own).unwrap();
        std::fs::write(own.join("pl.yaml"), "approval:\n  denied: Odrzucono\n").unwrap();
        let err = dispatch_hosted_plugin_locale_call(
            &mut registry,
            HostedPluginLocaleCall::RegisterLocalePath {
                lang: "pl".to_owned(),
                path: own.join("pl.yaml"),
            },
        )
        .unwrap_err();
        assert!(
            matches!(&err, HermesError::Security(message)
                if message.contains("across the plugin host boundary")),
            "{err}"
        );
        assert!(registry.is_empty());

        // A symlinked file is refused the same way, without ever reading its target.
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let secret = dir.path().join("secret.yaml");
            std::fs::write(&secret, "approval:\n  denied: never published\n").unwrap();
            let link = dir.path().join("pl.yaml");
            symlink(&secret, &link).unwrap();
            for call in [
                HostedPluginLocaleCall::RegisterLocalePath {
                    lang: "pl".to_owned(),
                    path: link.clone(),
                },
                HostedPluginLocaleCall::RegisterLocaleDir { path: link.clone() },
            ] {
                let err = dispatch_hosted_plugin_locale_call(&mut registry, call).unwrap_err();
                assert!(
                    matches!(&err, HermesError::Security(message)
                        if message.contains("across the plugin host boundary")),
                    "{err}"
                );
            }
            assert!(registry.is_empty());
        }
    }

    #[test]
    fn hosted_locale_confined_load_and_catalog_transfer_are_accepted() {
        let dir = tempdir().unwrap();
        let root = dir.path().join("plugin-root");
        let locales = root.join("locales");
        std::fs::create_dir_all(&locales).unwrap();
        std::fs::write(
            locales.join("pl.yaml"),
            "approval:\n  denied: Odrzucono\nstatus:\n  ready: Gotowy\n",
        )
        .unwrap();

        // The confined-side read happens inside the plugin's own root...
        let catalog = load_hosted_locale_catalog(
            &root,
            "pl",
            "core",
            "locales/pl.yaml",
            Some("polski"),
            false,
        )
        .unwrap();
        assert_eq!(catalog.lang, "pl");
        assert_eq!(catalog.endonym.as_deref(), Some("polski"));
        assert_eq!(
            catalog.entries.get("approval.denied").map(String::as_str),
            Some("Odrzucono")
        );

        // ...then only the in-memory catalog crosses the boundary and is registered.
        let mut registry = PluginLocaleRegistry::new();
        let handle = register_hosted_locale_catalog(&mut registry, catalog).unwrap();
        assert_eq!(
            (handle.lang.as_str(), handle.surface.as_str()),
            ("pl", "core")
        );
        assert_eq!(
            registry
                .layer("pl", "core")
                .get("approval.denied")
                .map(String::as_str),
            Some("Odrzucono")
        );

        // A surface layer registers beside the core one, and a later layer for the same
        // pair overrides per key while the earlier one fills the rest.
        std::fs::write(locales.join("pl.tui.yaml"), "status:\n  ready: Gotowe\n").unwrap();
        let tui =
            load_hosted_locale_catalog(&root, "pl", "tui", "locales/pl.tui.yaml", None, false)
                .unwrap();
        register_hosted_locale_catalog(&mut registry, tui).unwrap();
        assert!(registry.layer("pl", "tui").contains_key("status.ready"));
        assert!(!registry.layer("pl", "tui").contains_key("approval.denied"));
        let handle = register_hosted_locale_catalog(
            &mut registry,
            locale_catalog("pl", "core", &[("approval.denied", "Odrzucono ponownie")]),
        )
        .unwrap();
        assert!(handle.token > 0);
        assert_eq!(
            registry
                .layer("pl", "core")
                .get("approval.denied")
                .map(String::as_str),
            Some("Odrzucono ponownie")
        );
        assert_eq!(
            registry
                .layer("pl", "core")
                .get("status.ready")
                .map(String::as_str),
            Some("Gotowy")
        );
        assert_eq!(registry.len(), 3);
        assert!(registry.languages().contains("pl"));
    }

    #[test]
    fn hosted_locale_confined_load_enforces_bounds_and_hygiene_fail_closed() {
        let dir = tempdir().unwrap();
        let root = dir.path().join("plugin-root");
        let locales = root.join("locales");
        std::fs::create_dir_all(&locales).unwrap();
        std::fs::write(locales.join("pl.yaml"), "approval:\n  denied: Odrzucono\n").unwrap();
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(
            outside.join("pl.yaml"),
            "approval:\n  denied: never the plugin's file\n",
        )
        .unwrap();

        // Path hygiene: a traversal or absolute path never reaches an open, wherever it
        // points.
        for path in ["../outside/pl.yaml", "/etc/passwd"] {
            let err =
                load_hosted_locale_catalog(&root, "pl", "core", path, None, false).unwrap_err();
            assert!(matches!(err, HermesError::Security(_)), "{path}: {err}");
        }

        // File size bound (256 KiB).
        let big = format!("value: {}\n", "a".repeat(MAX_PLUGIN_LOCALE_FILE_BYTES));
        std::fs::write(locales.join("big.yaml"), big).unwrap();
        let err = load_hosted_locale_catalog(&root, "pl", "core", "locales/big.yaml", None, false)
            .unwrap_err();
        assert!(matches!(err, HermesError::Security(_)), "{err}");

        // Entry count bound (500).
        let mut many = String::new();
        for index in 0..=MAX_PLUGIN_LOCALE_ENTRIES {
            let _ = std::fmt::Write::write_fmt(&mut many, format_args!("k{index}: v{index}\n"));
        }
        std::fs::write(locales.join("many.yaml"), many).unwrap();
        let err = load_hosted_locale_catalog(&root, "pl", "core", "locales/many.yaml", None, false)
            .unwrap_err();
        assert!(matches!(err, HermesError::Security(_)), "{err}");

        // Nesting depth bound.
        let deep = format!(
            "key: {}1{}\n",
            "{a: ".repeat(super::MAX_PLUGIN_LOCALE_DEPTH + 4),
            "}".repeat(super::MAX_PLUGIN_LOCALE_DEPTH + 4)
        );
        std::fs::write(locales.join("deep.yaml"), deep).unwrap();
        let err = load_hosted_locale_catalog(&root, "pl", "core", "locales/deep.yaml", None, false)
            .unwrap_err();
        assert!(matches!(err, HermesError::Security(_)), "{err}");

        // YAML anchors, aliases, and merge keys never reach the parser.
        std::fs::write(
            locales.join("alias.yaml"),
            "base: &b\n  denied: nope\nmerged:\n  <<: *b\n",
        )
        .unwrap();
        let err =
            load_hosted_locale_catalog(&root, "pl", "core", "locales/alias.yaml", None, false)
                .unwrap_err();
        assert!(matches!(err, HermesError::Security(_)), "{err}");

        // Strict shape: non-text leaves, non-mapping documents, and non-string keys are
        // refused.
        for (name, text) in [
            ("num.yaml", "count: 42\n"),
            ("seq.yaml", "- not\n- a mapping\n"),
            ("null-key.yaml", "null: value\n"),
        ] {
            std::fs::write(locales.join(name), text).unwrap();
            let relative = format!("locales/{name}");
            let err = load_hosted_locale_catalog(&root, "pl", "core", &relative, None, false)
                .unwrap_err();
            assert!(matches!(err, HermesError::Validation(_)), "{name}: {err}");
        }

        // Control characters are sanitized out of every value on the confined side.
        std::fs::write(locales.join("ctrl.yaml"), "banner: \"a\\x07b\\u001bc\"\n").unwrap();
        let catalog =
            load_hosted_locale_catalog(&root, "pl", "core", "locales/ctrl.yaml", None, false)
                .unwrap();
        assert_eq!(
            catalog.entries.get("banner").map(String::as_str),
            Some("abc")
        );

        // Language tags and surfaces are validated before anything is read.
        for lang in ["p", "polski!", "pl-", "pl-verylongsubtag"] {
            let err =
                load_hosted_locale_catalog(&root, lang, "core", "locales/pl.yaml", None, false)
                    .unwrap_err();
            assert!(matches!(err, HermesError::Validation(_)), "{lang}: {err}");
        }
        let err = load_hosted_locale_catalog(&root, "pl", "tiu", "locales/pl.yaml", None, false)
            .unwrap_err();
        assert!(matches!(err, HermesError::Validation(_)), "{err}");

        // A payload that crosses the boundary is revalidated: an unnormalized tag, an
        // unknown surface, a bad key, a value still carrying control characters, or an
        // entry count above the bound all fail closed without touching the registry.
        let mut registry = PluginLocaleRegistry::new();
        let bad_payloads = vec![
            PluginLocaleCatalog {
                lang: "PL".to_owned(),
                ..locale_catalog("pl", "core", &[("k", "v")])
            },
            PluginLocaleCatalog {
                surface: "tiu".to_owned(),
                ..locale_catalog("pl", "core", &[("k", "v")])
            },
            locale_catalog("pl", "core", &[("k", "has\u{7}control")]),
            locale_catalog("pl", "core", &[("bad key", "v")]),
            locale_catalog("pl", "core", &[("a..b", "v")]),
            PluginLocaleCatalog {
                entries: (0..=MAX_PLUGIN_LOCALE_ENTRIES)
                    .map(|index| (format!("k{index}"), format!("v{index}")))
                    .collect(),
                ..locale_catalog("pl", "core", &[])
            },
        ];
        for payload in bad_payloads {
            let err = register_hosted_locale_catalog(&mut registry, payload).unwrap_err();
            assert!(
                matches!(err, HermesError::Validation(_) | HermesError::Security(_)),
                "{err}"
            );
            assert!(registry.is_empty());
        }
    }

    #[cfg(unix)]
    #[test]
    fn hosted_locale_confined_load_refuses_symlinks() {
        use std::os::unix::fs::symlink;

        let dir = tempdir().unwrap();
        let root = dir.path().join("plugin-root");
        let locales = root.join("locales");
        std::fs::create_dir_all(&locales).unwrap();
        let secret = dir.path().join("secret.yaml");
        std::fs::write(&secret, "approval:\n  denied: never the plugin's file\n").unwrap();

        // A locale file that is a symlink is a confinement violation, even one pointing
        // back inside the plugin's own root.
        symlink(locales.join("pl.yaml"), locales.join("in-root.yaml")).unwrap();
        std::fs::write(locales.join("pl.yaml"), "approval:\n  denied: Odrzucono\n").unwrap();
        let err =
            load_hosted_locale_catalog(&root, "pl", "core", "locales/in-root.yaml", None, false)
                .unwrap_err();
        assert!(matches!(err, HermesError::Security(_)), "{err}");

        std::fs::remove_file(locales.join("pl.yaml")).unwrap();
        symlink(&secret, locales.join("pl.yaml")).unwrap();
        let err = load_hosted_locale_catalog(&root, "pl", "core", "locales/pl.yaml", None, false)
            .unwrap_err();
        assert!(matches!(err, HermesError::Security(_)), "{err}");
        let err = load_hosted_locale_dir(&root, "locales", None).unwrap_err();
        assert!(matches!(err, HermesError::Security(_)), "{err}");

        // A symlinked intermediate directory is refused the same way.
        std::fs::remove_file(locales.join("pl.yaml")).unwrap();
        std::fs::remove_file(locales.join("in-root.yaml")).unwrap();
        symlink(&locales, root.join("linked-locales")).unwrap();
        let err =
            load_hosted_locale_catalog(&root, "de", "core", "linked-locales/de.yaml", None, false)
                .unwrap_err();
        assert!(matches!(err, HermesError::Security(_)), "{err}");
        let err = load_hosted_locale_dir(&root, "linked-locales", None).unwrap_err();
        assert!(matches!(err, HermesError::Security(_)), "{err}");
    }

    #[test]
    fn hosted_locale_dir_scan_skips_broken_files_and_ignores_unknown_names() {
        let dir = tempdir().unwrap();
        let root = dir.path().join("plugin-root");
        let locales = root.join("locales");
        std::fs::create_dir_all(&locales).unwrap();
        std::fs::write(locales.join("pl.yaml"), "approval:\n  denied: Odrzucono\n").unwrap();
        std::fs::write(locales.join("de.tui.yaml"), "status:\n  ready: Bereit\n").unwrap();
        // One broken file never disables the rest of the pack.
        std::fs::write(locales.join("fr.yaml"), "- not a mapping\n").unwrap();
        // An unknown surface and a non-locale name are ignored entirely.
        std::fs::write(locales.join("pl.tiu.yaml"), "status:\n  ready: x\n").unwrap();
        std::fs::write(locales.join("README.txt"), "notes\n").unwrap();

        let catalogs = load_hosted_locale_dir(&root, "locales", None).unwrap();
        assert_eq!(catalogs.len(), 2);

        // Only the in-memory catalogs cross the boundary.
        let mut registry = PluginLocaleRegistry::new();
        for catalog in catalogs {
            register_hosted_locale_catalog(&mut registry, catalog).unwrap();
        }
        assert_eq!(
            registry
                .layer("pl", "core")
                .get("approval.denied")
                .map(String::as_str),
            Some("Odrzucono")
        );
        assert_eq!(
            registry
                .layer("de", "tui")
                .get("status.ready")
                .map(String::as_str),
            Some("Bereit")
        );
        assert!(registry.layer("fr", "core").is_empty());
        assert_eq!(registry.languages().len(), 2);

        // A missing directory is an error, not an empty pack.
        let err = load_hosted_locale_dir(&root, "missing", None).unwrap_err();
        assert!(matches!(err, HermesError::Security(_)), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn hosted_locale_refuses_symlinked_plugin_root_behind_separator_spellings() {
        use std::os::unix::fs::symlink;

        let dir = tempdir().unwrap();
        let real_root = dir.path().join("plugin-root");
        let locales = real_root.join("locales");
        std::fs::create_dir_all(&locales).unwrap();
        std::fs::write(locales.join("pl.yaml"), "approval:\n  denied: Odrzucono\n").unwrap();
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(
            outside.join("pl.yaml"),
            "approval:\n  denied: never the plugin's file\n",
        )
        .unwrap();
        symlink(&outside, dir.path().join("linked-root")).unwrap();

        // On Linux, `symlink_metadata("link/")` and `symlink_metadata("link/.")`
        // dereference the link and report the target directory, so a spelling-sensitive
        // check would accept a symlinked root written with a trailing separator or `/.`.
        // Both spellings must be refused fail-closed.
        for spelling in ["linked-root/", "linked-root/."] {
            let root = dir.path().join(spelling);
            let err =
                load_hosted_locale_catalog(&root, "pl", "core", "locales/pl.yaml", None, false)
                    .unwrap_err();
            assert!(matches!(err, HermesError::Security(_)), "{spelling}: {err}");
            let err = load_hosted_locale_dir(&root, "locales", None).unwrap_err();
            assert!(matches!(err, HermesError::Security(_)), "{spelling}: {err}");
        }

        // The same spellings on the real directory still load: only symlinked roots
        // are refused, and a trailing separator is not itself a refusal.
        for spelling in ["plugin-root/", "plugin-root/."] {
            let root = dir.path().join(spelling);
            let catalog =
                load_hosted_locale_catalog(&root, "pl", "core", "locales/pl.yaml", None, false)
                    .unwrap();
            assert_eq!(
                catalog.entries.get("approval.denied").map(String::as_str),
                Some("Odrzucono"),
                "{spelling}"
            );
            let catalogs = load_hosted_locale_dir(&root, "locales", None).unwrap();
            assert_eq!(catalogs.len(), 1, "{spelling}");
        }
    }

    #[test]
    fn hosted_locale_rejects_bidi_and_format_spoofing_characters() {
        let dir = tempdir().unwrap();
        let root = dir.path().join("plugin-root");
        let locales = root.join("locales");
        std::fs::create_dir_all(&locales).unwrap();

        // YAML-loaded values and endonyms have control and bidirectional / format
        // characters stripped, not just C0/C1 controls.
        std::fs::write(locales.join("pl.yaml"), "banner: \"a\\u202Eb\\u2066c\"\n").unwrap();
        let catalog = load_hosted_locale_catalog(
            &root,
            "pl",
            "core",
            "locales/pl.yaml",
            Some("pol\u{202E}ski"),
            false,
        )
        .unwrap();
        assert_eq!(
            catalog.entries.get("banner").map(String::as_str),
            Some("abc")
        );
        assert_eq!(catalog.endonym.as_deref(), Some("polski"));

        // A directly registered catalog is revalidated fail-closed: RLO and LRI in a
        // value, and hostile ESC, BEL, RLO, or LRI in a directly supplied endonym,
        // never reach the registry.
        let mut registry = PluginLocaleRegistry::new();
        let hostile_payloads = vec![
            locale_catalog("pl", "core", &[("k", "RLO\u{202E}value")]),
            locale_catalog("pl", "core", &[("k", "LRI\u{2066}value")]),
            PluginLocaleCatalog {
                endonym: Some("esc\u{1b}endonym".to_owned()),
                ..locale_catalog("pl", "core", &[("k", "v")])
            },
            PluginLocaleCatalog {
                endonym: Some("bel\u{7}endonym".to_owned()),
                ..locale_catalog("pl", "core", &[("k", "v")])
            },
            PluginLocaleCatalog {
                endonym: Some("rlo\u{202E}endonym".to_owned()),
                ..locale_catalog("pl", "core", &[("k", "v")])
            },
            PluginLocaleCatalog {
                endonym: Some("lri\u{2066}endonym".to_owned()),
                ..locale_catalog("pl", "core", &[("k", "v")])
            },
        ];
        for payload in hostile_payloads {
            let err = register_hosted_locale_catalog(&mut registry, payload).unwrap_err();
            assert!(matches!(err, HermesError::Security(_)), "{err}");
            assert!(registry.is_empty());
        }
    }

    #[cfg(unix)]
    #[test]
    fn hosted_locale_dir_propagates_confinement_errors_but_skips_malformed_siblings() {
        use std::os::unix::fs::symlink;

        let dir = tempdir().unwrap();
        let root = dir.path().join("plugin-root");
        let locales = root.join("locales");
        std::fs::create_dir_all(&locales).unwrap();
        std::fs::write(locales.join("pl.yaml"), "approval:\n  denied: Odrzucono\n").unwrap();
        // A malformed sibling is skipped while the valid file still loads...
        std::fs::write(locales.join("fr.yaml"), "- not a mapping\n").unwrap();
        let catalogs = load_hosted_locale_dir(&root, "locales", None).unwrap();
        assert_eq!(catalogs.len(), 1);
        assert_eq!(catalogs[0].lang, "pl");

        // ...but a symlinked locale file among them fails the whole scan closed
        // instead of being downgraded to a skipped file: after the malformed fr.yaml
        // is skipped and pl.yaml loads, the symlinked sibling propagates as an error.
        let secret = dir.path().join("secret.yaml");
        std::fs::write(&secret, "approval:\n  denied: never the plugin's file\n").unwrap();
        symlink(&secret, locales.join("zz.yaml")).unwrap();
        let err = load_hosted_locale_dir(&root, "locales", None).unwrap_err();
        assert!(matches!(err, HermesError::Security(_)), "{err}");
    }

    #[test]
    fn hosted_locale_dir_preserves_per_language_metadata() {
        let dir = tempdir().unwrap();
        let root = dir.path().join("plugin-root");
        let locales = root.join("locales");
        std::fs::create_dir_all(&locales).unwrap();
        std::fs::write(locales.join("pl.yaml"), "approval:\n  denied: Odrzucono\n").unwrap();
        std::fs::write(locales.join("he.tui.yaml"), "status:\n  ready: מוכן\n").unwrap();

        let metadata = BTreeMap::from([
            (
                "pl".to_owned(),
                LocaleLanguageMetadata {
                    endonym: Some("polski".to_owned()),
                    rtl: false,
                },
            ),
            (
                "he".to_owned(),
                LocaleLanguageMetadata {
                    endonym: Some("עברית".to_owned()),
                    rtl: true,
                },
            ),
        ]);
        let catalogs = load_hosted_locale_dir(&root, "locales", Some(&metadata)).unwrap();
        assert_eq!(catalogs.len(), 2);

        // Each language's endonym and RTL flag round-trip through the scan and the
        // boundary registration.
        let mut registry = PluginLocaleRegistry::new();
        for catalog in catalogs {
            if catalog.lang == "pl" {
                assert_eq!(catalog.endonym.as_deref(), Some("polski"));
                assert!(!catalog.rtl);
            } else {
                assert_eq!(catalog.lang, "he");
                assert_eq!(catalog.surface, "tui");
                assert_eq!(catalog.endonym.as_deref(), Some("עברית"));
                assert!(catalog.rtl);
            }
            register_hosted_locale_catalog(&mut registry, catalog).unwrap();
        }
        assert_eq!(
            registry
                .layer("pl", "core")
                .get("approval.denied")
                .map(String::as_str),
            Some("Odrzucono")
        );
        assert_eq!(
            registry
                .layer("he", "tui")
                .get("status.ready")
                .map(String::as_str),
            Some("מוכן")
        );
    }

    #[test]
    fn hosted_category_plugin_registration_survives_locale_failures() {
        let mut registry = PluginLocaleRegistry::new();
        let catalog = locale_catalog("pl", "core", &[("approval.denied", "Odrzucono")]);
        let raw_path = HostedPluginLocaleCall::RegisterLocalePath {
            lang: "pl".to_owned(),
            path: PathBuf::from("../outside/pl.yaml"),
        };

        // A hosted context engine or cron scheduler binds no context: its locale calls -
        // even ones that would be accepted - are dropped, never forwarded, and the primary
        // registration still completes.
        for category in [
            PluginRegistrationCategory::ContextEngine,
            PluginRegistrationCategory::CronScheduler,
        ] {
            let registration = register_hosted_category_plugin(
                &mut registry,
                "localeengine",
                category,
                vec![
                    HostedPluginLocaleCall::RegisterCatalog(catalog.clone()),
                    raw_path.clone(),
                ],
            )
            .unwrap();
            assert_eq!(registration.plugin, "localeengine");
            assert_eq!(registration.category, category);
            assert_eq!(registration.locale_handles, Vec::new());
            assert!(registry.layer("pl", "core").is_empty());
        }

        // A memory provider forwards its locale calls: a path-based one the boundary
        // rejects, a valid catalog, then an invalid payload - only the second is retained,
        // and the provider's primary registration completes through all three.
        let registration = register_hosted_category_plugin(
            &mut registry,
            "localememory",
            PluginRegistrationCategory::MemoryProvider,
            vec![
                raw_path.clone(),
                HostedPluginLocaleCall::RegisterCatalog(catalog),
                HostedPluginLocaleCall::RegisterCatalog(locale_catalog(
                    "pl",
                    "nope",
                    &[("k", "v")],
                )),
            ],
        )
        .unwrap();
        assert_eq!(registration.plugin, "localememory");
        assert_eq!(registration.locale_handles.len(), 1);
        assert_eq!(
            registry
                .layer("pl", "core")
                .get("approval.denied")
                .map(String::as_str),
            Some("Odrzucono")
        );

        // A failed locale call never costs the provider a later one either.
        let registration = register_hosted_category_plugin(
            &mut registry,
            "localememory",
            PluginRegistrationCategory::MemoryProvider,
            vec![HostedPluginLocaleCall::RegisterCatalog(locale_catalog(
                "pl",
                "core",
                &[("k", "bad\u{7}value")],
            ))],
        )
        .unwrap();
        assert_eq!(registration.locale_handles, Vec::new());
        assert_eq!(registry.layer("pl", "core").len(), 1);
    }

    #[test]
    fn a_retiring_hosted_load_registers_nothing_but_keeps_using_its_ctx() {
        // A current load serves every `ctx` call, registrations included.
        for method in [
            "register_hook",
            "register_tool",
            "register_locale",
            "subscribe",
            "get_config",
            "set_config",
            "state_set",
        ] {
            assert!(
                hosted_ctx_call_is_served(method, HostedPluginLoadPhase::Current),
                "{method} must be served for a current load"
            );
        }

        // A retiring load is only running its cleanup: config, secrets and services
        // keep working until cleanup ends, but a hook, tool or event subscription it
        // registered then would stay in Hermes after the plugin was gone, so those
        // calls are dropped - never registered, never an error.
        for method in [
            "register_hook",
            "register_tool",
            "register_locale",
            "register_context_engine",
            "register_memory_provider",
            "subscribe",
        ] {
            assert!(
                !hosted_ctx_call_is_served(method, HostedPluginLoadPhase::Retiring),
                "{method} must be dropped for a retiring load"
            );
        }
        for method in [
            "get_config",
            "set_config",
            "get_secret",
            "set_secret",
            "state_set",
            "service_call",
        ] {
            assert!(
                hosted_ctx_call_is_served(method, HostedPluginLoadPhase::Retiring),
                "{method} must keep working for a retiring load's cleanup"
            );
        }

        // Only an exact `register_` prefix or the exact `subscribe` name is a
        // registration; lookalikes are ordinary calls.
        for method in [
            "",
            "register",
            "registered_hook",
            "Register_hook",
            "REGISTER_TOOL",
            "unsubscribe",
            "subscription",
        ] {
            assert!(
                !hosted_ctx_method_is_registration(method),
                "{method:?} must not count as a registration"
            );
        }
        assert!(hosted_ctx_method_is_registration("register_"));
        assert!(hosted_ctx_method_is_registration("subscribe"));
    }

    #[test]
    fn a_managed_plugin_switch_names_the_pinned_list_that_decides() {
        let enabled = "plugins:\n  enabled:\n    - zzlisted\n";
        assert_eq!(
            managed_plugin_toggle_refusal(Some(enabled), "zzprobe", true).as_deref(),
            Some("Cannot change 'plugins.enabled': it is managed by your administrator")
        );
        assert_eq!(
            managed_plugin_toggle_refusal(Some(enabled), "zzlisted", true),
            None
        );
        // The profile's own disabled list still wins at load.
        assert_eq!(
            managed_plugin_toggle_refusal(Some(enabled), "zzlisted", false),
            None
        );

        let disabled = "plugins:\n  disabled:\n    - zzprobe\n";
        assert_eq!(
            managed_plugin_toggle_refusal(Some(disabled), "zzprobe", true).as_deref(),
            Some("Cannot change 'plugins.disabled': it is managed by your administrator")
        );
        assert_eq!(
            managed_plugin_toggle_refusal(Some(disabled), "zzprobe", false),
            None
        );
        assert_eq!(
            managed_plugin_toggle_refusal(Some(disabled), "other", false).as_deref(),
            Some("Cannot change 'plugins.disabled': it is managed by your administrator")
        );

        assert_eq!(managed_plugin_toggle_refusal(None, "zzprobe", true), None);
        assert_eq!(
            managed_plugin_toggle_refusal(Some("not: [valid"), "zzprobe", true),
            None
        );
    }

    #[test]
    fn the_managed_config_builder_blocks_a_switch_through_the_manager() {
        let directory = tempdir().unwrap();
        let root = directory.path().join("plugins");
        std::fs::create_dir(&root).unwrap();
        let manager = PluginManager::new(root, PluginGuard::allow_all())
            .with_managed_config(Some("plugins:\n  disabled:\n    - zzlocked\n".to_owned()));

        let error = manager.enable("zzlocked").unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        assert!(manager.disable("zzother").is_err());
    }

    fn memory_manifest(name: &str, description: &str) -> PluginManifest {
        PluginManifest {
            name: name.to_owned(),
            version: "1.0.0".to_owned(),
            description: description.to_owned(),
            entry: "index.js".to_owned(),
            sha256: "a".repeat(64),
            capabilities: vec![PluginCapability::Tools],
            extra_files_sha256: BTreeMap::new(),
        }
    }

    #[test]
    fn memory_provider_manifests_list_inactive_rows_from_the_manifest() {
        let manifests = vec![
            memory_manifest("notes", "Notes\r\n  provider\twith\u{1b} controls"),
            memory_manifest("archive", "Archive"),
            memory_manifest("search", "Search"),
            memory_manifest("plain", "Plain"),
        ];
        let enabled = std::collections::BTreeSet::from(["search".to_owned()]);
        let disabled = std::collections::BTreeSet::from(["archive".to_owned()]);
        let listings =
            list_memory_provider_manifests(&manifests, Some("notes"), &enabled, &disabled);
        assert_eq!(
            listings
                .iter()
                .map(|listing| listing.name.as_str())
                .collect::<Vec<_>>(),
            ["archive", "notes", "plain", "search"]
        );
        let by_name = |name: &str| {
            listings
                .iter()
                .find(|listing| listing.name == name)
                .unwrap()
        };
        assert_eq!(by_name("notes").state, MemoryProviderState::Active);
        assert_eq!(by_name("notes").status, "ready");
        assert!(!by_name("notes").not_loaded);
        assert_eq!(by_name("notes").description, "Notes provider with controls");
        assert_eq!(by_name("search").state, MemoryProviderState::Enabled);
        assert!(!by_name("search").not_loaded);
        assert_eq!(by_name("plain").state, MemoryProviderState::NotLoaded);
        assert_eq!(by_name("plain").status, "needs_config");
        assert!(by_name("plain").not_loaded);
        assert_eq!(by_name("archive").state, MemoryProviderState::Disabled);
        assert_eq!(by_name("archive").status, "unavailable");
        assert!(by_name("archive").not_loaded);

        let single = memory_provider_listing(
            &memory_manifest("single", "One\nline"),
            None,
            &enabled,
            &disabled,
        );
        assert_eq!(single.description, "One line");
        assert!(single.not_loaded);
    }

    #[test]
    fn single_line_description_collapses_terminal_controls() {
        assert_eq!(
            single_line_description("Line one\r\nLine\ttwo\u{0}\u{1b} three"),
            "Line one Line two three"
        );
        assert_eq!(single_line_description("  a\t\t b  "), "a b");
        assert_eq!(
            single_line_description("a\u{2028}b\u{2029}c\u{200b}d"),
            "a b c d"
        );
        assert_eq!(single_line_description("\n\r\t"), "");
    }

    #[test]
    fn manager_lists_memory_provider_manifests_before_activation() {
        let directory = tempdir().unwrap();
        let root = directory.path().join("plugins");
        let provider_dir = root.join("memory").join("notes");
        std::fs::create_dir_all(&provider_dir).unwrap();
        std::fs::write(
            provider_dir.join(PLUGIN_MANIFEST_JSON),
            serde_json::to_vec(&memory_manifest("notes", "Notes\r\nprovider"))
                .expect("manifest serialization"),
        )
        .expect("manifest write");
        let manager = PluginManager::new(root, PluginGuard::allow_all());
        let listings = manager.installed_memory_provider_listings();
        assert_eq!(listings.len(), 1);
        assert_eq!(listings[0].name, "notes");
        assert_eq!(listings[0].description, "Notes provider");
        assert!(listings[0].not_loaded);
        assert_eq!(listings[0].status, "needs_config");
    }

    fn auto_apply_outcome(
        name: &str,
        status: AutoApplyStatus,
        current: &str,
        latest: &str,
    ) -> PluginAutoApplyOutcome {
        PluginAutoApplyOutcome {
            name: name.to_owned(),
            status,
            detail: format!("{name} adds tools"),
            current: current.to_owned(),
            latest: latest.to_owned(),
            failed_revision: None,
        }
    }

    fn write_install_value(home: &Path, name: &str, record: serde_json::Value) {
        let plugins = home.join("plugins");
        std::fs::create_dir_all(&plugins).unwrap();
        let path = plugins.join(".install-metadata.json");
        let mut rows = std::fs::read(&path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
            .and_then(|value| value.as_object().cloned())
            .unwrap_or_default();
        rows.insert(name.to_owned(), record);
        std::fs::write(path, serde_json::to_vec_pretty(&rows).unwrap()).unwrap();
    }

    fn seed_revision(home: &Path, name: &str, revision: &str) {
        write_install_value(
            home,
            name,
            json!({"source": "https://example.invalid/repo", "revision": revision}),
        );
    }

    fn queue_review(home: &Path, name: &str, latest: &str) {
        seed_revision(home, name, PIN_ONE);
        let outcome = auto_apply_outcome(name, AutoApplyStatus::NeedsReview, PIN_ONE, latest);
        report_auto_apply_outcomes(home, Some(&home.join("plugins")), &[outcome], None);
    }

    fn bare_review_notice(name: &str) -> String {
        format!(
            "Plugin update for {name} needs your review; nothing was changed. Run `hermes plugins update {name}` in a terminal."
        )
    }

    fn messages_for<'a>(messages: &'a [String], name: &str) -> Vec<&'a str> {
        messages
            .iter()
            .map(String::as_str)
            .filter(|message| is_auto_update_notice(message, name))
            .collect()
    }

    #[test]
    fn install_update_withdraws_only_the_updated_plugins_review_notice() {
        let directory = tempdir().unwrap();
        let home = directory.path().join("home");
        let wide_source = directory.path().join("wide-source");
        let other_source = directory.path().join("other-source");
        write_valid_plugin(&wide_source, "wide", "1.0.0", b"wide-v1");
        write_valid_plugin(&other_source, "wide-extra", "1.0.0", b"other-v1");
        let manager = PluginManager::new(home.join("plugins"), PluginGuard::strict_default());
        manager.install(&wide_source).unwrap();
        manager.install(&other_source).unwrap();
        queue_review(&home, "wide", PIN_TWO);
        queue_review(&home, "wide-extra", PIN_TWO);

        write_valid_plugin(&wide_source, "wide", "1.1.0", b"wide-v2");
        manager.install_update("wide", &wide_source).unwrap();

        let kept = claim_kept_notices(&home, false);
        assert_eq!(messages_for(&kept, "wide"), Vec::<&str>::new());
        assert_eq!(messages_for(&kept, "wide-extra").len(), 1);
    }

    #[test]
    fn second_auto_apply_pass_withdraws_stale_review_and_keeps_update_summary() {
        let directory = tempdir().unwrap();
        let home = directory.path().join("home");
        queue_review(&home, "wide", PIN_TWO);

        clear_update_notices(&home, "wide");
        let applied = auto_apply_outcome("wide", AutoApplyStatus::Updated, PIN_ONE, PIN_TWO);
        report_auto_apply_outcomes(&home, Some(&home.join("plugins")), &[applied], None);

        let kept = claim_kept_notices(&home, false);
        assert_eq!(messages_for(&kept, "wide"), Vec::<&str>::new());
        assert_eq!(kept.len(), 1);
        assert!(kept[0].contains("Plugins updated automatically"));
        assert!(kept[0].contains("wide"));
    }

    #[test]
    fn overlapping_update_suppresses_stale_review_but_semver_feed_still_queues() {
        let directory = tempdir().unwrap();
        let home = directory.path().join("home");
        seed_revision(&home, "a", PIN_TWO);
        seed_revision(&home, "b", PIN_ONE);
        let checked = BTreeMap::from([
            ("a".to_owned(), json!({"revision": PIN_ONE})),
            ("b".to_owned(), json!({"revision": PIN_ONE})),
        ]);
        let outcomes = vec![
            auto_apply_outcome("a", AutoApplyStatus::NeedsReview, PIN_ONE, PIN_TWO),
            auto_apply_outcome("b", AutoApplyStatus::Updated, PIN_ONE, PIN_TWO),
        ];
        report_auto_apply_outcomes(
            &home,
            Some(&home.join("plugins")),
            &outcomes,
            Some(&checked),
        );
        let kept = claim_kept_notices(&home, false);
        assert_eq!(messages_for(&kept, "a"), Vec::<&str>::new());
        assert!(kept.iter().any(|message| {
            message.contains("Plugins updated automatically") && message.contains('b')
        }));

        let feed_home = directory.path().join("feed-home");
        seed_revision(&feed_home, "feed", PIN_ONE);
        let checked_feed = BTreeMap::from([("feed".to_owned(), json!({"revision": PIN_ONE}))]);
        let feed_outcome =
            auto_apply_outcome("feed", AutoApplyStatus::NeedsReview, "1.0.0", "1.1.0");
        assert!(review_still_applies(
            &feed_outcome,
            &BTreeMap::from([("feed".to_owned(), json!({"revision": PIN_ONE}))]),
            Some(&checked_feed)
        ));
        report_auto_apply_outcomes(
            &feed_home,
            Some(&feed_home.join("plugins")),
            &[feed_outcome],
            Some(&checked_feed),
        );
        assert_eq!(
            messages_for(&claim_kept_notices(&feed_home, false), "feed").len(),
            1
        );
    }

    #[test]
    fn failure_after_publication_reports_retry_until_update_or_removal() {
        let directory = tempdir().unwrap();
        let home = directory.path().join("home");
        seed_revision(&home, "half", PIN_TWO);
        let checked = BTreeMap::from([("half".to_owned(), json!({"revision": PIN_ONE}))]);
        let mut outcome = auto_apply_outcome("half", AutoApplyStatus::Failed, PIN_ONE, PIN_TWO);
        outcome.failed_revision = Some(PIN_TWO.to_owned());
        report_auto_apply_outcomes(
            &home,
            Some(&home.join("plugins")),
            std::slice::from_ref(&outcome),
            Some(&checked),
        );
        let kept = claim_kept_notices(&home, false);
        assert_eq!(messages_for(&kept, "half").len(), 1);
        assert!(messages_for(&kept, "half")[0].contains("could not be applied automatically"));

        let at_failed = BTreeMap::from([("half".to_owned(), json!({"revision": PIN_TWO}))]);
        assert!(review_still_applies(&outcome, &at_failed, Some(&checked)));
        let moved = BTreeMap::from([("half".to_owned(), json!({"revision": TAG_PIN}))]);
        assert!(!review_still_applies(&outcome, &moved, Some(&checked)));
        assert!(!review_still_applies(
            &outcome,
            &BTreeMap::new(),
            Some(&checked)
        ));
    }

    #[test]
    fn clear_update_notices_pops_history_so_reinstall_can_repeat_review() {
        let directory = tempdir().unwrap();
        let home = directory.path().join("home");
        queue_review(&home, "wide", PIN_TWO);
        let history_path = home.join("plugin-update-checks/auto-apply.json");
        let history: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&history_path).unwrap()).unwrap();
        assert!(history.get("wide").is_some());

        clear_update_notices(&home, "wide");
        let history: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&history_path).unwrap()).unwrap();
        assert!(history.get("wide").is_none());

        queue_review(&home, "wide", PIN_TWO);
        let kept = claim_kept_notices(&home, false);
        assert_eq!(messages_for(&kept, "wide").len(), 1);
    }

    #[test]
    fn uninstall_and_forgetting_withdraw_notice_but_live_namesake_keeps_it() {
        let directory = tempdir().unwrap();
        let home = directory.path().join("home");
        let wide_source = directory.path().join("wide");
        let other_source = directory.path().join("other");
        write_valid_plugin(&wide_source, "wide", "1.0.0", b"wide");
        write_valid_plugin(&other_source, "other", "1.0.0", b"other");
        let manager = PluginManager::new(home.join("plugins"), PluginGuard::strict_default());
        manager.install(&wide_source).unwrap();
        manager.install(&other_source).unwrap();
        queue_review(&home, "wide", PIN_TWO);
        queue_review(&home, "other", PIN_TWO);
        assert!(manager.uninstall("wide").unwrap());
        let kept = claim_kept_notices(&home, false);
        assert_eq!(messages_for(&kept, "wide"), Vec::<&str>::new());
        assert_eq!(messages_for(&kept, "other").len(), 1);

        let missing_home = directory.path().join("missing-home");
        let missing_source = directory.path().join("gone-source");
        write_valid_plugin(&missing_source, "gone", "1.0.0", b"gone");
        let missing_manager =
            PluginManager::new(missing_home.join("plugins"), PluginGuard::strict_default());
        missing_manager.install(&missing_source).unwrap();
        std::fs::remove_dir_all(missing_manager.root().join("gone")).unwrap();
        queue_review(&missing_home, "gone", PIN_TWO);
        assert!(missing_manager.uninstall("gone").unwrap());
        assert_eq!(
            claim_kept_notices(&missing_home, false),
            Vec::<String>::new()
        );

        let namesake_home = directory.path().join("namesake-home");
        let old_source = directory.path().join("old-source");
        let live_source = directory.path().join("live-source");
        write_valid_plugin(&old_source, "old", "1.0.0", b"old");
        write_valid_plugin(&live_source, "live", "1.0.0", b"live");
        let namesake_manager =
            PluginManager::new(namesake_home.join("plugins"), PluginGuard::strict_default());
        namesake_manager.install(&old_source).unwrap();
        namesake_manager.install(&live_source).unwrap();
        std::fs::remove_dir_all(namesake_manager.root().join("old")).unwrap();
        queue_review(&namesake_home, "old", PIN_TWO);
        queue_review(&namesake_home, "live", PIN_TWO);
        let catalog = BTreeMap::from([("old".to_owned(), "live".to_owned())]);
        assert!(
            !namesake_manager
                .uninstall_with_catalog_names("old", &catalog)
                .unwrap()
        );
        let kept = claim_kept_notices(&namesake_home, false);
        assert_eq!(messages_for(&kept, "old").len(), 1);
        assert_eq!(messages_for(&kept, "live").len(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn unlinking_symlink_alias_preserves_live_target_siblings_notice() {
        let directory = tempdir().unwrap();
        let home = directory.path().join("home");
        let plugins = home.join("plugins");
        let victim = plugins.join("victim");
        std::fs::create_dir_all(&victim).unwrap();
        std::os::unix::fs::symlink(&victim, plugins.join("alias")).unwrap();
        queue_review(&home, "victim", PIN_TWO);

        remove_plugin_symlink_or_notice(
            &home,
            &plugins,
            "alias",
            &BTreeSet::from(["victim".to_owned()]),
        );

        assert!(std::fs::symlink_metadata(plugins.join("alias")).is_err());
        assert!(victim.is_dir());
        let kept = claim_kept_notices(&home, false);
        assert_eq!(messages_for(&kept, "victim").len(), 1);
    }

    #[test]
    fn clear_replaced_update_notice_respects_catalog_pin_custom_source_and_hold() {
        let directory = tempdir().unwrap();
        let catalog_home = directory.path().join("catalog-home");
        queue_review(&catalog_home, "wide", PIN_TWO);
        write_install_value(
            &catalog_home,
            "wide",
            json!({
                "pinned": false,
                "revision": PIN_TWO,
                "catalog": {"name": "wide", "sha": PIN_TWO, "pin": PIN_TWO}
            }),
        );
        clear_replaced_update_notice(
            &catalog_home,
            &catalog_home.join("plugins"),
            "wide",
            Some(PIN_TWO),
            true,
        );
        assert_eq!(
            claim_kept_notices(&catalog_home, false),
            Vec::<String>::new()
        );

        let held_home = directory.path().join("held-home");
        queue_review(&held_home, "wide", PIN_TWO);
        write_install_value(
            &held_home,
            "wide",
            json!({
                "pinned": true,
                "revision": TAG_PIN,
                "catalog": {"name": "wide", "sha": TAG_PIN, "pin": ""}
            }),
        );
        clear_replaced_update_notice(
            &held_home,
            &held_home.join("plugins"),
            "wide",
            Some(PIN_TWO),
            true,
        );
        assert_eq!(
            messages_for(&claim_kept_notices(&held_home, false), "wide").len(),
            1
        );

        let custom_home = directory.path().join("custom-home");
        queue_review(&custom_home, "wide", PIN_TWO);
        write_install_value(
            &custom_home,
            "wide",
            json!({"pinned": false, "revision": TAG_PIN}),
        );
        clear_replaced_update_notice(
            &custom_home,
            &custom_home.join("plugins"),
            "wide",
            None,
            true,
        );
        assert_eq!(
            claim_kept_notices(&custom_home, false),
            Vec::<String>::new()
        );

        let lock_home = directory.path().join("lock-home");
        assert!(keep_startup_notice(&lock_home, &bare_review_notice("wide")));
        std::fs::create_dir_all(lock_home.join("plugins")).unwrap();
        std::fs::write(
            lock_home.join("plugins/plugins.lock.json"),
            serde_json::to_vec(&json!({"plugins": {"wide": {"pinned": false}}})).unwrap(),
        )
        .unwrap();
        clear_replaced_update_notice(&lock_home, &lock_home.join("plugins"), "wide", None, true);
        assert_eq!(claim_kept_notices(&lock_home, false), Vec::<String>::new());
    }

    #[test]
    fn update_all_settles_current_rows_but_not_held_or_unrelated_notices() {
        let directory = tempdir().unwrap();
        let home = directory.path().join("home");
        for name in ["current", "held", "unrelated"] {
            queue_review(&home, name, PIN_TWO);
        }
        write_install_value(
            &home,
            "held",
            json!({
                "pinned": true,
                "revision": PIN_ONE,
                "catalog": {"name": "held", "sha": PIN_ONE, "pin": ""}
            }),
        );
        let rows = vec![
            PluginUpdateCheckRow {
                name: "current".to_owned(),
                class: "catalog".to_owned(),
                update_available: false,
                needs_fixing: None,
                reason: None,
            },
            PluginUpdateCheckRow {
                name: "held".to_owned(),
                class: "catalog".to_owned(),
                update_available: false,
                needs_fixing: None,
                reason: None,
            },
        ];
        let installs = BTreeMap::from([(
            "held".to_owned(),
            json!({
                "pinned": true,
                "revision": PIN_ONE,
                "catalog": {"name": "held", "sha": PIN_ONE, "pin": ""}
            }),
        )]);
        let plan: PluginUpdateAllPlan = plan_plugin_update_all(rows, Some(&installs));
        assert_eq!(plan.current, 1);
        assert_eq!(plan.current_names, ["current"]);
        assert_eq!(plan.skipped.len(), 1);

        settle_already_current_update_notices(&home, &plan);
        let kept = claim_kept_notices(&home, false);
        assert_eq!(messages_for(&kept, "current"), Vec::<&str>::new());
        assert_eq!(messages_for(&kept, "held").len(), 1);
        assert_eq!(messages_for(&kept, "unrelated").len(), 1);
    }

    #[test]
    fn withdrawal_preserves_crlf_missing_final_newline_and_bom_handling() {
        let directory = tempdir().unwrap();
        let home = directory.path().join("home");
        let path = home.join("cache/left-core-notices.jsonl");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let notice = serde_json::to_string(&bare_review_notice("wide")).unwrap();
        std::fs::write(
            &path,
            format!("\u{feff}{notice}\r\nnot from hermes\r\nlast line without newline"),
        )
        .unwrap();

        assert_eq!(withdraw_kept_notices(&home, |_| true), 1);
        assert_eq!(
            std::fs::read(&path).unwrap(),
            b"not from hermes\r\nlast line without newline"
        );
    }

    #[test]
    fn non_utf8_foreign_line_does_not_block_notice_withdrawal() {
        let directory = tempdir().unwrap();
        let home = directory.path().join("home");
        let path = home.join("cache/left-core-notices.jsonl");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let notice = serde_json::to_string(&bare_review_notice("wide")).unwrap();
        let foreign = b"\xff\xfe not utf-8\r\n";
        let mut raw = notice.into_bytes();
        raw.push(b'\n');
        raw.extend_from_slice(foreign);
        std::fs::write(&path, raw).unwrap();

        assert_eq!(withdraw_kept_notices(&home, |_| true), 1);
        assert_eq!(std::fs::read(&path).unwrap(), foreign);
    }

    #[test]
    fn withdrawal_keeps_non_string_json_removes_empty_file_and_absent_is_noop() {
        let directory = tempdir().unwrap();
        let home = directory.path().join("home");
        let path = home.join("cache/left-core-notices.jsonl");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let foreign = [
            "{\"name\":\"wide\"}",
            "42",
            "[\"wide\"]",
            "{\"routine\":\"routine\"}",
        ];
        let notice = serde_json::to_string(&bare_review_notice("wide")).unwrap();
        std::fs::write(&path, format!("{}\n{notice}\n", foreign.join("\n"))).unwrap();

        assert_eq!(withdraw_kept_notices(&home, |_| true), 1);
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            format!("{}\n", foreign.join("\n"))
        );

        std::fs::write(&path, format!("{notice}\n")).unwrap();
        clear_update_notices(&home, "wide");
        assert!(!path.exists());

        let absent = directory.path().join("absent-home");
        assert_eq!(withdraw_kept_notices(&absent, |_| true), 0);
        clear_update_notices(&absent, "wide");
        assert!(!absent.join("cache").exists());
        assert!(!absent.join("plugin-update-checks").exists());
    }

    #[test]
    fn routine_notices_deduplicate_and_survive_shared_claims() {
        let directory = tempdir().unwrap();
        let home = directory.path().join("home");
        assert!(keep_routine_startup_notice(&home, "settings unchanged"));
        assert!(keep_routine_startup_notice(&home, "settings unchanged"));
        assert_eq!(claim_kept_notices(&home, true), Vec::<String>::new());
        assert_eq!(
            claim_kept_notices(&home, false),
            ["settings unchanged".to_owned()]
        );
        assert_eq!(claim_kept_notices(&home, false), Vec::<String>::new());
        assert!(keep_startup_notice(&home, "ordinary"));
        assert!(keep_startup_notice(&home, "ordinary"));
        assert_eq!(claim_kept_notices(&home, false), ["ordinary".to_owned()]);
    }
}
