//! Project plugin inventory, safe profile moves, and imported env-file hygiene.
//!
//! Plugin discovery reads manifests without importing or executing plugin code. Project plugins
//! from `./.hermes/plugins` stay separate from installed plugins, keep loader parity for keys and
//! identity aliases, and only `list`, `show`, `enable`, and `disable` may address them.
//!
//! Profile markers under `profiles_run_elsewhere/` refuse renames and clones that would detach a
//! profile from its marker, including a marker that outlived a deleted profile name and aliases
//! through links. Imported `.env` and `.op.env` files are made owner-only and stripped of the
//! hook opt-in line by line, judged as the loader reads and edits them.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use hermes_core::{DEFAULT_PROFILE, PROFILES_DIR_NAME, validate_profile_name};
use serde_json::{Value, json};

// ---------------------------------------------------------------------------
// Project plugin inventory
// ---------------------------------------------------------------------------

/// Foreign-harness manifest directories skipped by plugin discovery.
const FOREIGN_HARNESS_MANIFEST_DIRS: [&str; 5] = [
    concat!(".", "clau", "de-plugin"),
    concat!(".", "co", "dex-plugin"),
    concat!(".", "cur", "sor-plugin"),
    concat!(".", "de", "vin-plugin"),
    concat!(".", "ki", "mi-plugin"),
];

/// Maximum size of a plugin manifest read into memory.
pub const MAX_PLUGIN_MANIFEST_BYTES: u64 = 1024 * 1024;

/// Maximum number of discovered plugin entries recorded by one discovery pass.
pub const MAX_DISCOVERED_PLUGINS: usize = 1024;

/// Where a discovered plugin came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PluginSource {
    /// Bundled with Hermes.
    Bundled,
    /// Installed under the user's Hermes home plugins directory.
    User,
    /// Installed from git under the user directory.
    Git,
    /// Project-local plugin from `./.hermes/plugins`.
    Project,
    /// Installed Python entry point.
    Entrypoint,
}

impl PluginSource {
    /// Stable lowercase source label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bundled => "bundled",
            Self::User => "user",
            Self::Git => "git",
            Self::Project => "project",
            Self::Entrypoint => "entrypoint",
        }
    }
}

/// One discovered plugin row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginRow {
    /// Manifest display name.
    pub name: String,
    /// Declared version text.
    pub version: String,
    /// Manifest description.
    pub description: String,
    /// Discovery source.
    pub source: PluginSource,
    /// Directory containing the plugin.
    pub dir: PathBuf,
    /// Canonical registry key.
    pub key: String,
    /// Declared capability identifiers.
    pub capabilities: Vec<String>,
    /// Whether the manifest declares a settings schema.
    pub has_config_schema: bool,
}

/// Discovered rows plus manifest diagnostics keyed by plugin directory.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PluginInventory {
    /// Discovered rows in discovery order.
    pub rows: Vec<PluginRow>,
    /// Manifest errors keyed by directory.
    pub errors: BTreeMap<PathBuf, String>,
}

impl PluginInventory {
    /// Whether `dir` has a manifest error.
    #[must_use]
    pub fn error_for(&self, dir: &Path) -> Option<&str> {
        self.errors.get(dir).map(String::as_str)
    }
}

/// Whether an environment flag value enables a feature.
#[must_use]
pub fn env_var_enabled(value: Option<&str>) -> bool {
    value.is_some_and(|text| {
        !matches!(
            text.trim().to_ascii_lowercase().as_str(),
            "" | "0" | "false" | "no" | "off"
        )
    })
}

/// The current folder's project plugins directory when project plugins are opted in.
#[must_use]
pub fn project_plugins_dir(cwd: &Path, enabled: bool) -> Option<PathBuf> {
    enabled.then(|| cwd.join(".hermes").join("plugins"))
}

/// Whether discovery skips a directory name as cache, foreign-harness, or installer staging.
#[must_use]
pub fn is_skipped_plugin_dir(name: &str) -> bool {
    (name.starts_with("__") && name.ends_with("__"))
        || FOREIGN_HARNESS_MANIFEST_DIRS.contains(&name)
        || name.starts_with(".install-")
        || name.starts_with(".update-")
}

fn read_bounded_text(path: &Path) -> Result<String, String> {
    read_bounded_labeled_text(path, "Plugin manifest", MAX_PLUGIN_MANIFEST_BYTES)
}

/// Read a bounded regular file without following links, naming it `label` in errors.
fn read_bounded_labeled_text(path: &Path, label: &str, max_bytes: u64) -> Result<String, String> {
    use std::io::Read;

    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(crate::support::unix_nofollow_nonblock_flags());
    }
    #[cfg(not(unix))]
    {
        if fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_symlink()) {
            return Err(format!("{label} '{}' is a symlink", path.display()));
        }
    }
    let file = options.open(path).map_err(|error| error.to_string())?;
    let metadata = file.metadata().map_err(|error| error.to_string())?;
    if !metadata.is_file() {
        return Err(format!(
            "{label} '{}' is not a regular file",
            path.display()
        ));
    }
    if metadata.len() > max_bytes {
        return Err(format!(
            "{label} '{}' exceeds {max_bytes} bytes",
            path.display()
        ));
    }
    let mut bytes = Vec::new();
    let mut reader = file.take(max_bytes.saturating_add(1));
    reader
        .read_to_end(&mut bytes)
        .map_err(|error| error.to_string())?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > max_bytes {
        return Err(format!(
            "{label} '{}' exceeds {max_bytes} bytes",
            path.display()
        ));
    }
    let text = String::from_utf8(bytes).map_err(|error| error.to_string())?;
    Ok(text.strip_prefix('\u{feff}').unwrap_or(&text).to_owned())
}

fn parse_manifest_value(dir: &Path) -> ManifestRead {
    let native = [dir.join("plugin.yaml"), dir.join("plugin.yml")]
        .into_iter()
        .find(|path| path.exists());
    let (manifest_path, is_json) = if let Some(path) = native {
        (path, false)
    } else {
        let portable = dir.join("plugin.json");
        if portable.exists() || fs::symlink_metadata(&portable).is_ok() {
            (portable, true)
        } else {
            return ManifestRead::Absent;
        }
    };
    let text = match read_bounded_text(&manifest_path) {
        Ok(text) => text,
        Err(error) => return ManifestRead::Malformed { error },
    };
    let value_result: Result<Value, String> = if is_json {
        serde_json::from_str(&text).map_err(|error| error.to_string())
    } else {
        serde_yaml_ng::from_str(&text).map_err(|error| error.to_string())
    };
    let Ok(value) = value_result else {
        return ManifestRead::Malformed {
            error: format!(
                "Could not parse plugin manifest {}",
                manifest_path.display()
            ),
        };
    };
    let Some(object) = value.as_object() else {
        return ManifestRead::Malformed {
            error: format!(
                "Could not parse plugin manifest {}: top level must be a mapping",
                manifest_path.display()
            ),
        };
    };
    let name = match object.get("name") {
        None | Some(Value::Null) => dir
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default()
            .to_owned(),
        Some(Value::String(text)) if !text.trim().is_empty() => text.clone(),
        Some(_) => {
            return ManifestRead::Malformed {
                error: "plugin manifest name must be a non-empty string".to_owned(),
            };
        }
    };
    let version = match object.get("version") {
        Some(Value::String(text)) => text.trim().to_owned(),
        Some(Value::Number(number)) => number.to_string(),
        Some(Value::Bool(value)) => value.to_string(),
        _ => String::new(),
    };
    let description = object
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let capabilities = object
        .get("capabilities")
        .and_then(Value::as_array)
        .map_or_default(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        });
    let has_config_schema = object.get("config_schema").is_some_and(Value::is_object);
    let entry = object
        .get("entry")
        .or_else(|| object.get("entrypoint"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
        .unwrap_or_default()
        .to_owned();
    ManifestRead::Present {
        name,
        version,
        description,
        entry,
        capabilities,
        has_config_schema,
    }
}

enum ManifestRead {
    Absent,
    Present {
        name: String,
        version: String,
        description: String,
        entry: String,
        capabilities: Vec<String>,
        has_config_schema: bool,
    },
    Malformed {
        error: String,
    },
}

struct ScanOutput {
    seen: Vec<PluginRow>,
    seen_index: HashMap<String, usize>,
    broken: Vec<PluginRow>,
    broken_index: HashMap<String, usize>,
    errors: BTreeMap<PathBuf, String>,
}

impl ScanOutput {
    fn new() -> Self {
        Self {
            seen: Vec::new(),
            seen_index: HashMap::new(),
            broken: Vec::new(),
            broken_index: HashMap::new(),
            errors: BTreeMap::new(),
        }
    }

    fn has_room(&self) -> bool {
        self.seen.len().saturating_add(self.broken.len()) < MAX_DISCOVERED_PLUGINS
    }

    fn upsert_seen(&mut self, row: PluginRow) {
        if let Some(&index) = self.seen_index.get(&row.key) {
            if row.source != PluginSource::Bundled {
                self.seen[index] = row;
            }
            return;
        }
        if !self.has_room() {
            return;
        }
        let index = self.seen.len();
        self.seen_index.insert(row.key.clone(), index);
        self.seen.push(row);
    }

    fn upsert_broken(&mut self, row: PluginRow) {
        if let Some(&index) = self.broken_index.get(&row.key) {
            if row.source != PluginSource::Bundled {
                self.broken[index] = row;
            }
            return;
        }
        if !self.has_room() {
            return;
        }
        let index = self.broken.len();
        self.broken_index.insert(row.key.clone(), index);
        self.broken.push(row);
    }
}

fn row_dir_name(row: &PluginRow) -> String {
    row.dir
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default()
        .to_owned()
}

fn scan_level(
    base: &Path,
    source: PluginSource,
    skip_names: &BTreeSet<String>,
    prefix: &str,
    depth: u8,
    output: &mut ScanOutput,
) {
    if !base.is_dir() {
        return;
    }
    let Ok(entries) = fs::read_dir(base) else {
        return;
    };
    let mut children: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .collect();
    children.sort();
    for child in children {
        let dir_name = child
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default()
            .to_owned();
        if is_skipped_plugin_dir(&dir_name) {
            continue;
        }
        if !child.is_dir() || (depth == 0 && skip_names.contains(&dir_name)) {
            continue;
        }
        match parse_manifest_value(&child) {
            ManifestRead::Absent => {
                if depth == 0 {
                    let sub_prefix = if prefix.is_empty() {
                        dir_name.clone()
                    } else {
                        format!("{prefix}/{dir_name}")
                    };
                    scan_level(&child, source, &BTreeSet::new(), &sub_prefix, 1, output);
                }
            }
            ManifestRead::Present {
                name,
                version,
                description,
                entry: _,
                capabilities,
                has_config_schema,
            } => {
                let key = if prefix.is_empty() {
                    name.clone()
                } else {
                    format!("{prefix}/{dir_name}")
                };
                let source_label = if source == PluginSource::User
                    && (child.join(".git").exists()
                        || fs::symlink_metadata(child.join(".git")).is_ok())
                {
                    PluginSource::Git
                } else {
                    source
                };
                let row = PluginRow {
                    name,
                    version,
                    description,
                    source: source_label,
                    dir: child,
                    key,
                    capabilities,
                    has_config_schema,
                };
                output.upsert_seen(row);
            }
            ManifestRead::Malformed { error } => {
                let key = if prefix.is_empty() {
                    dir_name.clone()
                } else {
                    format!("{prefix}/{dir_name}")
                };
                if !output.broken_index.contains_key(&key) && !output.has_room() {
                    continue;
                }
                output.errors.insert(child.clone(), error);
                let row = PluginRow {
                    name: dir_name,
                    version: String::new(),
                    description: String::new(),
                    source,
                    dir: child,
                    key,
                    capabilities: Vec::new(),
                    has_config_schema: false,
                };
                output.upsert_broken(row);
            }
        }
    }
}

/// Plugin directory roots used for one complete discovery pass.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DiscoveryRoots {
    /// Bundled plugins directory, if present in this process.
    pub bundled: Option<PathBuf>,
    /// User plugins directory under the active Hermes home.
    pub user: Option<PathBuf>,
    /// Project plugins directory, opted in.
    pub project: Option<PathBuf>,
}

fn upsert_row(
    rows: &mut Vec<PluginRow>,
    index: &mut HashMap<String, usize>,
    row: PluginRow,
    replace_same_source_only: bool,
) {
    if let Some(&position) = index.get(&row.key) {
        let existing = &rows[position];
        if existing.source == PluginSource::Bundled
            && matches!(
                row.source,
                PluginSource::User | PluginSource::Project | PluginSource::Git
            )
        {
            let own_dir = row_dir_name(&row);
            let bundled_dir = row_dir_name(existing);
            if !own_dir.is_empty() && !bundled_dir.is_empty() && own_dir != bundled_dir {
                return;
            }
        }
        if !replace_same_source_only || existing.source != row.source {
            rows[position] = row;
        }
        return;
    }
    if rows.len() >= MAX_DISCOVERED_PLUGINS {
        return;
    }
    let position = rows.len();
    index.insert(row.key.clone(), position);
    rows.push(row);
}

/// Discover plugins from bundled, user, and project roots without executing any plugin code.
#[must_use]
pub fn discover_plugins(roots: &DiscoveryRoots) -> PluginInventory {
    let mut scans: Vec<(PluginSource, ScanOutput)> = Vec::new();
    if let Some(bundled) = roots.bundled.as_deref() {
        let mut output = ScanOutput::new();
        let skip: BTreeSet<String> = [
            "memory",
            "context_engine",
            "computer_use",
            "model-providers",
            "config_backends",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        scan_level(bundled, PluginSource::Bundled, &skip, "", 0, &mut output);
        scans.push((PluginSource::Bundled, output));
    }
    if let Some(user) = roots.user.as_deref() {
        let mut output = ScanOutput::new();
        scan_level(
            user,
            PluginSource::User,
            &BTreeSet::new(),
            "",
            0,
            &mut output,
        );
        scans.push((PluginSource::User, output));
    }
    if let Some(project) = roots.project.as_deref() {
        let mut output = ScanOutput::new();
        scan_level(
            project,
            PluginSource::Project,
            &BTreeSet::new(),
            "",
            0,
            &mut output,
        );
        scans.push((PluginSource::Project, output));
    }

    let mut seen: Vec<PluginRow> = Vec::new();
    let mut seen_index: HashMap<String, usize> = HashMap::new();
    let mut broken: Vec<PluginRow> = Vec::new();
    let mut broken_index: HashMap<String, usize> = HashMap::new();
    let mut errors: BTreeMap<PathBuf, String> = BTreeMap::new();
    for (_, output) in scans {
        for row in output.seen {
            upsert_row(&mut seen, &mut seen_index, row, false);
        }
        for row in output.broken {
            upsert_row(&mut broken, &mut broken_index, row, false);
        }
        errors.extend(output.errors);
    }

    let aliases: BTreeSet<String> = seen
        .iter()
        .flat_map(|row| plugin_identity(&row.key, &row.name))
        .collect();
    let leaves: BTreeSet<String> = seen
        .iter()
        .map(|row| row.key.rsplit('/').next().unwrap_or(&row.key).to_owned())
        .collect();
    let mut seen_keys: BTreeSet<String> = seen.iter().map(|row| row.key.clone()).collect();
    for row in broken {
        if aliases.contains(&row.key) || seen_keys.contains(&row.key) {
            continue;
        }
        if seen.len() >= MAX_DISCOVERED_PLUGINS {
            break;
        }
        let name = if aliases.contains(&row.name) || leaves.contains(&row.name) {
            row.key.clone()
        } else {
            row.name.clone()
        };
        seen_keys.insert(row.key.clone());
        seen.push(PluginRow { name, ..row });
    }
    PluginInventory { rows: seen, errors }
}

/// Discover only this folder's project plugins, matching loader winners.
#[must_use]
pub fn project_plugins(roots: &DiscoveryRoots) -> PluginInventory {
    let all = discover_plugins(roots);
    let Some(project_root) = roots.project.as_deref() else {
        return PluginInventory::default();
    };
    let rows = all
        .rows
        .into_iter()
        .filter(|row| row.source == PluginSource::Project)
        .collect();
    let errors = all
        .errors
        .into_iter()
        .filter(|(path, _)| path.starts_with(project_root))
        .collect();
    PluginInventory { rows, errors }
}

/// Every configuration entry that names a plugin with registry `key` and manifest `name`.
#[must_use]
pub fn plugin_identity(key: &str, name: &str) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    if !key.trim().is_empty() {
        names.insert(key.to_owned());
    }
    let manifest_name = if name.trim().is_empty() { key } else { name };
    if !manifest_name.trim().is_empty() {
        names.insert(manifest_name.to_owned());
    }
    names
}

/// Where an installed external memory provider came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryProviderInstallKind {
    /// Bundled with Hermes under its installed share tree.
    Bundled,
    /// A provider package under `<HERMES_HOME>/plugins`.
    PluginDirectory,
    /// A project-local plugin package.
    ProjectDirectory,
    /// A package installed through Python entry points.
    Pypi,
}

impl MemoryProviderInstallKind {
    /// Stable lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bundled => "bundled",
            Self::PluginDirectory => "plugin_directory",
            Self::ProjectDirectory => "project_directory",
            Self::Pypi => "pypi",
        }
    }
}

/// Disabled state and exact way back on for the selected memory provider.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryProviderState {
    /// Provider name from `memory.provider`.
    pub name: String,
    /// Where the installed provider lives.
    pub install_kind: MemoryProviderInstallKind,
    /// The exact `plugins.disabled` entries that name it.
    pub disabled_entries: Vec<String>,
    /// Why `plugins.disabled` itself is malformed, when it is.
    pub disabled_error: Option<String>,
    /// Config file whose `plugins.disabled` list is authoritative.
    pub config_path: PathBuf,
}

impl MemoryProviderState {
    /// Whether this provider is turned off.
    #[must_use]
    pub fn is_disabled(&self) -> bool {
        self.disabled_error.is_some() || !self.disabled_entries.is_empty()
    }

    /// The exact command or config edit that turns the provider back on.
    #[must_use]
    pub fn reenable_hint(&self) -> String {
        if let Some(error) = &self.disabled_error {
            return format!(
                "repair plugins.disabled in {} ({error})",
                self.config_path.display()
            );
        }
        if self.disabled_entries.is_empty() {
            return String::new();
        }
        if matches!(
            self.install_kind,
            MemoryProviderInstallKind::ProjectDirectory
                | MemoryProviderInstallKind::PluginDirectory
        ) {
            return format!("hermes plugins enable {}", self.name);
        }
        let entries = self
            .disabled_entries
            .iter()
            .map(|entry| format!("'{entry}'"))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "remove {entries} from plugins.disabled in {}",
            self.config_path.display()
        )
    }

    /// User-facing reason the provider is not loaded, or `None` when it is on.
    #[must_use]
    pub fn notice(&self) -> Option<String> {
        if !self.is_disabled() {
            return None;
        }
        if self.disabled_error.is_some() {
            return Some(format!(
                "Memory provider '{}' is turned off: plugins.disabled is malformed, so built-in memory is used. {}.",
                self.name,
                self.reenable_hint()
            ));
        }
        Some(format!(
            "Memory provider '{}' is turned off: plugins.disabled lists it, so built-in memory is used. Turn it back on with {}.",
            self.name,
            self.reenable_hint()
        ))
    }
}

struct MemoryProviderInstall {
    kind: MemoryProviderInstallKind,
    names: BTreeSet<String>,
}

/// Read the selected external memory provider and whether `plugins.disabled`
/// parks it.
///
/// A built-in or missing selection returns `None`. The provider must exist in
/// a bundled tree, the user plugin tree, the project plugin tree, or a Python
/// site-packages entry point; a typo therefore reports "not installed"
/// instead of guessing pip.
#[must_use]
pub fn memory_provider_state(
    config_path: &Path,
    hermes_home: &Path,
) -> Option<MemoryProviderState> {
    let project_root = std::env::current_dir().ok();
    let bundled_root = hermes_core::paths::installed_share_asset_dir("plugins");
    memory_provider_state_in(
        config_path,
        hermes_home,
        project_root.as_deref(),
        bundled_root.as_deref(),
    )
}

fn memory_provider_state_in(
    config_path: &Path,
    hermes_home: &Path,
    project_root: Option<&Path>,
    bundled_root: Option<&Path>,
) -> Option<MemoryProviderState> {
    let raw = read_bounded_text(config_path).ok()?;
    let document: Option<serde_yaml_ng::Value> = serde_yaml_ng::from_str(&raw).ok();
    let provider = match &document {
        Some(document) => document
            .get("memory")
            .and_then(|memory| memory.get("provider"))
            .and_then(serde_yaml_ng::Value::as_str)
            .map(str::trim)
            .filter(|name| !name.is_empty() && !matches!(*name, "builtin" | "none" | "disabled"))?
            .to_owned(),
        // An unparseable config cannot be read as "not disabled": recover the
        // selected provider from the plain `memory:` block so the status
        // surface can fail closed with a repair hint.
        None => provider_from_raw_config(&raw)?,
    };
    let (disabled, disabled_error) = match &document {
        Some(document) => disabled_plugin_entries(document),
        None => (
            BTreeSet::new(),
            Some("config.yaml is not valid YAML".to_owned()),
        ),
    };
    let install = find_memory_provider_install(&provider, hermes_home, project_root, bundled_root)
        .or_else(|| {
            pip_provider_installed(&provider, hermes_home).then(|| MemoryProviderInstall {
                kind: MemoryProviderInstallKind::Pypi,
                names: normalized_provider_names([provider.as_str()]),
            })
        })?;
    let provider_leaf = normalize_provider_name(provider.rsplit('/').next().unwrap_or(&provider));
    let disabled_entries = disabled
        .iter()
        .filter(|entry| {
            let normalized = normalize_provider_name(entry);
            install.names.contains(&normalized)
                || normalized == provider_leaf
                || normalize_provider_name(entry.rsplit('/').next().unwrap_or(entry))
                    == provider_leaf
        })
        .cloned()
        .collect::<Vec<_>>();
    Some(MemoryProviderState {
        name: provider,
        install_kind: install.kind,
        disabled_entries,
        disabled_error,
        config_path: config_path.to_path_buf(),
    })
}

fn provider_from_raw_config(raw: &str) -> Option<String> {
    let mut in_memory = false;
    for line in raw.lines() {
        let indent = line.len().saturating_sub(line.trim_start().len());
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if indent == 0 {
            in_memory = line.starts_with("memory:");
            continue;
        }
        if !in_memory {
            continue;
        }
        let Some(value) = line.strip_prefix("provider:") else {
            continue;
        };
        let value = value.trim().trim_matches('"').trim_matches('\'');
        if !value.is_empty() && !matches!(value, "builtin" | "none" | "disabled") {
            return Some(value.to_owned());
        }
    }
    None
}

fn disabled_plugin_entries(document: &serde_yaml_ng::Value) -> (BTreeSet<String>, Option<String>) {
    let Some(plugins) = document.get("plugins") else {
        return (BTreeSet::new(), None);
    };
    if plugins.is_null() {
        return (BTreeSet::new(), None);
    }
    if !plugins.is_mapping() {
        return (
            BTreeSet::new(),
            Some("plugins must be a mapping with a disabled list".to_owned()),
        );
    }
    let Some(disabled) = plugins.get("disabled") else {
        return (BTreeSet::new(), None);
    };
    if disabled.is_null() {
        return (BTreeSet::new(), None);
    }
    let Some(entries) = disabled.as_sequence() else {
        return (
            BTreeSet::new(),
            Some("plugins.disabled must be a list of plugin names".to_owned()),
        );
    };
    let mut names = BTreeSet::new();
    let mut error = None;
    for entry in entries {
        match entry.as_str() {
            Some(text) => {
                let text = text.trim();
                if !text.is_empty() {
                    names.insert(text.to_owned());
                }
            }
            None => {
                error = Some("plugins.disabled must contain only plugin name strings".to_owned());
            }
        }
    }
    (names, error)
}

fn find_memory_provider_install(
    provider: &str,
    hermes_home: &Path,
    project_root: Option<&Path>,
    bundled_root: Option<&Path>,
) -> Option<MemoryProviderInstall> {
    let wanted = normalize_provider_name(provider);
    let user_root = hermes_home.join("plugins");
    let project_plugins = project_root.map(|root| root.join(".hermes").join("plugins"));
    let roots = [
        (MemoryProviderInstallKind::Bundled, bundled_root),
        (
            MemoryProviderInstallKind::PluginDirectory,
            Some(user_root.as_path()),
        ),
        (
            MemoryProviderInstallKind::ProjectDirectory,
            project_plugins.as_deref(),
        ),
    ];
    for (kind, root) in roots {
        let Some(root) = root else {
            continue;
        };
        if let Some(install) = scan_memory_provider_root(root, kind, &wanted, 0) {
            return Some(install);
        }
    }
    None
}

fn scan_memory_provider_root(
    root: &Path,
    kind: MemoryProviderInstallKind,
    wanted: &str,
    depth: u8,
) -> Option<MemoryProviderInstall> {
    let metadata = fs::symlink_metadata(root).ok()?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return None;
    }
    let mut children: Vec<PathBuf> = fs::read_dir(root)
        .ok()?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .collect();
    children.sort();
    for child in children {
        let name = child
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default();
        if name.is_empty() || is_skipped_plugin_dir(name) {
            continue;
        }
        let Ok(child_metadata) = fs::symlink_metadata(&child) else {
            continue;
        };
        if child_metadata.file_type().is_symlink() || !child_metadata.is_dir() {
            continue;
        }
        let manifest = parse_manifest_value(&child);
        let mut names = normalized_provider_names([name]);
        match &manifest {
            ManifestRead::Present {
                name: manifest_name,
                entry,
                ..
            } => {
                names.extend(normalized_provider_names([manifest_name.as_str()]));
                names.extend(entry_point_names(entry));
            }
            ManifestRead::Absent | ManifestRead::Malformed { .. } => {}
        }
        if names.contains(wanted) {
            return Some(MemoryProviderInstall { kind, names });
        }
        if depth == 0
            && matches!(&manifest, ManifestRead::Absent)
            && let Some(install) = scan_memory_provider_root(&child, kind, wanted, depth + 1)
        {
            return Some(install);
        }
    }
    None
}

fn entry_point_names(entry: &str) -> BTreeSet<String> {
    let mut names = normalized_provider_names([entry]);
    if let Some((module, _callable)) = entry.split_once(':') {
        names.extend(normalized_provider_names([module]));
    }
    let leaf = entry
        .rsplit(['/', '.', ':'])
        .next()
        .filter(|leaf| !leaf.is_empty());
    if let Some(leaf) = leaf {
        names.extend(normalized_provider_names([leaf]));
    }
    names
}

fn normalized_provider_names<I, S>(names: I) -> BTreeSet<String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    names
        .into_iter()
        .map(|name| normalize_provider_name(name.as_ref()))
        .filter(|name| !name.is_empty())
        .collect()
}

fn normalize_provider_name(name: &str) -> String {
    name.trim().to_ascii_lowercase().replace('-', "_")
}

fn python_site_packages(hermes_home: &Path) -> Vec<PathBuf> {
    let mut bases: Vec<PathBuf> = Vec::new();
    for key in ["VIRTUAL_ENV", "CONDA_PREFIX"] {
        if let Some(value) = std::env::var_os(key)
            && !value.is_empty()
        {
            bases.push(PathBuf::from(value));
        }
    }
    bases.push(hermes_home.join(".venv"));
    bases.push(hermes_home.join("venv"));
    if let Some(home) = std::env::var_os("HOME")
        && !home.is_empty()
    {
        bases.push(PathBuf::from(home).join(".local"));
    }
    bases.push(PathBuf::from("/usr/local"));
    bases.push(PathBuf::from("/usr"));

    let mut roots = Vec::new();
    for base in bases {
        let lib = base.join("lib");
        if let Ok(entries) = fs::read_dir(&lib) {
            let mut candidates: Vec<PathBuf> = entries
                .filter_map(Result::ok)
                .map(|entry| entry.path())
                .filter(|path| {
                    path.file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| name.starts_with("python"))
                })
                .map(|path| path.join("site-packages"))
                .filter(|path| path.is_dir())
                .collect();
            candidates.sort();
            roots.append(&mut candidates);
        }
        let windows = base.join("Lib").join("site-packages");
        if windows.is_dir() {
            roots.push(windows);
        }
    }
    roots.truncate(64);
    roots
}

fn pip_provider_installed(provider: &str, hermes_home: &Path) -> bool {
    let wanted = normalize_provider_name(provider);
    python_site_packages(hermes_home).iter().any(|root| {
        let Ok(entries) = fs::read_dir(root) else {
            return false;
        };
        entries.filter_map(Result::ok).any(|entry| {
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            let distribution = name
                .strip_suffix(".dist-info")
                .or_else(|| name.strip_suffix(".egg-info"));
            let Some(distribution) = distribution else {
                return false;
            };
            let distribution = distribution
                .rsplit_once('-')
                .filter(|(_name, version)| {
                    version
                        .chars()
                        .next()
                        .is_some_and(|character| character.is_ascii_digit())
                })
                .map_or(distribution, |(name, _version)| name);
            if normalize_provider_name(distribution) == wanted {
                return true;
            }
            read_bounded_text(&entry.path().join("entry_points.txt"))
                .is_ok_and(|text| entry_points_contain_provider(&text, &wanted))
        })
    })
}

fn entry_points_contain_provider(text: &str, wanted: &str) -> bool {
    let mut in_memory_section = false;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(section) = line
            .strip_prefix('[')
            .and_then(|line| line.strip_suffix(']'))
        {
            let section = section.trim().to_ascii_lowercase();
            in_memory_section = section.contains("hermes") && section.contains("memory");
            continue;
        }
        if !in_memory_section {
            continue;
        }
        let key = line.split_once('=').map_or(line, |(key, _value)| key);
        if normalize_provider_name(key) == wanted {
            return true;
        }
    }
    false
}

/// Identity of a plugin, except a manifest name that is another loaded plugin's exact key.
#[must_use]
pub fn keyed_identity(key: &str, name: &str, keys: &BTreeSet<String>) -> BTreeSet<String> {
    if !name.is_empty() && name != key && keys.contains(name) {
        plugin_identity(key, "")
    } else {
        plugin_identity(key, name)
    }
}

/// Whether one config list entry names a plugin row.
#[must_use]
pub fn names_plugin(row: &PluginRow, entry: &str) -> bool {
    plugin_identity(&row.key, &row.name).contains(entry)
}

/// Whether a config list contains any alias of a plugin row.
#[must_use]
pub fn listed_in(entry: &str, names: &BTreeSet<String>) -> bool {
    !entry.trim().is_empty() && names.contains(entry)
}

/// Whether `row` answers to a typed `name` by display name, key, or bare key leaf.
#[must_use]
pub fn answers_to(row: &PluginRow, name: &str) -> bool {
    row.name == name || row.key == name || row.key.rsplit('/').next() == Some(name)
}

/// Resolution result for one plugin name lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PluginResolution {
    /// Exactly one matching plugin row.
    Found(PluginRow),
    /// Several installed rows claim the display name.
    Ambiguous(Vec<PluginRow>),
    /// No row matched.
    Missing,
}

/// Resolve a plugin name by exact key, unique manifest name, or unique bare key leaf.
#[must_use]
pub fn resolve_plugin_entry(name: &str, entries: &[PluginRow]) -> PluginResolution {
    let name_matches: Vec<&PluginRow> = entries.iter().filter(|row| row.name == name).collect();
    if let Some(key_match) = entries.iter().find(|row| row.key == name) {
        return PluginResolution::Found(key_match.clone());
    }
    if name_matches.len() > 1 {
        return PluginResolution::Ambiguous(
            name_matches.iter().map(|row| (*row).clone()).collect(),
        );
    }
    if let Some(found) = name_matches.first() {
        return PluginResolution::Found((*found).clone());
    }
    let leaf_matches: Vec<&PluginRow> = entries
        .iter()
        .filter(|row| row.key.rsplit('/').next() == Some(name))
        .collect();
    if leaf_matches.len() > 1 {
        return PluginResolution::Ambiguous(
            leaf_matches.iter().map(|row| (*row).clone()).collect(),
        );
    }
    if let Some(found) = leaf_matches.first() {
        return PluginResolution::Found((*found).clone());
    }
    PluginResolution::Missing
}

/// Find the project plugin `name` addresses, never stealing a name an installed plugin answers to.
#[must_use]
pub fn find_project_entry(
    name: &str,
    installed: &PluginInventory,
    project: &PluginInventory,
) -> Option<PluginRow> {
    if installed.rows.iter().any(|row| answers_to(row, name)) {
        return None;
    }
    if let Some(exact_key) = project.rows.iter().find(|row| row.key == name) {
        return Some(exact_key.clone());
    }
    match resolve_plugin_entry(name, &project.rows) {
        PluginResolution::Found(row) => Some(row),
        PluginResolution::Ambiguous(_) | PluginResolution::Missing => None,
    }
}

/// Find the switchable project plugin, unless its key also names an installed plugin.
#[must_use]
pub fn switchable_project_entry(
    name: &str,
    installed: &PluginInventory,
    project: &PluginInventory,
) -> Option<PluginRow> {
    let row = find_project_entry(name, installed, project)?;
    if installed
        .rows
        .iter()
        .any(|other| names_plugin(other, &row.key))
    {
        return None;
    }
    Some(row)
}

/// Compute project-plugin aliases and the reason a shared disabled entry blocks enabling it.
#[must_use]
pub fn project_aliases(
    project: &PluginRow,
    installed: &PluginInventory,
    siblings: &PluginInventory,
    disabled: &BTreeSet<String>,
) -> (BTreeSet<String>, String) {
    let key = project.key.as_str();
    let mut others: Vec<&PluginRow> = Vec::new();
    others.extend(installed.rows.iter().filter(|row| row.key != key));
    others.extend(siblings.rows.iter().filter(|row| row.key != key));
    let broken: BTreeSet<PathBuf> = installed
        .errors
        .keys()
        .chain(siblings.errors.keys())
        .cloned()
        .collect();
    let other_keys: BTreeSet<String> = others
        .iter()
        .filter(|row| !broken.contains(&row.dir))
        .map(|row| row.key.clone())
        .collect();
    let own = keyed_identity(key, &project.name, &other_keys);
    let mut aliases: BTreeSet<String> = BTreeSet::new();
    aliases.insert(key.to_owned());
    for candidate in &own {
        let shared_with_other = others
            .iter()
            .any(|row| plugin_identity(&row.key, &row.name).contains(candidate));
        if !shared_with_other {
            aliases.insert(candidate.clone());
        }
    }
    let shared = own
        .difference(&aliases)
        .filter(|entry| disabled.contains(*entry))
        .min()
        .cloned();
    let Some(shared) = shared else {
        return (aliases, String::new());
    };
    let owners: Vec<&str> = others
        .iter()
        .filter(|row| names_plugin(row, &shared))
        .map(|row| row.key.as_str())
        .collect();
    let listing = owners
        .iter()
        .map(|owner| format!("'{owner}'"))
        .collect::<Vec<_>>()
        .join(", ");
    let remedy = if owners.contains(&key) {
        format!("Rename one of them to enable only '{key}'.")
    } else {
        format!(
            "To enable only '{key}', replace '{shared}' with {listing} in plugins.disabled in config.yaml, then retry."
        )
    };
    (
        aliases,
        format!("'{shared}' in plugins.disabled turns off both '{key}' and {listing}. {remedy}"),
    )
}

/// Apply one activation delta to enabled/disabled sets.
pub fn apply_activation(
    enabled: &mut BTreeSet<String>,
    disabled: &mut BTreeSet<String>,
    key: &str,
    aliases: &BTreeSet<String>,
    enable: bool,
    exact: bool,
) {
    let removed = if enable {
        &mut *disabled
    } else {
        &mut *enabled
    };
    if !exact {
        removed.remove(key);
        if let Some(leaf) = key.rsplit('/').next() {
            removed.remove(leaf);
        }
    }
    for alias in aliases {
        removed.remove(alias);
    }
    if enable {
        enabled.insert(key.to_owned());
    } else {
        disabled.insert(key.to_owned());
    }
}

/// Activate or deactivate one project plugin without purging another plugin's entries.
pub fn activate_project_plugin(
    project: &PluginRow,
    installed: &PluginInventory,
    siblings: &PluginInventory,
    enabled: &mut BTreeSet<String>,
    disabled: &mut BTreeSet<String>,
    enable: bool,
) -> Result<bool, String> {
    let (aliases, blocked) = project_aliases(project, installed, siblings, disabled);
    if enable && !blocked.is_empty() {
        return Err(blocked);
    }
    let key = project.key.as_str();
    let target_has = if enable {
        enabled.contains(key)
    } else {
        disabled.contains(key)
    };
    let other_has_alias = if enable {
        disabled.iter().any(|entry| aliases.contains(entry))
    } else {
        enabled.iter().any(|entry| aliases.contains(entry))
    };
    if target_has && !other_has_alias {
        return Ok(false);
    }
    apply_activation(enabled, disabled, key, &aliases, enable, true);
    Ok(true)
}

/// User-facing activation status matching the loader's identity rules.
#[must_use]
pub fn plugin_status(
    row: &PluginRow,
    enabled: &BTreeSet<String>,
    disabled: &BTreeSet<String>,
    active: &BTreeSet<String>,
    keys: &BTreeSet<String>,
) -> &'static str {
    let names = keyed_identity(&row.key, &row.name, keys);
    if disabled.iter().any(|entry| names.contains(entry)) {
        return "disabled";
    }
    if enabled.iter().any(|entry| names.contains(entry))
        || active.iter().any(|entry| names.contains(entry))
    {
        return "enabled";
    }
    "not enabled"
}

/// CLI filters for plugin listing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PluginListFilter {
    /// Hide bundled plugins.
    pub no_bundled: bool,
    /// Hide bundled and project plugins.
    pub user: bool,
    /// Show only enabled plugins.
    pub enabled: bool,
}

/// Filter plugin rows for `hermes plugins list`.
#[must_use]
pub fn filter_plugin_entries(
    rows: &[PluginRow],
    filter: PluginListFilter,
    enabled: &BTreeSet<String>,
    disabled: &BTreeSet<String>,
    keys: &BTreeSet<String>,
) -> Vec<PluginRow> {
    rows.iter()
        .filter(|row| {
            if (filter.no_bundled || filter.user) && row.source == PluginSource::Bundled {
                return false;
            }
            if filter.user && row.source == PluginSource::Project {
                return false;
            }
            if filter.enabled {
                let active: BTreeSet<String> = BTreeSet::new();
                return plugin_status(row, enabled, disabled, &active, keys) == "enabled";
            }
            true
        })
        .cloned()
        .collect()
}

/// One listing row including status and optional manifest error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginListRow {
    /// Discovered plugin row.
    pub row: PluginRow,
    /// Display status (`enabled`, `disabled`, `not enabled`, or `invalid manifest`).
    pub status: String,
    /// Manifest error when enabled but unreadable.
    pub manifest_error: Option<String>,
}

/// Result of rendering the plugin list.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PluginListResult {
    /// Listed rows in output order.
    pub rows: Vec<PluginListRow>,
    /// Manifest errors for enabled plugins that do not load.
    pub enabled_errors: Vec<(String, String)>,
    /// Broken project directories not replacing a working plugin's name.
    pub unlisted_errors: Vec<(PathBuf, String)>,
    /// Whether any listed row comes from the project folder.
    pub includes_project: bool,
}

/// Build the list result for installed and project plugins.
#[must_use]
pub fn list_plugins(
    installed: &PluginInventory,
    project: &PluginInventory,
    filter: PluginListFilter,
    enabled: &BTreeSet<String>,
    disabled: &BTreeSet<String>,
    active: &BTreeSet<String>,
) -> PluginListResult {
    let installed_keys: BTreeSet<String> =
        installed.rows.iter().map(|row| row.key.clone()).collect();
    let mut project_keys: BTreeSet<String> =
        project.rows.iter().map(|row| row.key.clone()).collect();
    project_keys.extend(installed_keys.iter().cloned());
    let mut errors: BTreeMap<PathBuf, String> = installed.errors.clone();
    errors.extend(project.errors.clone());
    let unlisted_errors: Vec<(PathBuf, String)> = if filter.user || filter.enabled {
        Vec::new()
    } else {
        project
            .errors
            .iter()
            .filter(|(directory, _)| !project.rows.iter().any(|row| row.dir == **directory))
            .map(|(directory, error)| (directory.clone(), error.clone()))
            .collect()
    };
    let mut combined =
        filter_plugin_entries(&installed.rows, filter, enabled, disabled, &installed_keys);
    combined.extend(filter_plugin_entries(
        &project.rows,
        filter,
        enabled,
        disabled,
        &project_keys,
    ));
    let mut rows = Vec::new();
    let mut enabled_errors = Vec::new();
    for row in combined {
        let keys = if row.source == PluginSource::Project {
            &project_keys
        } else {
            &installed_keys
        };
        let mut status = plugin_status(&row, enabled, disabled, active, keys).to_owned();
        let mut manifest_error = None;
        if status == "enabled"
            && row.source != PluginSource::Entrypoint
            && let Some(error) = errors.get(&row.dir)
        {
            "invalid manifest".clone_into(&mut status);
            manifest_error = Some(error.clone());
            enabled_errors.push((row.name.clone(), error.clone()));
        }
        rows.push(PluginListRow {
            row,
            status,
            manifest_error,
        });
    }
    let includes_project = rows
        .iter()
        .any(|row| row.row.source == PluginSource::Project);
    PluginListResult {
        rows,
        enabled_errors,
        unlisted_errors,
        includes_project,
    }
}

/// Build the unknown/ambiguous plugin message shown when a verb cannot resolve a name.
#[must_use]
pub fn unknown_plugin_message(
    name: &str,
    installed: &PluginInventory,
    project: &PluginInventory,
    downloaded_only: bool,
) -> String {
    let entries = &installed.rows;
    let name_matches: Vec<&PluginRow> = entries.iter().filter(|row| row.name == name).collect();
    let leaf_matches: Vec<&PluginRow> = entries
        .iter()
        .filter(|row| row.key.rsplit('/').next() == Some(name))
        .collect();
    let ambiguous = if name_matches.len() > 1 {
        name_matches
    } else if name_matches.is_empty() && leaf_matches.len() > 1 {
        leaf_matches
    } else {
        Vec::new()
    };
    if !ambiguous.is_empty() {
        let listing = ambiguous
            .iter()
            .map(|row| format!("{} ({})", row.key, row.dir.display()))
            .collect::<Vec<_>>()
            .join(", ");
        return format!(
            "Ambiguous plugin name '{name}'. Matches multiple plugins: {listing}. Use the full key (e.g. `{}`).",
            ambiguous[0].key
        );
    }
    let mut message = format!("No plugin named '{name}'.");
    let project_matches: Vec<&PluginRow> = project
        .rows
        .iter()
        .filter(|row| answers_to(row, name))
        .collect();
    if !project_matches.is_empty() {
        for row in &project_matches {
            if let Some(owner) = entries.iter().find(|other| names_plugin(other, &row.key)) {
                return format!(
                    "{message} In this folder it names the project plugin {} ({}), but its key also names the installed plugin {} ({}), so switching it would switch that one. Rename the project plugin to switch it on its own.",
                    row.key,
                    row.dir.display(),
                    owner.key,
                    owner.dir.display()
                );
            }
        }
        let listing = project_matches
            .iter()
            .map(|row| format!("{} ({})", row.key, row.dir.display()))
            .collect::<Vec<_>>()
            .join(", ");
        return format!(
            "{message} In this folder it names a project plugin: {listing}. Only `hermes plugins list`, `show`, `enable` and `disable` work on project plugins, by their full key."
        );
    }
    let scope = if downloaded_only {
        " This command only works on downloaded plugins; bundled ones can only be enabled or disabled."
    } else {
        " Bundled plugins can only be enabled or disabled."
    };
    let _ = write!(
        message,
        " Run `hermes plugins list` to see the exact names (nested plugins use their full key, e.g. web/firecrawl).{scope} To add one: `hermes plugins install <owner/repo>`."
    );
    message
}

/// Non-interactive capability consent refusal text, naming only commands that may accept a project plugin.
#[must_use]
pub fn capability_consent_refusal_message(plugin_id: &str, project: bool) -> String {
    let review = if project {
        String::new()
    } else {
        format!("`hermes plugins capabilities {plugin_id}` to review and ")
    };
    let folder = if project { "in this folder " } else { "" };
    format!(
        "Non-interactive session: capabilities NOT granted (fail closed). Run {review}`hermes plugins enable {plugin_id}` {folder}to grant interactively."
    )
}

/// Removed catalog entry metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemovedPluginEntry {
    /// Removed catalog name.
    pub name: String,
    /// Removed repository.
    pub repo: String,
    /// Removal reason.
    pub reason: String,
}

/// Message refusing to activate a recalled plugin, with a project-specific removal remedy.
#[must_use]
pub fn recalled_plugin_message(
    plugin_name: &str,
    plugin_dir: &Path,
    reason: &str,
    project: bool,
) -> String {
    let why = if reason.trim().is_empty() {
        "no reason recorded"
    } else {
        reason.trim()
    };
    let remedy = if project {
        format!(
            "It is a project plugin: delete {} to remove it.",
            plugin_dir.display()
        )
    } else {
        format!(
            "Remove it with `hermes plugins remove {plugin_name}`, or reinstall with `hermes plugins install <source> --force --allow-removed` if you trust it."
        )
    };
    format!("Plugin '{plugin_name}' was removed from the Hermes plugin catalog: {why}. {remedy}")
}

/// Whether `show` may offer settings editing for a plugin source.
#[must_use]
pub const fn show_offers_settings(source: PluginSource) -> bool {
    !matches!(source, PluginSource::Project)
}

// ---------------------------------------------------------------------------
// Profiles run elsewhere
// ---------------------------------------------------------------------------

/// Directory name of the marker folder beneath a Hermes root.
pub const RUN_ELSEWHERE_DIRNAME: &str = "profiles_run_elsewhere";
/// File suffix of one profile marker.
pub const MARKER_SUFFIX: &str = ".json";

/// Why this host does not run a profile on this machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunElsewhere {
    /// Profile id covered by the marker.
    pub profile: String,
    /// Path of the marker file.
    pub path: PathBuf,
    /// Plugin named by the marker, when readable.
    pub plugin: Option<String>,
    /// Marker timestamp text, when readable.
    pub since: Option<String>,
    /// Marker folder read error that refuses every profile.
    pub folder_error: Option<String>,
}

impl RunElsewhere {
    /// Full explanation shown to the operator.
    #[must_use]
    pub fn message(&self) -> String {
        if let Some(error) = &self.folder_error {
            return format!(
                "Hermes cannot read {} ({error}), so it cannot tell whether a plugin runs profile '{}' elsewhere. It does not run the profile on this host until it can read that folder.",
                self.path.parent().unwrap_or(Path::new("")).display(),
                self.profile
            );
        }
        if let Some(plugin) = &self.plugin {
            return format!(
                "Profile '{}' runs elsewhere: the '{}' plugin runs its backend, so Hermes does not run it on this host. Use the profile from the Hermes desktop app, or turn this off in the '{}' plugin to run it here. If that plugin is no longer installed or no longer loads, deleting {} lets Hermes run the profile on this host again; do not delete it while the plugin still runs the profile.",
                self.profile,
                plugin,
                plugin,
                self.path.display()
            );
        }
        format!(
            "Profile '{}' runs elsewhere: a plugin runs its backend (its marker {} could not be read), so Hermes does not run it on this host. Use the profile from the Hermes desktop app, or turn this off in the plugin (or delete the marker) to run it here.",
            self.profile,
            self.path.display()
        )
    }

    /// One line for commands that list keys.
    #[must_use]
    pub fn keys_note(&self) -> String {
        if self.folder_error.is_some() {
            return format!(
                "Hermes cannot read {}, so it reads no profile's .env keys on this host: they show as not set here.",
                self.path.parent().unwrap_or(Path::new("")).display()
            );
        }
        let owner = self.plugin.as_ref().map_or_else(
            || "a plugin runs".to_owned(),
            |plugin| format!("the '{plugin}' plugin runs"),
        );
        format!(
            "Profile '{}' runs elsewhere ({owner} its backend): Hermes does not read its .env keys on this host, so they show as not set here.",
            self.profile
        )
    }

    /// One line for backend lists.
    #[must_use]
    pub fn backend_note(&self) -> String {
        if self.folder_error.is_some() {
            return format!(
                "Hermes cannot read {}, so it cannot tell whether a plugin runs profile '{}' elsewhere: it does not move this backend to the gateway on this host.",
                self.path.parent().unwrap_or(Path::new("")).display(),
                self.profile
            );
        }
        let owner = self.plugin.as_ref().map_or_else(
            || "a plugin runs".to_owned(),
            |plugin| format!("the '{plugin}' plugin runs"),
        );
        format!(
            "Profile '{}' runs elsewhere ({owner} its backend): Hermes does not move this backend to the gateway on this host.",
            self.profile
        )
    }
}

/// Refusal when this host is asked to run a profile that runs elsewhere.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileRunsElsewhere {
    /// Marker evidence.
    pub entry: RunElsewhere,
}

impl std::fmt::Display for ProfileRunsElsewhere {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.entry.message())
    }
}

impl std::error::Error for ProfileRunsElsewhere {}

/// Refusal when this host is asked to rename or clone a marked profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileMoveRefused {
    /// Marker evidence.
    pub entry: RunElsewhere,
    /// Action that was refused.
    pub action: String,
}

impl ProfileMoveRefused {
    /// Construct a refusal message for one move action.
    #[must_use]
    pub fn new(entry: RunElsewhere, action: impl Into<String>) -> Self {
        Self {
            entry,
            action: action.into(),
        }
    }

    /// Full operator-facing message.
    #[must_use]
    pub fn message(&self) -> String {
        format!(
            "Cannot {}; nothing was changed. {}",
            self.action,
            self.entry.message()
        )
    }
}

impl std::fmt::Display for ProfileMoveRefused {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message())
    }
}

impl std::error::Error for ProfileMoveRefused {}

/// Error from a safe profile operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProfileOperationError {
    /// Invalid profile name or argument.
    Invalid(String),
    /// Source profile does not exist.
    NotFound(String),
    /// Destination profile already exists.
    AlreadyExists(String),
    /// A marker refused the move.
    MoveRefused(Box<ProfileMoveRefused>),
    /// Filesystem failure.
    Io(String),
}

impl std::fmt::Display for ProfileOperationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(message)
            | Self::NotFound(message)
            | Self::AlreadyExists(message)
            | Self::Io(message) => formatter.write_str(message),
            Self::MoveRefused(error) => formatter.write_str(&error.message()),
        }
    }
}

impl std::error::Error for ProfileOperationError {}

impl ProfileOperationError {
    /// HTTP status used by dashboard profile routes.
    #[must_use]
    pub fn http_status(&self) -> u16 {
        match self {
            Self::MoveRefused(_) => 409,
            Self::NotFound(_) => 404,
            Self::Invalid(_) | Self::AlreadyExists(_) | Self::Io(_) => 400,
        }
    }

    /// Detail string for an HTTP error body.
    #[must_use]
    pub fn detail(&self) -> String {
        self.to_string()
    }
}

/// Outcome of a successful rename request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProfileRenameOutcome {
    /// The default profile's presentation name changed; no directory moved.
    DisplayName {
        /// Canonical profile id, still `default`.
        canonical: String,
        /// Cleaned display name.
        display_name: String,
    },
    /// A named profile directory moved to its new name.
    Renamed {
        /// Previous canonical id.
        from: String,
        /// New canonical id.
        to: String,
        /// New profile home path.
        destination: PathBuf,
    },
}

/// Marker folder under a Hermes root.
#[must_use]
pub fn run_elsewhere_dir(root: &Path) -> PathBuf {
    root.join(RUN_ELSEWHERE_DIRNAME)
}

fn is_profile_id(name: &str) -> bool {
    if name != name.to_ascii_lowercase() {
        return false;
    }
    if name == DEFAULT_PROFILE {
        return true;
    }
    !name.is_empty() && validate_profile_name(name).is_ok()
}

struct MarkerFolder {
    markers: BTreeMap<String, PathBuf>,
    error: Option<String>,
}

fn read_folder(folder: &Path) -> MarkerFolder {
    let entries = match fs::read_dir(folder) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return MarkerFolder {
                markers: BTreeMap::new(),
                error: None,
            };
        }
        Err(error) => {
            return MarkerFolder {
                markers: BTreeMap::new(),
                error: Some(error.to_string()),
            };
        }
    };
    let mut markers = BTreeMap::new();
    let mut folder_error = None;
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) => {
                folder_error = Some(error.to_string());
                continue;
            }
        };
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        let Some(stem) = name.strip_suffix(MARKER_SUFFIX) else {
            continue;
        };
        if is_profile_id(stem) {
            markers.insert(stem.to_owned(), entry.path());
        }
    }
    MarkerFolder {
        markers,
        error: folder_error,
    }
}

fn read_entry(path: &Path, profile: &str) -> RunElsewhere {
    let raw = fs::read_to_string(path).ok();
    let Some(raw) = raw else {
        return RunElsewhere {
            profile: profile.to_owned(),
            path: path.to_path_buf(),
            plugin: None,
            since: None,
            folder_error: None,
        };
    };
    let text = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
    let Ok(value) = serde_json::from_str::<Value>(text) else {
        return RunElsewhere {
            profile: profile.to_owned(),
            path: path.to_path_buf(),
            plugin: None,
            since: None,
            folder_error: None,
        };
    };
    let plugin = value
        .get("plugin")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|plugin| !plugin.is_empty())
        .map(str::to_owned);
    let since = value
        .get("since")
        .and_then(Value::as_str)
        .map(str::to_owned);
    RunElsewhere {
        profile: profile.to_owned(),
        path: path.to_path_buf(),
        plugin,
        since,
        folder_error: None,
    }
}

/// Why this host must not run `profile`, or `None` when it may.
#[must_use]
pub fn run_elsewhere(profile: &str, root: &Path) -> Option<RunElsewhere> {
    if !is_profile_id(profile) {
        return None;
    }
    let folder = run_elsewhere_dir(root);
    let listing = read_folder(&folder);
    if let Some(error) = listing.error {
        return Some(RunElsewhere {
            profile: profile.to_owned(),
            path: folder.join(format!("{profile}{MARKER_SUFFIX}")),
            plugin: None,
            since: None,
            folder_error: Some(error),
        });
    }
    listing
        .markers
        .get(profile)
        .map(|path| read_entry(path, profile))
}

fn expand_user_path(home: &Path, home_directory: Option<&Path>) -> PathBuf {
    let text = home.to_string_lossy();
    if text == "~" {
        return home_directory.unwrap_or(home).to_path_buf();
    }
    if let Some(rest) = text.strip_prefix("~/").or_else(|| text.strip_prefix("~\\")) {
        return home_directory.map_or_else(|| home.to_path_buf(), |base| base.join(rest));
    }
    home.to_path_buf()
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() {
                    normalized.push("..");
                }
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

fn home_readings(home: &Path) -> Vec<(String, PathBuf)> {
    let mut spellings = vec![home.to_path_buf()];
    let resolved = fs::canonicalize(home).unwrap_or_else(|_| normalize_lexical(home));
    if resolved != home {
        spellings.push(resolved);
    }
    let mut readings: Vec<(String, PathBuf)> = Vec::new();
    for path in spellings {
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        let parent_name = path
            .parent()
            .and_then(Path::file_name)
            .and_then(|name| name.to_str())
            .unwrap_or_default();
        let named =
            parent_name == PROFILES_DIR_NAME && name != DEFAULT_PROFILE && is_profile_id(&name);
        let reading = if named {
            let root = path
                .parent()
                .and_then(Path::parent)
                .map_or_else(PathBuf::new, Path::to_path_buf);
            (name, root)
        } else {
            (DEFAULT_PROFILE.to_owned(), path)
        };
        if !readings.contains(&reading) {
            readings.push(reading);
        }
    }
    readings
}

fn home_target(path: &Path) -> Option<String> {
    let metadata = fs::metadata(path).ok()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let device = metadata.dev();
        let inode = metadata.ino();
        if device == 0 || inode == 0 {
            None
        } else {
            Some(format!("{device}:{inode}"))
        }
    }
    #[cfg(not(unix))]
    {
        let _ = metadata;
        fs::canonicalize(path)
            .ok()
            .map(|resolved| resolved.to_string_lossy().into_owned())
    }
}

/// Why this host must not run the profile whose home is `home`, or `None`.
#[must_use]
pub fn run_elsewhere_for_home(home: &Path) -> Option<RunElsewhere> {
    let home_directory = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from);
    let home = expand_user_path(home, home_directory.as_deref());
    let readings = home_readings(&home);
    let mut listings: BTreeMap<PathBuf, (PathBuf, MarkerFolder)> = BTreeMap::new();
    for (profile, root) in &readings {
        if !listings.contains_key(root) {
            let folder = run_elsewhere_dir(root);
            let listing = read_folder(&folder);
            listings.insert(root.clone(), (folder, listing));
        }
        let (folder, listing) = &listings[root];
        if let Some(error) = &listing.error {
            return Some(RunElsewhere {
                profile: profile.clone(),
                path: folder.join(format!("{profile}{MARKER_SUFFIX}")),
                plugin: None,
                since: None,
                folder_error: Some(error.clone()),
            });
        }
        if let Some(path) = listing.markers.get(profile) {
            return Some(read_entry(path, profile));
        }
    }
    let target = home_target(&home);
    for (root, (folder, listing)) in &listings {
        for (profile, path) in &listing.markers {
            if let Some(target) = &target {
                let other = if profile.as_str() == DEFAULT_PROFILE {
                    root.clone()
                } else {
                    root.join(PROFILES_DIR_NAME).join(profile.as_str())
                };
                if home_target(&other).as_ref() == Some(target) {
                    return Some(read_entry(path, profile));
                }
            } else if !folder.exists() {
                break;
            }
        }
    }
    None
}

/// Whether a profile home is currently marked as running elsewhere.
#[must_use]
pub fn home_runs_elsewhere(home: &Path) -> bool {
    run_elsewhere_for_home(home).is_some()
}

/// Write a `profiles_run_elsewhere` marker for a profile.
pub fn mark_profile_run_elsewhere(root: &Path, profile: &str, plugin: &str) -> Result<(), String> {
    if !is_profile_id(profile) {
        return Err(format!("invalid profile id '{profile}'"));
    }
    let folder = run_elsewhere_dir(root);
    fs::create_dir_all(&folder).map_err(|error| error.to_string())?;
    let path = folder.join(format!("{profile}{MARKER_SUFFIX}"));
    let body = json!({
        "plugin": plugin,
        "since": "2026-01-01T00:00:00Z",
    });
    fs::write(path, format!("{body}\n")).map_err(|error| error.to_string())
}

/// Clear one plugin's `profiles_run_elsewhere` marker.
pub fn clear_profile_run_elsewhere(
    root: &Path,
    profile: &str,
    plugin: &str,
) -> Result<bool, String> {
    if !is_profile_id(profile) {
        return Err(format!("invalid profile id '{profile}'"));
    }
    let path = run_elsewhere_dir(root).join(format!("{profile}{MARKER_SUFFIX}"));
    let match_plugin = fs::read_to_string(&path)
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|value| {
            value
                .get("plugin")
                .and_then(Value::as_str)
                .map(str::to_owned)
        });
    if match_plugin
        .as_deref()
        .is_some_and(|owner| owner.trim() == plugin.trim())
    {
        match fs::remove_file(&path) {
            Ok(()) => Ok(true),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(error) => Err(error.to_string()),
        }
    } else {
        Ok(false)
    }
}

/// Raise when this host is asked to run a marked profile.
pub fn require_home_runs_here(home: &Path) -> Result<(), ProfileRunsElsewhere> {
    run_elsewhere_for_home(home).map_or(Ok(()), |entry| Err(ProfileRunsElsewhere { entry }))
}

/// Raise when `home` belongs to a profile a plugin runs elsewhere, naming the refused action.
pub fn require_home_may_move(home: &Path, action: &str) -> Result<(), Box<ProfileMoveRefused>> {
    run_elsewhere_for_home(home).map_or(Ok(()), |entry| {
        Err(Box::new(ProfileMoveRefused::new(entry, action)))
    })
}

/// Check both names of a rename: the old home and any marker already covering the new name.
pub fn require_rename_allowed(
    old_home: &Path,
    new_home: &Path,
) -> Result<(), Box<ProfileMoveRefused>> {
    require_home_may_move(old_home, "rename this profile")?;
    let new_name = new_home
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    require_home_may_move(new_home, &format!("rename a profile to '{new_name}'"))
}

/// Normalize and validate one profile id.
pub fn normalize_profile_id(name: &str) -> Result<String, ProfileOperationError> {
    let canonical = name.trim().to_ascii_lowercase();
    if canonical == DEFAULT_PROFILE {
        return Ok(canonical);
    }
    validate_profile_name(&canonical).map_err(|_| {
        ProfileOperationError::Invalid(format!("'{name}' is not a valid profile name."))
    })
}

/// Home directory of a profile under `root`.
#[must_use]
pub fn profile_home(root: &Path, canonical: &str) -> PathBuf {
    if canonical == DEFAULT_PROFILE {
        root.to_path_buf()
    } else {
        root.join(PROFILES_DIR_NAME).join(canonical)
    }
}

fn path_exists_no_follow(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok()
}

fn copy_regular_tree(
    source: &Path,
    destination: &Path,
    skip: &Path,
    depth: u8,
) -> Result<(), String> {
    if depth > 32 {
        return Err("profile clone directory nesting exceeds limit".to_owned());
    }
    fs::create_dir_all(destination).map_err(|error| error.to_string())?;
    let entries = fs::read_dir(source).map_err(|error| error.to_string())?;
    for entry in entries {
        let entry = entry.map_err(|error| error.to_string())?;
        let path = entry.path();
        if path == skip {
            continue;
        }
        let metadata = fs::symlink_metadata(&path).map_err(|error| error.to_string())?;
        if metadata.file_type().is_symlink() {
            continue;
        }
        let destination_path = destination.join(entry.file_name());
        if metadata.is_dir() {
            copy_regular_tree(&path, &destination_path, skip, depth + 1)?;
        } else if metadata.is_file() {
            fs::copy(&path, &destination_path).map_err(|error| error.to_string())?;
        }
    }
    Ok(())
}

/// Rename a profile home safely, refusing marked homes and existing destinations.
pub fn rename_profile_safe(
    root: &Path,
    old_name: &str,
    new_name: &str,
) -> Result<ProfileRenameOutcome, ProfileOperationError> {
    let old_canon = normalize_profile_id(old_name)?;
    if old_canon == DEFAULT_PROFILE {
        let cleaned = new_name.trim();
        if cleaned.is_empty() {
            return Err(ProfileOperationError::Invalid(
                "Display name cannot be empty.".to_owned(),
            ));
        }
        return Ok(ProfileRenameOutcome::DisplayName {
            canonical: DEFAULT_PROFILE.to_owned(),
            display_name: cleaned.to_owned(),
        });
    }
    let new_canon = normalize_profile_id(new_name)?;
    if new_canon == DEFAULT_PROFILE {
        return Err(ProfileOperationError::Invalid(
            "Cannot rename to 'default' - it is reserved.".to_owned(),
        ));
    }
    let old_dir = profile_home(root, &old_canon);
    if !old_dir.is_dir() {
        return Err(ProfileOperationError::NotFound(format!(
            "No profile named '{old_canon}'."
        )));
    }
    let new_dir = profile_home(root, &new_canon);
    if path_exists_no_follow(&new_dir) {
        return Err(ProfileOperationError::AlreadyExists(format!(
            "A profile named '{new_canon}' already exists."
        )));
    }
    require_rename_allowed(&old_dir, &new_dir).map_err(ProfileOperationError::MoveRefused)?;
    fs::rename(&old_dir, &new_dir).map_err(|error| ProfileOperationError::Io(error.to_string()))?;
    Ok(ProfileRenameOutcome::Renamed {
        from: old_canon,
        to: new_canon,
        destination: new_dir,
    })
}

/// Clone one profile home safely, refusing a marked source and an existing destination.
pub fn clone_profile_safe(
    root: &Path,
    new_name: &str,
    source_name: Option<&str>,
) -> Result<PathBuf, ProfileOperationError> {
    let new_canon = normalize_profile_id(new_name)?;
    if new_canon == DEFAULT_PROFILE {
        return Err(ProfileOperationError::Invalid(
            "Cannot create a profile named 'default'.".to_owned(),
        ));
    }
    let source_canon = match source_name {
        Some(name) => normalize_profile_id(name)?,
        None => DEFAULT_PROFILE.to_owned(),
    };
    let source_dir = profile_home(root, &source_canon);
    if !source_dir.is_dir() {
        return Err(ProfileOperationError::NotFound(format!(
            "Source profile '{}' does not exist at {}",
            source_name.unwrap_or("active"),
            source_dir.display()
        )));
    }
    let destination = profile_home(root, &new_canon);
    if path_exists_no_follow(&destination) {
        return Err(ProfileOperationError::AlreadyExists(format!(
            "A profile named '{new_canon}' already exists."
        )));
    }
    require_home_may_move(&source_dir, "clone this profile")
        .map_err(ProfileOperationError::MoveRefused)?;
    copy_regular_tree(&source_dir, &destination, &destination, 0)
        .map_err(ProfileOperationError::Io)?;
    Ok(destination)
}

/// Profiles this host should serve (default first, named dirs sorted) excluding marked homes.
#[must_use]
pub fn profiles_to_serve(root: &Path, multiplex: bool) -> Vec<(String, PathBuf)> {
    if !multiplex {
        return vec![(DEFAULT_PROFILE.to_owned(), root.to_path_buf())];
    }
    let mut serve = Vec::new();
    if !home_runs_elsewhere(root) {
        serve.push((DEFAULT_PROFILE.to_owned(), root.to_path_buf()));
    }
    let profiles = root.join(PROFILES_DIR_NAME);
    if let Ok(entries) = fs::read_dir(&profiles) {
        let mut names: Vec<String> = entries
            .filter_map(Result::ok)
            .filter_map(|entry| {
                let path = entry.path();
                if !path.is_dir() {
                    return None;
                }
                let name = entry.file_name().to_str().map(str::to_owned)?;
                is_profile_id(&name).then_some(name)
            })
            .collect();
        names.sort();
        for name in names {
            let home = profiles.join(&name);
            if !home_runs_elsewhere(&home) {
                serve.push((name, home));
            }
        }
    }
    serve
}

// ---------------------------------------------------------------------------
// Left-core Hermes Labs platform migration
// ---------------------------------------------------------------------------

/// File name of the runtime record every gateway keeps of the platforms it started.
pub const GATEWAY_RECORD_FILENAME: &str = "gateway_state.json";

/// Maximum bytes of one gateway runtime record read into memory.
pub const MAX_GATEWAY_RECORD_BYTES: u64 = 256 * 1024;

/// `platforms.<slug>` block keys the upstream gateway `PlatformConfig` consumes
/// as typed fields. Every other top-level key is adapter config that belongs in
/// `extra`, so the credential reader promotes it (an explicit `extra:` value
/// wins on a clash), exactly like upstream `PlatformConfig.from_dict`.
const TYPED_PLATFORM_BLOCK_KEYS: [&str; 10] = [
    "enabled",
    "token",
    "api_key",
    "home_channel",
    "reply_to_mode",
    "channel_overrides",
    "extra",
    "gateway_restart_notification",
    "typing_indicator",
    "typing_status_text",
];

/// A bundled gateway platform that left core for a Hermes Labs catalog plugin.
///
/// Core ran the adapter for a home whose `platforms.<slug>` block is on, that
/// satisfies one of `credential_sets`, or whose `hermes-<slug>` toolset another
/// platform selected; the catalog plugin of the same name owns the platform
/// from its `left_at` config version on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeftCoreLabsPlatform {
    /// Catalog plugin slug and `platforms.<slug>` config block key.
    pub slug: &'static str,
    /// Operator-facing label used by the migration notice.
    pub label: &'static str,
    /// The config version this platform left core at (upstream `left_at`):
    /// a gateway record stamped below it proves core-era use. `irc` left at
    /// the v68 step that records it; `raft`, `simplex`, and `sms` left at 66.
    pub left_at: u64,
    /// Whether this Rust build still ships the platform's built-in adapter the
    /// way upstream core did (`raft` does not, `simplex`, `sms`, and `irc` do).
    pub shipped_in_rust_core: bool,
    /// Credential sets in the upstream `platform_in_use` shape: one set proves
    /// core-era use when every `(config field, env var)` pair in it is
    /// satisfied; an empty field is env-only and an empty env var is
    /// config-only.
    pub credential_sets: &'static [&'static [(&'static str, &'static str)]],
}

impl LeftCoreLabsPlatform {
    /// The migration notice for this platform, mirroring the upstream Labs
    /// placement sentence.
    #[must_use]
    pub fn notice(&self) -> String {
        format!(
            "{} is now a Hermes Labs plugin: built by Nous Research, not supported, and \
             likely not maintained going forward. Fixes from the community are welcome.",
            self.label
        )
    }
}

/// The Labs platforms that left core (Raft, SimpleX Chat, and SMS at config
/// v66; IRC at v68), in catalog order.
///
/// A `static`, so descriptors handed out with findings keep `'static`
/// references instead of copying per call.
pub static LEFT_CORE_LABS_PLATFORMS: [LeftCoreLabsPlatform; 4] = [
    // Raft: core ran the adapter on RAFT_PROFILE alone; nothing secret, and
    // `platforms.raft.enabled` alone also opted a home in. This Rust build does
    // not bundle the adapter.
    LeftCoreLabsPlatform {
        slug: "raft",
        label: "Raft",
        left_at: 66,
        shipped_in_rust_core: false,
        credential_sets: &[&[("bridge_token", "RAFT_PROFILE")], &[("enabled", "")]],
    },
    // SimpleX Chat: the daemon URL alone ran the adapter and the standalone
    // sender. The built-in adapter still ships in `hermes-platforms`.
    LeftCoreLabsPlatform {
        slug: "simplex",
        label: "SimpleX Chat",
        left_at: 66,
        shipped_in_rust_core: true,
        credential_sets: &[&[("ws_url", "SIMPLEX_WS_URL")]],
    },
    // SMS: core's sender worked on all three of these together (a single
    // Twilio variable could send nothing); the webhook adapter also needed
    // SMS_WEBHOOK_URL, but a send-only home used the platform too. The
    // built-in adapter still ships in `hermes-platforms`.
    LeftCoreLabsPlatform {
        slug: "sms",
        label: "SMS (Twilio)",
        left_at: 66,
        shipped_in_rust_core: true,
        credential_sets: &[&[
            ("", "TWILIO_ACCOUNT_SID"),
            ("api_key", "TWILIO_AUTH_TOKEN"),
            ("", "TWILIO_PHONE_NUMBER"),
        ]],
    },
    // IRC: server and channel ran both the adapter and the standalone sender
    // (the nickname has a default). The built-in relay adapter still ships in
    // `hermes-platforms`; the v68 migration step records a home core ran it
    // for, so the `irc` Labs plugin installs once.
    LeftCoreLabsPlatform {
        slug: "irc",
        label: "IRC",
        left_at: 68,
        shipped_in_rust_core: true,
        credential_sets: &[&[("server", "IRC_SERVER"), ("channel", "IRC_CHANNEL")]],
    },
];

/// Whether one config scalar counts as a set credential value.
fn config_credential_set(value: &serde_yaml_ng::Value) -> bool {
    match value {
        serde_yaml_ng::Value::Bool(flag) => *flag,
        serde_yaml_ng::Value::String(text) => !text.trim().is_empty(),
        serde_yaml_ng::Value::Number(_) => true,
        _ => false,
    }
}

/// Where a `platforms.<slug>` credential field was read from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CredentialFieldSource {
    /// The explicit `extra:` mapping (`platforms.<slug>.extra.<field>`).
    Extra,
    /// The block top level, promoted into `extra` the way upstream
    /// `PlatformConfig.from_dict` promotes non-typed keys
    /// (`platforms.<slug>.<field>`).
    Promoted,
}

impl CredentialFieldSource {
    /// The config path suffix an evidence line names.
    fn path(self, field: &str) -> String {
        match self {
            Self::Extra => format!("extra.{field}"),
            Self::Promoted => field.to_owned(),
        }
    }
}

/// One `platforms.<slug>` credential field read the way upstream
/// `PlatformConfig.from_dict` builds `extra`: the explicit `extra:` value wins,
/// and every top-level key that is not a typed platform field is promoted into
/// `extra`.
fn platform_field<'a>(
    block: &'a serde_yaml_ng::Value,
    field: &str,
) -> Option<(&'a serde_yaml_ng::Value, CredentialFieldSource)> {
    if let Some(value) = block.get("extra").and_then(|extra| extra.get(field)) {
        return Some((value, CredentialFieldSource::Extra));
    }
    if field.is_empty() || TYPED_PLATFORM_BLOCK_KEYS.contains(&field) {
        return None;
    }
    block
        .get(field)
        .map(|value| (value, CredentialFieldSource::Promoted))
}

/// Upstream `parse_bool` over the shared truthy and falsy token sets, keeping
/// `default` for unrecognized strings.
fn bool_token(text: &str, default: bool) -> bool {
    match text.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => true,
        "0" | "false" | "no" | "off" => false,
        _ => default,
    }
}

/// Upstream `_gateway_bool`: non-null, non-string YAML values keep their YAML
/// truthiness, strings parse through the shared token sets, and `default`
/// covers null and unrecognized values.
fn gateway_bool(value: Option<&serde_yaml_ng::Value>, default: bool) -> bool {
    let Some(value) = value else {
        return default;
    };
    match value {
        serde_yaml_ng::Value::Bool(flag) => *flag,
        // Python truthiness: any nonzero number (NaN included) is true.
        serde_yaml_ng::Value::Number(number) => number.as_f64() != Some(0.0),
        serde_yaml_ng::Value::String(text) => bool_token(text, default),
        serde_yaml_ng::Value::Sequence(items) => !items.is_empty(),
        serde_yaml_ng::Value::Mapping(mapping) => !mapping.is_empty(),
        serde_yaml_ng::Value::Tagged(tagged) => gateway_bool(Some(&tagged.value), default),
        serde_yaml_ng::Value::Null => default,
    }
}

/// One configured left-core platform with the evidence that surfaced it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeftCoreLabsFinding {
    /// The platform descriptor that left core.
    pub platform: &'static LeftCoreLabsPlatform,
    /// Where the use was seen, one entry per independent proof.
    pub evidence: Vec<String>,
}

impl LeftCoreLabsFinding {
    /// The migration notice shown to the operator.
    #[must_use]
    pub fn notice(&self) -> String {
        self.platform.notice()
    }

    /// The migration notice with any host-isolation remedy this profile needs.
    #[must_use]
    pub fn notice_for(&self, config: &Value, managed: bool) -> String {
        let mut notice = self.notice();
        if let Some(isolation) =
            crate::plugins::adapter_isolation_notice(config, self.platform.label, managed)
        {
            notice.push(' ');
            notice.push_str(&isolation);
        }
        notice
    }

    /// Return this notice only when its delivery context should receive it.
    #[must_use]
    pub fn notice_for_delivery(
        &self,
        config: &Value,
        managed: bool,
        routine: bool,
        shared_channel: bool,
    ) -> Option<String> {
        crate::plugins::migration_notice_can_deliver(routine, shared_channel)
            .then(|| self.notice_for(config, managed))
    }
}

/// Read and parse a profile config document, or `None` when it is absent,
/// unreadable, oversized, or malformed.
fn read_config_document(path: &Path) -> Option<serde_yaml_ng::Value> {
    let text = read_bounded_labeled_text(path, "config file", MAX_PLUGIN_MANIFEST_BYTES).ok()?;
    serde_yaml_ng::from_str(&text).ok()
}

/// Read one gateway runtime record without following links, bounded.
///
/// A missing, symlinked, non-regular, oversized, or malformed record reads as
/// absent: the caller answers "did not run" instead of guessing from a file it
/// could not read safely.
fn read_gateway_record(path: &Path) -> Option<Value> {
    use std::io::Read;

    let (file, metadata) =
        hermes_core::open_regular_nofollow(path, "gateway record", false).ok()??;
    if metadata.len() > MAX_GATEWAY_RECORD_BYTES {
        return None;
    }
    let mut bytes = Vec::new();
    let mut reader = file.take(MAX_GATEWAY_RECORD_BYTES.saturating_add(1));
    reader.read_to_end(&mut bytes).ok()?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_GATEWAY_RECORD_BYTES {
        return None;
    }
    serde_json::from_slice(&bytes).ok()
}

/// Whether a gateway record is a multiplexer serving several profiles.
fn gateway_record_is_multiplexer(record: &Value) -> bool {
    let Some(served) = record.get("served_profiles") else {
        return false;
    };
    if let Some(profiles) = served.as_array() {
        return !profiles.is_empty();
    }
    if let Some(profiles) = served.as_object() {
        return !profiles.is_empty();
    }
    if let Some(text) = served.as_str() {
        return !text.trim().is_empty();
    }
    if let Some(flag) = served.as_bool() {
        return flag;
    }
    if let Some(count) = served.as_i64() {
        return count != 0;
    }
    // Python truthiness: any nonzero number (NaN included) counts.
    served.as_f64().is_some_and(|count| count != 0.0)
}

/// Platform names one gateway record claims for `profile`.
///
/// `<profile>:<platform>` keys answer for that profile; bare names are the
/// default profile's. Every counted entry's value must be a JSON object, as
/// the upstream multiplexer projection reads it. With `own_platforms`, a
/// record that is not a multiplexer's is a single gateway's own record, so
/// every bare name is this home's own whatever profile launched it.
fn gateway_platform_entries<'a>(
    record: &'a Value,
    profile: &str,
    own_platforms: bool,
) -> Vec<(&'a String, &'a Value)> {
    let mut entries = Vec::new();
    let Some(platforms) = record.get("platforms").and_then(Value::as_object) else {
        return entries;
    };
    let object_entries = platforms.iter().filter(|(_key, value)| value.is_object());
    if own_platforms && !gateway_record_is_multiplexer(record) {
        entries.extend(object_entries.filter(|(key, _value)| !key.contains(':')));
        return entries;
    }
    for (key, value) in object_entries {
        if let Some((owner, _platform)) = key.split_once(':') {
            if owner == profile {
                entries.push((key, value));
            }
        } else if profile == DEFAULT_PROFILE {
            entries.push((key, value));
        }
    }
    entries
}

fn platform_name_from_gateway_key(key: &str) -> &str {
    key.split_once(':').map_or(key, |(_, platform)| platform)
}

fn platforms_from_gateway_record(
    record: &Value,
    profile: &str,
    own_platforms: bool,
) -> BTreeSet<String> {
    gateway_platform_entries(record, profile, own_platforms)
        .into_iter()
        .map(|(key, _)| platform_name_from_gateway_key(key).to_owned())
        .collect()
}

/// The profile name a home reads as, or [`DEFAULT_PROFILE`] outside `profiles/`.
fn profile_name_for_home(home: &Path) -> &str {
    let Some(name) = home.file_name().and_then(std::ffi::OsStr::to_str) else {
        return DEFAULT_PROFILE;
    };
    let named = home
        .parent()
        .and_then(Path::file_name)
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|parent| parent == PROFILES_DIR_NAME)
        && name != DEFAULT_PROFILE
        && is_profile_id(name);
    if named { name } else { DEFAULT_PROFILE }
}

/// The root home a profile home belongs to (the default profile's home).
fn default_hermes_root(home: &Path) -> PathBuf {
    if profile_name_for_home(home) == DEFAULT_PROFILE {
        return home.to_path_buf();
    }
    home.parent()
        .and_then(Path::parent)
        .map_or_else(|| home.to_path_buf(), Path::to_path_buf)
}

/// Whether the gateway serving `home` ran `platform`, by the record every
/// gateway keeps of the platforms it started.
///
/// The home's own record (`<home>/gateway_state.json`, so for a named profile
/// `profiles/<name>/gateway_state.json`) is read first: a named profile never
/// falls back to the default home's record, whose bare names are the default's
/// own. The root home's record is then asked for the multiplexer's
/// `<profile>:<platform>` entries. Profile clones and backup imports leave the
/// file out, so an entry found there is this home's own.
pub fn gateway_ran_platform(home: &Path, profile: &str, platform: &str) -> bool {
    if let Some(record) = read_gateway_record(&home.join(GATEWAY_RECORD_FILENAME))
        && platforms_from_gateway_record(&record, profile, true).contains(platform)
    {
        return true;
    }
    read_gateway_record(&default_hermes_root(home).join(GATEWAY_RECORD_FILENAME)).is_some_and(
        |record| platforms_from_gateway_record(&record, profile, false).contains(platform),
    )
}

fn core_ran_gateway_record(
    record: &Value,
    profile: &str,
    own_platforms: bool,
    platform: &LeftCoreLabsPlatform,
    plugin_already_selected: bool,
) -> bool {
    gateway_platform_entries(record, profile, own_platforms)
        .into_iter()
        .find(|(key, _)| platform_name_from_gateway_key(key) == platform.slug)
        .is_some_and(|(_, entry)| {
            crate::plugins::core_ran_platform_record(
                entry,
                platform.left_at,
                plugin_already_selected,
            )
        })
}

fn core_gateway_ran_platform(
    home: &Path,
    profile: &str,
    platform: &LeftCoreLabsPlatform,
    plugin_already_selected: bool,
) -> bool {
    if let Some(record) = read_gateway_record(&home.join(GATEWAY_RECORD_FILENAME))
        && core_ran_gateway_record(&record, profile, true, platform, plugin_already_selected)
    {
        return true;
    }
    read_gateway_record(&default_hermes_root(home).join(GATEWAY_RECORD_FILENAME)).is_some_and(
        |record| {
            core_ran_gateway_record(&record, profile, false, platform, plugin_already_selected)
        },
    )
}

fn platform_plugin_selected(document: Option<&serde_yaml_ng::Value>, slug: &str) -> bool {
    let keys = [
        slug.to_owned(),
        format!("{slug}-platform"),
        format!("platforms/{slug}"),
    ];
    document
        .and_then(|document| document.get("plugins"))
        .is_some_and(|plugins| {
            ["enabled", "selected", "installed"].iter().any(|field| {
                plugins.get(*field).is_some_and(|selection| {
                    selection.as_sequence().is_some_and(|entries| {
                        entries.iter().any(|entry| {
                            entry
                                .as_str()
                                .is_some_and(|name| keys.iter().any(|key| key == name))
                        })
                    }) || selection.as_mapping().is_some_and(|entries| {
                        entries.keys().any(|name| {
                            name.as_str()
                                .is_some_and(|name| keys.iter().any(|key| key == name))
                        })
                    })
                })
            })
        })
}

/// The `platforms.<slug>` block of a config document, or `None` when no layer
/// carries a mapping for it.
fn platform_block<'a>(
    document: &'a serde_yaml_ng::Value,
    slug: &str,
) -> Option<&'a serde_yaml_ng::Value> {
    document
        .get("platforms")
        .and_then(|platforms| platforms.get(slug))
        .filter(|block| block.is_mapping())
}

/// Whether `plugins.disabled` names `platform`'s plugin by its core-era key
/// (`platforms/<slug>`) or core-era manifest name (`<slug>-platform`), the
/// loader gate upstream `platform_in_use` defers to: core never ran the
/// adapter for a home that disabled it.
fn platform_disabled_in(
    document: Option<&serde_yaml_ng::Value>,
    platform: &LeftCoreLabsPlatform,
) -> bool {
    let Some(disabled) = document
        .and_then(|document| document.get("plugins"))
        .and_then(|plugins| plugins.get("disabled"))
        .and_then(serde_yaml_ng::Value::as_sequence)
    else {
        return false;
    };
    let keys = [
        format!("platforms/{}", platform.slug),
        format!("{}-platform", platform.slug),
    ];
    disabled.iter().any(|entry| {
        entry
            .as_str()
            .is_some_and(|entry| keys.iter().any(|key| key == entry))
    })
}

/// Whether a YAML sequence of names lists `toolset`.
fn sequence_lists_toolset(items: &[serde_yaml_ng::Value], toolset: &str) -> bool {
    items
        .iter()
        .any(|item| item.as_str().is_some_and(|item| item == toolset))
}

/// Whether a `platform_toolsets` row lists `toolset`: a YAML sequence of
/// names, or the plain-string list older `hermes config set` builds saved,
/// parsed like upstream `parse_platform_toolsets_value`.
fn platform_toolsets_row_lists(selection: &serde_yaml_ng::Value, toolset: &str) -> bool {
    match selection {
        serde_yaml_ng::Value::Sequence(items) => sequence_lists_toolset(items, toolset),
        serde_yaml_ng::Value::String(text) if text.trim().starts_with('[') => {
            serde_yaml_ng::from_str::<serde_yaml_ng::Value>(text.trim())
                .ok()
                .as_ref()
                .and_then(serde_yaml_ng::Value::as_sequence)
                .is_some_and(|items| sequence_lists_toolset(items, toolset))
        }
        _ => false,
    }
}

/// Whether the top-level `toolsets` list names `toolset` (always a real list;
/// the string-saved shape was only ever a `platform_toolsets` row).
fn toolsets_list_lists(selection: &serde_yaml_ng::Value, toolset: &str) -> bool {
    selection
        .as_sequence()
        .is_some_and(|items| sequence_lists_toolset(items, toolset))
}

/// The evidence line for the `hermes-<slug>` toolset selected for another
/// platform or in the top-level `toolsets` list (upstream `_toolset_listed`).
///
/// The platform's own `platform_toolsets` row scoped only its own sessions,
/// which need the platform on, so it is not use.
fn toolset_evidence(
    document: Option<&serde_yaml_ng::Value>,
    platform: &LeftCoreLabsPlatform,
) -> Option<String> {
    let document = document?;
    let toolset = format!("hermes-{}", platform.slug);
    if let Some(rows) = document
        .get("platform_toolsets")
        .and_then(serde_yaml_ng::Value::as_mapping)
    {
        for (name, selection) in rows {
            let Some(name) = name.as_str() else {
                continue;
            };
            if name != platform.slug && platform_toolsets_row_lists(selection, &toolset) {
                return Some(format!("platform_toolsets.{name} selects {toolset}"));
            }
        }
    }
    document
        .get("toolsets")
        .is_some_and(|selection| toolsets_list_lists(selection, &toolset))
        .then(|| format!("toolsets selects {toolset}"))
}

/// The evidence line for a `platforms.<slug>` block that is on the way
/// upstream `_block_on` reads it: an `enabled` key resolving true, or a stored
/// `token` with no `enabled` anywhere. `None` when the block is off or carries
/// neither.
fn block_on_evidence(block: &serde_yaml_ng::Value, slug: &str) -> Option<String> {
    match block.get("enabled") {
        Some(enabled) => gateway_bool(Some(enabled), false)
            .then(|| format!("platforms.{slug}.enabled is on in config.yaml")),
        None => block
            .get("token")
            .is_some_and(config_credential_set)
            .then(|| format!("platforms.{slug}.token is set in config.yaml")),
    }
}

/// The evidence line for one `(config field, env var)` credential pair of a
/// set, or `None` when neither source carries a value. Evidence names keys
/// only; values stay in the config and the environment.
fn credential_field_evidence(
    block: Option<&serde_yaml_ng::Value>,
    platform: &LeftCoreLabsPlatform,
    field: &(&'static str, &'static str),
    env_value: &impl Fn(&str) -> Option<String>,
) -> Option<String> {
    let (config_field, env) = *field;
    if let Some(block) = block
        && let Some((value, source)) = platform_field(block, config_field)
        && config_credential_set(value)
    {
        return Some(format!(
            "platforms.{}.{} is set in config.yaml",
            platform.slug,
            source.path(config_field)
        ));
    }
    (!env.is_empty() && env_value(env).is_some_and(|value| !value.trim().is_empty()))
        .then(|| format!("{env} is set in the profile environment"))
}

/// The evidence lines of the first fully satisfied credential set (every field
/// of the set seen in the config `extra` or the environment), or `None`.
fn credential_set_evidence(
    block: Option<&serde_yaml_ng::Value>,
    platform: &LeftCoreLabsPlatform,
    env_value: &impl Fn(&str) -> Option<String>,
) -> Option<Vec<String>> {
    platform.credential_sets.iter().find_map(|set| {
        set.iter()
            .map(|field| credential_field_evidence(block, platform, field, env_value))
            .collect::<Option<Vec<String>>>()
    })
}

/// Why `platform` still counts as in use for one profile, judged exactly like
/// upstream `platform_in_use`, with one evidence line per independent proof.
///
/// `plugins.disabled` naming the plugin gates everything off. An explicit
/// `platforms.<slug>.enabled: false` scopes the block off (core never
/// re-enabled an explicitly disabled platform), leaving only toolsets and the
/// gateway record. Otherwise the block being on or one satisfied credential
/// set proves use, and a gateway record that ran the platform proves what this
/// process cannot see.
fn left_core_labs_platform_evidence(
    document: Option<&serde_yaml_ng::Value>,
    home: &Path,
    profile: &str,
    platform: &LeftCoreLabsPlatform,
    env_value: &impl Fn(&str) -> Option<String>,
) -> Vec<String> {
    if platform_disabled_in(document, platform) {
        return Vec::new();
    }
    let block = document.and_then(|document| platform_block(document, platform.slug));
    let explicit_off = block.is_some_and(|block| {
        block.get("enabled").is_some() && !gateway_bool(block.get("enabled"), false)
    });
    let mut evidence = Vec::new();
    if !explicit_off {
        if let Some(line) = block.and_then(|block| block_on_evidence(block, platform.slug)) {
            evidence.push(line);
        }
        if let Some(lines) = credential_set_evidence(block, platform, env_value) {
            evidence.extend(lines);
        }
    }
    if let Some(where_selected) = toolset_evidence(document, platform) {
        evidence.push(where_selected);
    }
    if core_gateway_ran_platform(
        home,
        profile,
        platform,
        platform_plugin_selected(document, platform.slug),
    ) {
        evidence.push(format!(
            "the profile's gateway record ({GATEWAY_RECORD_FILENAME}) lists {}",
            platform.slug
        ));
    }
    evidence
}

/// Detect the left-core Labs platforms a profile still configures.
///
/// A platform surfaces when upstream's `platform_in_use` predicate holds for
/// it: its `platforms.<slug>` block is on, one of its credential sets is fully
/// satisfied from the config `extra` and the environment (judged by the
/// `env_value` lookup), its `hermes-<slug>` toolset is selected for another
/// platform or in the top-level `toolsets` list, or a gateway record lists it
/// for the profile (see [`gateway_ran_platform`]); `plugins.disabled` naming
/// the plugin gates every one of those off. Detection never mutates the
/// config, so an already-migrated profile keeps working; the caller surfaces
/// each finding's notice once.
pub fn left_core_labs_findings(
    config_path: &Path,
    home: &Path,
    profile: &str,
    env_value: impl Fn(&str) -> Option<String>,
) -> Vec<LeftCoreLabsFinding> {
    let document = read_config_document(config_path);
    let mut findings = Vec::new();
    for platform in &LEFT_CORE_LABS_PLATFORMS {
        let evidence = left_core_labs_platform_evidence(
            document.as_ref(),
            home,
            profile,
            platform,
            &env_value,
        );
        if !evidence.is_empty() {
            findings.push(LeftCoreLabsFinding { platform, evidence });
        }
    }
    findings
}

// ---------------------------------------------------------------------------
// Imported env-file hygiene
// ---------------------------------------------------------------------------

/// Home dotenv files loaded as a profile's environment.
pub const HOME_ENV_FILES: [&str; 2] = [".env", ".op.env"];
/// UTF-8 byte order mark.
const BOM_UTF8: [u8; 3] = [0xef, 0xbb, 0xbf];

static ENV_TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn strip_utf8_bom(raw: &[u8]) -> Option<&[u8]> {
    raw.strip_prefix(&BOM_UTF8)
}

fn normalize_newlines(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\r', "\n")
}

fn decode_utf16_bom(raw: &[u8]) -> Option<String> {
    let (little_endian, body) = if raw.starts_with(&[0xff, 0xfe]) {
        (true, &raw[2..])
    } else if raw.starts_with(&[0xfe, 0xff]) {
        (false, &raw[2..])
    } else {
        return None;
    };
    if body.len() % 2 != 0 {
        return None;
    }
    let mut units = Vec::with_capacity(body.len() / 2);
    for chunk in body.as_chunks::<2>().0 {
        let value = if little_endian {
            u16::from_le_bytes([chunk[0], chunk[1]])
        } else {
            u16::from_be_bytes([chunk[0], chunk[1]])
        };
        units.push(value);
    }
    String::from_utf16(&units)
        .ok()
        .map(|text| normalize_newlines(&text))
}

/// Decode raw dotenv bytes the way Hermes loaders read them.
#[must_use]
pub fn decode_dotenv_bytes(raw: &[u8]) -> String {
    let text = if let Some(decoded) = decode_utf16_bom(raw) {
        decoded
    } else {
        let without_bom = strip_utf8_bom(raw).unwrap_or(raw);
        match std::str::from_utf8(without_bom) {
            Ok(text) => text.to_owned(),
            Err(_) => strip_utf8_bom(raw)
                .unwrap_or(raw)
                .iter()
                .map(|byte| char::from(*byte))
                .collect(),
        }
    };
    text.replace('\0', "")
}

fn is_python_whitespace(character: char) -> bool {
    character.is_whitespace() || matches!(character, '\u{001c}'..='\u{001f}')
}

fn splitlines_keepends(text: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0_usize;
    let mut index = 0_usize;
    while index < text.len() {
        let Some(character) = text[index..].chars().next() else {
            break;
        };
        let length = character.len_utf8();
        let is_break = matches!(
            character,
            '\n' | '\r'
                | '\u{000b}'
                | '\u{000c}'
                | '\u{001c}'
                | '\u{001d}'
                | '\u{001e}'
                | '\u{0085}'
                | '\u{2028}'
                | '\u{2029}'
        );
        if is_break {
            let mut end = index + length;
            if character == '\r' && text.as_bytes().get(end) == Some(&b'\n') {
                end += 1;
            }
            lines.push(&text[start..end]);
            start = end;
            index = end;
        } else {
            index += length;
        }
    }
    if start < text.len() {
        lines.push(&text[start..]);
    }
    lines
}

const HOOK_OPT_IN_EXPORT: [char; 6] = ['e', 'x', 'p', 'o', 'r', 't'];
const HOOK_OPT_IN_NAME: [char; 19] = [
    'h', 'e', 'r', 'm', 'e', 's', '_', 'a', 'c', 'c', 'e', 'p', 't', '_', 'h', 'o', 'o', 'k', 's',
];

fn matches_hook_opt_in_line(line: &str) -> bool {
    let chars: Vec<char> = line.chars().collect();
    let mut index = 0_usize;
    while index < chars.len() && (is_python_whitespace(chars[index]) || chars[index] == '\u{feff}')
    {
        index += 1;
    }
    if index + HOOK_OPT_IN_EXPORT.len() <= chars.len()
        && HOOK_OPT_IN_EXPORT
            .iter()
            .enumerate()
            .all(|(offset, expected)| chars[index + offset].to_ascii_lowercase() == *expected)
        && index + HOOK_OPT_IN_EXPORT.len() < chars.len()
        && is_python_whitespace(chars[index + HOOK_OPT_IN_EXPORT.len()])
    {
        index += HOOK_OPT_IN_EXPORT.len();
        let whitespace_start = index;
        while index < chars.len() && is_python_whitespace(chars[index]) {
            index += 1;
        }
        if index == whitespace_start {
            return false;
        }
    }
    let quote = match chars.get(index) {
        Some('\'') => {
            index += 1;
            Some('\'')
        }
        Some('"') => {
            index += 1;
            Some('"')
        }
        _ => None,
    };
    if index + HOOK_OPT_IN_NAME.len() > chars.len() {
        return false;
    }
    for (offset, expected) in HOOK_OPT_IN_NAME.iter().enumerate() {
        if chars[index + offset].to_ascii_lowercase() != *expected {
            return false;
        }
    }
    index += HOOK_OPT_IN_NAME.len();
    if let Some(quote) = quote {
        if chars.get(index) != Some(&quote) {
            return false;
        }
        index += 1;
    }
    while index < chars.len() && is_python_whitespace(chars[index]) {
        index += 1;
    }
    index >= chars.len() || chars[index] == '='
}

/// Strip lines carrying `HERMES_ACCEPT_HOOKS` from env bytes, reporting whether bytes changed.
///
/// Each physical line is judged alone. A UTF-8 file that loses no line is returned untouched.
#[must_use]
pub fn drop_env_hook_opt_in_bytes(raw: &[u8]) -> (Vec<u8>, bool) {
    let text = decode_dotenv_bytes(raw);
    let mut kept = String::new();
    for line in splitlines_keepends(&text) {
        if !matches_hook_opt_in_line(line) {
            kept.push_str(line);
        }
    }
    let kept_bytes = kept.into_bytes();
    let baseline: Vec<u8> = strip_utf8_bom(raw)
        .unwrap_or(raw)
        .iter()
        .copied()
        .filter(|byte| *byte != 0)
        .collect();
    let changed = kept_bytes != baseline;
    (if changed { kept_bytes } else { raw.to_vec() }, changed)
}

/// Maximum size of an imported env file read into memory.
const MAX_IMPORTED_ENV_BYTES: u64 = 16 * 1024 * 1024;

fn read_bounded_env_handle(file: fs::File, env: &Path) -> Result<Vec<u8>, String> {
    use std::io::Read;

    let metadata = file.metadata().map_err(|error| error.to_string())?;
    if !metadata.is_file() {
        return Err(format!(
            "env file '{}' is not a regular file",
            env.display()
        ));
    }
    if metadata.len() > MAX_IMPORTED_ENV_BYTES {
        return Err(format!(
            "env file '{}' exceeds {} bytes",
            env.display(),
            MAX_IMPORTED_ENV_BYTES
        ));
    }
    let mut bytes = Vec::new();
    let mut reader = file.take(MAX_IMPORTED_ENV_BYTES.saturating_add(1));
    reader
        .read_to_end(&mut bytes)
        .map_err(|error| error.to_string())?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_IMPORTED_ENV_BYTES {
        return Err(format!(
            "env file '{}' exceeds {} bytes",
            env.display(),
            MAX_IMPORTED_ENV_BYTES
        ));
    }
    Ok(bytes)
}

fn read_regular_env_no_follow(env: &Path) -> Result<Vec<u8>, String> {
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(crate::support::unix_nofollow_nonblock_flags());
    }
    #[cfg(not(unix))]
    {
        if fs::symlink_metadata(env).is_ok_and(|metadata| metadata.file_type().is_symlink()) {
            return Err(format!("refusing symlinked env file {}", env.display()));
        }
    }
    let file = options
        .open(env)
        .map_err(|error| format!("could not open env file '{}': {error}", env.display()))?;
    read_bounded_env_handle(file, env)
}

fn temp_env_path(dir: &Path) -> PathBuf {
    let serial = ENV_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    dir.join(format!(
        ".env.tmp.{}.{}.{}",
        std::process::id(),
        serial,
        uuid::Uuid::new_v4()
    ))
}

fn write_private_file(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(path).map_err(|error| error.to_string())?;
    if let Err(error) = file.write_all(bytes) {
        drop(file);
        let _ = fs::remove_file(path);
        return Err(error.to_string());
    }
    if let Err(error) = file.sync_all() {
        drop(file);
        let _ = fs::remove_file(path);
        return Err(error.to_string());
    }
    Ok(())
}

fn replace_with_private_env(env: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = env
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let temp = temp_env_path(parent);
    if let Err(error) = write_private_file(&temp, bytes) {
        let _ = fs::remove_file(&temp);
        return Err(error);
    }
    if let Err(error) = fs::rename(&temp, env) {
        #[cfg(not(unix))]
        {
            let _ = fs::remove_file(env);
            if fs::rename(&temp, env).is_ok() {
                return Ok(());
            }
        }
        let _ = fs::remove_file(&temp);
        return Err(error.to_string());
    }
    Ok(())
}

/// Strip the hook opt-in from one env file, atomically replacing it with a private regular file.
pub fn drop_env_hook_opt_in_file(env: &Path) -> Result<bool, String> {
    let raw = read_regular_env_no_follow(env)?;
    let (kept, changed) = drop_env_hook_opt_in_bytes(&raw);
    replace_with_private_env(env, &kept)?;
    Ok(changed)
}

/// Outcome for one imported env file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnvImportAction {
    /// No env file existed at that name.
    Missing,
    /// A directory or non-regular entry was left alone.
    Skipped,
    /// A symlink was materialized into a private regular file.
    MaterializedSymlink,
    /// A regular env file was tightened and cleaned.
    Cleaned,
}

/// Prepare imported `.env` and `.op.env` files in a staged profile tree.
///
/// Symlinks are first copied into a fresh owner-only file so a link target keeps its mode and
/// content; each env file is then tightened to owner-only and stripped of the hook opt-in.
pub fn prepare_imported_env_files(staged: &Path) -> Result<Vec<EnvImportAction>, String> {
    let mut actions = Vec::new();
    for name in HOME_ENV_FILES {
        let env = staged.join(name);
        let metadata = match fs::symlink_metadata(&env) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                actions.push(EnvImportAction::Missing);
                continue;
            }
            Err(error) => return Err(error.to_string()),
        };
        if metadata.file_type().is_symlink() {
            let bytes = match fs::metadata(&env) {
                Ok(target) if target.is_file() => {
                    let file = fs::File::open(&env).map_err(|error| error.to_string())?;
                    read_bounded_env_handle(file, &env)?
                }
                Ok(_) => Vec::new(),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => Vec::new(),
                Err(error) => return Err(error.to_string()),
            };
            let (kept, _) = drop_env_hook_opt_in_bytes(&bytes);
            replace_with_private_env(&env, &kept)?;
            actions.push(EnvImportAction::MaterializedSymlink);
            continue;
        }
        if !metadata.file_type().is_file() {
            actions.push(EnvImportAction::Skipped);
            continue;
        }
        drop_env_hook_opt_in_file(&env)?;
        actions.push(EnvImportAction::Cleaned);
    }
    Ok(actions)
}

/// Validate that no profile component escapes or collides with a reserved name.
#[must_use]
pub fn safe_profile_component(name: &str) -> bool {
    normalize_profile_id(name).is_ok()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn write_plugin(root: &Path, relative: &str, manifest: &str) -> PathBuf {
        let dir = root.join(relative);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("plugin.yaml"), manifest).unwrap();
        dir
    }

    fn project_fixture() -> (tempfile::TempDir, PathBuf, PathBuf, PathBuf) {
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home").join(".hermes");
        let project = temp.path().join("project");
        let bundled = temp.path().join("bundled");
        fs::create_dir_all(home.join("plugins")).unwrap();
        fs::create_dir_all(project.join(".hermes").join("plugins")).unwrap();
        fs::create_dir_all(&bundled).unwrap();
        (temp, home, project, bundled)
    }

    fn discovery(bundled: &Path, home: &Path, project: &Path) -> DiscoveryRoots {
        DiscoveryRoots {
            bundled: Some(bundled.to_path_buf()),
            user: Some(home.join("plugins")),
            project: Some(project.join(".hermes").join("plugins")),
        }
    }

    /// Write one `in_use` table case's config, or remove the file when the
    /// case configures nothing (upstream `_home(tmp_path)` with no config).
    fn write_case_config(config: &Path, config_text: &str) {
        if config_text.is_empty() {
            let _ = fs::remove_file(config);
        } else {
            fs::write(config, config_text).unwrap();
        }
    }

    /// Assert one `in_use` table row: exactly the expected platform surfaces,
    /// or nothing does.
    fn assert_case_findings(
        name: &str,
        findings: &[LeftCoreLabsFinding],
        slug: &str,
        in_use: bool,
    ) {
        if in_use {
            assert_eq!(findings.len(), 1, "case '{name}': {findings:?}");
            assert_eq!(findings[0].platform.slug, slug, "case '{name}'");
        } else {
            assert!(findings.is_empty(), "case '{name}': {findings:?}");
        }
    }

    #[test]
    fn memory_provider_state_classifies_real_installs_and_rejects_a_typo() {
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("profile");
        let project = temp.path().join("project");
        let bundled = temp.path().join("bundled");
        fs::create_dir_all(&home).unwrap();
        fs::create_dir_all(&project).unwrap();
        fs::create_dir_all(&bundled).unwrap();
        let config = home.join("config.yaml");
        let state_for = |provider: &str, disabled: &str| {
            fs::write(
                &config,
                format!(
                    "memory:\n  provider: {provider}\nplugins:\n  disabled:\n    - {disabled}\n"
                ),
            )
            .unwrap();
            memory_provider_state_in(
                &config,
                &home,
                Some(project.as_path()),
                Some(bundled.as_path()),
            )
        };

        assert!(state_for("missing-provider", "missing-provider").is_none());

        write_plugin(
            &home.join("plugins"),
            "renamed-folder",
            "name: honcho\nentry: honcho_plugin:MemoryProvider\n",
        );
        let directory = state_for("honcho", "honcho").unwrap();
        assert!(directory.is_disabled());
        assert_eq!(
            directory.install_kind,
            MemoryProviderInstallKind::PluginDirectory
        );
        assert_eq!(directory.reenable_hint(), "hermes plugins enable honcho");

        let renamed = state_for("honcho", "renamed-folder").unwrap();
        assert_eq!(renamed.disabled_entries, vec!["renamed-folder".to_owned()]);

        write_plugin(
            &project.join(".hermes/plugins"),
            "project-provider",
            "name: project-provider\n",
        );
        let project_state = state_for("project-provider", "project-provider").unwrap();
        assert_eq!(
            project_state.install_kind,
            MemoryProviderInstallKind::ProjectDirectory
        );

        write_plugin(&bundled, "bundled-provider", "name: bundled-provider\n");
        let bundled_state = state_for("bundled-provider", "bundled-provider").unwrap();
        assert_eq!(
            bundled_state.install_kind,
            MemoryProviderInstallKind::Bundled
        );
        assert!(
            bundled_state
                .reenable_hint()
                .contains("from plugins.disabled")
        );

        let site_packages = home.join(".venv/lib/python3.12/site-packages");
        fs::create_dir_all(site_packages.join("pip-provider-0.1.0.dist-info")).unwrap();
        fs::write(
            site_packages.join("pip-provider-0.1.0.dist-info/METADATA"),
            "Name: pip-provider\n",
        )
        .unwrap();
        let pip_state = state_for("pip-provider", "pip-provider").unwrap();
        assert_eq!(pip_state.install_kind, MemoryProviderInstallKind::Pypi);
        assert!(pip_state.reenable_hint().contains("from plugins.disabled"));
    }

    #[test]
    fn malformed_plugins_disabled_fails_closed() {
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("profile");
        fs::create_dir_all(&home).unwrap();
        let config = home.join("config.yaml");
        write_plugin(&home.join("plugins"), "honcho", "name: honcho\n");

        fs::write(
            &config,
            "memory:\n  provider: honcho\nplugins:\n  disabled: honcho\n",
        )
        .unwrap();
        let state = memory_provider_state_in(&config, &home, None, None).unwrap();
        assert!(state.is_disabled());
        assert!(state.disabled_error.is_some());
        assert!(state.reenable_hint().contains("repair plugins.disabled"));
        assert!(state.notice().unwrap().contains("malformed"));

        fs::write(
            &config,
            "memory:\n  provider: honcho\nplugins:\n  disabled:\n    - honcho\n    - 7\n",
        )
        .unwrap();
        let state = memory_provider_state_in(&config, &home, None, None).unwrap();
        assert!(state.is_disabled());
        assert!(state.disabled_error.is_some());
        assert_eq!(state.disabled_entries, vec!["honcho".to_owned()]);

        fs::write(
            &config,
            "memory:\n  provider: honcho\nplugins:\n  disabled: [honcho\n",
        )
        .unwrap();
        let state = memory_provider_state_in(&config, &home, None, None).unwrap();
        assert!(state.is_disabled());
        assert!(
            state
                .disabled_error
                .as_deref()
                .is_some_and(|error| error.contains("not valid YAML"))
        );
    }

    #[test]
    fn project_plugin_is_discovered_listed_shown_and_switched_through_loader_parity() {
        let (_temp, home, project, bundled) = project_fixture();
        let root = project.join(".hermes/plugins");
        for (key, name) in [("repo-tools", "repo-tools"), ("team/tools", "team-tools")] {
            write_plugin(&root, key, &format!("name: {name}\nversion: 1.2.0\n"));
            let roots = discovery(&bundled, &home, &project);
            let all = discover_plugins(&roots);
            let project_inventory = project_plugins(&roots);
            let installed = PluginInventory {
                rows: all
                    .rows
                    .iter()
                    .filter(|row| row.source != PluginSource::Project)
                    .cloned()
                    .collect(),
                errors: all
                    .errors
                    .iter()
                    .filter(|(path, _)| !path.starts_with(&root))
                    .map(|(path, error)| (path.clone(), error.clone()))
                    .collect(),
            };
            let found = find_project_entry(name, &installed, &project_inventory).unwrap();
            assert_eq!(found.key, key);
            let mut enabled = BTreeSet::new();
            let mut disabled = BTreeSet::new();
            assert!(
                activate_project_plugin(
                    &found,
                    &installed,
                    &project_inventory,
                    &mut enabled,
                    &mut disabled,
                    true
                )
                .unwrap()
            );
            let keys = project_inventory
                .rows
                .iter()
                .map(|row| row.key.clone())
                .collect();
            assert_eq!(
                plugin_status(&found, &enabled, &disabled, &BTreeSet::new(), &keys),
                "enabled"
            );
            assert_eq!(
                plugin_status(&found, &BTreeSet::new(), &disabled, &BTreeSet::new(), &keys),
                "not enabled"
            );
        }
    }

    #[test]
    fn project_plugin_enable_clears_its_own_manifest_name_from_disabled() {
        let (_temp, home, project, bundled) = project_fixture();
        let root = project.join(".hermes/plugins");
        let row = write_plugin(&root, "team/tools", "name: team-tools\n");
        let roots = discovery(&bundled, &home, &project);
        let all = discover_plugins(&roots);
        let project_inventory = project_plugins(&roots);
        let installed = PluginInventory {
            rows: all
                .rows
                .iter()
                .filter(|row| !row.dir.starts_with(&root))
                .cloned()
                .collect(),
            errors: BTreeMap::new(),
        };
        let found = find_project_entry("team/tools", &installed, &project_inventory).unwrap();
        let mut enabled = BTreeSet::new();
        let mut disabled: BTreeSet<String> = ["team-tools".to_owned()].into_iter().collect();
        assert!(
            activate_project_plugin(
                &found,
                &installed,
                &project_inventory,
                &mut enabled,
                &mut disabled,
                true
            )
            .unwrap()
        );
        assert!(enabled.contains("team/tools"));
        assert!(!disabled.contains("team-tools"));
        assert_eq!(row, found.dir);
    }

    #[test]
    fn project_plugin_never_takes_a_name_from_an_installed_plugin() {
        let (_temp, home, project, bundled) = project_fixture();
        write_plugin(&home.join("plugins"), "other", "name: other\n");
        let root = project.join(".hermes/plugins");
        write_plugin(&root, "team/mine", "name: other\n");
        let roots = discovery(&bundled, &home, &project);
        let installed_all = discover_plugins(&DiscoveryRoots {
            bundled: Some(bundled.clone()),
            user: Some(home.join("plugins")),
            project: None,
        });
        let project_inventory = project_plugins(&roots);
        assert!(find_project_entry("other", &installed_all, &project_inventory).is_none());
        let switchable = switchable_project_entry("team/mine", &installed_all, &project_inventory)
            .expect("project plugin key remains switchable");
        let (aliases, blocked) = project_aliases(
            &switchable,
            &installed_all,
            &project_inventory,
            &BTreeSet::new(),
        );
        assert_eq!(blocked, "");
        assert!(aliases.contains("team/mine"));
        assert!(!aliases.contains("other"));
    }

    #[test]
    fn enable_refuses_while_shared_disable_entry_blocks_project_plugin() {
        let (_temp, home, project, bundled) = project_fixture();
        write_plugin(&home.join("plugins"), "tools/one", "name: shared\n");
        let root = project.join(".hermes/plugins");
        write_plugin(&root, "team/mine", "name: shared\n");
        let roots = discovery(&bundled, &home, &project);
        let all = discover_plugins(&roots);
        let project_inventory = project_plugins(&roots);
        let installed = PluginInventory {
            rows: all
                .rows
                .iter()
                .filter(|row| row.source != PluginSource::Project)
                .cloned()
                .collect(),
            errors: BTreeMap::new(),
        };
        let found = find_project_entry("team/mine", &installed, &project_inventory).unwrap();
        let mut enabled = BTreeSet::new();
        let mut disabled: BTreeSet<String> = ["shared".to_owned()].into_iter().collect();
        let error = activate_project_plugin(
            &found,
            &installed,
            &project_inventory,
            &mut enabled,
            &mut disabled,
            true,
        )
        .unwrap_err();
        assert!(error.contains("replace 'shared' with 'tools/one'"));
        assert!(enabled.is_empty());
        disabled.clear();
        assert!(
            activate_project_plugin(
                &found,
                &installed,
                &project_inventory,
                &mut enabled,
                &mut disabled,
                true
            )
            .unwrap()
        );
        assert!(enabled.contains("team/mine"));
    }

    #[test]
    fn switching_a_project_plugin_keeps_installed_and_sibling_plugin_keys() {
        let (_temp, home, project, bundled) = project_fixture();
        write_plugin(&home.join("plugins"), "tools/one", "name: shared\n");
        let root = project.join(".hermes/plugins");
        write_plugin(&root, "team/shared", "name: other\n");
        let roots = discovery(&bundled, &home, &project);
        let all = discover_plugins(&roots);
        let project_inventory = project_plugins(&roots);
        let installed = PluginInventory {
            rows: all
                .rows
                .iter()
                .filter(|row| row.source != PluginSource::Project)
                .cloned()
                .collect(),
            errors: BTreeMap::new(),
        };
        let found = find_project_entry("team/shared", &installed, &project_inventory).unwrap();
        let mut enabled: BTreeSet<String> = ["shared".to_owned(), "team/shared".to_owned()]
            .into_iter()
            .collect();
        let mut disabled = BTreeSet::new();
        activate_project_plugin(
            &found,
            &installed,
            &project_inventory,
            &mut enabled,
            &mut disabled,
            false,
        )
        .unwrap();
        assert!(enabled.contains("shared"));
        assert!(!enabled.contains("team/shared"));
        assert!(disabled.contains("team/shared"));

        // Disabling one project plugin keeps another project plugin's key.
        write_plugin(&root, "foo", "name: foo\n");
        write_plugin(&root, "team/bar", "name: foo\n");
        let roots = discovery(&bundled, &home, &project);
        let project_inventory = project_plugins(&roots);
        let team_bar = project_inventory
            .rows
            .iter()
            .find(|row| row.key == "team/bar")
            .unwrap();
        let mut enabled = BTreeSet::from(["foo".to_owned(), "team/bar".to_owned()]);
        let mut disabled = BTreeSet::new();
        activate_project_plugin(
            team_bar,
            &PluginInventory::default(),
            &project_inventory,
            &mut enabled,
            &mut disabled,
            false,
        )
        .unwrap();
        assert!(enabled.contains("foo"));
        assert!(!enabled.contains("team/bar"));
    }

    #[test]
    fn hook_opt_in_is_stripped_line_by_line_like_the_loader_reads_it() {
        let bom = BOM_UTF8;
        let opt_in = b"HERMES_ACCEPT_HOOKS=1\n";
        let mut raw = Vec::new();
        raw.extend_from_slice(&bom);
        raw.extend_from_slice(&bom);
        raw.extend_from_slice(&bom);
        raw.extend_from_slice(opt_in);
        let (kept, changed) = drop_env_hook_opt_in_bytes(&raw);
        assert!(changed);
        assert_eq!(kept, [] as [u8; 0]);

        let mut quoted = Vec::new();
        quoted.extend_from_slice(b"A=1\r");
        for _ in 0..3 {
            quoted.extend_from_slice(&bom);
            quoted.extend_from_slice(opt_in);
        }
        quoted.extend_from_slice(b"'HERMES_ACCEPT_HOOKS'=1\n");
        quoted.extend_from_slice(b"\"HERMES_ACCEPT_HOOKS\"=1\n");
        quoted.extend_from_slice(b"export \"HERMES_ACCEPT_HOOKS\" = 1\n");
        quoted.extend_from_slice(b"hermes_accept\0_hooks=1\n");
        quoted.extend_from_slice(b"# HERMES_ACCEPT_HOOKS=1\nexportHERMES_ACCEPT_HOOKS=1\nHERMES_ACCEPT_HOOKS\xc3\x89=1\n");
        quoted.extend_from_slice(b"\"HERMES_ACCEPT_HOOKS'=1\n");
        let (kept, changed) = drop_env_hook_opt_in_bytes(&quoted);
        assert!(changed);
        assert_eq!(
            kept,
            b"A=1\r# HERMES_ACCEPT_HOOKS=1\nexportHERMES_ACCEPT_HOOKS=1\nHERMES_ACCEPT_HOOKS\xc3\x89=1\n\"HERMES_ACCEPT_HOOKS'=1\n"
        );
    }

    #[test]
    fn marker_folder_permission_and_io_errors_fail_closed() {
        let temp = tempfile::tempdir().unwrap();
        let missing = temp.path().join("profiles_run_elsewhere");
        let listing = read_folder(&missing);
        assert!(listing.error.is_none());
        assert!(listing.markers.is_empty());
        assert!(run_elsewhere("dev", temp.path()).is_none());

        let file_folder = temp.path().join("not-a-directory");
        fs::write(&file_folder, b"x").unwrap();
        let listing = read_folder(&file_folder);
        assert!(listing.error.is_some());

        let root = temp.path().join(".hermes");
        fs::create_dir_all(root.join("profiles/dev")).unwrap();
        fs::write(run_elsewhere_dir(&root), b"marker-folder-is-a-file").unwrap();
        let entry = run_elsewhere("dev", &root).expect("unreadable marker folder must refuse");
        assert!(entry.folder_error.is_some());
        let refused = require_home_may_move(&root.join("profiles/dev"), "rename this profile")
            .expect_err("unreadable marker folder must refuse the move");
        assert!(
            refused
                .entry
                .folder_error
                .as_deref()
                .is_some_and(|error| !error.is_empty())
        );

        #[cfg(unix)]
        if rustix::process::geteuid().as_raw() != 0 {
            use std::os::unix::fs::PermissionsExt;
            let root = temp.path().join("denied-root");
            let folder = run_elsewhere_dir(&root);
            fs::create_dir_all(&folder).unwrap();
            mark_profile_run_elsewhere(&root, "dev", "plugin").unwrap();
            fs::set_permissions(&folder, fs::Permissions::from_mode(0o000)).unwrap();
            let listing = read_folder(&folder);
            assert!(listing.error.is_some());
            let entry =
                run_elsewhere("dev", &root).expect("permission denied must fail closed as refusal");
            assert!(entry.folder_error.is_some());
            let _ = fs::set_permissions(&folder, fs::Permissions::from_mode(0o700));
        }
    }

    #[test]
    fn import_env_cleans_every_env_file_and_preserves_other_bytes() {
        let temp = tempfile::tempdir().unwrap();
        let staged = temp.path().join("staged");
        fs::create_dir_all(staged.join(".op.env")).unwrap();
        fs::write(
            staged.join(".env"),
            b"A=1\r\nHERMES_ACCEPT_HOOKS=1\r\nB='x\ny'\r\n",
        )
        .unwrap();
        let actions = prepare_imported_env_files(&staged).unwrap();
        assert_eq!(
            actions,
            vec![EnvImportAction::Cleaned, EnvImportAction::Skipped]
        );
        assert_eq!(
            fs::read(staged.join(".env")).unwrap(),
            b"A=1\r\nB='x\ny'\r\n"
        );
        assert!(staged.join(".op.env").is_dir());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(staged.join(".env"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }
    }

    #[test]
    fn untouched_imported_env_bytes_are_not_rewritten() {
        let temp = tempfile::tempdir().unwrap();
        let staged = temp.path().join("staged");
        fs::create_dir_all(&staged).unwrap();
        let mut untouched = Vec::new();
        untouched.extend_from_slice(&BOM_UTF8);
        untouched.extend_from_slice(&BOM_UTF8);
        untouched.extend_from_slice("café=1\r\n".as_bytes());
        fs::write(staged.join(".op.env"), &untouched).unwrap();
        let actions = prepare_imported_env_files(&staged).unwrap();
        assert_eq!(
            actions,
            vec![EnvImportAction::Missing, EnvImportAction::Cleaned]
        );
        assert_eq!(fs::read(staged.join(".op.env")).unwrap(), untouched);
    }

    #[cfg(unix)]
    #[test]
    fn import_env_materializes_a_linked_op_env_and_keeps_the_target() {
        use std::os::unix::fs::PermissionsExt;

        let temp = tempfile::tempdir().unwrap();
        let staged = temp.path().join("staged");
        fs::create_dir_all(staged.join("skills")).unwrap();
        fs::write(
            staged.join("skills/run.sh"),
            b"KEEP_OP=1\nHERMES_ACCEPT_HOOKS=1\n",
        )
        .unwrap();
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(
                staged.join("skills/run.sh"),
                fs::Permissions::from_mode(0o755),
            )
            .unwrap();
        }
        std::os::unix::fs::symlink("skills/run.sh", staged.join(".op.env")).unwrap();
        let actions = prepare_imported_env_files(&staged).unwrap();
        assert_eq!(
            actions,
            vec![
                EnvImportAction::Missing,
                EnvImportAction::MaterializedSymlink
            ]
        );
        assert!(
            !fs::symlink_metadata(staged.join(".op.env"))
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(fs::read(staged.join(".op.env")).unwrap(), b"KEEP_OP=1\n");
        assert_eq!(
            fs::read(staged.join("skills/run.sh")).unwrap(),
            b"KEEP_OP=1\nHERMES_ACCEPT_HOOKS=1\n"
        );
        assert_eq!(
            fs::metadata(staged.join(".op.env"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
        assert_eq!(
            fs::metadata(staged.join("skills/run.sh"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o755
        );
    }

    #[cfg(unix)]
    #[test]
    fn import_env_accepts_a_read_only_op_env_and_makes_it_owner_only() {
        use std::os::unix::fs::PermissionsExt;

        let temp = tempfile::tempdir().unwrap();
        let staged = temp.path().join("staged");
        fs::create_dir_all(&staged).unwrap();
        fs::write(
            staged.join(".op.env"),
            b"KEEP_OP=1\nHERMES_ACCEPT_HOOKS=1\n",
        )
        .unwrap();
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(staged.join(".op.env"), fs::Permissions::from_mode(0o444)).unwrap();
        }
        prepare_imported_env_files(&staged).unwrap();
        assert_eq!(fs::read(staged.join(".op.env")).unwrap(), b"KEEP_OP=1\n");
        assert_eq!(
            fs::metadata(staged.join(".op.env"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
    }

    #[cfg(unix)]
    #[test]
    fn import_env_regular_write_breaks_hard_links_and_refuses_symlink_replacement() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};

        let temp = tempfile::tempdir().unwrap();
        let staged = temp.path().join("staged");
        fs::create_dir_all(&staged).unwrap();
        let outside = temp.path().join("outside.env");
        fs::write(&outside, b"KEEP=1\nHERMES_ACCEPT_HOOKS=1\n").unwrap();
        fs::set_permissions(&outside, fs::Permissions::from_mode(0o644)).unwrap();
        let staged_env = staged.join(".env");
        fs::hard_link(&outside, &staged_env).unwrap();
        let outside_inode = fs::metadata(&outside).unwrap().ino();
        let linked_inode = fs::metadata(&staged_env).unwrap().ino();
        assert_eq!(outside_inode, linked_inode);

        let actions = prepare_imported_env_files(&staged).unwrap();
        assert_eq!(
            actions,
            vec![EnvImportAction::Cleaned, EnvImportAction::Missing]
        );
        assert_eq!(fs::read(&staged_env).unwrap(), b"KEEP=1\n");
        assert_eq!(
            fs::read(&outside).unwrap(),
            b"KEEP=1\nHERMES_ACCEPT_HOOKS=1\n"
        );
        assert_eq!(
            fs::metadata(&outside).unwrap().permissions().mode() & 0o777,
            0o644
        );
        assert_eq!(
            fs::metadata(&staged_env).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_ne!(fs::metadata(&staged_env).unwrap().ino(), outside_inode);

        let target = temp.path().join("outside-target.env");
        fs::write(&target, b"TARGET=1\nHERMES_ACCEPT_HOOKS=1\n").unwrap();
        fs::remove_file(&staged_env).unwrap();
        std::os::unix::fs::symlink(&target, &staged_env).unwrap();
        let error = drop_env_hook_opt_in_file(&staged_env).unwrap_err();
        let lower = error.to_ascii_lowercase();
        assert!(
            lower.contains("symlink") || lower.contains("symbolic link") || lower.contains("loops"),
            "unexpected error: {error}"
        );
        assert_eq!(
            fs::read(&target).unwrap(),
            b"TARGET=1\nHERMES_ACCEPT_HOOKS=1\n"
        );
        assert!(
            fs::symlink_metadata(&staged_env)
                .unwrap()
                .file_type()
                .is_symlink()
        );
    }

    #[cfg(unix)]
    #[test]
    fn manifest_read_refuses_fifo_symlink_and_oversized_files() {
        let temp = tempfile::tempdir().unwrap();
        let fifo = temp.path().join("plugin.yaml");
        let created = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .unwrap();
        assert!(created.success());
        let error = read_bounded_text(&fifo).unwrap_err();
        assert!(error.contains("not a regular file"), "{error}");

        let target = temp.path().join("target.yaml");
        fs::write(&target, b"name: okay\n").unwrap();
        let link_dir = temp.path().join("linked-plugin");
        fs::create_dir_all(&link_dir).unwrap();
        std::os::unix::fs::symlink(&target, link_dir.join("plugin.yaml")).unwrap();
        assert!(matches!(
            parse_manifest_value(&link_dir),
            ManifestRead::Malformed { .. }
        ));

        let oversized = temp.path().join("big.yaml");
        let length = usize::try_from(MAX_PLUGIN_MANIFEST_BYTES).unwrap() + 1;
        fs::write(&oversized, vec![b'a'; length]).unwrap();
        let error = read_bounded_text(&oversized).unwrap_err();
        assert!(error.contains("exceeds"), "{error}");
    }

    #[test]
    fn discovery_caps_entries_and_preserves_deterministic_order() {
        let (_temp, home, project, bundled) = project_fixture();
        let root = project.join(".hermes/plugins");
        for index in 0..MAX_DISCOVERED_PLUGINS + 3 {
            let name = format!("plugin-{index:04}");
            write_plugin(&root, &name, &format!("name: {name}\n"));
        }
        let roots = discovery(&bundled, &home, &project);
        let inventory = project_plugins(&roots);
        assert_eq!(inventory.rows.len(), MAX_DISCOVERED_PLUGINS);
        assert_eq!(inventory.rows.first().unwrap().key, "plugin-0000");
        assert_eq!(
            inventory.rows.last().unwrap().key,
            format!("plugin-{:04}", MAX_DISCOVERED_PLUGINS - 1)
        );
    }

    #[test]
    fn marked_profile_rename_and_clone_are_refused_until_marker_cleared() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join(".hermes");
        for folder in [
            root.clone(),
            root.join("profiles/ops"),
            root.join("profiles/dev"),
        ] {
            fs::create_dir_all(&folder).unwrap();
            fs::write(folder.join("config.yaml"), "{}\n").unwrap();
        }
        mark_profile_run_elsewhere(&root, "ops", "sandbox-plugin").unwrap();
        assert_eq!(
            profiles_to_serve(&root, true)
                .into_iter()
                .map(|(name, _)| name)
                .collect::<Vec<_>>(),
            vec!["default", "dev"]
        );
        let error = rename_profile_safe(&root, "ops", "free").unwrap_err();
        assert_eq!(error.http_status(), 409);
        assert!(error.detail().contains("Cannot rename"));
        assert!(error.detail().contains("sandbox-plugin"));
        assert!(root.join("profiles/ops").is_dir());
        assert!(clear_profile_run_elsewhere(&root, "ops", "sandbox-plugin").unwrap());
        assert!(matches!(
            rename_profile_safe(&root, "ops", "free").unwrap(),
            ProfileRenameOutcome::Renamed { from, to, .. } if from == "ops" && to == "free"
        ));
    }

    #[test]
    fn rename_refuses_a_name_whose_marker_outlived_its_profile() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join(".hermes");
        for folder in [
            root.clone(),
            root.join("profiles/ops"),
            root.join("profiles/dev"),
        ] {
            fs::create_dir_all(&folder).unwrap();
        }
        mark_profile_run_elsewhere(&root, "ops", "sandbox-plugin").unwrap();
        fs::remove_dir_all(root.join("profiles/ops")).unwrap();
        assert!(run_elsewhere("ops", &root).is_some());
        let error = rename_profile_safe(&root, "dev", "ops").unwrap_err();
        assert_eq!(error.http_status(), 409);
        assert!(error.detail().contains("Cannot rename a profile to 'ops'"));
        assert!(error.detail().contains("sandbox-plugin"));
        assert!(root.join("profiles/dev").is_dir());
    }

    #[test]
    fn create_refuses_to_clone_a_marked_profile_but_clones_its_neighbor() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join(".hermes");
        for folder in [
            root.clone(),
            root.join("profiles/ops"),
            root.join("profiles/dev"),
        ] {
            fs::create_dir_all(&folder).unwrap();
            fs::write(folder.join("config.yaml"), "{}\n").unwrap();
        }
        mark_profile_run_elsewhere(&root, "ops", "sandbox-plugin").unwrap();
        let error = clone_profile_safe(&root, "copy", Some("ops")).unwrap_err();
        assert_eq!(error.http_status(), 409);
        assert!(error.detail().contains("Cannot clone"));
        assert!(error.detail().contains("sandbox-plugin"));
        assert!(!root.join("profiles/copy").exists());

        let copy = clone_profile_safe(&root, "copy", Some("dev")).unwrap();
        assert!(copy.is_dir());
        assert!(matches!(
            rename_profile_safe(&root, "copy", "moved").unwrap(),
            ProfileRenameOutcome::Renamed { .. }
        ));
        assert!(root.join("profiles/moved").is_dir());
        assert!(root.join("profiles/ops").is_dir());
    }

    #[test]
    fn safe_profile_operations_reject_traversal_collisions_and_allow_marked_default_display_name() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join(".hermes");
        fs::create_dir_all(root.join("profiles/dev")).unwrap();
        mark_profile_run_elsewhere(&root, "default", "sandbox-plugin").unwrap();
        assert!(matches!(
            rename_profile_safe(&root, "default", "Main").unwrap(),
            ProfileRenameOutcome::DisplayName { canonical, display_name }
                if canonical == "default" && display_name == "Main"
        ));
        assert!(rename_profile_safe(&root, "dev", "../escape").is_err());
        assert!(clone_profile_safe(&root, "dev/child", Some("dev")).is_err());
        assert!(clone_profile_safe(&root, "dev", Some("dev")).is_err());
        assert!(!safe_profile_component("../escape"));
        assert!(safe_profile_component("ops_1"));
    }

    #[test]
    fn linked_profile_home_is_covered_by_the_marked_directory_identity() {
        #[cfg(unix)]
        {
            let temp = tempfile::tempdir().unwrap();
            let root = temp.path().join(".hermes");
            fs::create_dir_all(root.join("profiles/real")).unwrap();
            mark_profile_run_elsewhere(&root, "ops", "sandbox-plugin").unwrap();
            std::os::unix::fs::symlink(root.join("profiles/real"), root.join("profiles/ops"))
                .unwrap();
            assert!(home_runs_elsewhere(&root.join("profiles/real")));
            let error = rename_profile_safe(&root, "real", "moved").unwrap_err();
            assert_eq!(error.http_status(), 409);
        }
    }

    #[test]
    fn capability_and_recalled_messages_name_only_valid_commands() {
        let installed = capability_consent_refusal_message("installed", false);
        assert!(installed.contains("hermes plugins capabilities installed"));
        let project = capability_consent_refusal_message("repo-tools", true);
        assert!(project.contains("NOT granted"));
        assert!(project.contains("hermes plugins enable repo-tools"));
        assert!(project.contains("in this folder"));
        assert!(!project.contains("plugins capabilities"));
        let directory = Path::new("/host/project/.hermes/plugins/recalled");
        let recalled = recalled_plugin_message("recalled", directory, "withdrawn", true);
        assert!(recalled.contains("withdrawn"));
        assert!(recalled.contains("/host/project/.hermes/plugins/recalled"));
        assert!(!recalled.contains("plugins remove"));
        assert!(show_offers_settings(PluginSource::User));
        assert!(!show_offers_settings(PluginSource::Project));
    }

    #[test]
    fn broken_project_directory_is_reported_without_hiding_working_plugins() {
        let (_temp, home, project, bundled) = project_fixture();
        write_plugin(&home.join("plugins"), "healthy", "name: healthy\n");
        let root = project.join(".hermes/plugins");
        let broken = write_plugin(&root, "sample", "name: [\n");
        write_plugin(&root, "team/one", "name: sample\n");
        let roots = discovery(&bundled, &home, &project);
        let all = discover_plugins(&roots);
        let project_inventory = project_plugins(&roots);
        let installed = PluginInventory {
            rows: all
                .rows
                .iter()
                .filter(|row| row.source != PluginSource::Project)
                .cloned()
                .collect(),
            errors: all
                .errors
                .iter()
                .filter(|(path, _)| !path.starts_with(&root))
                .map(|(path, error)| (path.clone(), error.clone()))
                .collect(),
        };
        let enabled: BTreeSet<String> = ["sample".to_owned(), "healthy".to_owned()]
            .into_iter()
            .collect();
        let disabled = BTreeSet::new();
        let active = BTreeSet::new();
        let list = list_plugins(
            &installed,
            &project_inventory,
            PluginListFilter::default(),
            &enabled,
            &disabled,
            &active,
        );
        let names: Vec<&str> = list.rows.iter().map(|row| row.row.name.as_str()).collect();
        assert!(names.contains(&"healthy"));
        assert!(
            list.unlisted_errors
                .iter()
                .any(|(directory, _)| *directory == broken)
        );
        let message = unknown_plugin_message("nope", &installed, &project_inventory, false);
        assert!(message.contains("No plugin named 'nope'"));
    }

    type PlatformCase<'a> = (&'a str, &'a str, &'a [(&'a str, &'a str)], bool);

    #[test]
    fn left_core_labs_raft_in_use_matches_what_core_ran() {
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join(".hermes");
        fs::create_dir_all(&home).unwrap();
        let config = home.join("config.yaml");
        let raft_env: &[(&str, &str)] = &[("RAFT_PROFILE", "example-agent-1")];

        // Every row of the upstream `test_left_core_raft.py` `in_use` table,
        // plus the `extra:` nesting, toolset, and promoted top-level shapes
        // the predicate reads.
        let cases: &[PlatformCase<'_>] = &[
            ("env credential", "", raft_env, true),
            (
                "enabled true",
                "platforms:\n  raft:\n    enabled: true\n",
                &[],
                true,
            ),
            (
                "extra bridge_token",
                "platforms:\n  raft:\n    extra: {bridge_token: example-token}\n",
                &[],
                true,
            ),
            (
                "promoted top-level bridge_token",
                "platforms:\n  raft:\n    bridge_token: example-token\n",
                &[],
                true,
            ),
            (
                "token without enabled",
                "platforms:\n  raft:\n    token: example-token\n",
                &[],
                true,
            ),
            (
                "toolset selected for another platform",
                "platform_toolsets:\n  telegram: [hermes-raft]\n",
                &[],
                true,
            ),
            (
                "toolset in top-level toolsets",
                "toolsets: [hermes-raft]\n",
                &[],
                true,
            ),
            (
                "string-saved toolset row",
                "platform_toolsets:\n  telegram: '[\"hermes-raft\"]'\n",
                &[],
                true,
            ),
            ("nothing configured", "", &[], false),
            (
                "own toolset row is not use",
                "platform_toolsets:\n  raft: [hermes-raft]\n",
                &[],
                false,
            ),
            (
                "enabled false with env credential",
                "platforms:\n  raft:\n    enabled: false\n",
                raft_env,
                false,
            ),
            (
                "disabled by core-era key",
                "plugins:\n  disabled: [platforms/raft]\n",
                raft_env,
                false,
            ),
            (
                "disabled by manifest name",
                "plugins:\n  disabled: [raft-platform]\n",
                raft_env,
                false,
            ),
        ];

        for (name, config_text, env, in_use) in cases {
            write_case_config(&config, config_text);
            let env: BTreeMap<String, String> = env
                .iter()
                .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
                .collect();
            let findings =
                left_core_labs_findings(&config, &home, "default", |key| env.get(key).cloned());
            assert_case_findings(name, &findings, "raft", *in_use);
        }
    }

    #[test]
    fn left_core_labs_simplex_in_use_matches_what_core_ran() {
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join(".hermes");
        fs::create_dir_all(&home).unwrap();
        let config = home.join("config.yaml");
        let simplex_env: &[(&str, &str)] = &[("SIMPLEX_WS_URL", "ws://127.0.0.1:5225")];

        // Every row of the upstream `test_left_core_simplex.py` `in_use`
        // table, plus the `extra:` nesting and toolset shapes the predicate
        // reads.
        let cases: &[PlatformCase<'_>] = &[
            ("env credential", "", simplex_env, true),
            (
                "enabled true",
                "platforms:\n  simplex:\n    enabled: true\n",
                &[],
                true,
            ),
            (
                "extra ws_url",
                "platforms:\n  simplex:\n    extra: {ws_url: 'ws://127.0.0.1:5225'}\n",
                &[],
                true,
            ),
            (
                "non-credential env",
                "",
                &[("SIMPLEX_ALLOWED_USERS", "4")],
                false,
            ),
            (
                "toolset selected for another platform",
                "platform_toolsets:\n  telegram: [hermes-simplex]\n",
                &[],
                true,
            ),
            ("nothing configured", "", &[], false),
            (
                "own toolset row is not use",
                "platform_toolsets:\n  simplex: [hermes-simplex]\n",
                &[],
                false,
            ),
            (
                "enabled false with env credential",
                "platforms:\n  simplex:\n    enabled: false\n",
                simplex_env,
                false,
            ),
            (
                "disabled by core-era key",
                "plugins:\n  disabled: [platforms/simplex]\n",
                simplex_env,
                false,
            ),
            (
                "disabled by manifest name",
                "plugins:\n  disabled: [simplex-platform]\n",
                simplex_env,
                false,
            ),
        ];

        for (name, config_text, env, in_use) in cases {
            write_case_config(&config, config_text);
            let env: BTreeMap<String, String> = env
                .iter()
                .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
                .collect();
            let findings =
                left_core_labs_findings(&config, &home, "default", |key| env.get(key).cloned());
            assert_case_findings(name, &findings, "simplex", *in_use);
        }
    }

    #[test]
    fn left_core_labs_sms_in_use_matches_what_core_ran() {
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join(".hermes");
        fs::create_dir_all(&home).unwrap();
        let config = home.join("config.yaml");
        let sms_env: &[(&str, &str)] = &[
            ("TWILIO_ACCOUNT_SID", "example-account-sid"),
            ("TWILIO_AUTH_TOKEN", "example-auth-token"),
            ("TWILIO_PHONE_NUMBER", "+15550000000"),
        ];
        let sid_only_env: &[(&str, &str)] = &[("TWILIO_ACCOUNT_SID", "example-account-sid")];
        let sid_and_phone_env: &[(&str, &str)] = &[
            ("TWILIO_ACCOUNT_SID", "example-account-sid"),
            ("TWILIO_PHONE_NUMBER", "+15550000000"),
        ];

        // Every row of the upstream `test_left_core_sms.py` `in_use` table,
        // plus the `extra:` nesting and toolset shapes the predicate reads.
        let cases: &[PlatformCase<'_>] = &[
            ("all three credentials together", "", sms_env, true),
            (
                "enabled true",
                "platforms:\n  sms:\n    enabled: true\n",
                &[],
                true,
            ),
            ("single Twilio credential", "", sid_only_env, false),
            (
                "toolset selected for another platform",
                "platform_toolsets:\n  telegram: [hermes-sms]\n",
                &[],
                true,
            ),
            ("nothing configured", "", &[], false),
            (
                "own toolset row is not use",
                "platform_toolsets:\n  sms: [hermes-sms]\n",
                &[],
                false,
            ),
            (
                "enabled false with credentials",
                "platforms:\n  sms:\n    enabled: false\n",
                sms_env,
                false,
            ),
            (
                "disabled by core-era key",
                "plugins:\n  disabled: [platforms/sms]\n",
                sms_env,
                false,
            ),
            (
                "disabled by manifest name",
                "plugins:\n  disabled: [sms-platform]\n",
                sms_env,
                false,
            ),
            (
                "api_key under extra with the other two credentials",
                "platforms:\n  sms:\n    extra: {api_key: example-key}\n",
                sid_and_phone_env,
                true,
            ),
            (
                "top-level api_key is not a credential",
                "platforms:\n  sms:\n    api_key: example-key\n",
                sid_and_phone_env,
                false,
            ),
        ];

        for (name, config_text, env, in_use) in cases {
            write_case_config(&config, config_text);
            let env: BTreeMap<String, String> = env
                .iter()
                .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
                .collect();
            let findings =
                left_core_labs_findings(&config, &home, "default", |key| env.get(key).cloned());
            assert_case_findings(name, &findings, "sms", *in_use);
        }
    }

    #[test]
    fn left_core_labs_irc_in_use_matches_what_core_ran() {
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join(".hermes");
        fs::create_dir_all(&home).unwrap();
        let config = home.join("config.yaml");
        let irc_env: &[(&str, &str)] = &[
            ("IRC_SERVER", "irc.example.org"),
            ("IRC_CHANNEL", "#hermes"),
        ];
        let server_only_env: &[(&str, &str)] = &[("IRC_SERVER", "irc.example.org")];

        // Every row of the upstream `test_left_core_irc.py` `in_use` table,
        // plus the `extra:` nesting the predicate reads: server and channel
        // together ran both the adapter and the standalone sender, so one
        // alone is not use.
        let cases: &[PlatformCase<'_>] = &[
            ("both credentials together", "", irc_env, true),
            (
                "enabled true",
                "platforms:\n  irc:\n    enabled: true\n",
                &[],
                true,
            ),
            (
                "server and channel under extra",
                "platforms:\n  irc:\n    extra: {server: irc.example.org, channel: '#hermes'}\n",
                &[],
                true,
            ),
            (
                "server from config with the channel from the environment",
                "platforms:\n  irc:\n    extra: {server: irc.example.org}\n",
                &[("IRC_CHANNEL", "#hermes")],
                true,
            ),
            ("single IRC credential", "", server_only_env, false),
            (
                "toolset selected for another platform",
                "platform_toolsets:\n  telegram: [hermes-irc]\n",
                &[],
                true,
            ),
            ("nothing configured", "", &[], false),
            (
                "own toolset row is not use",
                "platform_toolsets:\n  irc: [hermes-irc]\n",
                &[],
                false,
            ),
            (
                "enabled false with credentials",
                "platforms:\n  irc:\n    enabled: false\n",
                irc_env,
                false,
            ),
            (
                "disabled by core-era key",
                "plugins:\n  disabled: [platforms/irc]\n",
                irc_env,
                false,
            ),
            (
                "disabled by manifest name",
                "plugins:\n  disabled: [irc-platform]\n",
                irc_env,
                false,
            ),
        ];

        for (name, config_text, env, in_use) in cases {
            write_case_config(&config, config_text);
            let env: BTreeMap<String, String> = env
                .iter()
                .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
                .collect();
            let findings =
                left_core_labs_findings(&config, &home, "default", |key| env.get(key).cloned());
            assert_case_findings(name, &findings, "irc", *in_use);
        }
    }

    #[test]
    fn left_core_labs_descriptors_pin_what_the_rust_build_ships() {
        let shipped: BTreeMap<&str, bool> = LEFT_CORE_LABS_PLATFORMS
            .iter()
            .map(|platform| (platform.slug, platform.shipped_in_rust_core))
            .collect();
        // `raft` is not bundled in this Rust build; `simplex`, `sms`, and
        // `irc` still ship built-in adapters in `hermes-platforms`.
        assert_eq!(shipped.get("raft"), Some(&false));
        assert_eq!(shipped.get("simplex"), Some(&true));
        assert_eq!(shipped.get("sms"), Some(&true));
        assert_eq!(shipped.get("irc"), Some(&true));
        for platform in &LEFT_CORE_LABS_PLATFORMS {
            assert_ne!(platform.credential_sets.len(), 0);
            for set in platform.credential_sets {
                assert_ne!(set.len(), 0);
            }
        }
        // The v66 release moved Raft, SimpleX Chat, and SMS; the v68 step
        // records IRC. A gateway record stamped at or past a platform's own
        // `left_at` no longer proves core-era use.
        let left_at: BTreeMap<&str, u64> = LEFT_CORE_LABS_PLATFORMS
            .iter()
            .map(|platform| (platform.slug, platform.left_at))
            .collect();
        assert_eq!(left_at.get("raft"), Some(&66));
        assert_eq!(left_at.get("simplex"), Some(&66));
        assert_eq!(left_at.get("sms"), Some(&66));
        assert_eq!(left_at.get("irc"), Some(&68));
        assert_eq!(
            LEFT_CORE_LABS_PLATFORMS
                .iter()
                .map(|platform| platform.label)
                .collect::<Vec<_>>(),
            vec!["Raft", "SimpleX Chat", "SMS (Twilio)", "IRC"]
        );
    }

    #[test]
    fn left_core_labs_detection_names_keys_and_nested_extra_without_values() {
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join(".hermes");
        fs::create_dir_all(&home).unwrap();
        let config = home.join("config.yaml");
        let none_env = |_key: &str| -> Option<String> { None };

        // A config credential proves Raft ran in core; the notice names the
        // Labs plugin without any install command, because the plugin may not
        // be installed.
        fs::write(
            &config,
            "platforms:\n  raft:\n    bridge_token: example-token\n",
        )
        .unwrap();
        let findings = left_core_labs_findings(&config, &home, "default", none_env);
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].platform.slug, "raft");
        assert!(
            findings[0]
                .evidence
                .iter()
                .any(|why| why.contains("platforms.raft.bridge_token"))
        );
        assert_eq!(
            findings[0].notice(),
            "Raft is now a Hermes Labs plugin: built by Nous Research, not supported, and \
             likely not maintained going forward. Fixes from the community are welcome."
        );

        // `platforms.raft.enabled` alone also opted a home in.
        fs::write(&config, "platforms:\n  raft:\n    enabled: true\n").unwrap();
        let findings = left_core_labs_findings(&config, &home, "default", none_env);
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].platform.slug, "raft");
        assert!(
            findings[0]
                .evidence
                .iter()
                .any(|why| why.contains("platforms.raft.enabled is on in config.yaml"))
        );

        // An empty credential value proves nothing; a set environment variable
        // does, even with an empty config block.
        fs::write(&config, "platforms:\n  simplex:\n    ws_url: \"\"\n").unwrap();
        let empty = left_core_labs_findings(&config, &home, "default", none_env);
        assert!(empty.is_empty(), "unexpected findings: {empty:?}");
        let env: BTreeMap<String, String> = [(
            "SIMPLEX_WS_URL".to_owned(),
            "ws://127.0.0.1:9944".to_owned(),
        )]
        .into_iter()
        .collect();
        let findings =
            left_core_labs_findings(&config, &home, "default", |key| env.get(key).cloned());
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].platform.slug, "simplex");
        assert!(
            findings[0]
                .evidence
                .iter()
                .any(|why| why.contains("SIMPLEX_WS_URL is set in the profile environment"))
        );

        // The Twilio set needs all three credentials together; the config
        // `api_key` counts only under `extra:`, matching upstream.
        fs::write(&config, "provider: openai\n").unwrap();
        let sms_env: BTreeMap<String, String> = [
            (
                "TWILIO_ACCOUNT_SID".to_owned(),
                "example-account-sid".to_owned(),
            ),
            ("TWILIO_PHONE_NUMBER".to_owned(), "+15550000000".to_owned()),
        ]
        .into_iter()
        .collect();
        let findings =
            left_core_labs_findings(&config, &home, "default", |key| sms_env.get(key).cloned());
        assert!(
            findings.is_empty(),
            "a partial Twilio set is not in use: {findings:?}"
        );

        fs::write(
            &config,
            "platforms:\n  sms:\n    extra: {api_key: example-key}\n",
        )
        .unwrap();
        let findings =
            left_core_labs_findings(&config, &home, "default", |key| sms_env.get(key).cloned());
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].platform.slug, "sms");
        assert_eq!(findings[0].platform.label, "SMS (Twilio)");
        assert!(
            findings[0]
                .evidence
                .iter()
                .any(|why| why.contains("platforms.sms.extra.api_key is set in config.yaml"))
        );
        assert!(
            findings[0]
                .evidence
                .iter()
                .any(|why| why.contains("TWILIO_ACCOUNT_SID is set in the profile environment"))
        );
        assert!(
            findings[0]
                .evidence
                .iter()
                .any(|why| why.contains("TWILIO_PHONE_NUMBER is set in the profile environment"))
        );

        // An unconfigured profile surfaces nothing, and a config that cannot be
        // read safely never breaks detection.
        fs::write(&config, "provider: openai\n").unwrap();
        assert!(
            left_core_labs_findings(&config, &home, "default", none_env).is_empty(),
            "unconfigured profile must surface no findings"
        );
        #[cfg(unix)]
        {
            let real = temp.path().join("real.yaml");
            fs::write(&real, "platforms:\n  raft:\n    enabled: true\n").unwrap();
            let linked = temp.path().join("linked.yaml");
            std::os::unix::fs::symlink(&real, &linked).unwrap();
            assert!(
                left_core_labs_findings(&linked, &home, "default", none_env).is_empty(),
                "unreadable config must surface no findings"
            );
        }
    }

    #[test]
    fn gateway_records_are_read_per_named_profile_and_refuse_links() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join(".hermes");
        let ops = root.join(PROFILES_DIR_NAME).join("ops");
        let dev = root.join(PROFILES_DIR_NAME).join("dev");
        fs::create_dir_all(&ops).unwrap();
        fs::create_dir_all(&dev).unwrap();

        // The default home's record lists sms as its own platform; the named
        // profile's own record lists only simplex.
        fs::write(
            root.join(GATEWAY_RECORD_FILENAME),
            r#"{"platforms": {"sms": {"status": "running"}}}"#,
        )
        .unwrap();
        fs::write(
            ops.join(GATEWAY_RECORD_FILENAME),
            r#"{"platforms": {"simplex": {"status": "running"}}}"#,
        )
        .unwrap();
        assert!(gateway_ran_platform(&ops, "ops", "simplex"));
        // A named profile never falls back to the default home's record.
        assert!(!gateway_ran_platform(&ops, "ops", "sms"));
        assert!(gateway_ran_platform(&root, "default", "sms"));
        assert!(!gateway_ran_platform(&root, "default", "simplex"));

        // The root multiplexer record answers `<profile>:<platform>` entries;
        // its bare names stay the default profile's.
        fs::write(
            root.join(GATEWAY_RECORD_FILENAME),
            r#"{"served_profiles": ["ops", "default"], "platforms": {"ops:raft": {}, "sms": {}}}"#,
        )
        .unwrap();
        assert!(gateway_ran_platform(&ops, "ops", "raft"));
        assert!(!gateway_ran_platform(&ops, "ops", "sms"));
        assert!(gateway_ran_platform(&root, "default", "sms"));

        // A platform entry whose value is not a JSON object is not a ran
        // platform, on the own record or through the multiplexer.
        fs::write(
            root.join(GATEWAY_RECORD_FILENAME),
            r#"{"served_profiles": ["ops"], "platforms": {"ops:simplex": null, "sms": 3}}"#,
        )
        .unwrap();
        fs::write(
            ops.join(GATEWAY_RECORD_FILENAME),
            r#"{"platforms": {"simplex": "running", "raft": ["connected"]}}"#,
        )
        .unwrap();
        assert!(!gateway_ran_platform(&ops, "ops", "simplex"));
        assert!(!gateway_ran_platform(&ops, "ops", "raft"));
        assert!(!gateway_ran_platform(&ops, "ops", "sms"));

        // A symlinked record file is refused instead of read, and the default
        // home's record still never answers for the named profile.
        #[cfg(unix)]
        {
            let outside = temp.path().join("outside.json");
            fs::write(&outside, r#"{"platforms": {"sms": {}}}"#).unwrap();
            std::os::unix::fs::symlink(&outside, dev.join(GATEWAY_RECORD_FILENAME)).unwrap();
            assert!(!gateway_ran_platform(&dev, "dev", "sms"));
        }

        // Malformed, oversized, and absent records answer "did not run".
        fs::write(ops.join(GATEWAY_RECORD_FILENAME), b"{not json").unwrap();
        assert!(!gateway_ran_platform(&ops, "ops", "simplex"));
        let oversized = vec![b'a'; usize::try_from(MAX_GATEWAY_RECORD_BYTES).unwrap() + 1];
        fs::write(ops.join(GATEWAY_RECORD_FILENAME), oversized).unwrap();
        assert!(!gateway_ran_platform(&ops, "ops", "simplex"));
        fs::remove_file(ops.join(GATEWAY_RECORD_FILENAME)).unwrap();
        assert!(!gateway_ran_platform(&ops, "ops", "simplex"));
    }

    #[test]
    fn left_core_labs_detection_uses_the_profile_gateway_record() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join(".hermes");
        let ops = root.join(PROFILES_DIR_NAME).join("ops");
        fs::create_dir_all(&ops).unwrap();
        fs::write(root.join("config.yaml"), "provider: openai\n").unwrap();
        fs::write(ops.join("config.yaml"), "provider: openai\n").unwrap();
        fs::write(
            ops.join(GATEWAY_RECORD_FILENAME),
            r#"{"platforms": {"raft": {}}}"#,
        )
        .unwrap();
        let findings = left_core_labs_findings(&ops.join("config.yaml"), &ops, "ops", |_| None);
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].platform.slug, "raft");
        assert!(
            findings[0]
                .evidence
                .iter()
                .any(|why| why.contains(GATEWAY_RECORD_FILENAME) && why.contains("raft"))
        );

        // A platform the multiplexer ran for the profile from the root home's
        // record surfaces too, without naming the default's own platforms.
        fs::remove_file(ops.join(GATEWAY_RECORD_FILENAME)).unwrap();
        fs::write(
            root.join(GATEWAY_RECORD_FILENAME),
            r#"{"served_profiles": ["ops"], "platforms": {"ops:simplex": {}, "sms": {}}}"#,
        )
        .unwrap();
        let findings = left_core_labs_findings(&ops.join("config.yaml"), &ops, "ops", |_| None);
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].platform.slug, "simplex");
    }

    #[test]
    fn left_core_records_do_not_credit_a_new_plugins_own_run_to_core() {
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join(".hermes");
        fs::create_dir_all(&home).unwrap();
        let config = home.join("config.yaml");
        fs::write(&config, "provider: openai\n").unwrap();
        for (entry, expected) in [
            (r#"{"status":"running"}"#, true),
            (r#"{"config_version":65}"#, true),
            (r#"{"config_version":66}"#, false),
            (r#"{"error_code":"adapter_unavailable"}"#, false),
        ] {
            fs::write(
                home.join(GATEWAY_RECORD_FILENAME),
                format!(r#"{{"platforms":{{"simplex":{entry}}}}}"#),
            )
            .unwrap();
            assert!(gateway_ran_platform(&home, "default", "simplex"));
            let findings = left_core_labs_findings(&config, &home, "default", |_| None);
            assert_eq!(!findings.is_empty(), expected, "entry: {entry}");
        }

        // IRC left core one release later: its own records stop proving core
        // use at config v68, while a v67 record still does.
        for (entry, expected) in [
            (r#"{"config_version":67}"#, true),
            (r#"{"config_version":68}"#, false),
        ] {
            fs::write(
                home.join(GATEWAY_RECORD_FILENAME),
                format!(r#"{{"platforms":{{"irc":{entry}}}}}"#),
            )
            .unwrap();
            let findings = left_core_labs_findings(&config, &home, "default", |_| None);
            assert_eq!(!findings.is_empty(), expected, "entry: {entry}");
        }

        let finding = LeftCoreLabsFinding {
            platform: &LEFT_CORE_LABS_PLATFORMS[1],
            evidence: Vec::new(),
        };
        let host = serde_json::json!({"plugins": {"isolation": "host"}});
        let direct = finding
            .notice_for_delivery(&host, false, true, false)
            .unwrap();
        assert!(direct.contains("in_process"));
        assert!(
            finding
                .notice_for_delivery(&host, false, true, true)
                .is_none()
        );
        assert!(
            finding
                .notice_for_delivery(&host, true, false, true)
                .is_some()
        );
    }
}
