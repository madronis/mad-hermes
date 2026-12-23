//! Plugin-scoped dashboard services and platform reconciliation.
//!
//! A dashboard route is mounted once and answers for several profiles, and may
//! hand its services to work that outlives the request. [`DashboardPluginServiceBinding`]
//! binds the request's serving profile — canonical home, declared secret scope
//! and activation epoch — so background work keeps that profile after the HTTP
//! response, and fails closed once the plugin is reloaded or disabled there. A
//! portable `plugin.json` package is admitted by its `config_schema` secret
//! declarations alone; no plugin code runs.
//!
//! [`reconcile_plugin_platforms`] applies ONE plugin's platform changes in the
//! running gateway: the same diff as a full reconcile, cut down to the
//! platforms whose registration the plugin owns. Everything else the profile's
//! files may hold — another plugin's edited platform, a built-in one, a plugin
//! the new credentials would install — is neither applied nor acknowledged.
//! [`PluginEnvScope`] decides which environment names that apply may touch:
//! the names the owning plugin's manifest declares, minus Hermes' reserved
//! names, the host-dangerous names `hermes_security` denylists, built-in
//! platform prefixes and other plugins' prefixes, so unrelated pending
//! changes stay untouched for the next full read.
//!
//! [`compute_platform_build_print`] fingerprints one platform's build material
//! so rotating a credential restarts every platform of the owning plugin while
//! a gate or home channel the runner reads itself restarts nothing. Secret
//! values only ever feed a [`Zeroizing`] digest buffer: they are never logged
//! and never appear in a receipt or a print.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use hermes_core::{HermesError, HermesResult};
use hermes_security::is_dangerous_env_key;
use serde_json::Value;
use sha2::{Digest, Sha256};
use zeroize::Zeroizing;

/// Maximum number of platforms one plugin-scoped reconcile may own.
pub const MAX_PLUGIN_PLATFORMS: usize = 64;

/// Maximum number of environment names one manifest may declare.
pub const MAX_DECLARED_ENV_KEYS: usize = 128;

/// Maximum UTF-8 byte length of one declared environment name.
pub const MAX_ENV_KEY_BYTES: usize = 128;

/// Maximum retained byte length of a sanitized blocked-platform reason.
pub const MAX_BLOCKED_REASON_BYTES: usize = 256;

/// Environment names Hermes and the process itself own, exact. A plugin
/// manifest cannot declare them and a plugin-scoped reconcile never applies
/// them.
const RESERVED_ENV_NAMES: &[&str] = &[
    "ALL_PROXY",
    "CURL_CA_BUNDLE",
    "HOME",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "LANG",
    "NO_PROXY",
    "OLDPWD",
    "PATH",
    "PWD",
    "PYTHONHOME",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "REQUESTS_CA_BUNDLE",
    "SHELL",
    "SHLVL",
    "SSH_AUTH_SOCK",
    "TEMP",
    "TERM",
    "TMP",
    "TMPDIR",
    "TZ",
    "USER",
    "VIRTUAL_ENV",
];

/// Environment name prefixes Hermes and the toolchain own; a name under one of
/// them is never a plugin's credential.
const RESERVED_ENV_PREFIXES: &[&str] = &[
    "CARGO_", "DYLD_", "GATEWAY_", "HERMES_", "LC_", "LD_", "NODE_", "PYTHON_", "RUST_", "SSL_",
];

/// Whether `name` is one of Hermes' own reserved environment names.
///
/// Besides Hermes' exact names and prefixes, any name
/// [`hermes_security::is_dangerous_env_key`] calls dangerous — `BASH_ENV`,
/// `IFS`, `ENV`, `CDPATH`, `PROMPT_COMMAND`, the `GIT_*` / `SSH_*` /
/// `NODE_*` / `LD_*` / `DYLD_*` families and the rest — is reserved, so no
/// portable schema or scope ever admits a name that could steer a process,
/// its loaders or its toolchain.
fn is_reserved_env_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    RESERVED_ENV_NAMES.contains(&upper.as_str())
        || RESERVED_ENV_PREFIXES
            .iter()
            .any(|prefix| upper.starts_with(prefix))
        || is_dangerous_env_key(name)
}

/// Whether `name` is a strict ASCII environment-name identifier:
/// `[A-Za-z_][A-Za-z0-9_]*` of at most [`MAX_ENV_KEY_BYTES`] bytes. Anything
/// else — `=`, NUL, control characters, whitespace, quotes, `-`, non-ASCII,
/// a leading digit — is rejected, matching `hermes_security`'s env-key
/// validation and stricter still.
fn is_valid_env_name(name: &str) -> bool {
    let mut characters = name.chars();
    match characters.next() {
        Some(first) if first.is_ascii_alphabetic() || first == '_' => {}
        _ => return false,
    }
    name.len() <= MAX_ENV_KEY_BYTES
        && characters.all(|character| character.is_ascii_alphanumeric() || character == '_')
}

/// Fails closed unless `name` is a usable environment name: a strict ASCII
/// identifier of 1..=[`MAX_ENV_KEY_BYTES`] bytes.
fn bounded_env_name(name: &str) -> HermesResult<()> {
    if name.is_empty() {
        return Err(HermesError::Config(
            "an environment name is required".to_owned(),
        ));
    }
    if name.len() > MAX_ENV_KEY_BYTES {
        return Err(HermesError::Config(format!(
            "environment name exceeds {MAX_ENV_KEY_BYTES} bytes"
        )));
    }
    if !is_valid_env_name(name) {
        return Err(HermesError::Config(format!(
            "environment name '{}' is not a valid [A-Za-z_][A-Za-z0-9_]* identifier",
            name.escape_default()
        )));
    }
    Ok(())
}

/// The environment names one plugin's manifest declares as its own.
///
/// A native manifest declares `requires_env` / `optional_env` names; a portable
/// `plugin.json` package declares its `config_schema` secrets, folded into the
/// same lists without executing any Python. Reserved names are left out.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PluginManifestDeclarations {
    /// Plugin key the declarations belong to (path-derived, so two plugins can
    /// share one manifest name).
    pub plugin_key: String,
    /// Names the plugin requires.
    pub requires_env: Vec<String>,
    /// Names the plugin may use.
    pub optional_env: Vec<String>,
}

impl PluginManifestDeclarations {
    /// Declares a native manifest's `requires_env` / `optional_env` names.
    pub fn new(
        plugin_key: &str,
        requires_env: &[&str],
        optional_env: &[&str],
    ) -> HermesResult<Self> {
        Self::from_lists(
            plugin_key,
            requires_env.iter().map(|name| (*name).to_owned()).collect(),
            optional_env.iter().map(|name| (*name).to_owned()).collect(),
        )
    }

    /// Declares a portable `plugin.json` package from its `config_schema`.
    ///
    /// Every `secret` field's environment name — the explicit `env` or the
    /// `<PLUGIN>_<KEY>` default — becomes a required or optional declaration;
    /// reserved names are left out and non-mapping specs are ignored. Nothing
    /// here executes plugin code.
    pub fn from_portable_config_schema(
        plugin_key: &str,
        config_schema: &Value,
    ) -> HermesResult<Self> {
        let Some(fields) = config_schema.as_object() else {
            return Err(HermesError::Config(
                "portable config_schema must be a JSON object".to_owned(),
            ));
        };
        let mut requires_env: Vec<String> = Vec::new();
        let mut optional_env: Vec<String> = Vec::new();
        for (field, spec) in fields {
            if !spec.is_object() || portable_field_type(spec) != "secret" {
                continue;
            }
            let name = match spec.get("env").and_then(Value::as_str).map(str::trim) {
                Some(explicit) if !explicit.is_empty() => explicit.to_owned(),
                _ => portable_default_env_name(plugin_key, field),
            };
            if is_reserved_env_name(&name) {
                continue;
            }
            if spec.get("required").and_then(Value::as_bool) == Some(true) {
                if !requires_env.contains(&name) {
                    requires_env.push(name);
                }
            } else if !optional_env.contains(&name) {
                optional_env.push(name);
            }
        }
        optional_env.retain(|name| !requires_env.contains(name));
        Self::from_lists(plugin_key, requires_env, optional_env)
    }

    fn from_lists(
        plugin_key: &str,
        requires_env: Vec<String>,
        optional_env: Vec<String>,
    ) -> HermesResult<Self> {
        if plugin_key.trim().is_empty() {
            return Err(HermesError::Config("a plugin key is required".to_owned()));
        }
        let total = requires_env.len().saturating_add(optional_env.len());
        if total > MAX_DECLARED_ENV_KEYS {
            return Err(HermesError::Config(format!(
                "manifest declares more than {MAX_DECLARED_ENV_KEYS} environment names"
            )));
        }
        for name in requires_env.iter().chain(optional_env.iter()) {
            bounded_env_name(name)?;
        }
        Ok(Self {
            plugin_key: plugin_key.to_owned(),
            requires_env,
            optional_env,
        })
    }

    /// Every environment name the manifest declares, deduplicated, with
    /// reserved names left out.
    pub fn declared_env_names(&self) -> HermesResult<BTreeSet<String>> {
        let mut names = BTreeSet::new();
        for name in self.requires_env.iter().chain(self.optional_env.iter()) {
            if name.is_empty() || is_reserved_env_name(name) {
                continue;
            }
            bounded_env_name(name)?;
            names.insert(name.clone());
        }
        Ok(names)
    }
}

/// The declared type of one portable `config_schema` field.
fn portable_field_type(spec: &Value) -> &'static str {
    if spec.get("secret").and_then(Value::as_bool) == Some(true) {
        return "secret";
    }
    match spec.get("type").and_then(Value::as_str) {
        Some("secret") => "secret",
        _ => "other",
    }
}

/// The `.env` name a portable secret field is stored under by default:
/// `<PLUGIN>_<KEY>` upper-snaked (`acme-chat` + `api_key` → `ACME_CHAT_API_KEY`).
fn portable_default_env_name(plugin_key: &str, field: &str) -> String {
    let raw = format!("{plugin_key}_{field}").to_ascii_uppercase();
    let mut cleaned = String::with_capacity(raw.len());
    let mut last_was_separator = false;
    for character in raw.chars() {
        if character.is_ascii_alphanumeric() {
            cleaned.push(character);
            last_was_separator = false;
        } else if !last_was_separator {
            cleaned.push('_');
            last_was_separator = true;
        }
    }
    cleaned.trim_matches('_').to_owned()
}

/// One registered platform entry, as the gateway's platform registry holds it.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PlatformRegistration {
    /// Platform name, the registry's key.
    pub name: String,
    /// Plugin key that registered the platform; empty for a built-in platform
    /// or one the core registered itself.
    pub owner: String,
    /// Environment names the entry requires: credentials the adapter reads at
    /// connect, whatever their prefix.
    pub required_env: Vec<String>,
    /// Environment names the RUNNER reads per message or delivery (the entry's
    /// declared gates, its home channel): a change there applies without
    /// rebuilding the adapter, so it is not build material.
    pub runner_read_env: Vec<String>,
    /// Environment names the entry's own policy reads.
    pub own_policy_env: Vec<String>,
    /// Environment name prefixes the platform owns in the profile `.env`.
    pub env_prefixes: Vec<String>,
    /// Environment names whose presence enables the platform.
    pub activation_env: Vec<String>,
}

impl PlatformRegistration {
    /// A registration for `name` owned by `owner` with the given `.env` prefixes.
    pub fn new(name: &str, owner: &str, env_prefixes: &[&str]) -> HermesResult<Self> {
        if name.trim().is_empty() {
            return Err(HermesError::Config(
                "a platform registration needs a name".to_owned(),
            ));
        }
        if name.len() > MAX_ENV_KEY_BYTES {
            return Err(HermesError::Config(format!(
                "platform name exceeds {MAX_ENV_KEY_BYTES} bytes"
            )));
        }
        Ok(Self {
            name: name.to_owned(),
            owner: owner.to_owned(),
            env_prefixes: env_prefixes
                .iter()
                .map(|prefix| (*prefix).to_owned())
                .collect(),
            ..Self::default()
        })
    }

    /// Sets the names the entry requires.
    pub fn with_required_env(mut self, names: &[&str]) -> Self {
        self.required_env = names.iter().map(|name| (*name).to_owned()).collect();
        self
    }

    /// Sets the names the runner reads per message or delivery.
    pub fn with_runner_read_env(mut self, names: &[&str]) -> Self {
        self.runner_read_env = names.iter().map(|name| (*name).to_owned()).collect();
        self
    }

    /// Sets the names the entry's own policy reads.
    pub fn with_own_policy_env(mut self, names: &[&str]) -> Self {
        self.own_policy_env = names.iter().map(|name| (*name).to_owned()).collect();
        self
    }

    /// Sets the names whose presence enables the platform.
    pub fn with_activation_env(mut self, names: &[&str]) -> Self {
        self.activation_env = names.iter().map(|name| (*name).to_owned()).collect();
        self
    }
}

/// Immutable snapshot of the platform registry one reconcile runs against.
#[derive(Debug, Clone, Default)]
pub struct PlatformRegistrySnapshot {
    entries: BTreeMap<String, PlatformRegistration>,
}

impl PlatformRegistrySnapshot {
    /// Snapshots `entries`; fails closed past [`MAX_PLUGIN_PLATFORMS`] or on a
    /// nameless entry.
    pub fn new(entries: impl IntoIterator<Item = PlatformRegistration>) -> HermesResult<Self> {
        let mut map: BTreeMap<String, PlatformRegistration> = BTreeMap::new();
        for entry in entries {
            if entry.name.trim().is_empty() {
                return Err(HermesError::Config(
                    "a platform registration needs a name".to_owned(),
                ));
            }
            if map.len() >= MAX_PLUGIN_PLATFORMS {
                return Err(HermesError::Config(format!(
                    "more than {MAX_PLUGIN_PLATFORMS} platform registrations"
                )));
            }
            map.insert(entry.name.clone(), entry);
        }
        Ok(Self { entries: map })
    }

    /// The registration of `name`, when registered.
    pub fn get(&self, name: &str) -> Option<&PlatformRegistration> {
        self.entries.get(name)
    }

    /// Whether `name` is registered.
    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// Every registered platform name, sorted.
    pub fn registered_names(&self) -> Vec<&str> {
        self.entries.keys().map(String::as_str).collect()
    }

    /// Every platform name the plugin `owner` registers; platforms without an
    /// owner are nobody's siblings.
    pub fn platforms_owned_by(&self, owner: &str) -> BTreeSet<String> {
        if owner.is_empty() {
            return BTreeSet::new();
        }
        self.entries
            .values()
            .filter(|entry| entry.owner == owner)
            .map(|entry| entry.name.clone())
            .collect()
    }
}

/// `(names, prefixes)` the registry entries of every platform but `mine`
/// (platform names) claim outright.
fn claimed_platform_env(
    registry: &PlatformRegistrySnapshot,
    mine: &BTreeSet<String>,
) -> (BTreeSet<String>, Vec<String>) {
    let mut names: BTreeSet<String> = BTreeSet::new();
    let mut prefixes: Vec<String> = Vec::new();
    for entry in registry.entries.values() {
        if mine.contains(&entry.name) {
            continue;
        }
        names.extend(entry.required_env.iter().cloned());
        names.extend(entry.runner_read_env.iter().cloned());
        names.extend(entry.own_policy_env.iter().cloned());
        names.extend(entry.activation_env.iter().cloned());
        prefixes.extend(entry.env_prefixes.iter().cloned());
    }
    (names, prefixes)
}

/// The environment prefixes of Hermes itself and of every platform but `mine`
/// (platform names): a declared name under one of them belongs to its prefix's
/// owner.
fn foreign_env_prefixes(
    registry: &PlatformRegistrySnapshot,
    mine: &BTreeSet<String>,
) -> Vec<String> {
    let mut prefixes: Vec<String> = vec!["GATEWAY_".to_owned(), "HERMES_".to_owned()];
    for entry in registry.entries.values() {
        if mine.contains(&entry.name) {
            continue;
        }
        prefixes.extend(entry.env_prefixes.iter().cloned());
    }
    prefixes
}

/// The environment names, whatever their prefix, that `entry` reads as declared
/// by its registered entry (`required_env`) and by the manifest of the plugin
/// `owner` (a plugin key), reserved names left out.
///
/// The entry's own names are the platform's even when another shares them; a
/// manifest speaks for the whole plugin, so a name only it declares is every
/// one of its platforms' unless another plugin's entry claims it or it is a
/// gate the runner reads for a sibling platform (no adapter reads that one).
fn declared_platform_env(
    registry: &PlatformRegistrySnapshot,
    entry: &PlatformRegistration,
    owner: &str,
    manifest: Option<&PluginManifestDeclarations>,
) -> HermesResult<BTreeSet<String>> {
    let mut names: BTreeSet<String> = entry
        .required_env
        .iter()
        .filter(|name| is_valid_env_name(name) && !is_reserved_env_name(name))
        .cloned()
        .collect();
    let Some(manifest) = manifest else {
        return Ok(names);
    };
    if owner.is_empty() || manifest.plugin_key != owner {
        return Ok(names);
    }
    let manifest_names: BTreeSet<String> = manifest
        .declared_env_names()?
        .difference(&names)
        .cloned()
        .collect();
    if manifest_names.is_empty() {
        return Ok(names);
    }
    let siblings = registry.platforms_owned_by(owner);
    let mut mine: BTreeSet<String> = siblings.clone();
    mine.insert(entry.name.clone());
    let (mut claimed, mut prefixes) = claimed_platform_env(registry, &mine);
    let entry_gates: BTreeSet<&str> = entry.runner_read_env.iter().map(String::as_str).collect();
    for sibling in &siblings {
        let Some(sibling_entry) = registry.get(sibling) else {
            continue;
        };
        for gate in &sibling_entry.runner_read_env {
            if !gate.is_empty() && !entry_gates.contains(gate.as_str()) {
                claimed.insert(gate.clone());
                prefixes.push(format!("{gate}_"));
            }
        }
    }
    for name in manifest_names {
        if !claimed.contains(&name)
            && !prefixes
                .iter()
                .any(|prefix| name.starts_with(prefix.as_str()))
        {
            names.insert(name);
        }
    }
    Ok(names)
}

/// The environment names a plugin-scoped reconcile may apply for one plugin.
///
/// A name belongs to the owned platforms when their prefixes or the names their
/// entries or the owning plugin's manifest declare cover it, and no longer (or,
/// for a declared name, any) prefix of another platform or of Hermes claims it.
/// Hermes' own reserved names are rejected outright, so unrelated and foreign
/// pending changes stay untouched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginEnvScope {
    plugin_key: String,
    owned: BTreeSet<String>,
    mine_prefixes: Vec<String>,
    foreign_prefixes: Vec<String>,
    declared: BTreeSet<String>,
}

impl PluginEnvScope {
    /// Builds the scope of `plugin_key` over its `owned` platforms, reading the
    /// entries' declared names and `manifest`'s declarations.
    pub fn build(
        registry: &PlatformRegistrySnapshot,
        plugin_key: &str,
        owned: &BTreeSet<String>,
        manifest: Option<&PluginManifestDeclarations>,
    ) -> HermesResult<Self> {
        if plugin_key.trim().is_empty() {
            return Err(HermesError::Security("a plugin key is required".to_owned()));
        }
        if owned.len() > MAX_PLUGIN_PLATFORMS {
            return Err(HermesError::Config(format!(
                "plugin '{plugin_key}' owns more than {MAX_PLUGIN_PLATFORMS} platforms"
            )));
        }
        let mut mine_prefixes: Vec<String> = Vec::new();
        for name in owned {
            let Some(entry) = registry.get(name) else {
                continue;
            };
            mine_prefixes.extend(entry.env_prefixes.iter().cloned());
        }
        let foreign_prefixes = foreign_env_prefixes(registry, owned);
        let mut declared: BTreeSet<String> = BTreeSet::new();
        for name in owned {
            let Some(entry) = registry.get(name) else {
                continue;
            };
            // The entry's own gates and its own activation names: a plugin may
            // apply its own unprefixed activation name.
            for gate in entry
                .runner_read_env
                .iter()
                .chain(entry.own_policy_env.iter())
                .chain(entry.activation_env.iter())
            {
                if is_valid_env_name(gate) && !is_reserved_env_name(gate) {
                    declared.insert(gate.clone());
                }
            }
            declared.extend(declared_platform_env(
                registry, entry, plugin_key, manifest,
            )?);
        }
        Ok(Self {
            plugin_key: plugin_key.to_owned(),
            owned: owned.clone(),
            mine_prefixes,
            foreign_prefixes,
            declared,
        })
    }

    /// The plugin key the scope was built for.
    pub fn plugin_key(&self) -> &str {
        &self.plugin_key
    }

    /// The platforms the scope covers.
    pub fn owned_platforms(&self) -> &BTreeSet<String> {
        &self.owned
    }

    /// Whether the environment name `name` belongs to the owned platforms.
    ///
    /// A name that is not a strict ASCII identifier, or that Hermes or the
    /// `hermes_security` denylist reserve, is never owned.
    pub fn owns(&self, name: &str) -> bool {
        if !is_valid_env_name(name) || is_reserved_env_name(name) {
            return false;
        }
        let own = longest_prefix_len(name, &self.mine_prefixes);
        let foreign = longest_prefix_len(name, &self.foreign_prefixes);
        (own > 0 || self.declared.contains(name)) && own >= foreign
    }
}

/// The length of the longest prefix of `prefixes` that `name` starts with.
fn longest_prefix_len(name: &str, prefixes: &[String]) -> usize {
    prefixes
        .iter()
        .filter(|prefix| name.starts_with(prefix.as_str()))
        .map(String::len)
        .max()
        .unwrap_or(0)
}

/// The outcome of applying one plugin's pending environment changes.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct EnvApplication {
    /// Names this apply set or changed.
    pub applied: Vec<String>,
    /// Names this apply removed: the profile `.env` held them and no longer does.
    pub removed: Vec<String>,
    /// Foreign or unrelated changes left pending for the next full reconcile.
    pub untouched: Vec<String>,
}

/// Applies the plugin-owned subset of `current_dotenv` into `process_env`,
/// returning the updated environment and what happened.
///
/// A key leaves the environment only when the previous read held it and the
/// fresh one no longer does: a value the process was launched with and the
/// `.env` never named is not the `.env`'s to remove. Only names `scope` owns
/// are touched; everything else — another plugin's credentials, Hermes' own
/// names, unrelated keys — stays pending, so the next full read still finds
/// their changes. Reserved names are never applied.
pub fn apply_plugin_scoped_env_changes(
    scope: &PluginEnvScope,
    previous_dotenv: &BTreeMap<String, String>,
    current_dotenv: &BTreeMap<String, String>,
    process_env: &BTreeMap<String, String>,
) -> HermesResult<(BTreeMap<String, String>, EnvApplication)> {
    let mut env: BTreeMap<String, String> = process_env.clone();
    let mut report = EnvApplication::default();
    for (name, value) in current_dotenv {
        if !scope.owns(name) {
            continue;
        }
        if env.get(name) != Some(value) {
            report.applied.push(name.clone());
            env.insert(name.clone(), value.clone());
        }
    }
    for name in previous_dotenv.keys() {
        if !scope.owns(name) || current_dotenv.contains_key(name) {
            continue;
        }
        if env.remove(name).is_some() {
            report.removed.push(name.clone());
        }
    }
    for name in current_dotenv.keys() {
        if scope.owns(name) {
            continue;
        }
        let changed_on_disk = previous_dotenv.get(name) != current_dotenv.get(name);
        let differs_in_env = process_env.get(name) != current_dotenv.get(name);
        if changed_on_disk || differs_in_env {
            report.untouched.push(name.clone());
        }
    }
    Ok((env, report))
}

/// Log-safe fingerprint of what one adapter build read.
///
/// `config` digests the platform's typed settings and registration identity
/// (which plugin registers it, and that plugin's code revision); `env` digests
/// the profile `.env` values the platform owns — its env prefixes and the names
/// its entry or its plugin's manifest declares, which adapters read directly at
/// connect. `env` is `None` when the print is config-only (a platform that was
/// never taken). `ready` is the registered entry's requirements probe as the
/// read saw it: requirements can turn met through state no config or `.env`
/// holds, so an attempt that built nothing while they were unmet is retried
/// once they are met, and a built adapter never restarts over its probe.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PlatformBuildPrint {
    /// Digest of the platform's config settings and registration identity.
    pub config: String,
    /// Digest of the owned `.env` values; `None` when the print is config-only.
    pub env: Option<String>,
    /// The registered entry's requirements probe as this read saw it.
    pub ready: Option<bool>,
    /// Digest of the owning plugin's identity and code revision.
    pub plugin: String,
}

impl PlatformBuildPrint {
    /// Whether building from `self` would differ from building from `other`.
    pub fn differs(&self, other: &Self) -> bool {
        if self.config != other.config {
            return true;
        }
        if let (Some(mine), Some(theirs)) = (self.env.as_ref(), other.env.as_ref())
            && mine != theirs
        {
            return true;
        }
        self.ready == Some(false) && other.ready == Some(true)
    }

    /// This print once an adapter was built from it: its requirements no
    /// longer decide anything.
    pub fn built(&self) -> Self {
        let mut built = self.clone();
        if built.ready.is_some() {
            built.ready = None;
        }
        built
    }
}

/// The inputs of one platform's build print.
///
/// The [`Debug`] representation is manual and redacts `.env` material: only
/// the key count is shown, never a value, so `{:?}` logging an input can
/// never leak a secret.
#[derive(Clone)]
pub struct BuildPrintInput<'a> {
    /// Platform name.
    pub platform: &'a str,
    /// Compare-relevant config settings, as strings; the runner-owned fields
    /// (the home channel) and the runner-stamped extras must already be
    /// excluded, or every comparison reads as a change.
    pub config: &'a BTreeMap<String, String>,
    /// The `.env` values adapters read; `None` for a config-only print.
    pub dotenv: Option<&'a BTreeMap<String, String>>,
    /// Registry snapshot the registration and ownership are read from.
    pub registry: &'a PlatformRegistrySnapshot,
    /// The owning plugin's manifest declarations, when the platform is
    /// plugin-owned.
    pub manifest: Option<&'a PluginManifestDeclarations>,
    /// The owning plugin's code revision; empty when untracked.
    pub owner_revision: &'a str,
    /// The registered entry's requirements probe result, when taken.
    pub requirements_met: Option<bool>,
}

impl fmt::Debug for BuildPrintInput<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BuildPrintInput")
            .field("platform", &self.platform)
            .field("config", &self.config)
            .field("dotenv", &RedactedDotenv(self.dotenv))
            .field("registry", &self.registry)
            .field("manifest", &self.manifest)
            .field("owner_revision", &self.owner_revision)
            .field("requirements_met", &self.requirements_met)
            .finish()
    }
}

/// Redacted [`Debug`] view of a build print's `.env` values: only the key
/// count is shown, every value stays out of the output.
struct RedactedDotenv<'a>(Option<&'a BTreeMap<String, String>>);

impl fmt::Debug for RedactedDotenv<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            None => formatter.write_str("None"),
            Some(dotenv) => write!(formatter, "Some({} keys, values [REDACTED])", dotenv.len()),
        }
    }
}

/// Computes the deterministic SHA-256 build fingerprint of one platform.
///
/// The fingerprint covers the platform's config settings, its registration
/// identity (owner and code revision), the `.env` values it owns — its
/// prefixes and the names its entry or the owning plugin's manifest declares —
/// and the registered `required_env`. A credential one platform of a plugin
/// declares under a sibling's prefix (for example `ACME_CHAT_TOKEN`, read by
/// `acme_chat` and `acme_alerts`) is build material for every platform of that
/// plugin, so rotating it restarts them all. Ownership follows the longest
/// prefix, as [`PluginEnvScope::owns`] decides it: a name under another
/// platform's longer prefix (`ACME_CHAT_PRO_TOKEN` under `acme_chat_pro`'s
/// `ACME_CHAT_PRO_`) is that platform's, never this one's. Prefixes of other
/// plugins, of built-in platforms and of Hermes stay foreign, an undeclared
/// name stays with its own prefix's platform, and a gate or home channel the
/// runner reads itself is skipped: changing one restarts nothing. Every
/// `(name, value)` pair enters the digest framed with byte-length prefixes,
/// so two distinct pairs can never share digest material.
pub fn compute_platform_build_print(
    input: &BuildPrintInput<'_>,
) -> HermesResult<PlatformBuildPrint> {
    let registered = input.registry.contains(input.platform);
    let entry = if registered && input.dotenv.is_some() {
        input.registry.get(input.platform)
    } else {
        None
    };
    let owner = entry.map_or("", |found| found.owner.as_str());
    let mut declared: BTreeSet<String> = match entry {
        Some(found) => declared_platform_env(input.registry, found, owner, input.manifest)?,
        None => BTreeSet::new(),
    };
    let siblings = if declared.is_empty() {
        BTreeSet::new()
    } else {
        input.registry.platforms_owned_by(owner)
    };

    let mut config_material = Zeroizing::new(String::new());
    push_sorted_pairs(&mut config_material, input.config);
    config_material.push_str("\u{1f}meta\n");
    push_framed_pair(
        &mut config_material,
        "registered",
        if registered { "1" } else { "0" },
    );
    push_framed_pair(&mut config_material, "owner", owner);
    push_framed_pair(&mut config_material, "revision", input.owner_revision);
    let config = digest_material(&config_material);

    let plugin = if input.owner_revision.is_empty() {
        String::new()
    } else {
        let mut material = Zeroizing::new(String::new());
        push_framed_pair(&mut material, "owner", owner);
        push_framed_pair(&mut material, "revision", input.owner_revision);
        digest_material(&material)
    };

    let Some(dotenv) = input.dotenv else {
        return Ok(PlatformBuildPrint {
            config,
            env: None,
            ready: None,
            plugin,
        });
    };

    let (prefixes, skip): (Vec<String>, Vec<String>) = match entry {
        Some(found) => (found.env_prefixes.clone(), found.runner_read_env.clone()),
        None => (vec![default_platform_prefix(input.platform)], Vec::new()),
    };
    let skip_prefixes: Vec<String> = skip.iter().map(|gate| format!("{gate}_")).collect();
    let mut mine = siblings.clone();
    mine.insert(input.platform.to_owned());
    let foreign = foreign_env_prefixes(input.registry, &mine);
    // Longest-prefix arbitration, as `PluginEnvScope::owns` decides it: a name
    // under a longer foreign prefix (for example `ACME_CHAT_PRO_TOKEN` under
    // `acme_chat_pro`'s `ACME_CHAT_PRO_` while this platform holds
    // `ACME_CHAT_`) belongs to that foreign platform, never to this one.
    declared
        .retain(|name| longest_prefix_len(name, &prefixes) >= longest_prefix_len(name, &foreign));

    let mut env_material = Zeroizing::new(String::new());
    for (name, value) in dotenv {
        if !is_valid_env_name(name) {
            continue;
        }
        let own = longest_prefix_len(name, &prefixes);
        let foreign_len = longest_prefix_len(name, &foreign);
        let prefix_owned = own > 0 && own >= foreign_len;
        let gate_owned = skip.iter().any(|gate| name == gate)
            || skip_prefixes
                .iter()
                .any(|prefix| name.starts_with(prefix.as_str()));
        if (prefix_owned || declared.contains(name)) && !gate_owned {
            push_framed_pair(&mut env_material, name, value);
        }
    }
    let ready = if entry.is_some() {
        input.requirements_met
    } else {
        None
    };
    Ok(PlatformBuildPrint {
        config,
        env: Some(digest_material(&env_material)),
        ready,
        plugin,
    })
}

/// The `.env` prefix a platform owns by its name alone, when no registration
/// holds a prefix table for it.
fn default_platform_prefix(name: &str) -> String {
    let mut prefix = name.to_ascii_uppercase();
    prefix.push('_');
    prefix
}

/// Appends `pairs` in their sorted order into the digest material, each pair
/// framed with its byte-length prefixes so two distinct `(name, value)` pairs
/// can never produce the same material.
fn push_sorted_pairs(material: &mut String, pairs: &BTreeMap<String, String>) {
    for (name, value) in pairs {
        push_framed_pair(material, name, value);
    }
}

/// Appends one `(name, value)` pair framed as
/// `{name_len}:{name}={value_len}:{value}\n`: the byte lengths make the
/// framing unambiguous whatever `=`es, newlines or separators the value
/// carries, so no two distinct pairs collide in the digest material.
fn push_framed_pair(material: &mut String, name: &str, value: &str) {
    material.push_str(&name.len().to_string());
    material.push(':');
    material.push_str(name);
    material.push('=');
    material.push_str(&value.len().to_string());
    material.push(':');
    material.push_str(value);
    material.push('\n');
}

/// SHA-256 of `material`, hex-encoded and truncated. `material` is a
/// [`Zeroizing`] buffer, so secret values never outlive the digest.
fn digest_material(material: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(material.as_bytes());
    let encoded = hex::encode(hasher.finalize());
    encoded.chars().take(32).collect()
}

/// One platform reconcile plan: what to start, restart, stop and forget.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PlatformPlan {
    /// Platforms with no adapter yet that the config asks for.
    pub start: Vec<String>,
    /// Live platforms whose build material went stale.
    pub restart: Vec<String>,
    /// Live platforms the config no longer wants.
    pub stop: Vec<String>,
    /// Platforms a build attempt owns that are no longer wanted and nothing
    /// runs for (nothing to tear down).
    pub forget: Vec<String>,
}

impl PlatformPlan {
    /// Whether the plan changes any platform.
    pub fn is_empty(&self) -> bool {
        self.start.is_empty() && self.restart.is_empty() && self.stop.is_empty()
    }
}

/// Plans the platform changes `wanted` asks for.
///
/// `wanted` maps a platform to the print the config asks for, `built` to the
/// print its last build attempt read, and `live` names the platforms with an
/// adapter or a queued reconnect — a failed start counts, so the next
/// reconcile retries it. Only platforms a build attempt owns are ever stopped:
/// runtime-owned adapters have no print. When `among` is given, only those
/// platforms are judged; the others keep their records. This one planner is
/// the shared executor of a plugin-scoped reconcile and a profile rescan.
pub fn plan_platform_changes(
    wanted: &BTreeMap<String, PlatformBuildPrint>,
    built: &BTreeMap<String, PlatformBuildPrint>,
    live: &BTreeSet<String>,
    among: Option<&BTreeSet<String>>,
) -> PlatformPlan {
    let judged = |name: &str| among.is_none_or(|set| set.contains(name));
    let mut plan = PlatformPlan::default();
    for (name, want) in wanted {
        if !judged(name) {
            continue;
        }
        match built.get(name) {
            None => plan.start.push(name.clone()),
            Some(have) => {
                if have.differs(want) {
                    if live.contains(name) {
                        plan.restart.push(name.clone());
                    } else {
                        plan.start.push(name.clone());
                    }
                }
            }
        }
    }
    for name in built.keys() {
        if !judged(name) || wanted.contains_key(name) {
            continue;
        }
        if live.contains(name) {
            plan.stop.push(name.clone());
        } else {
            plan.forget.push(name.clone());
        }
    }
    plan
}

/// Mutable reconcile bookkeeping shared by the plugin-scoped path and a
/// profile rescan: build prints, failed starts and dependency verdicts.
#[derive(Debug, Clone, Default)]
pub struct ReconcileLedger {
    /// The print each platform's last build attempt read.
    pub built: BTreeMap<String, PlatformBuildPrint>,
    /// Platforms whose start failed: the next reconcile retries them.
    pub failed: BTreeSet<String>,
    /// Why a dependency probe keeps a platform blocked.
    pub blocked: BTreeMap<String, String>,
}

/// Records that starting `platform` failed: its build print is dropped and the
/// platform joins the retry queue, so the next plugin-scoped reconcile or
/// profile rescan starts it again.
pub fn record_start_failure(ledger: &mut ReconcileLedger, platform: &str) {
    ledger.built.remove(platform);
    ledger.failed.insert(platform.to_owned());
}

/// Records that `platform` started: it leaves the retry queue.
pub fn record_start_success(ledger: &mut ReconcileLedger, platform: &str) {
    ledger.failed.remove(platform);
}

/// Records that `platform` was retired: it leaves the retry queue and loses
/// its build print.
pub fn record_platform_retired(ledger: &mut ReconcileLedger, platform: &str) {
    record_start_success(ledger, platform);
    ledger.built.remove(platform);
}

/// The receipt of one plugin-scoped reconcile.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ReconcileReceipt {
    /// Whether the reconcile applied the plugin's own diff.
    pub applied: bool,
    /// Profile the reconcile ran for.
    pub profile: String,
    /// Whether any platform started, restarted or stopped.
    pub changed: bool,
    /// Platforms started.
    pub started: Vec<String>,
    /// Platforms restarted.
    pub restarted: Vec<String>,
    /// Platforms stopped.
    pub stopped: Vec<String>,
    /// Why one of the plugin's owned platforms stays blocked, as this read
    /// leaves the ledger. Other platforms' reasons — another plugin's, a
    /// built-in's — never enter this plugin's receipt.
    pub reasons: BTreeMap<String, String>,
}

/// The platforms the plugin `plugin_key` registers, by the registrations alone,
/// plus the known ones it owns. Reads no configuration. Fails closed past
/// [`MAX_PLUGIN_PLATFORMS`].
pub fn owned_platforms(
    registry: &PlatformRegistrySnapshot,
    plugin_key: &str,
    known: &BTreeSet<String>,
) -> HermesResult<BTreeSet<String>> {
    let mut owned: BTreeSet<String> = BTreeSet::new();
    for name in registry
        .registered_names()
        .into_iter()
        .chain(known.iter().map(String::as_str))
    {
        let owns = registry
            .get(name)
            .is_some_and(|entry| entry.owner == plugin_key && !plugin_key.is_empty());
        if !owns || owned.contains(name) {
            continue;
        }
        if owned.len() >= MAX_PLUGIN_PLATFORMS {
            return Err(HermesError::Config(format!(
                "plugin '{plugin_key}' registers more than {MAX_PLUGIN_PLATFORMS} platforms"
            )));
        }
        owned.insert(name.to_owned());
    }
    Ok(owned)
}

/// Plans and records ONE plugin's platform changes, from that plugin's own
/// dashboard.
///
/// The same diff as a full platform reconcile, cut down to the platforms whose
/// current registration `plugin_key` owns. A platform whose start failed is in
/// the retry queue, so the next reconcile — this one or a profile rescan,
/// sharing [`plan_platform_changes`] — starts it again. Dependency-probe
/// verdicts are recorded and cleared only for the owned platforms: every other
/// platform's blocked reason stays the last full read's. The caller performs
/// the plan's starts, restarts and stops and reports each outcome through
/// [`record_start_success`], [`record_start_failure`] or
/// [`record_platform_retired`].
pub fn reconcile_plugin_platforms(
    registry: &PlatformRegistrySnapshot,
    ledger: &mut ReconcileLedger,
    plugin_key: &str,
    _manifest: Option<&PluginManifestDeclarations>,
    wanted: &BTreeMap<String, PlatformBuildPrint>,
    blocked_now: &BTreeMap<String, String>,
    live_adapters: &BTreeSet<String>,
    profile: &str,
) -> HermesResult<ReconcileReceipt> {
    if plugin_key.trim().is_empty() {
        return Err(HermesError::Security("a plugin key is required".to_owned()));
    }
    let known: BTreeSet<String> = ledger
        .built
        .keys()
        .chain(ledger.failed.iter())
        .cloned()
        .collect();
    let owned = owned_platforms(registry, plugin_key, &known)?;
    let mut receipt = ReconcileReceipt {
        applied: true,
        profile: profile.to_owned(),
        ..ReconcileReceipt::default()
    };
    if owned.is_empty() {
        return Ok(receipt);
    }
    let live: BTreeSet<String> = live_adapters
        .iter()
        .chain(ledger.failed.iter())
        .cloned()
        .collect();
    let wanted_owned: BTreeMap<String, PlatformBuildPrint> = wanted
        .iter()
        .filter(|(name, _)| owned.contains(*name))
        .map(|(name, print)| ((*name).clone(), (*print).clone()))
        .collect();
    let built_owned: BTreeMap<String, PlatformBuildPrint> = ledger
        .built
        .iter()
        .filter(|(name, _)| owned.contains(*name))
        .map(|(name, print)| ((*name).clone(), (*print).clone()))
        .collect();
    let plan = plan_platform_changes(&wanted_owned, &built_owned, &live, None);
    for platform in &plan.forget {
        ledger.built.remove(platform);
    }
    // Only this read's verdicts on the plugin's own platforms: the others'
    // reasons are the last full read's.
    for name in &owned {
        ledger.blocked.remove(name);
    }
    for (name, reason) in blocked_now {
        if owned.contains(name) {
            ledger
                .blocked
                .insert(name.clone(), sanitize_blocked_reason(reason));
        }
    }
    receipt.changed = !plan.is_empty();
    receipt.started = plan.start;
    receipt.restarted = plan.restart;
    receipt.stopped = plan.stop;
    // Only this plugin's own platforms' reasons: another platform's blocked
    // verdict is the last full read's, never this plugin's to read.
    receipt.reasons = ledger
        .blocked
        .iter()
        .filter(|(name, _)| owned.contains(*name))
        .map(|(name, reason)| (name.clone(), reason.clone()))
        .collect();
    Ok(receipt)
}

/// Sanitizes a blocked-platform reason for a receipt: control characters and
/// bidirectional marks are dropped, line breaks become spaces, and the reason
/// is truncated to [`MAX_BLOCKED_REASON_BYTES`] bytes.
pub fn sanitize_blocked_reason(reason: &str) -> String {
    let mut out = String::with_capacity(reason.len().min(MAX_BLOCKED_REASON_BYTES));
    for character in reason.chars() {
        let mapped = match character {
            '\r' | '\n' | '\t' => ' ',
            '\u{061C}'
            | '\u{200E}'
            | '\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2066}'..='\u{2069}'
            | '\u{200B}'..='\u{200D}'
            | '\u{2060}'..='\u{2064}'
            | '\u{FEFF}' => continue,
            character if character.is_control() => continue,
            character => character,
        };
        if out.len().saturating_add(mapped.len_utf8()) > MAX_BLOCKED_REASON_BYTES {
            break;
        }
        out.push(mapped);
    }
    out
}

/// The live status of one plugin activation in one profile's plugin manager.
///
/// The gateway (or plugin host) calls [`ActivationLiveStatus::reload`] on every
/// forced reload and [`ActivationLiveStatus::set_enabled`] when the profile's
/// lists stop admitting the plugin; every holder of a
/// [`DashboardPluginServiceBinding`] made before that fails closed on its next
/// use.
#[derive(Debug, Default)]
pub struct ActivationLiveStatus {
    epoch: AtomicU64,
    enabled: AtomicBool,
}

impl ActivationLiveStatus {
    /// A live status whose activation is at `epoch` and admitted (`enabled`).
    pub fn new(epoch: u64, enabled: bool) -> Self {
        Self {
            epoch: AtomicU64::new(epoch),
            enabled: AtomicBool::new(enabled),
        }
    }

    /// The activation's current epoch.
    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::SeqCst)
    }

    /// Whether the plugin is currently enabled for the profile.
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::SeqCst)
    }

    /// Records a forced reload: the epoch moves and every binding made before
    /// it fails closed from now on. Returns the new epoch.
    pub fn reload(&self) -> u64 {
        self.epoch.fetch_add(1, Ordering::SeqCst) + 1
    }

    /// Records whether the profile's lists admit the plugin.
    pub fn set_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::SeqCst);
    }
}

/// The validated inputs of [`DashboardPluginServiceBinding::bind`].
#[derive(Debug, Clone)]
pub struct DashboardServiceRequest {
    /// Plugin key the dashboard route serves.
    pub plugin_key: String,
    /// Serving profile's identifier.
    pub profile_id: String,
    /// Serving profile's home; canonicalized when the binding is made.
    pub home: PathBuf,
    /// Declared secret scope the profile's secrets live in.
    pub secret_scope: String,
    /// Activation epoch the request was answered at; it must equal the live
    /// status's current epoch, or the binding is refused.
    pub activation_epoch: u64,
    /// Shared live-status handle the gateway keeps for the activation.
    pub live: Arc<ActivationLiveStatus>,
}

/// A dashboard request's serving profile, bound for background work.
///
/// One plugin directory in one profile: every call enters that profile's home
/// and declared secret scope itself, whichever thread or request it runs on,
/// and is refused once that activation is gone — a reload bumped the epoch, or
/// the profile's lists disabled the plugin. Nothing here loads a plugin: a
/// portable `plugin.json` package is admitted by its manifest alone.
#[derive(Debug, Clone)]
pub struct DashboardPluginServiceBinding {
    plugin_key: String,
    profile_id: String,
    home: PathBuf,
    secret_scope: String,
    activation_epoch: u64,
    live: Arc<ActivationLiveStatus>,
}

/// The bound profile state one dashboard call runs inside.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginProfileScope {
    plugin_key: String,
    profile_id: String,
    home: PathBuf,
    secret_scope: String,
}

impl PluginProfileScope {
    /// The plugin key the scope serves.
    pub fn plugin_key(&self) -> &str {
        &self.plugin_key
    }

    /// The serving profile's identifier.
    pub fn profile_id(&self) -> &str {
        &self.profile_id
    }

    /// The serving profile's canonical home.
    pub fn home(&self) -> &Path {
        &self.home
    }

    /// The declared secret scope the profile's secrets live in.
    pub fn secret_scope(&self) -> &str {
        &self.secret_scope
    }
}

impl DashboardPluginServiceBinding {
    /// Binds the request's serving profile. Fails closed on an empty plugin
    /// key, profile or secret scope, a control character in any of them, a
    /// home that cannot be canonicalized, or a requested `activation_epoch`
    /// that is not the live status's current epoch — a caller cannot forge a
    /// future epoch and gain validity on the next reload. The binding records
    /// the live epoch it observed, so only a reload after the bind retires it.
    pub fn bind(request: &DashboardServiceRequest) -> HermesResult<Self> {
        let plugin_key = bounded_identifier(&request.plugin_key, "plugin key")?;
        let profile_id = bounded_identifier(&request.profile_id, "profile id")?;
        let secret_scope = bounded_identifier(&request.secret_scope, "secret scope")?;
        let live_epoch = request.live.epoch();
        if request.activation_epoch != live_epoch {
            return Err(HermesError::Security(format!(
                "plugin '{plugin_key}' requested activation epoch {} but the live \
                 epoch is {live_epoch}; rebind against the live activation",
                request.activation_epoch
            )));
        }
        if request.home.as_os_str().is_empty() {
            return Err(HermesError::Security(
                "a profile home is required".to_owned(),
            ));
        }
        let home = request.home.canonicalize().map_err(|error| {
            HermesError::Security(format!("profile home cannot be canonicalized: {error}"))
        })?;
        Ok(Self {
            plugin_key,
            profile_id,
            home,
            secret_scope,
            activation_epoch: live_epoch,
            live: Arc::clone(&request.live),
        })
    }

    /// The plugin key the binding serves.
    pub fn plugin_key(&self) -> &str {
        &self.plugin_key
    }

    /// The serving profile's identifier.
    pub fn profile_id(&self) -> &str {
        &self.profile_id
    }

    /// The serving profile's canonical home.
    pub fn home(&self) -> &Path {
        &self.home
    }

    /// The declared secret scope the profile's secrets live in.
    pub fn secret_scope(&self) -> &str {
        &self.secret_scope
    }

    /// The activation epoch the binding was made at.
    pub fn activation_epoch(&self) -> u64 {
        self.activation_epoch
    }

    /// Whether this binding and `other` follow the same activation: one plugin
    /// directory in one profile at one epoch. A host rebinds when they differ,
    /// refusing the old binding's holders from then on.
    pub fn follows_same_activation(&self, other: &Self) -> bool {
        self.activation_epoch == other.activation_epoch
            && self.plugin_key == other.plugin_key
            && self.profile_id == other.profile_id
            && self.home == other.home
            && self.secret_scope == other.secret_scope
    }

    /// Fails closed unless the activation is still live: the plugin was not
    /// reloaded since this binding was made and is still enabled for the
    /// profile.
    pub fn check_active(&self) -> HermesResult<()> {
        let live_epoch = self.live.epoch();
        let plugin_key = self.plugin_key.as_str();
        let profile_id = self.profile_id.as_str();
        let activation_epoch = self.activation_epoch;
        if live_epoch != activation_epoch {
            return Err(HermesError::Security(format!(
                "plugin '{plugin_key}' was reloaded since this dashboard binding was made \
                 (activation {activation_epoch}, live {live_epoch})"
            )));
        }
        if !self.live.is_enabled() {
            return Err(HermesError::Security(format!(
                "plugin '{plugin_key}' is disabled for profile '{profile_id}'"
            )));
        }
        Ok(())
    }

    /// Enters the bound profile's home and secret scope and runs `work` inside
    /// it, so background work started by a dashboard route keeps its
    /// originating profile after the HTTP response. Fails closed once the
    /// activation is gone.
    pub fn enter_scope<T>(&self, work: impl FnOnce(&PluginProfileScope) -> T) -> HermesResult<T> {
        self.check_active()?;
        let scope = PluginProfileScope {
            plugin_key: self.plugin_key.clone(),
            profile_id: self.profile_id.clone(),
            home: self.home.clone(),
            secret_scope: self.secret_scope.clone(),
        };
        Ok(work(&scope))
    }

    /// The manifest declarations of this binding's plugin, from a portable
    /// `plugin.json` `config_schema`, without executing any Python.
    pub fn portable_declarations(
        &self,
        config_schema: &Value,
    ) -> HermesResult<PluginManifestDeclarations> {
        PluginManifestDeclarations::from_portable_config_schema(&self.plugin_key, config_schema)
    }
}

/// Validates one binding identifier: non-empty, bounded, no control characters.
fn bounded_identifier(value: &str, what: &str) -> HermesResult<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Security(format!("a {what} is required")));
    }
    if trimmed.len() > MAX_ENV_KEY_BYTES {
        return Err(HermesError::Security(format!(
            "the {what} exceeds {MAX_ENV_KEY_BYTES} bytes"
        )));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Security(format!(
            "the {what} must not contain control characters"
        )));
    }
    Ok(trimmed.to_owned())
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]
mod tests {
    use std::fs;

    use serde_json::json;
    use tempfile::tempdir;

    use super::*;

    fn map_of(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect()
    }

    fn set_of(names: &[&str]) -> BTreeSet<String> {
        names.iter().map(|name| (*name).to_owned()).collect()
    }

    fn registration(name: &str, owner: &str, prefixes: &[&str]) -> PlatformRegistration {
        PlatformRegistration::new(name, owner, prefixes).unwrap()
    }

    fn print_of(config: &str) -> PlatformBuildPrint {
        PlatformBuildPrint {
            config: config.to_owned(),
            env: Some(["env-", config].join("")),
            ready: None,
            plugin: "plugin".to_owned(),
        }
    }

    fn print_for(
        registry: &PlatformRegistrySnapshot,
        manifest: Option<&PluginManifestDeclarations>,
        platform: &str,
        dotenv: &[(&str, &str)],
    ) -> PlatformBuildPrint {
        let config = map_of(&[("enabled", "true")]);
        let dotenv_map = map_of(dotenv);
        compute_platform_build_print(&BuildPrintInput {
            platform,
            config: &config,
            dotenv: Some(&dotenv_map),
            registry,
            manifest,
            owner_revision: "rev-1",
            requirements_met: Some(true),
        })
        .unwrap()
    }

    fn bound_binding(home: &Path) -> (Arc<ActivationLiveStatus>, DashboardPluginServiceBinding) {
        let live = Arc::new(ActivationLiveStatus::new(4, true));
        let binding = DashboardPluginServiceBinding::bind(&DashboardServiceRequest {
            plugin_key: "acme".to_owned(),
            profile_id: "work".to_owned(),
            home: home.to_path_buf(),
            secret_scope: ["scope-", "work"].join(""),
            activation_epoch: 4,
            live: Arc::clone(&live),
        })
        .unwrap();
        (live, binding)
    }

    #[test]
    fn binding_retains_the_profile_across_background_work() {
        let directory = tempdir().unwrap();
        let home = directory.path().join("profiles/work");
        fs::create_dir_all(&home).unwrap();
        let (_live, binding) = bound_binding(&home);

        // Background work after the response: another thread, another call.
        let moved = binding.clone();
        let observed = std::thread::spawn(move || {
            moved.enter_scope(|scope| {
                (
                    scope.profile_id().to_owned(),
                    scope.home().to_path_buf(),
                    scope.secret_scope().to_owned(),
                    scope.plugin_key().to_owned(),
                )
            })
        })
        .join()
        .unwrap()
        .unwrap();
        assert_eq!(observed.0, "work");
        assert_eq!(observed.1, home.canonicalize().unwrap());
        assert_eq!(observed.2, ["scope-", "work"].join(""));
        assert_eq!(observed.3, "acme");
        assert_eq!(binding.activation_epoch(), 4);
        assert_eq!(binding.profile_id(), "work");
        assert!(binding.follows_same_activation(&binding));
    }

    #[test]
    fn binding_fails_closed_after_a_reload_or_a_disable() {
        let directory = tempdir().unwrap();
        let home = directory.path().join("profiles/work");
        fs::create_dir_all(&home).unwrap();
        let (live, binding) = bound_binding(&home);
        binding.enter_scope(|_| ()).unwrap();

        live.set_enabled(false);
        let disabled = binding.enter_scope(|_| ()).unwrap_err();
        assert!(matches!(disabled, HermesError::Security(_)));
        assert!(disabled.to_string().contains("disabled"), "{disabled}");

        live.set_enabled(true);
        live.reload();
        let reloaded = binding.check_active().unwrap_err();
        assert!(matches!(reloaded, HermesError::Security(_)));
        assert!(reloaded.to_string().contains("reloaded"), "{reloaded}");
        assert!(binding.enter_scope(|_| ()).is_err());
    }

    #[test]
    fn binding_refuses_an_incomplete_request() {
        let directory = tempdir().unwrap();
        let valid_home = directory.path().join("home");
        fs::create_dir_all(&valid_home).unwrap();
        let live = Arc::new(ActivationLiveStatus::new(1, true));
        let mut request = DashboardServiceRequest {
            plugin_key: "  ".to_owned(),
            profile_id: "work".to_owned(),
            home: valid_home.clone(),
            secret_scope: "scope".to_owned(),
            activation_epoch: 1,
            live: Arc::clone(&live),
        };
        assert!(DashboardPluginServiceBinding::bind(&request).is_err());

        request.plugin_key = "acme".to_owned();
        request.secret_scope = "bad\u{7}scope".to_owned();
        assert!(DashboardPluginServiceBinding::bind(&request).is_err());

        request.secret_scope = "scope".to_owned();
        request.home = PathBuf::new();
        assert!(DashboardPluginServiceBinding::bind(&request).is_err());

        request.home = directory.path().join("missing");
        assert!(DashboardPluginServiceBinding::bind(&request).is_err());

        request.home = valid_home;
        let binding = DashboardPluginServiceBinding::bind(&request).unwrap();
        assert!(binding.follows_same_activation(&binding));
    }

    #[test]
    fn binding_refuses_an_activation_epoch_off_the_live_status() {
        let directory = tempdir().unwrap();
        let home = directory.path().join("profiles/work");
        fs::create_dir_all(&home).unwrap();
        let live = Arc::new(ActivationLiveStatus::new(4, true));
        let request = |epoch: u64| DashboardServiceRequest {
            plugin_key: "acme".to_owned(),
            profile_id: "work".to_owned(),
            home: home.clone(),
            secret_scope: "scope".to_owned(),
            activation_epoch: epoch,
            live: Arc::clone(&live),
        };

        // A forged future epoch is refused outright: it cannot gain validity
        // when a reload later moves the live epoch onto it.
        let future = DashboardPluginServiceBinding::bind(&request(5)).unwrap_err();
        assert!(matches!(future, HermesError::Security(_)));
        assert!(future.to_string().contains("epoch"), "{future}");
        assert!(DashboardPluginServiceBinding::bind(&request(3)).is_err());

        let binding = DashboardPluginServiceBinding::bind(&request(4)).unwrap();
        assert_eq!(binding.activation_epoch(), 4);
        binding.enter_scope(|_| ()).unwrap();

        // After a reload only a rebind against the new live epoch binds.
        live.reload();
        assert!(DashboardPluginServiceBinding::bind(&request(4)).is_err());
        let rebound = DashboardPluginServiceBinding::bind(&request(5)).unwrap();
        assert_eq!(rebound.activation_epoch(), 5);
        assert!(!binding.follows_same_activation(&rebound));
    }

    #[test]
    fn binding_derives_portable_declarations_from_the_schema() {
        let directory = tempdir().unwrap();
        let home = directory.path().join("home");
        fs::create_dir_all(&home).unwrap();
        let (_live, binding) = bound_binding(&home);
        let schema = json!({
            "token": {"type": "secret", "env": "ACME_A"},
            "api_key": {"type": "secret", "required": true},
            "flag": {"secret": true},
            "region": {"type": "str", "env": "ACME_REGION"},
            "proxy": {"type": "secret", "env": "HTTPS_PROXY"},
            "plain": "secret",
        });
        let declarations = binding.portable_declarations(&schema).unwrap();
        assert_eq!(declarations.plugin_key, "acme");
        assert!(
            declarations
                .requires_env
                .contains(&"ACME_API_KEY".to_owned())
        );
        assert!(declarations.optional_env.contains(&"ACME_A".to_owned()));
        assert!(declarations.optional_env.contains(&"ACME_FLAG".to_owned()));
        let declared = declarations.declared_env_names().unwrap();
        assert!(declared.contains("ACME_A"));
        assert!(declared.contains("ACME_API_KEY"));
        assert!(!declared.contains("ACME_PLAIN"));
        assert!(!declared.contains("ACME_REGION"));
        assert!(!declared.contains("HTTPS_PROXY"));
    }

    #[test]
    fn manifest_declarations_left_out_reserved_names_and_enforce_bounds() {
        let native = PluginManifestDeclarations::new(
            "acme",
            &["PATH", "ACME_B"],
            &["HERMES_YOLO", "ACME_C"],
        )
        .unwrap();
        assert_eq!(
            native.declared_env_names().unwrap(),
            set_of(&["ACME_B", "ACME_C"])
        );

        let too_many: Vec<String> = (0..=MAX_DECLARED_ENV_KEYS)
            .map(|index| format!("ACME_KEY_{index}"))
            .collect();
        let refs: Vec<&str> = too_many.iter().map(String::as_str).collect();
        assert!(PluginManifestDeclarations::new("acme", &refs, &[]).is_err());

        let long = "A".repeat(MAX_ENV_KEY_BYTES + 1);
        assert!(PluginManifestDeclarations::new("acme", &[long.as_str()], &[]).is_err());

        assert!(PluginManifestDeclarations::new(" ", &["ACME_A"], &[]).is_err());
    }

    #[test]
    fn dangerous_host_env_names_are_never_declarable_or_ownable() {
        let schema = json!({
            "shell": {"type": "secret", "env": "BASH_ENV"},
            "split": {"type": "secret", "env": "IFS"},
            "run": {"type": "secret", "env": "ENV", "required": true},
            "dirs": {"type": "secret", "env": "CDPATH"},
            "hook": {"type": "secret", "env": "PROMPT_COMMAND"},
            "git": {"type": "secret", "env": "GIT_CONFIG_GLOBAL"},
            "ssh": {"type": "secret", "env": "SSH_ASKPASS"},
            "node": {"type": "secret", "env": "NODE_OPTIONS"},
            "loader": {"type": "secret", "env": "LD_PRELOAD"},
            "own": {"type": "secret", "env": "ACME_TOKEN"},
        });
        let declarations =
            PluginManifestDeclarations::from_portable_config_schema("acme", &schema).unwrap();
        assert_eq!(
            declarations.declared_env_names().unwrap(),
            set_of(&["ACME_TOKEN"])
        );
        for name in [
            "BASH_ENV",
            "IFS",
            "ENV",
            "CDPATH",
            "PROMPT_COMMAND",
            "GIT_CONFIG_GLOBAL",
            "SSH_ASKPASS",
            "NODE_OPTIONS",
            "LD_PRELOAD",
        ] {
            assert!(
                !declarations.requires_env.contains(&name.to_owned())
                    && !declarations.optional_env.contains(&name.to_owned()),
                "{name} must stay undeclared"
            );
        }

        // A native manifest cannot make them the plugin's either.
        let native =
            PluginManifestDeclarations::new("acme", &["BASH_ENV", "ACME_OK"], &["IFS"]).unwrap();
        assert_eq!(native.declared_env_names().unwrap(), set_of(&["ACME_OK"]));

        let registry =
            PlatformRegistrySnapshot::new(vec![registration("acme_chat", "acme", &["ACME_CHAT_"])])
                .unwrap();
        let scope =
            PluginEnvScope::build(&registry, "acme", &set_of(&["acme_chat"]), None).unwrap();
        for name in [
            "BASH_ENV",
            "IFS",
            "ENV",
            "CDPATH",
            "PROMPT_COMMAND",
            "GIT_CONFIG",
            "SSH_AGENT_PID",
            "NODE_OPTIONS",
            "PYTHONPATH",
            "LD_LIBRARY_PATH",
            "DYLD_INSERT_LIBRARIES",
        ] {
            assert!(!scope.owns(name), "{name} must never be owned");
        }
    }

    #[test]
    fn env_names_must_be_strict_ascii_identifiers() {
        assert!(bounded_env_name("ACME_X").is_ok());
        assert!(bounded_env_name("_PRIVATE").is_ok());
        assert!(bounded_env_name("a").is_ok());
        for bad in [
            "ACME=X", "ACME\0X", "ACME X", "ACME-X", "1ACME", "=ACME", "ACMÉ", "ACME.X",
            "\"ACME\"", "ACME\n", "\u{7}",
        ] {
            assert!(bounded_env_name(bad).is_err(), "{bad:?} must be refused");
        }
        let long = "A".repeat(MAX_ENV_KEY_BYTES + 1);
        assert!(bounded_env_name(long.as_str()).is_err());
        assert!(bounded_env_name(&"A".repeat(MAX_ENV_KEY_BYTES)).is_ok());

        // Declarations refuse them too, from native lists and portable schemas.
        assert!(PluginManifestDeclarations::new("acme", &["ACME=X"], &[]).is_err());
        assert!(PluginManifestDeclarations::new("acme", &["ACME\0X"], &[]).is_err());
        let schema = json!({"token": {"type": "secret", "env": "ACME=X"}});
        assert!(PluginManifestDeclarations::from_portable_config_schema("acme", &schema).is_err());
        let nul_schema = json!({"token": {"type": "secret", "env": "ACME\0X"}});
        assert!(
            PluginManifestDeclarations::from_portable_config_schema("acme", &nul_schema).is_err()
        );
    }

    #[test]
    fn declared_names_reach_the_scope_and_foreign_ones_stay_out() {
        let registry = PlatformRegistrySnapshot::new(vec![
            registration("acme_chat", "acme", &["ACME_CHAT_"]),
            registration("otherchat", "other-plugin", &["OTHERCHAT_"]),
            registration("slack", "", &["SLACK_"]),
            registration("acme_chat_pro", "acme-pro", &["ACME_CHAT_PRO_"]),
        ])
        .unwrap();
        let manifest =
            PluginManifestDeclarations::new("acme", &["ACME_A", "SHARED_VENDOR_KEY"], &["ACME_B"])
                .unwrap();
        let owned = set_of(&["acme_chat"]);
        let scope = PluginEnvScope::build(&registry, "acme", &owned, Some(&manifest)).unwrap();
        for name in ["ACME_CHAT_TOKEN", "ACME_A", "ACME_B", "SHARED_VENDOR_KEY"] {
            assert!(scope.owns(name), "{name} must be owned");
        }
        for name in [
            "HERMES_YOLO_MODE",
            "GATEWAY_ALLOW_ALL",
            "PATH",
            "HOME",
            "TMPDIR",
            "LD_LIBRARY_PATH",
            "DYLD_LIBRARY_PATH",
            "RUST_LOG",
            "SSL_CERT_FILE",
            "SLACK_BOT_TOKEN",
            "OTHERCHAT_TOKEN",
            "ACME_CHAT_PRO_TOKEN",
            "UNRELATED_KEY",
            "",
        ] {
            assert!(!scope.owns(name), "{name} must stay out");
        }

        // Another plugin's scope does not admit acme's declared names.
        let other_scope =
            PluginEnvScope::build(&registry, "other-plugin", &set_of(&["otherchat"]), None)
                .unwrap();
        assert!(!other_scope.owns("ACME_A"));
        assert!(other_scope.owns("OTHERCHAT_TOKEN"));

        assert!(PluginEnvScope::build(&registry, " ", &owned, None).is_err());
        assert!(PluginEnvScope::build(&registry, "acme", &BTreeSet::new(), None).is_ok());
    }

    #[test]
    fn an_env_name_belongs_to_its_most_specific_platform() {
        let registry = PlatformRegistrySnapshot::new(vec![
            PlatformRegistration::new("ownchat", "ownchat-plugin", &["OWNCHAT_"])
                .unwrap()
                .with_required_env(&["SHARED_VENDOR_KEY", "SLACK_BOT_TOKEN"])
                .with_runner_read_env(&["GATEWAY_ALLOW_ALL_USERS"]),
            registration("ownchat_pro", "pro", &["OWNCHAT_PRO_"]),
            registration("slack", "", &["SLACK_"]),
        ])
        .unwrap();
        let scope = PluginEnvScope::build(&registry, "ownchat-plugin", &set_of(&["ownchat"]), None)
            .unwrap();
        for name in ["OWNCHAT_TOKEN", "SHARED_VENDOR_KEY"] {
            assert!(scope.owns(name), "{name} must be owned");
        }
        for name in [
            "OWNCHAT_PRO_TOKEN",
            "SLACK_BOT_TOKEN",
            "GATEWAY_ALLOW_ALL_USERS",
            "UNRELATED_KEY",
        ] {
            assert!(!scope.owns(name), "{name} belongs to its own platform");
        }
    }

    #[test]
    fn a_manifest_does_not_take_over_names_another_platforms_entry_claims() {
        let registry = PlatformRegistrySnapshot::new(vec![
            registration("acme_chat", "acme", &["ACME_CHAT_"]),
            PlatformRegistration::new("vendortool", "other-plugin", &["VENDORTOOL_"])
                .unwrap()
                .with_required_env(&["VENDOR_BOT_TOKEN"])
                .with_runner_read_env(&["VENDOR_USERS"])
                .with_own_policy_env(&["VENDOR_POLICY"])
                .with_activation_env(&["VENDOR_ENABLE"]),
        ])
        .unwrap();
        let manifest = PluginManifestDeclarations::new(
            "acme",
            &[
                "ACME_VENDOR_TOKEN",
                "VENDOR_BOT_TOKEN",
                "VENDOR_USERS",
                "VENDOR_POLICY",
                "VENDOR_ENABLE",
                "VENDORTOOL_KEY",
            ],
            &[],
        )
        .unwrap();
        let scope =
            PluginEnvScope::build(&registry, "acme", &set_of(&["acme_chat"]), Some(&manifest))
                .unwrap();
        assert!(scope.owns("ACME_VENDOR_TOKEN"));
        for name in [
            "VENDOR_BOT_TOKEN",
            "VENDOR_USERS",
            "VENDOR_POLICY",
            "VENDOR_ENABLE",
            "VENDORTOOL_KEY",
        ] {
            assert!(!scope.owns(name), "{name} belongs to its own platform");
        }

        // A credential both entries declare is each one's own.
        let shared = PlatformRegistrySnapshot::new(vec![
            PlatformRegistration::new("acme_chat", "acme", &["ACME_CHAT_"])
                .unwrap()
                .with_required_env(&["VENDOR_BOT_TOKEN"]),
            PlatformRegistration::new("vendortool", "other-plugin", &["VENDORTOOL_"])
                .unwrap()
                .with_required_env(&["VENDOR_BOT_TOKEN"]),
        ])
        .unwrap();
        let scope = PluginEnvScope::build(&shared, "acme", &set_of(&["acme_chat"]), None).unwrap();
        assert!(scope.owns("VENDOR_BOT_TOKEN"));
    }

    #[test]
    fn a_platforms_own_activation_env_is_its_own_to_apply() {
        let registry = PlatformRegistrySnapshot::new(vec![
            PlatformRegistration::new("acme_chat", "acme", &["ACME_CHAT_"])
                .unwrap()
                .with_activation_env(&["ACME_CHAT_ENABLED", "ACME_ENABLE"]),
            registration("otherchat", "other-plugin", &["OTHERCHAT_"])
                .with_activation_env(&["OTHERCHAT_ENABLE"]),
        ])
        .unwrap();
        let scope =
            PluginEnvScope::build(&registry, "acme", &set_of(&["acme_chat"]), None).unwrap();
        // The owned entry's own unprefixed activation name is the plugin's to
        // apply; the sibling platform's stays out.
        assert!(scope.owns("ACME_ENABLE"));
        assert!(scope.owns("ACME_CHAT_ENABLED"));
        assert!(!scope.owns("OTHERCHAT_ENABLE"));

        // A foreign prefix still wins over a declared activation name.
        let contested = PlatformRegistrySnapshot::new(vec![
            PlatformRegistration::new("acme_chat", "acme", &["ACME_CHAT_"])
                .unwrap()
                .with_activation_env(&["SLACK_BOT_TOKEN"]),
            registration("slack", "", &["SLACK_"]),
        ])
        .unwrap();
        let scope =
            PluginEnvScope::build(&contested, "acme", &set_of(&["acme_chat"]), None).unwrap();
        assert!(!scope.owns("SLACK_BOT_TOKEN"));
    }

    #[test]
    fn unrelated_pending_env_changes_stay_untouched() {
        let registry = PlatformRegistrySnapshot::new(vec![
            registration("acme_chat", "acme", &["ACME_CHAT_"]),
            registration("otherchat", "other-plugin", &["OTHERCHAT_"]),
        ])
        .unwrap();
        let scope =
            PluginEnvScope::build(&registry, "acme", &set_of(&["acme_chat"]), None).unwrap();
        let previous = map_of(&[("ACME_CHAT_TOKEN", "old"), ("ACME_CHAT_GONE", "bye")]);
        let current = map_of(&[
            ("ACME_CHAT_TOKEN", "new"),
            ("OTHERCHAT_COLOR", "blue"),
            ("SLACK_IGNORED_CHANNELS", "C1"),
            ("UNRELATED_KEY", "x"),
        ]);
        let process_env = map_of(&[("ACME_CHAT_TOKEN", "old"), ("ACME_CHAT_GONE", "bye")]);
        let (env, report) =
            apply_plugin_scoped_env_changes(&scope, &previous, &current, &process_env).unwrap();
        assert_eq!(env.get("ACME_CHAT_TOKEN").map(String::as_str), Some("new"));
        assert!(!env.contains_key("ACME_CHAT_GONE"));
        assert!(!env.contains_key("OTHERCHAT_COLOR"));
        assert!(!env.contains_key("UNRELATED_KEY"));
        assert_eq!(report.applied, vec!["ACME_CHAT_TOKEN".to_owned()]);
        assert_eq!(report.removed, vec!["ACME_CHAT_GONE".to_owned()]);
        assert_eq!(
            report.untouched,
            vec![
                "OTHERCHAT_COLOR".to_owned(),
                "SLACK_IGNORED_CHANNELS".to_owned(),
                "UNRELATED_KEY".to_owned(),
            ]
        );

        // A launch-provided value the `.env` never named is not the `.env`'s
        // to remove.
        let launch_env = map_of(&[("ACME_CHAT_TOKEN", "from-launch")]);
        let (env, report) =
            apply_plugin_scoped_env_changes(&scope, &BTreeMap::new(), &current, &launch_env)
                .unwrap();
        assert_eq!(env.get("ACME_CHAT_TOKEN").map(String::as_str), Some("new"));
        assert_eq!(report.removed, Vec::<String>::new());
        assert_eq!(report.applied, vec!["ACME_CHAT_TOKEN".to_owned()]);
    }

    #[test]
    fn rotating_a_shared_credential_restarts_every_platform_of_the_plugin() {
        let registry = PlatformRegistrySnapshot::new(vec![
            PlatformRegistration::new("acme_chat", "acme", &["ACME_CHAT_"])
                .unwrap()
                .with_runner_read_env(&["ACME_CHAT_ALLOWED_USERS", "ACME_CHAT_HOME_CHANNEL"]),
            registration("acme_alerts", "acme", &["ACME_ALERT_"]),
            registration("acme_chat_pro", "acme-pro", &["ACME_CHAT_PRO_"]),
            registration("slack", "", &["SLACK_"]),
        ])
        .unwrap();
        let manifest = PluginManifestDeclarations::new(
            "acme",
            &["ACME_CHAT_TOKEN", "ACME_CHAT_PRO_TOKEN", "SLACK_BOT_TOKEN"],
            &[],
        )
        .unwrap();

        let empty = print_for(&registry, Some(&manifest), "acme_chat", &[]);
        let alerts_empty = print_for(&registry, Some(&manifest), "acme_alerts", &[]);

        // Rotating the shared declared credential moves BOTH siblings' prints.
        let old = print_for(
            &registry,
            Some(&manifest),
            "acme_chat",
            &[("ACME_CHAT_TOKEN", "old")],
        );
        let new = print_for(
            &registry,
            Some(&manifest),
            "acme_chat",
            &[("ACME_CHAT_TOKEN", "new")],
        );
        assert_ne!(old.env, new.env);
        assert_ne!(empty.env, new.env);
        let alerts_old = print_for(
            &registry,
            Some(&manifest),
            "acme_alerts",
            &[("ACME_CHAT_TOKEN", "old")],
        );
        let alerts_new = print_for(
            &registry,
            Some(&manifest),
            "acme_alerts",
            &[("ACME_CHAT_TOKEN", "new")],
        );
        assert_ne!(alerts_old.env, alerts_new.env);
        assert_ne!(alerts_empty.env, alerts_new.env);
        assert!(new.differs(&empty));

        // An undeclared name stays with the platform whose prefix it has.
        let extra_old = print_for(
            &registry,
            Some(&manifest),
            "acme_chat",
            &[("ACME_CHAT_EXTRA", "one")],
        );
        let extra_new = print_for(
            &registry,
            Some(&manifest),
            "acme_chat",
            &[("ACME_CHAT_EXTRA", "two")],
        );
        assert_ne!(extra_old.env, extra_new.env);
        let alerts_extra = print_for(
            &registry,
            Some(&manifest),
            "acme_alerts",
            &[("ACME_CHAT_EXTRA", "two")],
        );
        assert_eq!(alerts_extra.env, alerts_empty.env);

        // A gate the runner reads itself restarts nothing, on either platform.
        let users = print_for(
            &registry,
            Some(&manifest),
            "acme_chat",
            &[("ACME_CHAT_ALLOWED_USERS", "someone")],
        );
        assert_eq!(users.env, empty.env);
        let thread = print_for(
            &registry,
            Some(&manifest),
            "acme_chat",
            &[("ACME_CHAT_HOME_CHANNEL_THREAD_ID", "7")],
        );
        assert_eq!(thread.env, empty.env);
        let alerts_gate = print_for(
            &registry,
            Some(&manifest),
            "acme_alerts",
            &[("ACME_CHAT_ALLOWED_USERS", "someone")],
        );
        assert_eq!(alerts_gate.env, alerts_empty.env);

        // Names under another plugin's or a built-in platform's prefix stay out
        // although declared.
        let foreign = print_for(
            &registry,
            Some(&manifest),
            "acme_chat",
            &[("SLACK_BOT_TOKEN", "x")],
        );
        assert_eq!(foreign.env, empty.env);
        let alerts_foreign = print_for(
            &registry,
            Some(&manifest),
            "acme_alerts",
            &[("ACME_CHAT_PRO_TOKEN", "x")],
        );
        assert_eq!(alerts_foreign.env, alerts_empty.env);

        // The same inputs give the same digest.
        assert_eq!(
            new.env,
            print_for(
                &registry,
                Some(&manifest),
                "acme_chat",
                &[("ACME_CHAT_TOKEN", "new")]
            )
            .env
        );
    }

    #[test]
    fn a_longer_foreign_prefix_keeps_its_names_out_of_the_build_print() {
        let registry = PlatformRegistrySnapshot::new(vec![
            PlatformRegistration::new("acme_chat", "acme", &["ACME_CHAT_"])
                .unwrap()
                .with_runner_read_env(&["ACME_CHAT_ALLOWED_USERS"]),
            registration("acme_chat_pro", "acme-pro", &["ACME_CHAT_PRO_"]),
        ])
        .unwrap();
        let manifest = PluginManifestDeclarations::new("acme", &["ACME_CHAT_TOKEN"], &[]).unwrap();

        let base = print_for(&registry, Some(&manifest), "acme_chat", &[]);
        // Rotating `acme_chat_pro`'s own credential never moves `acme_chat`:
        // the longer foreign prefix owns the name.
        let with_pro = print_for(
            &registry,
            Some(&manifest),
            "acme_chat",
            &[("ACME_CHAT_PRO_TOKEN", "rotated")],
        );
        assert_eq!(with_pro.env, base.env);
        assert!(!with_pro.differs(&base));

        // Even a manifest declaration cannot pull it in.
        let declaring = PluginManifestDeclarations::new(
            "acme",
            &["ACME_CHAT_TOKEN", "ACME_CHAT_PRO_TOKEN"],
            &[],
        )
        .unwrap();
        let declared_pro = print_for(
            &registry,
            Some(&declaring),
            "acme_chat",
            &[("ACME_CHAT_PRO_TOKEN", "rotated")],
        );
        assert_eq!(declared_pro.env, base.env);

        // The pro platform's own print does move with its credential.
        let pro_base = print_for(&registry, None, "acme_chat_pro", &[]);
        let pro_new = print_for(
            &registry,
            None,
            "acme_chat_pro",
            &[("ACME_CHAT_PRO_TOKEN", "rotated")],
        );
        assert_ne!(pro_base.env, pro_new.env);

        // The platform's own token still moves its own print.
        let with_own = print_for(
            &registry,
            Some(&manifest),
            "acme_chat",
            &[("ACME_CHAT_TOKEN", "rotated")],
        );
        assert_ne!(with_own.env, base.env);
        assert!(with_own.differs(&base));
    }

    #[test]
    fn distinct_name_value_pairs_never_share_digest_material() {
        let registry =
            PlatformRegistrySnapshot::new(vec![registration("acme_chat", "acme", &["ACME_CHAT_"])])
                .unwrap();
        let print_with =
            |dotenv: &[(&str, &str)]| print_for(&registry, None, "acme_chat", dotenv).env;
        // Separator-carrying and `=`-carrying values can no longer merge
        // neighbouring pairs into the same material.
        assert_ne!(
            print_with(&[("ACME_CHAT_A", "b"), ("ACME_CHAT_C", "d")]),
            print_with(&[("ACME_CHAT_A", "b\u{1f}ACME_CHAT_C"), ("ACME_CHAT_D", "d")]),
        );
        assert_ne!(
            print_with(&[("ACME_CHAT_A", "1=2"), ("ACME_CHAT_C", "3")]),
            print_with(&[("ACME_CHAT_A", "1"), ("ACME_CHAT_C", "2=3")]),
        );
        // The config digest is framed the same way: these two maps produced
        // the same material under a bare `name=value` framing.
        let config_print = |config: &BTreeMap<String, String>| {
            compute_platform_build_print(&BuildPrintInput {
                platform: "acme_chat",
                config,
                dotenv: None,
                registry: &registry,
                manifest: None,
                owner_revision: "rev-1",
                requirements_met: None,
            })
            .unwrap()
            .config
        };
        let first = map_of(&[("a", "b\u{1f}c"), ("d", "e")]);
        let second = map_of(&[("a", "b"), ("c\u{1f}d", "e")]);
        assert_ne!(config_print(&first), config_print(&second));

        // Owner and owner_revision are length-framed too, so delimiter-carrying
        // transitions can never share config or plugin digest material.
        let empty = BTreeMap::new();
        let reg_a =
            PlatformRegistrySnapshot::new(vec![registration("acme_chat", "acme", &["ACME_CHAT_"])])
                .unwrap();
        let reg_b = PlatformRegistrySnapshot::new(vec![registration(
            "acme_chat",
            "acme\u{1f}revision=r1",
            &["ACME_CHAT_"],
        )])
        .unwrap();
        let print_a = compute_platform_build_print(&BuildPrintInput {
            platform: "acme_chat",
            config: &empty,
            dotenv: Some(&empty),
            registry: &reg_a,
            manifest: None,
            owner_revision: "r1\u{1f}revision=r2",
            requirements_met: None,
        })
        .unwrap();
        let print_b = compute_platform_build_print(&BuildPrintInput {
            platform: "acme_chat",
            config: &empty,
            dotenv: Some(&empty),
            registry: &reg_b,
            manifest: None,
            owner_revision: "r2",
            requirements_met: None,
        })
        .unwrap();
        assert_ne!(print_a.config, print_b.config);
        assert_ne!(print_a.plugin, print_b.plugin);
    }

    #[test]
    fn a_build_print_covers_config_identity_and_requirements() {
        let registry = PlatformRegistrySnapshot::new(vec![
            registration("acme_chat", "acme", &["ACME_CHAT_"])
                .with_required_env(&["ACME_CHAT_TOKEN"]),
        ])
        .unwrap();
        let manifest = PluginManifestDeclarations::new("acme", &["ACME_CHAT_TOKEN"], &[]).unwrap();
        let config = map_of(&[("enabled", "true")]);
        let dotenv = map_of(&[("ACME_CHAT_TOKEN", "new")]);

        let base = compute_platform_build_print(&BuildPrintInput {
            platform: "acme_chat",
            config: &config,
            dotenv: Some(&dotenv),
            registry: &registry,
            manifest: Some(&manifest),
            owner_revision: "rev-1",
            requirements_met: Some(true),
        })
        .unwrap();
        assert_eq!(base.ready, Some(true));
        assert_eq!(
            base.plugin,
            compute_platform_build_print(&BuildPrintInput {
                platform: "acme_chat",
                config: &config,
                dotenv: Some(&dotenv),
                registry: &registry,
                manifest: Some(&manifest),
                owner_revision: "rev-1",
                requirements_met: Some(false),
            })
            .unwrap()
            .plugin
        );

        // A config change moves the config digest.
        let mut changed_config = config.clone();
        changed_config.insert("token".to_owned(), "different".to_owned());
        let changed = compute_platform_build_print(&BuildPrintInput {
            platform: "acme_chat",
            config: &changed_config,
            dotenv: Some(&dotenv),
            registry: &registry,
            manifest: Some(&manifest),
            owner_revision: "rev-1",
            requirements_met: Some(true),
        })
        .unwrap();
        assert_ne!(changed.config, base.config);
        assert!(changed.differs(&base));

        // A code revision moves the config digest and the plugin digest.
        let revised = compute_platform_build_print(&BuildPrintInput {
            platform: "acme_chat",
            config: &config,
            dotenv: Some(&dotenv),
            registry: &registry,
            manifest: Some(&manifest),
            owner_revision: "rev-2",
            requirements_met: Some(true),
        })
        .unwrap();
        assert_ne!(revised.config, base.config);
        assert_ne!(revised.plugin, base.plugin);

        // A requirements probe that turns met restarts a platform that built
        // nothing; a built one never restarts over its probe.
        let mut unmet = base.clone();
        unmet.ready = Some(false);
        let mut met = base.clone();
        met.ready = Some(true);
        assert!(unmet.differs(&met));
        assert!(!met.differs(&unmet));
        assert_eq!(unmet.built().ready, None);

        // A config-only print carries no env digest and no probe.
        let config_only = compute_platform_build_print(&BuildPrintInput {
            platform: "acme_chat",
            config: &config,
            dotenv: None,
            registry: &registry,
            manifest: Some(&manifest),
            owner_revision: "rev-1",
            requirements_met: Some(true),
        })
        .unwrap();
        assert_eq!(config_only.env, None);
        assert_eq!(config_only.ready, None);

        // An unregistered platform has no probe and no owner.
        let unregistered = compute_platform_build_print(&BuildPrintInput {
            platform: "ghost",
            config: &config,
            dotenv: Some(&dotenv),
            registry: &registry,
            manifest: Some(&manifest),
            owner_revision: "",
            requirements_met: Some(true),
        })
        .unwrap();
        assert_eq!(unregistered.ready, None);
        assert_eq!(unregistered.plugin, "");
    }

    #[test]
    fn the_build_print_debug_never_shows_a_dotenv_value() {
        let registry =
            PlatformRegistrySnapshot::new(vec![registration("acme_chat", "acme", &["ACME_CHAT_"])])
                .unwrap();
        let config = map_of(&[("enabled", "true")]);
        let dotenv = map_of(&[
            ("ACME_CHAT_TOKEN", "s3cr3t-token-value"),
            ("ACME_CHAT_SECRET", "hunter2"),
        ]);
        let input = BuildPrintInput {
            platform: "acme_chat",
            config: &config,
            dotenv: Some(&dotenv),
            registry: &registry,
            manifest: None,
            owner_revision: "rev-1",
            requirements_met: Some(true),
        };
        let debug = format!("{input:?}");
        assert!(!debug.contains("s3cr3t-token-value"), "{debug}");
        assert!(!debug.contains("hunter2"), "{debug}");
        assert!(debug.contains("[REDACTED]"), "{debug}");
        assert!(debug.contains("2 keys"), "{debug}");

        let config_only = BuildPrintInput {
            dotenv: None,
            ..input
        };
        let debug = format!("{config_only:?}");
        assert!(!debug.contains("s3cr3t-token-value"), "{debug}");
        assert!(debug.contains("dotenv: None"), "{debug}");
    }

    #[test]
    fn reconcile_applies_only_the_plugins_own_platforms() {
        let registry = PlatformRegistrySnapshot::new(vec![
            registration("ownchat", "own-plugin", &["OWNCHAT_"]),
            registration("otherchat", "other-plugin", &["OTHERCHAT_"]),
        ])
        .unwrap();
        let mut ledger = ReconcileLedger::default();
        ledger.built.insert("ownchat".to_owned(), print_of("v1"));
        ledger.built.insert("otherchat".to_owned(), print_of("v1"));
        let mut wanted = BTreeMap::new();
        wanted.insert("ownchat".to_owned(), print_of("v2"));
        wanted.insert("otherchat".to_owned(), print_of("v2"));
        let live = set_of(&["ownchat", "otherchat"]);
        let receipt = reconcile_plugin_platforms(
            &registry,
            &mut ledger,
            "own-plugin",
            None,
            &wanted,
            &BTreeMap::new(),
            &live,
            "default",
        )
        .unwrap();
        assert!(receipt.applied);
        assert!(receipt.changed);
        assert_eq!(receipt.profile, "default");
        assert_eq!(receipt.restarted, vec!["ownchat".to_owned()]);
        assert!(receipt.started.is_empty() && receipt.stopped.is_empty());
    }

    #[test]
    fn blocked_verdicts_are_recorded_and_cleared_only_for_the_plugins_own_platforms() {
        let registry = PlatformRegistrySnapshot::new(vec![
            registration("ownchat", "own-plugin", &["OWNCHAT_"]),
            registration("otherchat", "other-plugin", &["OTHERCHAT_"]),
        ])
        .unwrap();
        let mut ledger = ReconcileLedger::default();
        ledger
            .blocked
            .insert("otherchat".to_owned(), "its own reason".to_owned());
        ledger.built.insert("ownchat".to_owned(), print_of("v1"));
        let mut wanted = BTreeMap::new();
        wanted.insert("ownchat".to_owned(), print_of("v1"));
        let mut blocked_now = BTreeMap::new();
        blocked_now.insert("ownchat".to_owned(), "dependencies missing\u{7}".to_owned());
        let live = set_of(&["ownchat"]);
        let receipt = reconcile_plugin_platforms(
            &registry,
            &mut ledger,
            "own-plugin",
            None,
            &wanted,
            &blocked_now,
            &live,
            "default",
        )
        .unwrap();
        assert_eq!(
            receipt.reasons.get("ownchat").map(String::as_str),
            Some("dependencies missing")
        );
        // Another platform's verdict stays out of this plugin's receipt,
        // although the ledger still holds it for the next full read.
        assert!(!receipt.reasons.contains_key("otherchat"));
        assert_eq!(
            ledger.blocked.get("otherchat").map(String::as_str),
            Some("its own reason")
        );
        assert_eq!(
            ledger.blocked.get("ownchat").map(String::as_str),
            Some("dependencies missing")
        );

        // Recovery clears only the plugin's own verdict.
        let receipt = reconcile_plugin_platforms(
            &registry,
            &mut ledger,
            "own-plugin",
            None,
            &wanted,
            &BTreeMap::new(),
            &live,
            "default",
        )
        .unwrap();
        assert!(!receipt.reasons.contains_key("ownchat"));
        assert!(!receipt.reasons.contains_key("otherchat"));
        assert_eq!(
            ledger.blocked.get("otherchat").map(String::as_str),
            Some("its own reason")
        );
    }

    #[test]
    fn a_failed_start_is_retried_by_the_next_reconcile() {
        let registry = PlatformRegistrySnapshot::new(vec![registration(
            "ownchat",
            "own-plugin",
            &["OWNCHAT_"],
        )])
        .unwrap();
        let mut ledger = ReconcileLedger::default();
        ledger.built.insert("ownchat".to_owned(), print_of("v1"));
        let mut wanted = BTreeMap::new();
        wanted.insert("ownchat".to_owned(), print_of("v1"));
        let live = set_of(&["ownchat"]);
        let receipt = reconcile_plugin_platforms(
            &registry,
            &mut ledger,
            "own-plugin",
            None,
            &wanted,
            &BTreeMap::new(),
            &live,
            "default",
        )
        .unwrap();
        assert!(!receipt.changed);

        // The start fails: the print is dropped and the platform joins the
        // retry queue, so the next reconcile starts it again.
        record_start_failure(&mut ledger, "ownchat");
        assert!(ledger.failed.contains("ownchat"));
        assert!(!ledger.built.contains_key("ownchat"));
        let receipt = reconcile_plugin_platforms(
            &registry,
            &mut ledger,
            "own-plugin",
            None,
            &wanted,
            &BTreeMap::new(),
            &live,
            "default",
        )
        .unwrap();
        assert_eq!(receipt.started, vec!["ownchat".to_owned()]);
        record_start_success(&mut ledger, "ownchat");
        assert!(!ledger.failed.contains("ownchat"));

        // A retired platform leaves the retry queue and loses its print.
        record_start_failure(&mut ledger, "ownchat");
        record_platform_retired(&mut ledger, "ownchat");
        assert!(ledger.failed.is_empty() && ledger.built.is_empty());
    }

    #[test]
    fn a_platform_the_config_no_longer_wants_is_stopped_or_forgotten() {
        let registry = PlatformRegistrySnapshot::new(vec![registration(
            "ownchat",
            "own-plugin",
            &["OWNCHAT_"],
        )])
        .unwrap();
        let mut ledger = ReconcileLedger::default();
        ledger.built.insert("ownchat".to_owned(), print_of("v1"));
        let receipt = reconcile_plugin_platforms(
            &registry,
            &mut ledger,
            "own-plugin",
            None,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &set_of(&["ownchat"]),
            "default",
        )
        .unwrap();
        assert_eq!(receipt.stopped, vec!["ownchat".to_owned()]);

        // Nothing runs for it any more: nothing to tear down, only to forget.
        let receipt = reconcile_plugin_platforms(
            &registry,
            &mut ledger,
            "own-plugin",
            None,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeSet::new(),
            "default",
        )
        .unwrap();
        assert_eq!(receipt.stopped, Vec::<String>::new());
        assert!(!ledger.built.contains_key("ownchat"));
    }

    #[test]
    fn a_rescan_judges_only_the_platforms_among_its_scope() {
        let mut built = BTreeMap::new();
        built.insert("ownchat".to_owned(), print_of("v1"));
        built.insert("otherchat".to_owned(), print_of("v1"));
        let mut wanted = BTreeMap::new();
        wanted.insert("ownchat".to_owned(), print_of("v2"));
        wanted.insert("otherchat".to_owned(), print_of("v2"));
        let live = set_of(&["ownchat", "otherchat"]);
        let plan = plan_platform_changes(&wanted, &built, &live, Some(&set_of(&["ownchat"])));
        assert_eq!(plan.restart, vec!["ownchat".to_owned()]);
        assert_eq!(plan.stop, Vec::<String>::new());
        let full = plan_platform_changes(&wanted, &built, &live, None);
        assert_eq!(full.restart.len(), 2);
        assert!(full.restart.contains(&"otherchat".to_owned()));
    }

    #[test]
    fn reconcile_refuses_an_empty_plugin_key_and_unknown_ownership() {
        let registry = PlatformRegistrySnapshot::new(vec![registration(
            "ownchat",
            "own-plugin",
            &["OWNCHAT_"],
        )])
        .unwrap();
        let mut ledger = ReconcileLedger::default();
        let error = reconcile_plugin_platforms(
            &registry,
            &mut ledger,
            " ",
            None,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeSet::new(),
            "default",
        )
        .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)));

        // A plugin with no platforms applies nothing.
        let receipt = reconcile_plugin_platforms(
            &registry,
            &mut ledger,
            "nobody",
            None,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeSet::new(),
            "default",
        )
        .unwrap();
        assert!(receipt.applied && !receipt.changed);
        assert_eq!(receipt.started, Vec::<String>::new());
    }

    #[test]
    fn the_registry_snapshot_enforces_its_bounds() {
        let too_many: Vec<PlatformRegistration> = (0..=MAX_PLUGIN_PLATFORMS)
            .map(|index| registration(&format!("plat_{index}"), "acme", &[]))
            .collect();
        assert!(PlatformRegistrySnapshot::new(too_many).is_err());

        let full: Vec<PlatformRegistration> = (0..MAX_PLUGIN_PLATFORMS)
            .map(|index| registration(&format!("plat_{index}"), "acme", &[]))
            .collect();
        let registry = PlatformRegistrySnapshot::new(full).unwrap();
        let known: BTreeSet<String> = (0..MAX_PLUGIN_PLATFORMS)
            .map(|index| format!("plat_{index}"))
            .collect();
        let owned = owned_platforms(&registry, "acme", &known).unwrap();
        assert_eq!(owned.len(), MAX_PLUGIN_PLATFORMS);
        assert!(PlatformRegistration::new("", "acme", &[]).is_err());
    }

    #[test]
    fn blocked_reasons_are_sanitized_and_bounded() {
        let sanitized = sanitize_blocked_reason("dependencies \u{202E}missing\u{7}\nnext");
        assert_eq!(sanitized, "dependencies missing next");
        let long = "x".repeat(MAX_BLOCKED_REASON_BYTES + 40);
        assert_eq!(
            sanitize_blocked_reason(&long).len(),
            MAX_BLOCKED_REASON_BYTES
        );
        assert_eq!(sanitize_blocked_reason("\u{202A}\u{FEFF}"), "");
    }
}
